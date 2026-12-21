"""Freefall MCP tools. The app is the only live input backend."""

import asyncio
import base64
import hmac
import json
import os
import sys
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from typing import Literal

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.server import Settings
from mcp.types import ImageContent, TextContent
from starlette.responses import Response
from pydantic import BaseModel, Field

from ..config import load_config
from ..server import Session, socket_path

Mode = Literal["dry-run", "background", "drive", "guide"]


class LocalHTTP(FastMCP):
    def streamable_http_app(self):
        token = os.environ.get("FREEFALL_MCP_TOKEN", "")
        if len(token) < 32 or not token.isascii() or not token.isprintable() or " " in token:
            raise ValueError("Set FREEFALL_MCP_TOKEN to a random token (32+ printable ASCII characters, no spaces)")
        expected = ("Bearer " + token).encode()
        app = super().streamable_http_app()

        def authenticate(next_app):
            async def handle(scope, receive, send):
                if scope["type"] == "http":
                    values = [v for k, v in scope["headers"] if k.lower() == b"authorization"]
                    if len(values) != 1 or not hmac.compare_digest(values[0], expected):
                        return await Response(status_code=401, headers={"WWW-Authenticate": "Bearer"})(
                            scope, receive, send
                        )
                await next_app(scope, receive, send)

            return handle

        app.add_middleware(authenticate)
        return app


class Decision(BaseModel):
    name: str
    kind: Literal["predicate", "choice", "score"]
    instructions: str
    options: list[str] | None = None
    levels: int | None = Field(None, ge=2, le=10)


class Bridge:
    def __init__(self):
        self.local = None
        # Identity of a stale loopback-control file that already failed to
        # connect. On Windows a refused 127.0.0.1 connect costs ~2 s; retrying
        # the same unchanged file on every tool call paid that on each observe
        # and act. Retry only when the file is rewritten.
        self._control_failed = None

    async def close(self):
        if self.local:
            await self.local.close()
            self.local = None

    @staticmethod
    async def _open_windows(path):
        """(reader, writer, token) for the brain's loopback control port, or
        None when no brain is running (missing, stale or malformed endpoint)."""
        try:
            endpoint = json.loads(Path(path).read_text(encoding="utf-8"))
            port, token = int(endpoint["port"]), endpoint["token"]
            if not isinstance(token, str):
                return None
            async with asyncio.timeout(0.3):
                reader, writer = await asyncio.open_connection("127.0.0.1", port, limit=16 << 20)
        except (OSError, ValueError, KeyError, TypeError, TimeoutError):
            return None
        return reader, writer, token

    async def _connect_control(self, path):
        """Connect to the loopback control port unless this exact stale file
        already failed; a rewritten file gets one fresh attempt."""
        try:
            st = os.stat(path)
        except OSError:
            return None
        key = (st.st_mtime_ns, st.st_size)
        if key == self._control_failed:
            return None
        conn = await self._open_windows(path)
        if conn is None:
            self._control_failed = key
        else:
            self._control_failed = None
        return conn

    async def call(self, op, **args):
        path = socket_path(int(os.getenv("FREEFALL_PORT", "8765")))
        conn = None
        if sys.platform == "win32":
            conn = await self._connect_control(path)
        else:
            try:
                reader, writer = await asyncio.open_unix_connection(path, limit=16 << 20)
                conn = reader, writer, None
            except (FileNotFoundError, ConnectionRefusedError):
                pass
        if conn is not None:
            reader, writer, token = conn
            request = dict(op=op, **args)
            if token is not None:
                request["token"] = token
            try:
                writer.write(json.dumps(request).encode() + b"\n")
                await writer.drain()
                response = json.loads(await reader.readline())
            finally:
                writer.close()
            if token is not None and response.get("error") == "unauthorized":
                response = {}  # endpoint file from an older run: use the local session
            if "error" in response:
                raise ValueError(response["error"])
            if "value" in response:
                await self.close()
                return response["value"]
        if not self.local:
            self.local = Session(load_config())
        return await self.local.call(op, **args)


def prepare_observe_image(
    jpeg_b64: str,
    *,
    region: list[int] | None = None,
    scale: int = 2,
    grid: bool = False,
) -> tuple[str, dict]:
    """Crop/enlarge or grid-label an observe JPEG in ORIGINAL image pixels.

    Returns the encoded JPEG and metadata. Grid labels and region offsets are
    always expressed in the source image's pixels, so a coordinate read from
    the zoomed or gridded frame can be passed to freefall_act unchanged.
    """
    from PIL import Image, ImageDraw

    try:
        scale_value = max(1, min(4, int(scale)))
    except (TypeError, ValueError):
        scale_value = 2
    image = Image.open(BytesIO(base64.b64decode(jpeg_b64))).convert("RGB")
    source_w, source_h = image.size
    crop_box = (0, 0, source_w, source_h)
    if region is not None:
        if not isinstance(region, (list, tuple)) or len(region) != 4:
            raise ValueError("region must be [x, y, width, height] in image pixels")
        try:
            x, y, w, h = (int(v) for v in region)
        except (TypeError, ValueError) as exc:
            raise ValueError("region values must be integers") from exc
        if w <= 0 or h <= 0:
            raise ValueError("region width and height must be positive")
        x2, y2 = min(source_w, x + w), min(source_h, y + h)
        x, y = max(0, x), max(0, y)
        if x2 <= x or y2 <= y:
            raise ValueError("region is outside the captured image")
        crop_box = (x, y, x2, y2)
    out = image.crop(crop_box)
    if region is not None and scale_value != 1:
        out = out.resize((out.width * scale_value, out.height * scale_value), Image.Resampling.LANCZOS)
    elif scale_value != 1 and region is None:
        out = out.resize((out.width * scale_value, out.height * scale_value), Image.Resampling.LANCZOS)
    if grid:
        draw = ImageDraw.Draw(out)
        ox, oy = crop_box[0], crop_box[1]
        span = max(crop_box[2] - ox, crop_box[3] - oy)
        step = 50 if span <= 600 else 100
        start_x = ((ox + step - 1) // step) * step
        start_y = ((oy + step - 1) // step) * step
        for gx in range(start_x, crop_box[2], step):
            px = (gx - ox) * (out.width // (crop_box[2] - ox))
            draw.line([(px, 0), (px, out.height)], fill=(255, 60, 60), width=1)
            draw.text((min(px + 2, max(0, out.width - 30)), 2), str(gx), fill=(255, 40, 40))
        for gy in range(start_y, crop_box[3], step):
            py = (gy - oy) * (out.height // (crop_box[3] - oy))
            draw.line([(0, py), (out.width, py)], fill=(255, 60, 60), width=1)
            draw.text((2, min(py + 1, max(0, out.height - 12))), str(gy), fill=(255, 40, 40))
    buffer = BytesIO()
    out.save(buffer, format="JPEG", quality=78)
    meta = {
        "source_width": source_w,
        "source_height": source_h,
        "output_width": out.width,
        "output_height": out.height,
        "region": list(crop_box),
        "scale": scale_value,
        "grid": bool(grid),
    }
    return base64.b64encode(buffer.getvalue()).decode("ascii"), meta


def build(bridge=None, host="127.0.0.1", port=8766, *, http=False):
    bridge = bridge or Bridge()

    @asynccontextmanager
    async def lifespan(server):
        try:
            yield {}
        finally:
            await bridge.close()

    # Resolve the SDK lifespan forward reference before settings validation.
    Settings.model_rebuild()
    server = LocalHTTP if http else FastMCP
    m = server(
        "freefall",
        host=host,
        port=port,
        stateless_http=http,
        lifespan=None if http else lifespan,
    )

    @m.tool()
    async def freefall_observe(
        region: list[int] | None = None,
        scale: int = 2,
        grid: bool = False,
    ):
        """Return the latest JPEG screenshot plus frame sequence, mode, label and task states.
        Optional region=[x,y,w,h] crops that area (original image pixels) and enlarges it by
        scale (1-4); grid=true overlays a labeled coordinate grid. Labels/region stay in the
        ORIGINAL image pixels, so coordinates for freefall_act are always source-image pixels."""
        data = await bridge.call("observe")
        jpeg = data.pop("jpeg")
        rendered, meta = prepare_observe_image(jpeg, region=region, scale=scale, grid=grid)
        data.update(meta)
        return [
            TextContent(type="text", text=json.dumps(data)),
            ImageContent(type="image", data=rendered, mimeType="image/jpeg"),
        ]

    @m.tool()
    async def freefall_run_task(
        text: str,
        mode: Mode | None = None,
        provider: str | None = None,
        decider: str | None = None,
    ) -> dict:
        """Start a task in `mode`, or in the app's current mode (Background by default; dry-run
        without the app). Poll freefall_task_status with task_id. Drive needs explicit app consent."""
        return await bridge.call("run_task", text=text, mode=mode, provider=provider, decider=decider)

    @m.tool()
    async def freefall_task_status(id: int) -> dict:
        """Look up one task by the numeric task_id freefall_run_task returned, as `id`: its state,
        notes and outcome ("needs_input" when it ended on a question for the user,
        "completed", "stopped", or null while running). Treat the id as an opaque number. After a reconnect, a brain restart
        or an upgrade an earlier id may be unknown; then its outcome is unavailable, so check
        what actually happened before submitting the task again. An unknown id never answers
        for another task."""
        return await bridge.call("task_status", id=id)

    @m.tool()
    async def freefall_tasks() -> list[dict]:
        """List this session's active, queued, done and stopped tasks. Each has `outcome`:
        "needs_input" (done on a question for the user: bring it back to them), "completed",
        "stopped", or null while active or queued."""
        return await bridge.call("tasks")

    @m.tool()
    async def freefall_act(lines: list[str]) -> list[str]:
        """Run validated command lines in order through safety in the current mode. Coordinates are JPEG
        pixels in the latest freefall_observe image. Batch deterministic lines (move/click, wait, type,
        press) in one call and call freefall_observe once before and once after to save round trips."""
        return await bridge.call("act", lines=lines)

    @m.tool()
    async def freefall_point(instruction: str) -> list[str]:
        """Hand one short mouse step, e.g. 'Click the "Apply" button', to the pointer lane (Dexter).
        Its clicks, moves and scrolls run through safety in the current mode. Needs FREEFALL_POINTER
        and a client capturing one target app."""
        instruction = instruction.strip()
        if not instruction:
            # Otherwise the empty line reaches the command parser and comes back
            # as "invalid command batch", which names neither the tool nor the argument.
            raise ValueError("point needs an instruction, e.g. 'Click the \"Apply\" button'")
        quoted = instruction.replace("\\", "\\\\").replace('"', '\\"')
        return await bridge.call("act", lines=[f'point "{quoted}"'])

    @m.tool()
    async def freefall_decide(questions: list[Decision]) -> list[dict]:
        """Ask predicate, choice (options) or score (levels) questions about the screen without acting."""
        return await bridge.call("decide", questions=[q.model_dump() for q in questions])

    @m.tool()
    async def freefall_stop() -> dict:
        """Cancel the current task and pending commands. A fresh frame is required to resume."""
        return await bridge.call("stop")

    @m.tool()
    async def freefall_set_mode(mode: Mode) -> dict:
        """Select a supported input mode while idle. Only the app can grant drive consent."""
        return await bridge.call("set_mode", mode=mode)

    return m


def run(http):
    if not http:
        return build().run()
    host, port = http.rsplit(":", 1)
    if host != "127.0.0.1":
        raise ValueError("MCP HTTP requires 127.0.0.1")

    async def serve_http():
        # A shared local brain must survive individual stateless HTTP requests.
        bridge = Bridge()
        try:
            await build(bridge, host, int(port), http=True).run_streamable_http_async()
        finally:
            await bridge.close()

    asyncio.run(serve_http())
