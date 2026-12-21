"""Freefall MCP tools. The app is the only live input backend."""

import asyncio
import base64
import hmac
import json
import os
import re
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

from PIL import Image

from ..commands import quote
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


ROUTINE_MAX_BYTES = 64 * 1024
ROUTINE_MAX_FILES = 200
ROUTINE_PARAM_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
ROUTINE_PLACEHOLDER = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")


def _routine_names(raw: dict, fallback_id: str) -> tuple[str, str]:
    rid = raw.get("id") if isinstance(raw.get("id"), str) and raw.get("id").strip() else fallback_id
    name = raw.get("name") if isinstance(raw.get("name"), str) and raw.get("name").strip() else rid
    return rid.strip(), name.strip()


def _validate_routine(raw: dict, source: str) -> dict:
    if not isinstance(raw, dict):
        raise ValueError(f"{source}: routine must be a JSON object")
    rid, name = _routine_names(raw, Path(source).stem)
    status = str(raw.get("status") or "approved").strip().lower()
    if status in {"disabled", "draft", "pending", "rejected"}:
        raise ValueError(f"routine {rid} is not approved (status={status})")
    connection_id = str(raw.get("connectionId") or "").strip()
    current_connection = os.environ.get("FREEFALL_CONNECTION_ID", "").strip()
    if connection_id and current_connection and connection_id != current_connection:
        raise ValueError(f"routine {rid} belongs to another connection")

    layout = raw.get("layout")
    if not isinstance(layout, dict):
        raise ValueError(f"routine {rid}: layout must contain width and height")
    try:
        layout_w, layout_h = int(layout.get("width")), int(layout.get("height"))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"routine {rid}: layout width/height must be integers") from exc
    if layout_w <= 0 or layout_h <= 0:
        raise ValueError(f"routine {rid}: layout width/height must be positive")

    parameters: dict[str, dict] = {}
    raw_params = raw.get("parameters") or []
    if isinstance(raw_params, dict):
        raw_params = [
            {"name": key, **value} if isinstance(value, dict) else {"name": key, "required": False}
            for key, value in raw_params.items()
        ]
    if not isinstance(raw_params, list):
        raise ValueError(f"routine {rid}: parameters must be a list")
    for entry in raw_params:
        if isinstance(entry, str):
            entry = {"name": entry}
        if not isinstance(entry, dict):
            raise ValueError(f"routine {rid}: invalid parameter entry")
        pname = str(entry.get("name") or "").strip()
        if not ROUTINE_PARAM_NAME.match(pname):
            raise ValueError(f"routine {rid}: invalid parameter name {pname!r}")
        if pname in parameters:
            raise ValueError(f"routine {rid}: duplicate parameter {pname}")
        default = entry.get("default")
        if default is not None and not isinstance(default, str):
            raise ValueError(f"routine {rid}: default for {pname} must be a string")
        try:
            max_length = int(entry.get("max_length") or 1500)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"routine {rid}: max_length for {pname} must be an integer") from exc
        if max_length <= 0 or max_length > 2000:
            raise ValueError(f"routine {rid}: max_length for {pname} must be 1..2000")
        parameters[pname] = {
            "required": bool(entry.get("required", default is None)),
            "default": default,
            "max_length": max_length,
        }

    steps = raw.get("steps")
    if not isinstance(steps, list) or not steps:
        raise ValueError(f"routine {rid}: steps must be a non-empty list")
    clean_steps: list[dict] = []
    for position, step in enumerate(steps, 1):
        if not isinstance(step, dict):
            raise ValueError(f"routine {rid}: step {position} must be an object")
        allowed = {"click", "move", "key", "type", "wait_ms", "button", "double", "act"}
        unknown = set(step) - allowed
        if unknown:
            raise ValueError(f"routine {rid}: step {position} has unknown keys {sorted(unknown)}")
        wait_ms = step.get("wait_ms", 0)
        if not isinstance(wait_ms, int) or isinstance(wait_ms, bool) or wait_ms < 0 or wait_ms > 30_000:
            raise ValueError(f"routine {rid}: step {position} wait_ms must be 0..30000")
        actions = [key for key in ("click", "move", "key", "type", "act") if key in step]
        if len(actions) > 1:
            raise ValueError(f"routine {rid}: step {position} has more than one action")
        if not actions and wait_ms == 0:
            raise ValueError(f"routine {rid}: step {position} has no action or wait")
        if "click" in step:
            point = step["click"]
            if not isinstance(point, list) or len(point) != 2:
                raise ValueError(f"routine {rid}: step {position} click must be [nx, ny]")
            for value in point:
                if not isinstance(value, (int, float)) or isinstance(value, bool) or not 0 <= value <= 1:
                    raise ValueError(f"routine {rid}: step {position} click coordinates must be 0..1")
            button = step.get("button", "left")
            if button not in {"left", "right"}:
                raise ValueError(f"routine {rid}: step {position} button must be left or right")
            if step.get("double") and button != "left":
                raise ValueError(f"routine {rid}: step {position} double requires left button")
        if "move" in step:
            point = step["move"]
            if (
                not isinstance(point, list)
                or len(point) != 2
                or any(
                    not isinstance(value, (int, float)) or isinstance(value, bool) or not 0 <= value <= 1
                    for value in point
                )
            ):
                raise ValueError(f"routine {rid}: step {position} move must be [nx, ny] in 0..1")
        if "key" in step:
            key = step["key"]
            if not isinstance(key, str) or not key.strip() or len(key) > 80 or any(c in key for c in "\r\n"):
                raise ValueError(f"routine {rid}: step {position} key must be a short single line")
        if "type" in step and not isinstance(step["type"], str):
            raise ValueError(f"routine {rid}: step {position} type must be a string")
        if "act" in step:
            act = step["act"]
            if not isinstance(act, list) or not act or not all(isinstance(line, str) and line.strip() for line in act):
                raise ValueError(f"routine {rid}: step {position} act must be a non-empty list of lines")
        clean_steps.append(step)
    return {
        "id": rid,
        "name": name,
        "description": str(raw.get("description") or ""),
        "connectionId": connection_id or None,
        "layout": {"width": layout_w, "height": layout_h},
        "parameters": parameters,
        "steps": clean_steps,
        "version": raw.get("version", 1),
    }


def _routine_dir() -> Path:
    raw = os.environ.get("FREEFALL_ROUTINES_DIR", "").strip()
    if not raw:
        raise ValueError("saved routines are unavailable: FREEFALL_ROUTINES_DIR is not set")
    directory = Path(raw)
    if not directory.is_dir():
        raise ValueError("saved routines directory is not available")
    return directory


def saved_routines() -> list[dict]:
    raw = os.environ.get("FREEFALL_ROUTINES_DIR", "").strip()
    directory = Path(raw) if raw else None
    if directory is None or not directory.is_dir():
        return []
    result: list[dict] = []
    for path in sorted(directory.glob("*.json"))[:ROUTINE_MAX_FILES]:
        try:
            if path.stat().st_size > ROUTINE_MAX_BYTES:
                continue
            raw = json.loads(path.read_text(encoding="utf-8"))
            result.append(_validate_routine(raw, path.name))
        except (OSError, ValueError, json.JSONDecodeError):
            continue
    return result


def load_routine(name: str) -> dict:
    wanted = (name or "").strip().casefold()
    if not wanted:
        raise ValueError("routine name is required")
    for routine in saved_routines():
        if routine["id"].casefold() == wanted or routine["name"].casefold() == wanted:
            return routine
    raise ValueError(f"saved routine not found: {name}")


def resolve_routine_params(routine: dict, supplied: dict | None) -> dict[str, str]:
    provided = supplied or {}
    if not isinstance(provided, dict):
        raise ValueError("params must be an object of string values")
    unknown = set(provided) - set(routine["parameters"])
    if unknown:
        raise ValueError(f"unknown routine parameter(s): {', '.join(sorted(unknown))}")
    values: dict[str, str] = {}
    for name, spec in routine["parameters"].items():
        value = provided.get(name, spec["default"])
        if value is None:
            value = ""
        if not isinstance(value, str):
            raise ValueError(f"routine parameter {name} must be a string")
        if spec["required"] and not value.strip():
            raise ValueError(f"missing required routine parameter: {name}")
        if len(value) > spec["max_length"]:
            raise ValueError(f"routine parameter {name} exceeds {spec['max_length']} characters")
        values[name] = value
    return values


def render_routine_template(template: str, values: dict[str, str]) -> str:
    def replace(match: re.Match) -> str:
        name = match.group(1)
        if name not in values:
            raise ValueError(f"unknown routine placeholder: {{{{{name}}}}}")
        return values[name]

    return ROUTINE_PLACEHOLDER.sub(replace, template)


def routine_step_lines(step: dict, values: dict[str, str], frame_w: int, frame_h: int) -> list[str]:
    lines: list[str] = []
    if "click" in step:
        nx, ny = step["click"]
        x, y = round(nx * frame_w), round(ny * frame_h)
        if step.get("double"):
            lines.append(f"double {x} {y}")
        elif step.get("button", "left") == "right":
            lines.append(f"rightclick {x} {y}")
        else:
            lines.append(f"click {x} {y}")
    elif "move" in step:
        nx, ny = step["move"]
        lines.append(f"move {round(nx * frame_w)} {round(ny * frame_h)}")
    elif "key" in step:
        lines.append(f"key {step['key'].strip()}")
    elif "type" in step:
        text = render_routine_template(step["type"], values)
        parts = text.splitlines() if text else []
        if text and not parts:
            parts = [text]
        if text.endswith(("\n", "\r")):
            parts.append("")
        for index, part in enumerate(parts):
            for start in range(0, len(part), 800):
                lines.append(f"type {quote(part[start : start + 800])}")
            if index < len(parts) - 1:
                lines.append("key shift+enter")
    elif "act" in step:
        lines.extend(render_routine_template(line, values) for line in step["act"])
    wait_ms = int(step.get("wait_ms") or 0)
    if wait_ms:
        lines.append(f"wait {wait_ms}")
    return lines


def act_lines_ok(results: list) -> bool:
    return bool(results) and all(
        isinstance(line, str) and (line.endswith("(ok)") or line.endswith("(ok, simulated)")) for line in results
    )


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
    async def freefall_list_routines() -> list[dict]:
        """List saved parameterized desktop routines for this connection. Each entry has
        id, name, description, layout and parameters; call freefall_run_routine by id."""
        return [
            {
                "id": routine["id"],
                "name": routine["name"],
                "description": routine["description"],
                "layout": routine["layout"],
                "parameters": routine["parameters"],
                "version": routine["version"],
            }
            for routine in saved_routines()
        ]

    @m.tool()
    async def freefall_run_routine(name: str, params: dict[str, str] | None = None):
        """Run a saved parameterized desktop routine (see freefall_list_routines) in one local
        call: fixed clicks/keys/types with {{param}} substitution and normalized coordinates,
        then return per-step results plus the final screenshot. Requires drive mode and the
        recorded layout size; if it reports a layout mismatch or failed step, fall back to
        freefall_observe/freefall_act."""
        routine = load_routine(name)
        values = resolve_routine_params(routine, params)
        frame = await bridge.call("observe")
        jpeg = frame.pop("jpeg")
        payload: dict = {
            "routine": routine["id"],
            "name": routine["name"],
            "ok": False,
            "mode": frame.get("mode"),
            "steps": [],
            "error": None,
        }
        try:
            if frame.get("mode") == "dry-run":
                raise ValueError("freefall session is dry-run; call freefall_set_mode drive first")
            image = Image.open(BytesIO(base64.b64decode(jpeg)))
            width, height = image.size
            expected = routine["layout"]
            if abs(width - expected["width"]) > 2 or abs(height - expected["height"]) > 2:
                raise ValueError(
                    f"routine layout mismatch: recorded {expected['width']}x{expected['height']}, "
                    f"current {width}x{height}; use freefall_observe/freefall_act instead"
                )
            for index, step in enumerate(routine["steps"], 1):
                lines = routine_step_lines(step, values, width, height)
                if not lines:
                    continue
                results = await bridge.call("act", lines=lines)
                ok = act_lines_ok(results)
                payload["steps"].append({"step": index, "ok": ok, "results": results})
                if not ok:
                    raise ValueError(f"routine step {index} failed: results={results}")
            payload["ok"] = True
        except Exception as exc:
            payload["error"] = str(exc)
        final = await bridge.call("observe")
        final_jpeg = final.pop("jpeg")
        payload["final_seq"] = final.get("seq")
        payload["mode"] = final.get("mode")
        return [
            TextContent(type="text", text=json.dumps(payload, ensure_ascii=False)),
            ImageContent(type="image", data=final_jpeg, mimeType="image/jpeg"),
        ]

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
