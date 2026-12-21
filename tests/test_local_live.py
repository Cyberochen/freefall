"""Local (client-less) sessions: a local MCP session may run in drive mode.

`freefall mcp` with no app connected used to be dry-run only: local sessions
had `modes = {"dry-run"}` and the wire executor always recorded events into
the dry-run backend. On a desktop OS the brain already has a real input
backend (`act.backend.make_input_backend`), so a local session in `drive`
posts through it directly (SendInput on Windows) and gets the input monitor's
Esc-twice kill switch. Unlike `freefall run --live`, ordinary user input does
not interrupt the MCP task: the operator is using the same desktop while the
task runs (typing in the calling app, moving the mouse), and treating that as
a takeover skipped every click/act command as "skipped: interrupted".

The caller (an MCP client such as anCOS) is responsible for the approval in
front of the tool call; the brain's own confirmations stay controlled by the
config as before (`confirmations = false`).

Offline: fake input backend, synthetic frame, no real screen or input.
"""

import asyncio

import pytest

from freefall.act.quartz import DryRunBackend
from freefall.commands import parse_line
from freefall.config import Config
from freefall.server.dispatch import WireSink
from freefall.server.session import Session
from freefall.types import DisplayGeometry, Frame


def _session(**extra):
    return Session(Config(provider="fake", decider="fake", stt="fake:search", **extra))


def _frame():
    return Frame(b"", 1280, 831, 0.0, display=DisplayGeometry(1, 0, 0, 1280, 831))


class RecordingBackend:
    def __init__(self):
        self.posted = []

    def post(self, event):
        self.posted.append(event)


def test_local_session_offers_drive_and_consents():
    s = _session()
    assert s.local
    assert "drive" in s.modes
    assert s.consent is True
    s.validate_mode("drive")  # must not raise
    assert s.platform is None  # the brain resolves its own OS (platforms.resolve_platform(None))


def test_client_session_stays_dry_run_only():
    s = Session(Config(provider="fake", decider="fake", stt="fake:search"), ws=object())
    assert s.modes == {"dry-run"}
    assert s.consent is False
    with pytest.raises(ValueError, match="mode unavailable"):
        s.validate_mode("drive")


def test_local_drive_wiresink_uses_live_input_backend(monkeypatch):
    backend = RecordingBackend()
    monkeypatch.setattr("freefall.act.backend.make_input_backend", lambda live: backend)
    s = _session()
    s.mode = "drive"
    s.cmd_id = "c_000000000001"
    sink = WireSink(s)
    assert sink.live is True
    assert sink.backend is backend
    assert sink.user_event_count is None  # typing is not interrupted by desktop input
    res = asyncio.run(sink.execute(parse_line('type "hi"'), _frame()))
    assert res.error is None
    assert [e.kind for e in backend.posted if e.kind == "unicode"]
    assert res.injected is True


def test_local_dry_run_still_uses_dry_backend(monkeypatch):
    called = []
    monkeypatch.setattr(
        "freefall.act.backend.make_input_backend", lambda live: called.append(live) or RecordingBackend()
    )
    s = _session()
    sink = WireSink(s)  # session.mode is "dry-run"
    assert sink.live is False
    assert isinstance(sink.backend, DryRunBackend)
    assert called == []


def test_local_background_request_runs_as_drive():
    s = _session()
    assert asyncio.run(s.call("set_mode", mode="background")) == {"mode": "drive"}
    assert s.mode == "drive"
    # A client session keeps the strict answer (background is not granted by default).
    c = Session(Config(provider="fake", decider="fake", stt="fake:search"), ws=object())
    assert c._local_mode("background") == "background"


def test_local_drive_brain_is_not_dry_run():
    s = _session()
    s.mode = "drive"
    assert s.brain().cfg.dry_run is False
    s.mode = "dry-run"
    assert s.brain().cfg.dry_run is True


def test_local_drive_monitor_only_wires_esc_kill_switch(monkeypatch):
    seen = []

    class FakeMonitor:
        def __init__(self, killswitch, on_user_input=None, on_kill=None):
            seen.append(on_user_input)
            self.on_kill = on_kill
            self.error = None

        def start(self):
            return self

        def stop(self):
            pass

    monkeypatch.setattr("freefall.act.interrupt.UserInputMonitor", FakeMonitor)
    s = _session()
    s.mode = "drive"
    b = s.brain()
    s._ensure_input_monitor(b)
    assert seen == [None]  # ordinary desktop input is not forwarded to brain.interrupt
    s._input_monitor.on_kill()
    assert b.executor.killswitch.stopped is True


def test_local_live_confirmations_off_skips_per_command_risk_decider():
    s = _session(confirmations=False)
    s.mode = "drive"
    assert s.brain().gate.mode == "off"
    # The default (confirmations on) keeps the live mutating risk check.
    s2 = _session()
    s2.mode = "drive"
    assert s2.brain().gate.mode == "mutating"


def test_stale_control_endpoint_is_not_retried_until_rewritten(tmp_path, monkeypatch):
    from freefall.mcp import Bridge

    control = tmp_path / "control-8765.json"
    control.write_text("one", encoding="utf-8")
    calls = []

    async def fail(path):
        calls.append(path)
        return None

    monkeypatch.setattr(Bridge, "_open_windows", staticmethod(fail))
    bridge = Bridge()
    assert asyncio.run(bridge._connect_control(str(control))) is None
    assert asyncio.run(bridge._connect_control(str(control))) is None
    assert len(calls) == 1
    control.write_text("two-longer", encoding="utf-8")
    assert asyncio.run(bridge._connect_control(str(control))) is None
    assert len(calls) == 2


def test_prepare_observe_image_crops_scales_and_keeps_source_pixels():
    import base64
    from io import BytesIO
    from PIL import Image
    from freefall.mcp import prepare_observe_image

    image = Image.new("RGB", (300, 200), (10, 20, 30))
    raw = BytesIO()
    image.save(raw, format="JPEG")
    encoded = base64.b64encode(raw.getvalue()).decode("ascii")

    rendered, meta = prepare_observe_image(encoded, region=[50, 20, 100, 80], scale=2, grid=True)
    assert meta == {
        "source_width": 300,
        "source_height": 200,
        "output_width": 200,
        "output_height": 160,
        "region": [50, 20, 150, 100],
        "scale": 2,
        "grid": True,
    }
    assert Image.open(BytesIO(base64.b64decode(rendered))).size == (200, 160)
    with pytest.raises(ValueError, match="region must be"):
        prepare_observe_image(encoded, region=[1, 2, 3])


def test_saved_routine_loading_params_and_step_lines(tmp_path, monkeypatch):
    import json

    from freefall.mcp import load_routine, resolve_routine_params, routine_step_lines, saved_routines

    routine = {
        "id": "demo-post",
        "name": "演示发布",
        "status": "approved",
        "connectionId": "conn-1",
        "layout": {"width": 1280, "height": 853},
        "parameters": [{"name": "content", "required": True, "max_length": 100}],
        "steps": [
            {"click": [0.05, 0.1], "wait_ms": 500},
            {"type": "标题\n{{content}}", "wait_ms": 300},
            {"click": [0.5, 0.5], "button": "right"},
        ],
    }
    (tmp_path / "demo-post.json").write_text(json.dumps(routine, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setenv("FREEFALL_ROUTINES_DIR", str(tmp_path))
    monkeypatch.setenv("FREEFALL_CONNECTION_ID", "conn-1")

    listed = saved_routines()
    assert [entry["id"] for entry in listed] == ["demo-post"]
    monkeypatch.setenv("FREEFALL_ROUTINES_DIR", str(tmp_path / "missing"))
    assert saved_routines() == []
    monkeypatch.setenv("FREEFALL_ROUTINES_DIR", str(tmp_path))
    loaded = load_routine("演示发布")
    values = resolve_routine_params(loaded, {"content": "第一行\n第二行"})

    assert routine_step_lines(loaded["steps"][0], values, 1280, 853) == ["click 64 85", "wait 500"]
    typed = routine_step_lines(loaded["steps"][1], values, 1280, 853)
    assert typed[0] == 'type "标题"'
    assert typed[1] == "key shift+enter"
    assert typed[2] == 'type "第一行"'
    assert typed[3] == "key shift+enter"
    assert typed[4] == 'type "第二行"'
    assert typed[-1] == "wait 300"
    assert routine_step_lines(loaded["steps"][2], values, 1280, 853)[0] == "rightclick 640 426"
    with pytest.raises(ValueError, match="missing required routine parameter"):
        resolve_routine_params(loaded, {})
    with pytest.raises(ValueError, match="unknown routine parameter"):
        resolve_routine_params(loaded, {"content": "x", "extra": "y"})
