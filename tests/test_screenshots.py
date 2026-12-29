import io
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from PIL import Image

from ai_assist.screenshots import WebCapture, allowed_url, window_options


def test_origins() -> None:
    origins = ["https://demo.example", "http://localhost:8080"]
    assert allowed_url("https://demo.example:443/page", origins)
    assert allowed_url("http://localhost:8080/", origins)
    for bad in (
        "file:///etc/passwd",
        "https://user@demo.example",
        "https://demo.example.evil",
        "http://demo.example",
        "https://demo.example:123/",
        "https://demo.example\\@evil.com",
        "data:,test",
    ):
        assert not allowed_url(bad, origins)


def test_inputs() -> None:
    for extra in (
        {"width": 90000},
        {"full_page": True, "selector": "main"},
        {"clip": {"x": 0, "y": 0, "width": -4, "height": 33}},
        {"path": "overwrite"},
    ):
        with pytest.raises(ValueError):
            WebCapture(url="https://demo.example", **extra)
    assert window_options() == {"types": 2, "multiple": False, "persist_mode": 0}


@pytest.mark.parametrize("target", ["web", "window"])
async def test_capture(make_replay_agent: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target: str) -> None:
    monkeypatch.setenv("AI_ASSIST_VISION_DIR", str(tmp_path))
    monkeypatch.setenv("AI_ASSIST_SCREENSHOT_ORIGINS", "https://demo.example")
    monkeypatch.setenv("AI_ASSIST_SCREENSHOT_WINDOW", "true")
    a = await make_replay_agent([])
    name = "internal__screenshot_" + target
    assert a._is_repeatable_tool(name)
    assert name in a._internal_tool_routes
    out = io.BytesIO()
    Image.new("RGB", (40, 30)).save(out, format="PNG")
    capture = AsyncMock(return_value=out.getvalue())
    monkeypatch.setattr("ai_assist.screenshots.capture_" + target, capture)
    a.filesystem_tools._validate_path = AsyncMock(return_value=None)
    args = {"url": "https://demo.example", "selector": "main"} if target == "web" else {}
    result = await a._execute_tool_impl(name, args)
    assert "Error" not in result
    saved = next(tmp_path.glob("*.png"))
    assert str(saved) in result and saved.stat().st_mode & 0o077 == 0
    assert saved.read_bytes() == out.getvalue()
    a.filesystem_tools._validate_path.return_value = "Error: blocked"
    assert "blocked" in await a._execute_tool_impl(name, args)
    capture.assert_awaited_once()


@pytest.mark.integration
async def test_browser_local() -> None:
    import asyncio

    from ai_assist.screenshots import capture_web

    pytest.importorskip("playwright")

    async def serve(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        await reader.readuntil(b"\r\n\r\n")
        writer.write(
            b"HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nConnection: close\r\n\r\n<!doctype html><style>body{margin:0;height:1600px}main{background:red;width:80px;height:50px}</style><main></main>"
        )
        await writer.drain()
        writer.close()

    async with await asyncio.start_server(serve, "127.0.0.1", 0) as server:
        url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
        cases: list[tuple[dict[str, Any], tuple[int, int]]] = [
            ({}, (1280, 800)),
            ({"selector": "main"}, (80, 50)),
            ({"clip": {"x": 10, "y": 10, "width": 40, "height": 20}}, (40, 20)),
            ({"full_page": True}, (1280, 1600)),
        ]
        for opts, size in cases:
            png = await capture_web(WebCapture(url=url, **opts), [url])
            with Image.open(io.BytesIO(png)) as im:
                assert im.size == size and im.getpixel((0, 0))[:3] == (255, 0, 0)


@pytest.mark.parametrize("mode", ["window", "monitor", "cancel"])
async def test_portal(monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    import os
    from types import SimpleNamespace

    from ai_assist import screenshots

    monkeypatch.setattr(screenshots, "platform", "linux")
    dbus = pytest.importorskip("dbus_next")
    aio = pytest.importorskip("dbus_next.aio")
    calls = []
    handlers = []

    class Portal:
        unique_name = ":1.42"

        async def connect(self) -> Any:
            return self

        def add_message_handler(self, fn: Any) -> None:
            handlers.append(fn)

        def remove_message_handler(self, fn: Any) -> None:
            handlers.remove(fn)

        def disconnect(self) -> None:
            calls.append("disconnect")

        async def call(self, msg: Any) -> Any:
            calls.append(msg.member)
            if msg.member == "Close":
                return None
            if msg.member == "OpenPipeWireRemote":
                return SimpleNamespace(
                    message_type=dbus.MessageType.METHOD_RETURN, body=[0], unix_fds=[os.open(os.devnull, os.O_RDONLY)]
                )
            options = msg.body[-1]
            path = "/org/freedesktop/portal/desktop/request/1_42/" + options["handle_token"].value
            data = {}
            if msg.member == "CreateSession":
                data["session_handle"] = dbus.Variant("s", "/session/test")
            if msg.member == "SelectSources":
                assert options["types"].value == 2 and not options["multiple"].value
                assert options["persist_mode"].value == 0
            if msg.member == "Start":
                data["streams"] = dbus.Variant(
                    "a(ua{sv})", [[42, {"source_type": dbus.Variant("u", 1 if mode == "monitor" else 2)}]]
                )
            handlers[0](
                SimpleNamespace(
                    path=path,
                    interface="org.freedesktop.portal.Request",
                    member="Response",
                    body=[int(mode == "cancel" and msg.member == "Start"), data],
                )
            )
            return SimpleNamespace(message_type=dbus.MessageType.METHOD_RETURN, body=[path])

    monkeypatch.setattr(aio, "MessageBus", lambda **kwargs: Portal())
    frame = AsyncMock(return_value=b"frame")
    monkeypatch.setattr(screenshots, "pipewire_frame", frame)
    if mode == "window":
        assert await screenshots.capture_window() == b"frame"
        frame.assert_awaited_once()
    else:
        with pytest.raises(PermissionError):
            await screenshots.capture_window()
        frame.assert_not_awaited()
    assert calls[-2:] == ["Close", "disconnect"] and not handlers


def test_origin_config(monkeypatch: pytest.MonkeyPatch) -> None:
    from ai_assist.config import AiAssistConfig

    monkeypatch.setenv("AI_ASSIST_SCREENSHOT_ORIGINS", "https://demo.example/private")
    with pytest.raises(ValueError, match="origin"):
        AiAssistConfig()


async def test_prompt_capture(make_replay_agent: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from ai_assist.screenshots import CapturePolicy

    monkeypatch.setenv("AI_ASSIST_SCREENSHOT_WEB", "true")
    agent = await make_replay_agent([])
    assert "internal__screenshot_web" in agent._internal_tool_routes
    url = "https://93.184.216.34/path?private=value"
    ask = AsyncMock(side_effect=["n", "y", "a"])
    from ai_assist.audit import audited_call

    decisions = []
    for expected in [False, True, True, True]:
        policy = CapturePolicy([], ask)
        with audited_call() as call:
            assert bool(await policy.authorize(url)) == expected
        decisions.extend(event["decision"] for event in call.events)
    assert decisions == ["denied", "approved", "approved (always)", "pre-approved"]
    assert ask.await_count == 3
    assert ask.await_args.args == ("https://93.184.216.34",)
    assert not await CapturePolicy([], None).authorize("https://93.184.216.34:8443")


async def test_capture_network_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    from ai_assist.screenshots import CapturePolicy

    ask = AsyncMock(return_value="a")
    policy = CapturePolicy([], ask)
    assert await policy.authorize("https://93.184.216.34")
    assert await policy.authorize("https://1.1.1.1/logo", asset=True)
    assert not await policy.authorize("http://127.0.0.1", asset=True)
    assert not await policy.authorize("http://169.254.169.254")
    assert not await policy.authorize("http://[fd00:ec2::254]")
    ask.assert_awaited_once()
    assert await policy.authorize("http://127.0.0.1:8000")
    assert "private" in ask.await_args.args[0].lower()
    assert not await CapturePolicy([], None).authorize("http://127.0.0.1:8001")
    assert not await CapturePolicy([], None).authorize("http://127.0.0.1:8000", asset=True)


async def test_capture_pin_and_private_approval(monkeypatch: pytest.MonkeyPatch) -> None:
    from ai_assist.screenshots import CapturePolicy

    resolve = AsyncMock(side_effect=["93.184.216.34", "10.0.0.1", "10.0.0.2"])
    monkeypatch.setattr("ai_assist.screenshots._resolve", resolve)
    url = "https://demo.example"
    ask = AsyncMock(return_value="a")
    policy = CapturePolicy([], ask)
    assert await policy.authorize(url) == "93.184.216.34"
    assert await policy.authorize(url + "/style", asset=True) == "93.184.216.34"
    assert await CapturePolicy([url], ask).authorize(url) == "10.0.0.1"
    assert ask.await_count == 2
    assert not await CapturePolicy([], None, autonomous=True).authorize(url)


async def test_background_capture_denies_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    from ai_assist.screenshots import CapturePolicy

    monkeypatch.setattr("ai_assist.screenshots.in_background_task", lambda: True)
    ask = AsyncMock(return_value="y")
    assert not await CapturePolicy([], ask).authorize("https://93.184.216.34")
    ask.assert_not_awaited()
