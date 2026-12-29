from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest


@pytest.mark.parametrize("mode", ["window", "cancel", "denied", "timeout"])
async def test_macos_picker(monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    import asyncio
    from unittest.mock import Mock

    from ai_assist import screenshots

    monkeypatch.setattr(screenshots, "platform", "darwin")
    files: list[Path] = []
    proc = Mock(returncode=None)

    async def wait() -> int:
        if mode == "timeout" and not proc.kill.called:
            raise asyncio.CancelledError
        proc.returncode = int(mode == "denied")
        return proc.returncode

    proc.wait = AsyncMock(side_effect=wait)

    async def launch(*args: str, **kwargs: Any) -> Any:
        assert args[0] == "/usr/sbin/screencapture"
        assert "-i" in args and "-w" in args and "-x" in args
        path = Path(args[-1])
        assert path.parent.stat().st_mode & 0o077 == 0
        files.append(path)
        if mode != "cancel":
            path.write_bytes(b"frame")
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", launch)
    if mode == "window":
        assert await screenshots.capture_window() == b"frame"
    elif mode == "timeout":
        with pytest.raises(asyncio.CancelledError):
            await screenshots.capture_window()
        proc.kill.assert_called_once()
        assert proc.wait.await_count == 2
    else:
        with pytest.raises(PermissionError):
            await screenshots.capture_window()
    assert len(files) == 1 and not files[0].parent.exists()
