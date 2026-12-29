import asyncio
import tempfile
from pathlib import Path


async def capture_macos_window(max_bytes: int) -> bytes:
    with tempfile.TemporaryDirectory(prefix="ai-assist-window-") as directory:
        path = Path(directory) / "window.png"
        proc = await asyncio.create_subprocess_exec(
            "/usr/sbin/screencapture",
            "-i",
            "-w",
            "-x",
            "-o",
            "-t",
            "png",
            str(path),
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            status = await proc.wait()
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()
        if status or not path.is_file() or not path.stat().st_size:
            raise PermissionError(
                "Window selection cancelled or denied. Check Screen Recording permission for your terminal in macOS Privacy & Security."
            )
        with path.open("rb") as image:
            return image.read(max_bytes + 1)
