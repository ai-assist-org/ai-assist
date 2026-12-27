import asyncio
import json
import logging
import os
import re
import time
from contextlib import suppress
from pathlib import Path
from typing import Any
from uuid import uuid4

from watchdog.events import FileSystemEvent, FileSystemEventHandler

from .file_watchdog import _get_shared_observer, _release_shared_observer

logger = logging.getLogger(__name__)


class EventInbox:
    def __init__(self, root: Path, ttl: float = 600, retries: int = 5, interval: float = 30) -> None:
        self.root = root.expanduser() / "events"
        self.ttl = ttl
        self.retries = retries
        self.interval = interval

    def directory(self, channel: str, create: bool = True) -> Path:
        if not re.fullmatch(r"[a-zA-Z0-9_-][a-zA-Z0-9_.-]{0,127}", channel):
            raise ValueError("Invalid channel")
        base = self.root / channel
        for name in ("inbox", "processing", "done", "dead", "consumers"):
            path = base / name
            if self.root.is_symlink() or base.is_symlink() or path.is_symlink():
                raise ValueError("Invalid queue directory")
            if create:
                path.mkdir(parents=True, exist_ok=True)
        return base

    def publish(self, channel: str, event: dict[str, Any], coalesce_key: str | None = None) -> str:
        if not isinstance(event, dict) or "event_id" in event:
            raise ValueError("Expected an event object without reserved event_id")
        if coalesce_key is not None:
            event = dict(event, coalesce_key=str(coalesce_key))
        folder = self.directory(channel) / "inbox"
        uid = uuid4().hex
        tmp = folder / f".tmp-{uid}.json"
        data = json.dumps(event, allow_nan=False)
        with tmp.open("x") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        target = folder / f"{time.time_ns()}_{uid}.json"
        tmp.rename(target)
        fd = os.open(folder, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        if coalesce_key is not None:
            # Latest-wins: drop same-keyed events still pending in the inbox.
            # The new event lands first, so a crash can only leave a duplicate
            # to process (at-least-once), never a lost event. Events already
            # claimed into processing/ are never touched.
            for path in sorted(folder.glob("[0-9]*.json")):
                with suppress(FileNotFoundError):
                    if path == target:
                        continue
                    if json.loads(path.read_text()).get("coalesce_key") == coalesce_key:
                        path.unlink()
        return uid

    def finish(self, event_id: str, retry: bool | None = None) -> None:
        channel, name = event_id.split("/", 1)
        if not re.fullmatch(r"[0-9]+_[a-f0-9]{32}_[0-9]+_[a-f0-9]{32}\.json", name):
            raise ValueError("Invalid receipt")
        base = self.directory(channel)
        source = base / "processing" / name
        stamp, uid, attempt, _ = name.split("_")
        if source.is_symlink():
            raise ValueError("Invalid claim")
        control = json.loads(source.read_text()).get("type") == "control"
        count = int(attempt) + 1
        target = "done"
        if retry is not None:
            target = "inbox" if control or (retry and count < self.retries) else "dead"
        source.rename(base / target / f"{stamp}_{uid}_{count}.json")

    def claim(self, base: Path) -> dict[str, Any] | None:
        for path in (base / "processing").glob("*.json"):
            with suppress(FileNotFoundError):
                if time.time() - path.stat().st_mtime >= self.ttl:
                    self.finish(f"{base.name}/{path.name}", True)
        candidates = []
        for path in sorted((base / "inbox").glob("[0-9]*.json")):
            if path.is_symlink() or not re.fullmatch(r"[0-9]+_[a-f0-9]{32}(_[0-9]+)?\.json", path.name):
                continue
            with suppress(FileNotFoundError):
                try:
                    event = json.loads(path.read_text())
                    if not isinstance(event, dict):
                        raise ValueError("Expected event object")
                except ValueError:
                    logger.exception("Malformed event %s", path)
                    path.rename(base / "dead" / path.name)
                    continue
                candidates.append((event.get("type") != "control", path, event))
        for ordinary, path, event in sorted(candidates):
            with suppress(FileNotFoundError):
                stem = path.stem if path.stem.count("_") == 2 else path.stem + "_0"
                receipt = f"{stem}_{uuid4().hex}.json"
                os.utime(path)
                path.rename(base / "processing" / receipt)
                token = f"{base.name}/{receipt}"
                if (
                    ordinary
                    and event.get("dedupe_key") is not None
                    and any(
                        json.loads(done.read_text()).get("dedupe_key") == event["dedupe_key"]
                        for done in (base / "done").glob("*.json")
                        if not done.is_symlink()
                    )
                ):
                    self.finish(token)
                    continue
                return dict(event, event_id=token)
        return None

    def _rescan_delay(self, base: Path) -> float:
        delay = self.interval
        for path in (base / "processing").glob("*.json"):
            with suppress(FileNotFoundError):
                delay = min(delay, path.stat().st_mtime + self.ttl - time.time())
        return max(0.01, delay)

    async def consume(self, channel: str, timeout: float | None = None) -> dict[str, Any] | None:
        base = self.directory(channel)
        folder = str(base / "inbox")
        loop = asyncio.get_running_loop()
        signal = asyncio.Event()
        deadline = None if timeout is None else loop.time() + timeout

        class Handler(FileSystemEventHandler):
            def on_any_event(self, event: FileSystemEvent) -> None:
                if event.event_type in ("created", "moved", "closed"):
                    loop.call_soon_threadsafe(signal.set)

        observer = _get_shared_observer(folder)
        handler = Handler()
        status = base / "consumers" / f"{os.getpid()}-{time.time_ns()}-{uuid4().hex}.json"
        watch = None
        try:
            try:
                watch = observer.schedule(handler, folder)
                if not observer.is_alive():
                    observer.start()
            except OSError:
                logger.exception("Using timed rescans for %s", channel)
            while True:
                signal.clear()
                await asyncio.to_thread(status.touch)
                item = await asyncio.to_thread(self.claim, base)
                if item:
                    return item
                delay = await asyncio.to_thread(self._rescan_delay, base)
                if deadline is not None:
                    delay = min(delay, deadline - loop.time())
                if delay <= 0:
                    return None
                with suppress(TimeoutError):
                    await asyncio.wait_for(signal.wait(), delay)
        finally:
            status.unlink(missing_ok=True)
            if watch and observer.is_alive():
                observer.remove_handler_for_watch(handler, watch)
            _release_shared_observer(folder)
