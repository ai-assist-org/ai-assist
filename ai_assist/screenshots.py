"""Capture a page or a user-selected desktop window."""

import asyncio
import ipaddress
import logging
import os
import shutil
import socket
import uuid
from collections.abc import Awaitable, Callable
from sys import platform
from typing import Any
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .audit import record_authorization_event
from .background_tasks import in_background_task
from .config import SCREENSHOT_APPROVALS, get_config_dir

logger = logging.getLogger(__name__)
MAX_PIXELS = 24_000_000
MAX_BYTES = 16 * 1024 * 1024


class Clip(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    x: int = Field(ge=0, le=100000)
    y: int = Field(ge=0, le=100000)
    width: int = Field(ge=1, le=4096)
    height: int = Field(ge=1, le=4096)


class WebCapture(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    url: str
    width: int = Field(default=1280, ge=100, le=4096)
    height: int = Field(default=800, ge=100, le=4096)
    selector: str | None = Field(default=None, min_length=1, max_length=512)
    clip: Clip | None = None
    full_page: bool = False

    @model_validator(mode="after")
    def one_target(self) -> WebCapture:
        if sum((self.selector is not None, self.clip is not None, self.full_page)) > 1:
            raise ValueError("Choose one capture target")
        return self


def origin(url: str) -> tuple[str, str | None, int]:
    u = urlsplit(url)
    return u.scheme, u.hostname, u.port if u.port is not None else (443 if u.scheme == "https" else 80)


def allowed_url(url: str, origins: list[str]) -> bool:
    if "\\" in url or any(ord(c) <= 32 for c in url):
        return False
    target = urlsplit(url)
    if target.scheme not in ("http", "https") or not target.hostname or target.username is not None:
        return False
    return any(origin(url) == origin(item) for item in origins)


Approval = Callable[[str], Awaitable[str]]


def _stored_origins() -> set[str]:
    path = get_config_dir() / SCREENSHOT_APPROVALS
    if not path.exists():
        return set()
    return set(path.read_text().splitlines())


async def _resolve(host: str, port: int) -> str:
    records = await asyncio.get_running_loop().getaddrinfo(host, port, type=socket.SOCK_STREAM)
    addresses = [ipaddress.ip_address(record[4][0]) for record in records]
    return str(next((addr for addr in addresses if addr.version == 4), addresses[0]))


class CapturePolicy:
    def __init__(self, origins: list[str], ask: Approval | None, autonomous: bool = False) -> None:
        self.origins = origins
        self.ask = ask
        self.autonomous = autonomous
        self.pins: dict[str, str] = {}
        self.approved: set[str] = set()

    async def authorize(self, url: str, *, asset: bool = False) -> str | None:
        if not allowed_url(url, [url]):
            return None
        target = httpx.URL(url)
        host = target.raw_host.decode("ascii")
        if not host or "%" in host or target.userinfo or urlsplit(url).port == 0:
            return None
        site = f"{target.scheme}://{target.netloc.decode('ascii')}"
        if site in self.approved:
            return self.pins[site]
        if site not in self.pins:
            self.pins[site] = await _resolve(host, origin(url)[2])
        address = ipaddress.ip_address(self.pins[site])
        if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped:
            address = address.ipv4_mapped
        if (
            address.is_link_local
            or address.is_multicast
            or address.is_unspecified
            or (address.is_reserved and not address.is_loopback)
            or str(address) in {"fd00:ec2::254", "168.63.129.16", "100.100.100.200", "192.0.0.192"}
        ):
            return None
        private = not address.is_global
        if asset:
            return None if private else self.pins[site]
        scope = f"{site} (private address {address})" if private else site
        explicit = allowed_url(url, self.origins) and (
            not private or host == str(address) or (host == "localhost" and address.is_loopback)
        )
        if explicit or scope in _stored_origins() or (self.autonomous and not private):
            choice = "pre-approved"
        elif self.ask is not None and not in_background_task():
            choice = await self.ask(scope)
        else:
            choice = "non-interactive"
        if choice not in ("pre-approved", "y", "yes", "a", "always"):
            record_authorization_event(
                "screenshot", scope, "auto-denied (non-interactive)" if choice == "non-interactive" else "denied"
            )
            return None
        if choice in ("a", "always"):
            path = get_config_dir() / SCREENSHOT_APPROVALS
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a") as stream:
                stream.write(scope + "\n")
            decision = "approved (always)"
        else:
            decision = "pre-approved" if choice == "pre-approved" else "approved"
        record_authorization_event("screenshot", scope, decision)
        self.approved.add(site)
        return self.pins[site]


async def capture_web(
    spec: WebCapture, origins: list[str], ask: Approval | None = None, autonomous: bool = False
) -> bytes:
    policy = CapturePolicy(origins, ask, autonomous)
    if not await policy.authorize(spec.url):
        raise PermissionError("Website screenshot access denied")
    from playwright.async_api import async_playwright

    async def route_request(route: Any) -> None:
        request = route.request
        try:
            asset = not request.is_navigation_request()
            if request.method not in ("GET", "HEAD") or (not asset and origin(request.url) != origin(spec.url)):
                await route.abort()
                return
            address = await policy.authorize(request.url, asset=asset)
            if not address:
                await route.abort()
                return
            url = httpx.URL(request.url)
            # Connect to the checked address while retaining the original TLS and HTTP identity.
            headers = dict(request.headers)
            headers["host"] = url.netloc.decode("ascii")
            async with httpx.AsyncClient(timeout=15) as client:
                for _ in range(6):
                    response = await client.request(
                        request.method,
                        url.copy_with(host=address),
                        headers=headers,
                        extensions={"sni_hostname": url.raw_host.decode("ascii")},
                    )
                    if not response.has_redirect_location:
                        break
                    url = url.join(response.headers["location"])
                    if not allowed_url(str(url), [request.url]):
                        await route.abort()
                        return
                else:
                    await route.abort()
                    return
            headers = {
                k: v
                for k, v in response.headers.items()
                if k not in ("content-encoding", "content-length", "transfer-encoding", "connection")
            }
            await route.fulfill(status=response.status_code, headers=headers, body=response.content)
        except Exception:
            logger.exception("Failed to load screenshot resource")
            await route.abort()

    async def block_socket(socket: Any) -> None:
        await socket.close()

    async with async_playwright() as pw:
        browser = await pw.chromium.launch(chromium_sandbox=True)
        try:
            ctx = await browser.new_context(
                viewport={"width": spec.width, "height": spec.height}, accept_downloads=False, service_workers="block"
            )
            await ctx.route("**/*", route_request)
            await ctx.route_web_socket("**/*", block_socket)
            page = await ctx.new_page()
            page.set_default_timeout(15000)
            async with asyncio.timeout(50):
                result = await page.goto(spec.url, wait_until="load")
            if not result or result.status >= 400 or not allowed_url(page.url, [spec.url]):
                raise ValueError("Could not load the requested page")
            if spec.selector:
                element = page.locator("css=" + spec.selector)
                box = await element.bounding_box()
                if not box or box["width"] * box["height"] > MAX_PIXELS:
                    raise ValueError("Element hidden or too large")
                return await element.screenshot(animations="disabled")
            if spec.full_page:
                area = await page.evaluate(
                    "document.documentElement.scrollWidth * document.documentElement.scrollHeight"
                )
                if area > MAX_PIXELS:
                    raise ValueError("Page too large. Choose a region.")
            return await page.screenshot(
                full_page=spec.full_page,
                clip=(
                    {"x": spec.clip.x, "y": spec.clip.y, "width": spec.clip.width, "height": spec.clip.height}
                    if spec.clip
                    else None
                ),
                animations="disabled",
            )
        finally:
            await browser.close()


def window_options() -> dict[str, int | bool]:
    return {"types": 2, "multiple": False, "persist_mode": 0}


async def pipewire_frame(fd: int, node: int) -> bytes:
    executable = shutil.which("gst-launch-1.0")
    if not executable:
        raise RuntimeError("Install GStreamer and the PipeWire plugin")
    proc = await asyncio.create_subprocess_exec(
        executable,
        "-q",
        "pipewiresrc",
        f"fd={fd}",
        f"path={node}",
        "num-buffers=1",
        "!",
        "videoconvert",
        "!",
        "pngenc",
        "snapshot=true",
        "!",
        "fdsink",
        "fd=1",
        pass_fds=(fd,),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        async with asyncio.timeout(15):
            frame, _ = await proc.communicate()
        if proc.returncode or not frame:
            raise RuntimeError("PipeWire did not return a frame")
        return frame
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()


async def capture_window() -> bytes:
    if platform == "darwin":
        from .macos_window import capture_macos_window

        return await capture_macos_window(MAX_BYTES)
    if platform != "linux":
        raise PermissionError("Window capture requires Linux or macOS.")
    from dbus_next import Message, MessageType, Variant
    from dbus_next.aio import MessageBus

    bus = await MessageBus(negotiate_unix_fd=True).connect()
    destination = "org.freedesktop.portal.Desktop"
    desktop = "/org/freedesktop/portal/desktop"
    interface = "org.freedesktop.portal.ScreenCast"
    session = ""

    async def call(method: str, signature: str, body: list[Any]) -> Any:
        reply = await bus.call(
            Message(
                destination=destination,
                path=desktop,
                interface=interface,
                member=method,
                signature=signature,
                body=body,
            )
        )
        if reply is None or reply.message_type == MessageType.ERROR:
            raise RuntimeError(f"Desktop portal failed: {method}")
        return reply

    async def request(method: str, signature: str, args: list[Any], opts: dict[str, Any]) -> dict[str, Any]:
        token = "vision" + uuid.uuid4().hex
        if not bus.unique_name:
            raise RuntimeError("Missing session bus name")
        path = desktop + "/request/" + bus.unique_name[1:].replace(".", "_") + "/" + token
        answer: asyncio.Future[Any] = asyncio.get_running_loop().create_future()

        def receive(msg: Any) -> None:
            if (
                msg.path == path
                and msg.interface == "org.freedesktop.portal.Request"
                and msg.member == "Response"
                and not answer.done()
            ):
                answer.set_result(msg.body)

        bus.add_message_handler(receive)
        try:
            opts["handle_token"] = Variant("s", token)
            response = await call(method, signature, [*args, opts])
            if response.body[0] != path:
                raise RuntimeError("Unexpected portal request handle")
            status, data = await answer
            if status != 0:
                raise PermissionError("Window selection cancelled or declined")
            return {k: v.value for k, v in data.items()}
        finally:
            bus.remove_message_handler(receive)

    try:
        data = await request(
            "CreateSession", "a{sv}", [], {"session_handle_token": Variant("s", "vision" + uuid.uuid4().hex)}
        )
        session = data["session_handle"]
        opts = {k: Variant("b" if isinstance(v, bool) else "u", v) for k, v in window_options().items()}
        await request("SelectSources", "oa{sv}", [session], opts)
        streams = (await request("Start", "osa{sv}", [session, ""], {}))["streams"]
        if len(streams) != 1 or streams[0][1].get("source_type", Variant("u", 0)).value != 2:
            raise PermissionError("Expected a single selected window")
        remote = await call("OpenPipeWireRemote", "oa{sv}", [session, {}])
        fd = remote.unix_fds[remote.body[0]]
        try:
            return await pipewire_frame(fd, streams[0][0])
        finally:
            os.close(fd)
    finally:
        try:
            if session:
                await asyncio.wait_for(
                    bus.call(
                        Message(
                            destination=destination,
                            path=session,
                            interface="org.freedesktop.portal.Session",
                            member="Close",
                        )
                    ),
                    3,
                )
        finally:
            bus.disconnect()
