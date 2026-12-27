import asyncio
import base64
import fcntl
import hashlib
import json
import logging
import os
import secrets
import tempfile
import time
import uuid
import webbrowser
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlencode, urlsplit

import httpx
import jwt

logger = logging.getLogger(__name__)


class RevokedSession(ValueError):
    pass


ISSUER = "https://auth.openai.com"
AUTH = ISSUER + "/api/accounts"
RESOURCE = "https://api.openai.com/v1"
PERMISSION = "chatgpt.tokens.use.direct"
LOGIN = "Run ai-assist /chatgpt-login to authorize ChatGPT plan usage."


@contextmanager
def locked(directory: Path) -> Iterator[dict[str, Any]]:
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (directory / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = directory / "session.json"
        yield json.loads(path.read_text()) if path.exists() else {}


def save(directory: Path, data: dict[str, Any]) -> None:
    with tempfile.NamedTemporaryFile(mode="w", dir=directory, delete=False) as file:
        json.dump(data, file)
    os.replace(file.name, directory / "session.json")


def exchange(**fields: str) -> dict[str, Any]:
    response = httpx.post(AUTH + "/oauth/token", data=dict(resource=RESOURCE, **fields), timeout=30)
    if response.status_code in (400, 401, 403):
        error = response.json().get("error")
        if isinstance(error, dict):
            error = error.get("code")
        if error in (
            "invalid_grant",
            "invalid_refresh_token",
            "refresh_token_expired",
            "refresh_token_invalidated",
            "refresh_token_reused",
        ):
            raise RevokedSession(LOGIN)
        raise ValueError(LOGIN)
    response.raise_for_status()
    return response.json()


def update(directory: Path, session: dict[str, Any], tokens: dict[str, Any]) -> str:
    scope = tokens.get("scope", session.get("scope", ""))
    if PERMISSION not in scope.split():
        raise ValueError("ChatGPT plan permission was not granted. " + LOGIN)
    session.update(scope=scope, access_token=tokens["access_token"], expires_at=time.time() + int(tokens["expires_in"]))
    if tokens.get("refresh_token"):
        session["refresh_token"] = tokens["refresh_token"]
    if not session.get("refresh_token") or not session["access_token"]:
        raise ValueError(LOGIN)
    save(directory, session)
    return str(session["access_token"])


def registration(session: dict[str, Any]) -> dict[str, Any]:
    return {k: session[k] for k in ("host", "client_id", "sub")}


def access_token(directory: Path) -> str:
    with locked(directory) as session:
        if not session.get("refresh_token") or PERMISSION not in session.get("scope", "").split():
            raise ValueError(LOGIN)
        if session["expires_at"] > time.time() + 90:
            return str(session["access_token"])
        try:
            tokens = exchange(
                grant_type="refresh_token", client_id=session["client_id"], refresh_token=session["refresh_token"]
            )
        except RevokedSession:
            logger.exception("ChatGPT session expired or revoked")
            save(directory, registration(session))
            raise
        return update(directory, session, tokens)


def logout(directory: Path) -> None:
    with locked(directory) as session:
        if session.get("refresh_token"):
            httpx.post(
                AUTH + "/oauth/revoke",
                data={
                    "token": session["refresh_token"],
                    "token_type_hint": "refresh_token",
                    "client_id": session["client_id"],
                },
                timeout=30,
            ).raise_for_status()
            save(directory, registration(session))


def verify(token: str, client: str, nonce: str) -> str:
    key = jwt.PyJWKClient(ISSUER + "/.well-known/jwks.json").get_signing_key_from_jwt(token)
    claims = jwt.decode(
        token,
        key.key,
        algorithms=["RS256"],
        issuer=ISSUER,
        audience=client,
        options={"require": ["exp", "sub", "nonce"]},
    )
    if claims["nonce"] != nonce:
        raise ValueError("Invalid sign-in nonce")
    return str(claims["sub"])


async def login(directory: Path) -> None:
    with locked(directory) as session:
        if "host" not in session:
            session["host"] = uuid.uuid4().urn
            save(directory, session)
    state, nonce, verifier = (secrets.token_urlsafe(48) for _ in range(3))
    result: asyncio.Future[dict[str, str]] = asyncio.get_running_loop().create_future()

    async def receive(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            line = (await asyncio.wait_for(reader.readline(), 10)).decode("ascii", errors="replace").split()
            url = urlsplit(line[1] if len(line) == 3 and line[0] == "GET" else "")
            data = parse_qs(url.query)
            valid = (
                url.path == "/auth/callback"
                and data.get("state") == [state]
                and data.get("iss", [ISSUER]) == [ISSUER]
                and all(len(v) == 1 for v in data.values())
            )
            if valid and not result.done():
                result.set_result({k: v[0] for k, v in data.items()})
            writer.write(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nConnection: close\r\n\r\nReturn to ai-assist for the sign-in result."
            )
            await writer.drain()
        finally:
            writer.close()

    async with await asyncio.start_server(receive, "127.0.0.1", 0) as server:
        redirect = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/auth/callback"
        params = {
            "client_id": session.get("client_id", "dynamic_agent_client"),
            "ext_agent_host_id": session["host"],
            "response_type": "code",
            "redirect_uri": redirect,
            "resource": RESOURCE,
            "scope": f"openid profile email offline_access resource.invoke {PERMISSION}",
            "state": state,
            "nonce": nonce,
            "code_challenge_method": "S256",
            "code_challenge": base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode().rstrip("="),
        }
        if "client_id" not in session:
            params["agent_name_hint"] = "ai-assist"
        url = AUTH + "/authorize?" + urlencode(params)
        print("Continue with ChatGPT to use your plan for model requests.")
        if not await asyncio.to_thread(webbrowser.open, url):
            print(url)
        callback = await asyncio.wait_for(result, 300)
    client = callback.get("client_id", session.get("client_id"))
    if (
        "error" in callback
        or not callback.get("code")
        or not client
        or client == "dynamic_agent_client"
        or client != session.get("client_id", client)
    ):
        raise ValueError("ChatGPT sign-in cancelled or invalid registration")
    tokens = exchange(
        grant_type="authorization_code",
        client_id=client,
        code=callback["code"],
        code_verifier=verifier,
        redirect_uri=redirect,
    )
    sub = verify(tokens["id_token"], client, nonce)
    if sub != session.get("sub", sub):
        raise ValueError("Unexpected ChatGPT account")
    with locked(directory) as current:
        if current != session:
            raise ValueError("ChatGPT session changed during sign-in. " + LOGIN)
        update(directory, {"host": session["host"], "client_id": client, "sub": sub}, tokens)


def models(directory: Path) -> list[str]:
    response = httpx.get(
        RESOURCE + "/models", headers={"Authorization": "Bearer " + access_token(directory)}, timeout=30
    )
    response.raise_for_status()
    return [
        f"{item['slug']}  ({item['display_name']})"
        for item in response.json()["models"]
        if item["visibility"] == "list"
    ]
