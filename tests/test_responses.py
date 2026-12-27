import json
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any

import pytest

from ai_assist.config import AiAssistConfig
from ai_assist.providers import IncompleteStream, client_for
from ai_assist.providers import subscription as auth
from ai_assist.providers.responses import ResponseStream, translate


def test_translation() -> None:
    request: dict[str, Any] = {
        "model": "test",
        "system": "instructions",
        "max_tokens": 500,
        "output_config": {"effort": "max"},
        "messages": [
            {"role": "assistant", "content": [{"type": "tool_use", "id": "a", "name": "read", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "a", "content": "hello"}]},
        ],
        "tools": [{"name": "read", "input_schema": {"type": "object"}}],
    }
    p = translate(True, **request)
    assert p["stream"] and not p["store"] and "max_output_tokens" not in p
    assert p["instructions"] == "instructions" and p["reasoning"] == {"effort": "xhigh"}
    assert p["tools"][0]["tools"][0]["strict"] is False
    assert p["input"][0]["namespace"] == p["tools"][0]["name"]
    assert [i["type"] for i in p["input"]] == ["function_call", "function_call_output"]
    assert translate(False, **request)["max_output_tokens"] == 500


def test_stream() -> None:
    usage = NS(
        input_tokens=10,
        output_tokens=4,
        input_tokens_details=NS(cached_tokens=6),
        output_tokens_details=NS(reasoning_tokens=2),
    )
    output = [NS(type="function_call", call_id=i, name="read", arguments="{}") for i in ("a", "b")]
    s = ResponseStream(
        iter(
            [
                NS(type="response.output_text.delta", delta="hello"),
                NS(type="response.completed", response=NS(output=output, usage=usage)),
            ]
        )
    )
    assert next(iter(s)).delta.text == "hello"
    r = s.get_final_message()
    assert r.stop_reason == "tool_use" and [b.id for b in r.content] == ["a", "b"]
    assert r.usage and r.usage.input_tokens == 4 and r.usage.output_tokens_details.thinking_tokens == 2
    with pytest.raises(IncompleteStream):
        ResponseStream(iter([])).get_final_message()


def test_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    c = AiAssistConfig(
        provider="chatgpt",
        openai_base_url="https://gateway.invalid/v1",
        openai_api_key="api",
        compaction_provider="responses",
        compaction_model="test",
        chatgpt_dir=tmp_path,
    )
    a = NS(config=c)
    assert str(client_for(a, "compaction").client.base_url).startswith("https://gateway.invalid/")
    with pytest.raises(ValueError, match="login"):
        client_for(a).messages.create(model="test", messages=[], max_tokens=10)
    monkeypatch.setattr(
        auth, "exchange", lambda **kwargs: {"access_token": "fresh", "expires_in": 3600, "refresh_token": "new"}
    )
    auth.save(tmp_path, {"client_id": "issued", "refresh_token": "old", "expires_at": 0, "scope": auth.PERMISSION})
    assert auth.access_token(tmp_path) == "fresh"
    assert json.loads((tmp_path / "session.json").read_text())["refresh_token"] == "new"
    assert (tmp_path / "session.json").stat().st_mode & 0o077 == 0


async def test_browser_login(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from urllib.parse import parse_qs, urlsplit

    import httpx

    def open_browser(url: str) -> bool:
        params = parse_qs(urlsplit(url).query)
        assert params["client_id"] == ["dynamic_agent_client"]
        assert params["resource"] == [auth.RESOURCE]
        for state in ("incorrect", params["state"][0]):
            httpx.get(
                params["redirect_uri"][0],
                params={"state": state, "code": "example", "client_id": "issued"},
                trust_env=False,
            )
        return True

    def exchange(**fields: str) -> dict[str, Any]:
        assert fields["client_id"] == "issued" and fields["code"] == "example"
        return {
            "id_token": "test",
            "access_token": "token",
            "refresh_token": "renew",
            "scope": auth.PERMISSION,
            "expires_in": 3600,
        }

    monkeypatch.setattr(auth.webbrowser, "open", open_browser)
    monkeypatch.setattr(auth, "exchange", exchange)
    monkeypatch.setattr(auth, "verify", lambda *args: "account")
    await auth.login(tmp_path)
    assert auth.access_token(tmp_path) == "token"
    monkeypatch.setattr(auth.httpx, "post", lambda *a, **kw: NS(raise_for_status=lambda: None))
    auth.logout(tmp_path)
    with pytest.raises(ValueError, match="login"):
        auth.access_token(tmp_path)


def test_no_grant(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="permission"):
        auth.update(tmp_path, {}, {"scope": "openid"})
    assert not (tmp_path / "session.json").exists()


def test_reasoning_history() -> None:
    output = [
        NS(type="reasoning", encrypted_content="opaque", id="rs_1"),
        NS(type="function_call", call_id="call1", name="read", arguments="{}"),
    ]
    s = ResponseStream(iter([NS(type="response.completed", response=NS(output=output, usage=None))]))
    blocks = [b.model_dump() for b in s.get_final_message().content]
    items = translate(True, model="m", max_tokens=16, messages=[{"role": "assistant", "content": blocks}])["input"]
    assert items[0] == {"type": "reasoning", "id": "rs_1", "encrypted_content": "opaque", "summary": []}


@pytest.mark.parametrize("provider", ["chatgpt", "responses"])
async def test_agent_responses(provider: str, make_replay_agent: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx2 as httpx

    agent = await make_replay_agent([], model="test-model")
    agent.config.provider = provider
    agent.config.openai_api_key = "example-api"
    agent.config.openai_base_url = "https://gateway.invalid/v1"
    monkeypatch.setattr(auth, "access_token", lambda path: "example-plan")

    def send(client: httpx.Client, request: httpx.Request, **kwargs: object) -> httpx.Response:
        plan = provider == "chatgpt"
        assert request.url.host == ("api.openai.com" if plan else "gateway.invalid")
        assert request.url.path == "/v1/responses"
        assert request.headers["authorization"] == ("Bearer example-plan" if plan else "Bearer example-api")
        payload = json.loads(request.content)
        assert ("max_output_tokens" in payload) != plan
        response = {
            "id": "resp_1",
            "object": "response",
            "status": "completed",
            "model": "test-model",
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "hello", "annotations": []}],
                }
            ],
            "usage": {
                "input_tokens": 15,
                "output_tokens": 2,
                "total_tokens": 17,
                "input_tokens_details": {"cached_tokens": 10},
                "output_tokens_details": {"reasoning_tokens": 0},
            },
        }
        events = [
            {"type": "response.output_text.delta", "delta": "hello"},
            {"type": "response.completed", "response": response},
        ]
        data = "".join("data: " + json.dumps(event) + "\n\n" for event in events)
        return httpx.Response(200, request=request, headers={"content-type": "text/event-stream"}, text=data)

    monkeypatch.setattr(httpx.Client, "send", send)
    assert await agent.query("hi", raise_on_api_error=True) == "hello"
    assert agent.get_token_usage()[0]["input_tokens"] == 5


def test_models(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(auth, "access_token", lambda directory: "example")
    monkeypatch.setattr(
        auth.httpx,
        "get",
        lambda *a, **kw: NS(
            raise_for_status=lambda: None,
            json=lambda: {
                "models": [
                    {"slug": "model-b", "display_name": "B", "visibility": "list"},
                    {"slug": "model-a", "visibility": "hide"},
                ]
            },
        ),
    )
    assert auth.models(tmp_path) == ["model-b  (B)"]


def test_revoked_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    registration = {"host": "host", "client_id": "issued", "sub": "account"}
    auth.save(tmp_path, {**registration, "scope": auth.PERMISSION, "expires_at": 0, "refresh_token": "old"})
    monkeypatch.setattr(
        auth.httpx, "post", lambda *a, **kw: NS(status_code=400, json=lambda: {"error": "invalid_grant"})
    )
    with pytest.raises(ValueError, match="login"):
        auth.access_token(tmp_path)
    assert json.loads((tmp_path / "session.json").read_text()) == registration
