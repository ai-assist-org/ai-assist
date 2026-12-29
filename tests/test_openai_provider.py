from unittest.mock import Mock

import pytest

from ai_assist.config import AiAssistConfig
from ai_assist.providers.chat import ChatProvider, translate


def test_translate() -> None:
    result = {"type": "tool_result", "content": "ok", "tool_use_id": "id"}
    request = translate(
        model="m",
        max_tokens=12,
        output_config={"effort": "max"},
        messages=[{"role": "user", "content": [result, {"type": "text", "text": "question"}]}],
    )
    assert request["messages"] == [
        {"role": "tool", "content": "ok", "tool_call_id": "id"},
        {"role": "user", "content": "question"},
    ]
    assert request["reasoning_effort"] == "xhigh"


def test_stream() -> None:
    from openai.types.chat import ChatCompletionChunk

    provider = ChatProvider(AiAssistConfig(provider="openai", openai_api_key="unused"))
    create = Mock()
    provider.client = Mock()
    provider.client.chat.completions.create = create
    chunks = []
    for part, finish in [('{"a":', None), ("2}", "tool_calls")]:
        delta = {"tool_calls": [{"index": 0, "id": "abc", "function": {"name": "tool", "arguments": part}}]}
        if not finish:
            delta["tool_calls"][0]["extra_content"] = {"google": {"thought_signature": "opaque"}}
        chunks.append(
            ChatCompletionChunk.model_validate(
                {
                    "id": "1",
                    "created": 1,
                    "model": "m",
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                }
            )
        )
    create.return_value = Mock()
    create.return_value.__iter__ = Mock(return_value=iter(chunks))
    with provider.messages.stream(model="m", messages=[], max_tokens=5) as stream:
        response = stream.get_final_message()
    assert response.content[0].input == {"a": 2}
    assert create.return_value.close.called
    from ai_assist.agent import _serialize_content

    history = [{"role": "assistant", "content": _serialize_content(response.content)}]
    replay = translate(model="m", messages=history, max_tokens=8)
    assert replay["messages"][0]["tool_calls"][0]["extra_content"]["google"]["thought_signature"] == "opaque"


def test_incomplete() -> None:
    from ai_assist.providers.chat import ChatStream

    with pytest.raises(ValueError):
        ChatStream(iter([])).get_final_message()


async def test_agent_chat(make_replay_agent, monkeypatch: pytest.MonkeyPatch) -> None:
    import json

    import httpx2 as httpx

    agent = await make_replay_agent([], model="chat-test")
    agent.config.provider = "openai"
    agent.config.openai_api_key = "test"
    agent.config.openai_base_url = "https://gateway.invalid/v1"

    def send(client: httpx.Client, request: httpx.Request, **kwargs: object) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        assert json.loads(request.content)["model"] == "chat-test"
        chunks = [
            {"choices": [{"delta": {"content": "hello"}, "index": 0, "finish_reason": "stop"}]},
            {
                "choices": [],
                "usage": {
                    "prompt_tokens": 15,
                    "completion_tokens": 2,
                    "total_tokens": 17,
                    "prompt_tokens_details": {"cached_tokens": 10},
                },
            },
        ]
        data = "".join(
            "data: "
            + json.dumps(dict(chunk, id="1", model="chat-test", object="chat.completion.chunk", created=1))
            + "\n\n"
            for chunk in chunks
        )
        return httpx.Response(
            200, request=request, headers={"content-type": "text/event-stream"}, text=data + "data: [DONE]\n\n"
        )

    monkeypatch.setattr(httpx.Client, "send", send)
    assert await agent.query("hi", raise_on_api_error=True) == "hello"
    assert agent.get_token_usage()[0]["input_tokens"] == 5


@pytest.fixture(scope="session")
def live_chat_config() -> AiAssistConfig:
    return AiAssistConfig()


@pytest.mark.integration
def test_live_chat(live_chat_config: AiAssistConfig) -> None:
    config = live_chat_config
    if config.provider != "openai" or not config.openai_api_key or not config.openai_base_url:
        pytest.skip("Configure an explicit OpenAI-compatible gateway for live checks")
    provider = ChatProvider(config)
    response = provider.create(
        model=config.model,
        max_tokens=512,
        messages=[{"role": "user", "content": "Call test__echo twice in parallel with values A and B."}],
        tools=[
            {
                "name": "test__echo",
                "description": "Echo a value",
                "input_schema": {"type": "object", "properties": {"value": {"type": "string"}}, "required": ["value"]},
            }
        ],
    )
    assert response.usage is not None
    assert sorted(block.input["value"] for block in response.content if block.input) == ["A", "B"]


def test_stream_without_finish_is_retryable() -> None:
    from types import SimpleNamespace

    from ai_assist.agent import _is_transient_stream_error
    from ai_assist.providers.chat import ChatStream

    delta = SimpleNamespace(content="partial", refusal=None, tool_calls=None)
    chunk = SimpleNamespace(usage=None, choices=[SimpleNamespace(delta=delta, finish_reason=None)])
    with pytest.raises(ValueError) as error:
        ChatStream(iter([chunk])).get_final_message()
    assert _is_transient_stream_error(error.value)


def test_call_history_round_trip() -> None:
    import json

    call = {"type": "tool_use", "id": "tool-5", "name": "server__read", "input": {"file": "example"}}
    messages = [
        {"role": "assistant", "content": [{"type": "thinking", "thinking": "hidden"}, call]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tool-5", "content": "hello"}]},
    ]
    before = json.dumps(messages)
    params = translate(model="test", messages=messages, max_tokens=32)
    translated = params["messages"][0]["tool_calls"][0]
    assert translated["id"] == params["messages"][1]["tool_call_id"] == "tool-5"
    assert json.loads(translated["function"]["arguments"]) == call["input"]
    assert "hidden" not in json.dumps(params)
    assert json.dumps(messages) == before


def test_provider_formats() -> None:
    from typing import Any

    from ai_assist.providers import chat, responses

    block = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "YWJj"}}
    req: dict[str, Any] = {
        "model": "test",
        "max_tokens": 44,
        "messages": [{"role": "user", "content": [{"type": "text", "text": "compare"}, block, block]}],
    }
    parts = chat.translate(**req)["messages"][0]["content"]
    assert [p["type"] for p in parts] == ["text", "image_url", "image_url"]
    url = parts[1]["image_url"]["url"]
    assert url.startswith("data:image/png;base64,")
    for plan in (True, False):
        items = responses.translate(plan, **req)["input"][0]["content"]
        assert items[0] == {"type": "input_text", "text": "compare"}
        assert items[1] == {"type": "input_image", "image_url": url, "detail": "auto"}
    assert block["type"] == "image"
