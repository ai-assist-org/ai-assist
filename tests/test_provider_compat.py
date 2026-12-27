import pytest

from ai_assist.agent import AiAssistAgent, _serialize_content


def test_signed_history_survives_serialization() -> None:
    blocks = [
        {"type": "thinking", "thinking": "thought", "signature": "signed"},
        {"type": "redacted_thinking", "data": "opaque"},
        {"type": "text", "text": "answer", "citations": []},
    ]
    assert _serialize_content(blocks) == blocks


def test_cache_markers_leave_tool_history_intact() -> None:
    block = {"type": "tool_result", "tool_use_id": "abc", "content": "done"}
    messages = [{"role": "user", "content": [block]}]
    request = AiAssistAgent._with_message_cache_breakpoints(messages)
    assert request[0]["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in messages[0]["content"][0]


def test_default_provider_is_anthropic(monkeypatch: pytest.MonkeyPatch) -> None:
    from ai_assist.config import AiAssistConfig

    monkeypatch.delenv("AI_ASSIST_PROVIDER", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "unused")
    assert AiAssistConfig().provider == "anthropic"


def test_custom_provider_preserves_endpoint_and_headers() -> None:
    from unittest.mock import Mock

    from ai_assist.config import AiAssistConfig
    from ai_assist.providers import anthropic_client

    config = AiAssistConfig(anthropic_base_url="https://example.org", llm_api_key="test")
    direct, vertex = Mock(), Mock()
    assert anthropic_client(config, direct, vertex) is direct.return_value
    assert direct.call_args.kwargs["default_headers"] == config.custom_endpoint_headers
    assert direct.call_args.kwargs["base_url"] == config.anthropic_base_url
    vertex.assert_not_called()
