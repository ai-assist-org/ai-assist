"""Tests for model max_tokens discovery"""

import pytest

from ai_assist.agent import AiAssistAgent
from ai_assist.config import AiAssistConfig


def test_startup_model_display_includes_configured_effort(monkeypatch):
    """Startup display shows the selected effort when configured."""
    messages = []
    monkeypatch.setattr("ai_assist.agent.console_print", messages.append)

    AiAssistAgent(
        AiAssistConfig(
            anthropic_api_key="test-key",
            model="claude-sonnet-4-6",
            effort="high",
            mcp_servers={},
        )
    )

    assert "🤖 Model: claude-sonnet-4-6 (max output tokens: 64,000, effort: high)" in messages


def test_opus_46_max_tokens():
    """Claude Opus 4.6 should have 128K max output tokens"""
    config = AiAssistConfig(
        anthropic_api_key="test-key",
        model="claude-opus-4-6-20260205",
        mcp_servers={},
    )
    agent = AiAssistAgent(config)
    assert agent.get_max_tokens() == 128000


def test_opus_45_max_tokens():
    """Claude Opus 4.5 should have 64K max output tokens"""
    config = AiAssistConfig(
        anthropic_api_key="test-key",
        model="claude-opus-4-5-20251101",
        mcp_servers={},
    )
    agent = AiAssistAgent(config)
    assert agent.get_max_tokens() == 64000


def test_sonnet_4_max_tokens():
    """Claude Sonnet 4.5 should have 8192 max tokens"""
    config = AiAssistConfig(
        anthropic_api_key="test-key",
        model="claude-sonnet-4-5-20250929",
        mcp_servers={},
    )
    agent = AiAssistAgent(config)
    assert agent.get_max_tokens() == 8192


def test_sonnet_35_max_tokens():
    """Claude 3.5 Sonnet should have 8192 max tokens"""
    config = AiAssistConfig(
        anthropic_api_key="test-key",
        model="claude-3-5-sonnet-20241022",
        mcp_servers={},
    )
    agent = AiAssistAgent(config)
    assert agent.get_max_tokens() == 8192


def test_haiku_35_max_tokens():
    """Claude 3.5 Haiku should have 8192 max tokens"""
    config = AiAssistConfig(
        anthropic_api_key="test-key",
        model="claude-3-5-haiku-20241022",
        mcp_servers={},
    )
    agent = AiAssistAgent(config)
    assert agent.get_max_tokens() == 8192


def test_opus_3_max_tokens():
    """Claude 3 Opus should have 4096 max tokens"""
    config = AiAssistConfig(
        anthropic_api_key="test-key",
        model="claude-3-opus-20240229",
        mcp_servers={},
    )
    agent = AiAssistAgent(config)
    assert agent.get_max_tokens() == 4096


def test_unknown_model_default():
    """Unknown model should default to 4096 with warning"""
    config = AiAssistConfig(
        anthropic_api_key="test-key",
        model="claude-future-model-99",
        mcp_servers={},
    )
    agent = AiAssistAgent(config)
    # Should use conservative default
    assert agent.get_max_tokens() == 4096


def test_unknown_opus_4_pattern():
    """Unknown Opus 4.x model should infer 64K from name pattern (conservative)"""
    config = AiAssistConfig(
        anthropic_api_key="test-key",
        model="claude-opus-4-9-20991231",  # Future version
        mcp_servers={},
    )
    agent = AiAssistAgent(config)
    assert agent.get_max_tokens() == 64000


def test_unknown_sonnet_4_pattern():
    """Unknown Sonnet 4 model should infer 8192 from name pattern"""
    config = AiAssistConfig(
        anthropic_api_key="test-key",
        model="claude-sonnet-4-9-20991231",  # Future version
        mcp_servers={},
    )
    agent = AiAssistAgent(config)
    assert agent.get_max_tokens() == 8192


def test_vertex_model_format_opus_46():
    """Dateless model ID should work for Opus 4.6"""
    config = AiAssistConfig(
        anthropic_api_key="test-key",
        model="claude-opus-4-6",
        mcp_servers={},
    )
    agent = AiAssistAgent(config)
    assert agent.get_max_tokens() == 128000


def test_vertex_model_format_opus_45():
    """Vertex AI model format (with @) should work for Opus 4.5"""
    config = AiAssistConfig(
        anthropic_api_key="test-key",
        model="claude-opus-4-5@20251101",
        mcp_servers={},
    )
    agent = AiAssistAgent(config)
    assert agent.get_max_tokens() == 64000


def test_vertex_default_opus_46():
    """Vertex AI @default format for Opus 4.6"""
    config = AiAssistConfig(
        anthropic_api_key="test-key",
        model="claude-opus-4-6@default",
        mcp_servers={},
    )
    agent = AiAssistAgent(config)
    assert agent.get_max_tokens() == 128000


def test_vertex_default_opus_45():
    """Vertex AI @default format for Opus 4.5"""
    config = AiAssistConfig(
        anthropic_api_key="test-key",
        model="claude-opus-4-5@default",
        mcp_servers={},
    )
    agent = AiAssistAgent(config)
    assert agent.get_max_tokens() == 64000


@pytest.mark.parametrize(
    "model, max_output, context",
    [
        # Limits from OpenRouter's model list; DeepSeek's output cap is the lowest
        # across the providers OpenRouter may route to.
        ("deepseek/deepseek-v4.1-flash", 384000, 1048576),
        ("deepseek/deepseek-v4-flash-0731", 384000, 1048576),
        # RITS via the EnMaaS gateway: its vLLM reports max_model_len=1048576 and accepts
        # max_tokens=384000; the name's capitals must not defeat the lookup.
        ("rits/deepseek-ai/DeepSeek-V4.1-Flash-1017", 384000, 1048576),
        # EnMaaS-hosted open-weight models: 1M shared window, conservative 64K output reserve.
        ("rits/zai-org/glm-5-3", 65536, 1048576),
        ("rits/meta-models/Muse-Spark-Open-816B-A42B-NVFP4", 65536, 1048576),
        ("rits/thinkingmachines/Inkling-2-Small", 65536, 1048576),
        ("z-ai/glm-5.3-flash", 131072, 1048576),
        ("z-ai/glm-4.7-flash", 117964, 200000),
    ],
)
def test_openrouter_model_limits(model, max_output, context):
    agent = AiAssistAgent(AiAssistConfig(anthropic_api_key="test-key", model=model, mcp_servers={}))

    assert agent.get_max_tokens() == max_output
    assert agent.get_context_window_size() == context
