import asyncio

import pytest

from ai_assist.config import AiAssistConfig


def test_roles(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AI_ASSIST_PROVIDER_LOW", "openai")
    monkeypatch.setenv("AI_ASSIST_MODEL_LOW", "small:no")
    monkeypatch.setenv("AI_ASSIST_SYNTHESIS_PROVIDER", "openai")
    monkeypatch.setenv("AI_ASSIST_SYNTHESIS_MODEL", "synth")
    config = AiAssistConfig(provider="anthropic")
    assert config.tier_providers == {"low": "openai"}
    assert config.synthesis_provider == "openai"
    assert config.compaction_provider is None


async def test_scope(make_replay_agent) -> None:
    agent = await make_replay_agent([], model="main")
    agent.config.tier_providers = {"low": "openai"}
    agent.config.model_tiers = {"low": "small"}

    async def task() -> None:
        with agent.model_scope("low", "small", "low"):
            await asyncio.sleep(0)
            assert agent.config.provider == "openai"
            assert agent.config.model == "small"

    running = asyncio.create_task(task())
    await asyncio.sleep(0)
    assert agent.config.provider == "anthropic"
    assert agent.config.model == "main"
    await running


def test_doctor_separates_providers() -> None:
    from types import SimpleNamespace

    from ai_assist.main import _doctor_model_checks

    config = AiAssistConfig(
        provider="anthropic", model="same", model_tiers={"low": "same"}, tier_providers={"low": "openai"}
    )
    assert len(_doctor_model_checks(SimpleNamespace(config=config))) == 2


def test_sandbox_provider_secrets() -> None:
    from ai_assist.sandbox import _build_compose

    direct = _build_compose(set())["services"]["ai-assist"]["environment"]
    assert "AI_ASSIST_PROVIDER_LOW" in direct
    assert "OPENAI_BASE_URL" in direct
    assert direct["OPENAI_API_KEY"] == "${OPENAI_API_KEY:-}"
    dci = _build_compose({"dci"})["services"]["dci-mcp-server"]["environment"]
    assert "OPENAI_API_KEY" not in dci


async def test_selected_model_usage(make_replay_agent) -> None:
    from types import SimpleNamespace

    agent = await make_replay_agent([], model="main")
    agent.config.synthesis_model = "synth"
    agent.config.synthesis_provider = "openai"
    agent._track_token_usage(SimpleNamespace(usage=SimpleNamespace(input_tokens=1, output_tokens=2)), turn=-1)
    usage = agent.get_token_usage()[-1]
    assert usage["model"] == "synth"
    assert usage["provider"] == "openai"


async def test_provider_switch(make_replay_agent) -> None:
    from unittest.mock import AsyncMock, Mock

    from ai_assist.tui_interactive import switch_provider

    agent = await make_replay_agent([], model="main")
    agent.config.openai_api_key = "unused"
    console = Mock()
    assert not await switch_provider("/provider openai target", agent, console, AsyncMock(return_value="no"))
    assert agent.config.provider == "anthropic"
    assert await switch_provider("/provider openai target:no", agent, console, AsyncMock(return_value="yes"))
    assert agent.config.provider == "openai"
    assert agent.config.model == "target"
    assert agent.config.effort == "no"
