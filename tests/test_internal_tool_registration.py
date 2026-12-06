"""Every advertised internal tool must reach the provider that advertised it."""

from unittest.mock import AsyncMock, Mock, patch

from ai_assist.agent import AiAssistAgent
from ai_assist.config import AiAssistConfig


async def test_advertised_internal_tools_dispatch_to_their_registered_provider(tmp_path, isolate_config_dir):
    agent = AiAssistAgent(AiAssistConfig(anthropic_api_key="test", mcp_servers={}, allowed_paths=[str(tmp_path)]))
    await agent.connect_to_servers()

    offered = {tool["name"] for tool in agent.available_tools if tool["name"].startswith("internal__")}
    offered.update(tool["name"] for tool in agent.task_result_tool.get_tool_definitions())
    assert offered == set(agent._internal_tool_routes)

    with patch.object(agent, "_validate_tool_arguments", return_value=None):
        for name in offered:
            provider, use_full_name = agent._internal_tool_routes[name]
            with patch.object(provider, "execute_tool", new_callable=AsyncMock, return_value=name) as execute:
                assert await agent._execute_tool(name, {}) == name
                execute.assert_awaited_once_with(name if use_full_name else name.removeprefix("internal__"), {})


async def test_unknown_internal_tool_has_no_fallback_provider(tmp_path, isolate_config_dir):
    agent = AiAssistAgent(AiAssistConfig(anthropic_api_key="test", mcp_servers={}, allowed_paths=[str(tmp_path)]))
    await agent.connect_to_servers()

    with patch.object(agent.report_tools, "execute_tool", new_callable=AsyncMock) as execute:
        result = await agent._execute_tool("internal__not_registered", {})

    assert result.startswith("Error:")
    execute.assert_not_awaited()


async def test_background_provider_added_after_connection_is_dispatched(tmp_path, isolate_config_dir):
    agent = AiAssistAgent(AiAssistConfig(anthropic_api_key="test", mcp_servers={}, allowed_paths=[str(tmp_path)]))
    await agent.connect_to_servers()

    definition = {"name": "internal__late_background", "input_schema": {"type": "object", "properties": {}}}
    provider = Mock()
    provider.get_tool_definitions.return_value = [definition]
    provider.execute_tool = AsyncMock(return_value="background result")
    agent.background_task_tools = provider
    agent.available_tools.append(definition)

    assert await agent._execute_tool("internal__late_background", {}) == "background result"
    provider.execute_tool.assert_awaited_once_with("late_background", {})
