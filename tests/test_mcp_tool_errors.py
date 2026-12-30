"""MCP tool results flagged with isError must reach the model as errors, not data."""

import json
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from mcp.types import CallToolResult

from ai_assist.agent import AiAssistAgent
from ai_assist.config import AiAssistConfig, MCPServerConfig, PaginationConfig
from ai_assist.report_tools import ReportTools

ERROR_TEXT = "Authentication failed: invalid API token"


def _mcp_result(text: str, is_error: bool) -> MagicMock:
    result = MagicMock()
    result.content = [MagicMock(text=text)]
    result.is_error = is_error
    return result


def _agent(tmp_path, pagination: PaginationConfig | None = None) -> AiAssistAgent:
    config = AiAssistConfig(
        anthropic_api_key="test-key",
        working_dirs=["/tmp"],
        allowed_paths=[str(tmp_path)],
        mcp_servers={"test": MCPServerConfig(command="echo", pagination=pagination)},
    )
    agent = AiAssistAgent(config=config)
    agent.report_tools = ReportTools(reports_dir=tmp_path / "reports")
    session = AsyncMock()
    session.call_tool.return_value = _mcp_result(ERROR_TEXT, is_error=True)
    agent.sessions = {"test": session}
    return agent


@pytest.mark.asyncio
async def test_mcp_error_returned_as_error(tmp_path):
    agent = _agent(tmp_path)

    result = await agent._execute_tool("test__list_videos", {"channel": "x"})

    assert result.startswith("Error:")
    assert ERROR_TEXT in result


@pytest.mark.asyncio
async def test_mcp_error_not_saved_to_file(tmp_path):
    agent = _agent(tmp_path)
    output_file = tmp_path / "list.json"

    result = await agent._execute_tool("test__list_videos", {"channel": "x", "__save_to_file": str(output_file)})

    assert result.startswith("Error:")
    assert ERROR_TEXT in result
    assert not output_file.exists()


@pytest.mark.asyncio
async def test_mcp_error_flagged_is_error_to_model(tmp_path):
    agent = _agent(tmp_path)
    # Initialize per-query state normally set in the streaming loop
    agent._tool_result_cache = {}
    agent._duplicate_tool_call_count = 0
    agent._recent_tool_calls_for_loop = []
    block = SimpleNamespace(type="tool_use", id="toolu_1", name="test__list_videos", input={"channel": "x"})

    tool_results, _ = await agent._execute_tools_concurrently([block])

    assert tool_results[0]["is_error"] is True
    assert ERROR_TEXT in tool_results[0]["content"]


@pytest.mark.asyncio
async def test_mcp_error_audited_as_failed_and_not_stored(tmp_path, caplog):
    agent = _agent(tmp_path)
    agent.knowledge_graph = MagicMock()
    agent.kg_save_enabled = True

    with caplog.at_level(logging.INFO, logger="ai_assist.audit"):
        await agent._execute_tool("test__list_videos", {"channel": "x"})

    assert "-> FAILED" in caplog.text
    agent.knowledge_graph.upsert_entity.assert_not_called()


@pytest.mark.asyncio
async def test_mcp_error_not_collected_to_report_without_pagination(tmp_path, caplog):
    agent = _agent(tmp_path)

    with caplog.at_level(logging.INFO, logger="ai_assist.audit"):
        result = await agent._execute_tool("test__list_videos", {"channel": "x", "__collect_to_report": "videos:jsonl"})

    assert result.startswith("Error:")
    assert ERROR_TEXT in result
    assert not (tmp_path / "reports" / "videos.jsonl").exists()
    assert "-> FAILED" in caplog.text


@pytest.mark.asyncio
async def test_mcp_error_not_collected_to_report_with_pagination(tmp_path):
    pagination = PaginationConfig(
        offset_param="offset", limit_param="limit", default_page_size=2, total_field="_meta.count"
    )
    agent = _agent(tmp_path, pagination=pagination)

    result = await agent._execute_tool("test__list_videos", {"channel": "x", "__collect_to_report": "videos:jsonl"})

    assert result.startswith("Error:")
    assert ERROR_TEXT in result
    assert not (tmp_path / "reports" / "videos.jsonl").exists()


@pytest.mark.asyncio
async def test_mcp_success_unchanged(tmp_path):
    agent = _agent(tmp_path)
    agent.sessions["test"].call_tool.return_value = _mcp_result('{"videos": []}', is_error=False)

    result = await agent._execute_tool("test__list_videos", {"channel": "x"})

    assert result == '{"videos": []}'


@pytest.mark.asyncio
async def test_real_call_tool_result_error_detected(tmp_path):
    """Use the SDK's own model so a mock can't hide the attribute name."""

    agent = _agent(tmp_path)
    agent.sessions["test"].call_tool.return_value = CallToolResult.model_validate(
        {"content": [{"type": "text", "text": ERROR_TEXT}], "isError": True}
    )

    result = await agent._execute_tool("test__list_videos", {"channel": "x"})

    assert result == f"Error: list_videos failed: {ERROR_TEXT}"


@pytest.mark.asyncio
async def test_real_call_tool_result_success_unchanged(tmp_path):

    agent = _agent(tmp_path)
    agent.sessions["test"].call_tool.return_value = CallToolResult.model_validate(
        {"content": [{"type": "text", "text": '{"videos": []}'}]}
    )

    result = await agent._execute_tool("test__list_videos", {"channel": "x"})

    assert result == '{"videos": []}'


def _structured(data: dict, text: str | None = None, *, error: bool = False) -> CallToolResult:
    return CallToolResult.model_validate(
        {
            "structuredContent": data,
            "isError": error,
            "content": [] if text is None else [{"type": "text", "text": text}],
        }
    )


@pytest.mark.parametrize("failure", ["flag", "transport", "collection"])
async def test_retry_failed_read_then_cache_success(tmp_path: Path, failure: str) -> None:
    agent = _agent(tmp_path)
    agent._tool_result_cache = {}
    agent._duplicate_tool_call_count = 0
    agent._recent_tool_calls_for_loop = []
    session = agent.sessions["test"]
    session.call_tool.side_effect = [
        _structured({"reason": "busy"}, error=True) if failure == "flag" else TimeoutError("busy"),
        _mcp_result('{"videos": []}', is_error=False),
    ]
    args = {"__collect_to_report": "videos:jsonl"} if failure == "collection" else {}
    block = SimpleNamespace(type="tool_use", id="toolu_1", name="test__list_videos", input=args)
    first, _ = await agent._execute_tools_concurrently([block])
    assert first[0]["is_error"]
    assert not agent._tool_result_cache
    second, _ = await agent._execute_tools_concurrently([block])
    third, _ = await agent._execute_tools_concurrently([block])
    assert not second[0].get("is_error") and not third[0].get("is_error")
    assert session.call_tool.await_count == 2
    assert agent._duplicate_tool_call_count == 1


@pytest.mark.parametrize("data", [{"case": {"id": 42}}, {}, {"items": []}])
async def test_structured_result_preferred(tmp_path: Path, data: dict) -> None:
    agent = _agent(tmp_path)
    agent.sessions["test"].call_tool.return_value = _structured(data, "human summary")
    assert json.loads(await agent._execute_tool("test__get_case", {})) == data


async def test_structured_only_and_error_details(tmp_path: Path) -> None:
    agent = _agent(tmp_path)
    call = agent.sessions["test"].call_tool
    call.return_value = _structured({"id": 42})
    assert json.loads(await agent._execute_tool("test__get_case", {})) == {"id": 42}
    call.return_value = _structured({"reason": "busy"}, error=True)
    result = await agent._execute_tool("test__get_case", {})
    assert result.startswith("Error:") and "busy" in result and "successfully" not in result
    call.return_value = _structured({"id": 42}, ERROR_TEXT, error=True)
    assert (await agent._execute_tool("test__get_case", {})).endswith(ERROR_TEXT)


async def test_wrapped_json_string_keeps_existing_shape(tmp_path: Path) -> None:
    agent = _agent(tmp_path)
    raw = '{"jobs": []}'
    agent.sessions["test"].call_tool.return_value = _structured({"result": raw}, raw)
    assert await agent._execute_tool("test__list_jobs", {}) == raw


@pytest.mark.parametrize("paginate", [False, True])
async def test_structured_report(tmp_path: Path, paginate: bool) -> None:
    agent = _agent(
        tmp_path, PaginationConfig(default_page_size=1, total_field="total", data_field="videos") if paginate else None
    )
    agent.sessions["test"].call_tool.side_effect = [
        _structured({"total": 2, "videos": [{"id": i}]}, "summary") for i in (1, 2)
    ]
    result = await agent._execute_tool("test__list_videos", {"__collect_to_report": "videos:jsonl"})
    assert not result.startswith("Error")
    rows = [json.loads(line) for line in (tmp_path / "reports/videos.jsonl").read_text().splitlines()]
    assert rows == ([{"id": 1}, {"id": 2}] if paginate else [{"total": 2, "videos": [{"id": 1}]}])


@pytest.mark.parametrize("paginate", [False, True])
async def test_collection_write_error_is_failure(tmp_path: Path, paginate: bool) -> None:
    agent = _agent(tmp_path, PaginationConfig(total_field="total") if paginate else None)
    agent.sessions["test"].call_tool.return_value = _structured({"items": [1]})
    agent.tool_result_router.report_tools._write_report = MagicMock(return_value="Error: cannot save")
    result = await agent._execute_tool("test__list_items", {"__collect_to_report": "items:jsonl"})
    assert result == "Error: cannot save"


async def test_structured_data_redacted_before_filter_and_collection(tmp_path: Path) -> None:
    agent = _agent(tmp_path)
    agent.redactor.redact = MagicMock(side_effect=lambda text: text.replace("secret-test", "masked"))
    agent.sessions["test"].call_tool.return_value = _structured({"case": "secret-test"}, "summary")
    agent.tool_result_router.apply_jq_filter = MagicMock(return_value="masked")
    await agent._execute_tool("test__get_case", {"__jq_filter": ".case"})
    assert json.loads(agent.tool_result_router.apply_jq_filter.call_args.args[0]) == {"case": "masked"}
    await agent._execute_tool("test__get_case", {"__collect_to_report": "cases:jsonl"})
    assert json.loads((tmp_path / "reports/cases.jsonl").read_text()) == {"case": "masked"}
