"""Tests for action tools (agent CRUD for event-schedules.json)"""

import json
import tempfile
from pathlib import Path

import pytest

from ai_assist.action_tools import ActionTools


@pytest.fixture
def temp_json_file():
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir) / "event-schedules.json"


@pytest.fixture
def tools(temp_json_file):
    return ActionTools(schedules_file=temp_json_file)


@pytest.fixture
def seeded_tools(temp_json_file):
    data = {
        "version": "2.0",
        "actions": [
            {"name": "Monitor", "trigger": {"type": "interval", "every": "5m"}, "prompt": "Check stuff"},
            {"name": "Alert", "trigger": {"type": "mqtt", "topic": "alerts/#"}, "prompt": "Handle alert"},
        ],
    }
    temp_json_file.write_text(json.dumps(data))
    return ActionTools(schedules_file=temp_json_file)


class TestCreateAction:
    @pytest.mark.asyncio
    async def test_create_interval_action(self, tools, temp_json_file):
        result = await tools.execute_tool(
            "internal__create_action",
            {"name": "DCI Check", "trigger": {"type": "interval", "every": "10m"}, "prompt": "Check DCI"},
        )
        assert "Created" in result
        data = json.loads(temp_json_file.read_text())
        assert len(data["actions"]) == 1
        assert data["actions"][0]["name"] == "DCI Check"

    @pytest.mark.asyncio
    async def test_create_mqtt_action(self, tools):
        tools.schedules_file.write_text(json.dumps({"event_sources": {"mqtt": {"broker": "localhost"}}, "actions": []}))
        result = await tools.execute_tool(
            "internal__create_action",
            {"name": "Alert Handler", "trigger": {"type": "mqtt", "topic": "alerts/#"}, "prompt": "Handle alert"},
        )
        assert "Created" in result
        assert "mqtt" in result

    @pytest.mark.asyncio
    async def test_create_duplicate_name(self, seeded_tools):
        result = await seeded_tools.execute_tool(
            "internal__create_action",
            {"name": "Monitor", "trigger": {"type": "interval", "every": "1h"}, "prompt": "New"},
        )
        assert "already exists" in result

    @pytest.mark.asyncio
    async def test_create_invalid_trigger(self, tools):
        result = await tools.execute_tool(
            "internal__create_action",
            {"name": "Bad", "trigger": {"type": "interval"}, "prompt": "Test"},
        )
        assert "Invalid" in result

    @pytest.mark.asyncio
    async def test_create_once_action(self, tools):
        result = await tools.execute_tool(
            "internal__create_action",
            {
                "name": "Reminder",
                "trigger": {"type": "once", "at": "2099-05-07T14:00:00"},
                "prompt": "Check deploy",
                "notify": True,
            },
        )
        assert "Created" in result


class TestListActions:
    @pytest.mark.asyncio
    async def test_list_all(self, seeded_tools):
        result = await seeded_tools.execute_tool("internal__list_actions", {})
        assert "Monitor" in result
        assert "Alert" in result

    @pytest.mark.asyncio
    async def test_list_filtered(self, seeded_tools):
        result = await seeded_tools.execute_tool("internal__list_actions", {"trigger_type": "mqtt"})
        assert "Alert" in result
        assert "Monitor" not in result

    @pytest.mark.asyncio
    async def test_list_empty(self, tools):
        result = await tools.execute_tool("internal__list_actions", {})
        assert "No actions" in result


class TestUpdateAction:
    @pytest.mark.asyncio
    async def test_update_prompt(self, seeded_tools):
        result = await seeded_tools.execute_tool(
            "internal__update_action",
            {"name": "Monitor", "prompt": "New prompt"},
        )
        assert "Updated" in result

    @pytest.mark.asyncio
    async def test_update_trigger(self, seeded_tools):
        result = await seeded_tools.execute_tool(
            "internal__update_action",
            {"name": "Monitor", "trigger": {"type": "interval", "every": "10m"}},
        )
        assert "Updated" in result

    @pytest.mark.asyncio
    async def test_update_not_found(self, seeded_tools):
        result = await seeded_tools.execute_tool(
            "internal__update_action",
            {"name": "Nonexistent", "prompt": "New"},
        )
        assert "not found" in result

    @pytest.mark.asyncio
    async def test_update_invalid(self, seeded_tools):
        result = await seeded_tools.execute_tool(
            "internal__update_action",
            {"name": "Monitor", "trigger": {"type": "unknown"}},
        )
        assert "Invalid" in result


class TestDeleteAction:
    @pytest.mark.asyncio
    async def test_delete(self, seeded_tools, temp_json_file):
        result = await seeded_tools.execute_tool("internal__delete_action", {"name": "Monitor"})
        assert "Deleted" in result
        data = json.loads(temp_json_file.read_text())
        assert len(data["actions"]) == 1

    @pytest.mark.asyncio
    async def test_delete_not_found(self, seeded_tools):
        result = await seeded_tools.execute_tool("internal__delete_action", {"name": "Ghost"})
        assert "not found" in result


class TestEnableAction:
    @pytest.mark.asyncio
    async def test_disable(self, seeded_tools):
        result = await seeded_tools.execute_tool("internal__enable_action", {"name": "Monitor", "enabled": False})
        assert "disabled" in result

    @pytest.mark.asyncio
    async def test_enable(self, seeded_tools):
        result = await seeded_tools.execute_tool("internal__enable_action", {"name": "Monitor", "enabled": True})
        assert "enabled" in result

    @pytest.mark.asyncio
    async def test_enable_not_found(self, seeded_tools):
        result = await seeded_tools.execute_tool("internal__enable_action", {"name": "Ghost", "enabled": True})
        assert "not found" in result


class TestGetActionStatus:
    @pytest.mark.asyncio
    async def test_status(self, seeded_tools):
        result = await seeded_tools.execute_tool("internal__get_action_status", {"name": "Monitor"})
        assert "Monitor" in result
        assert "interval" in result

    @pytest.mark.asyncio
    async def test_status_not_found(self, seeded_tools):
        result = await seeded_tools.execute_tool("internal__get_action_status", {"name": "Ghost"})
        assert "not found" in result


@pytest.mark.parametrize("operation", ["create", "update"])
@pytest.mark.parametrize(
    "invalid",
    [
        {"time_zone": "UTC"},
        {"status": "completed"},
        {"prompt": "  "},
        {"enabled": "false"},
        {"notify": True, "notification_channels": ["unknown"]},
        {"conditions": [{"if": "count > 1", "thenn": {}}]},
        {"max_turns": 0},
        {"conditions": [{"if": "count > 1", "then": {"action": "notify", "mesage": "bad"}}]},
        {"trigger": {"type": "interval_range", "between": "09:00", "and": "15:00", "every": "99999999999999999999h"}},
        {"prompt_arguments": {"unused": "x"}},
        {"trigger": {"type": "schedule", "at": "25:00", "days": "daily"}},
        {"trigger": {"type": "schedule", "at": "12:15", "days": "daily", "timezone": "Missing/Zone"}},
        {"trigger": {"type": "schedule", "at": "12:15", "days": "daily", "tz": "UTC"}},
        {"trigger": {"type": "once", "at": "2099-02-30T09:00"}},
        {"trigger": {"type": "once", "at": "2099-02-01"}},
        {"trigger": {"type": "once", "at": "2000-01-01T09:00"}},
        {"trigger": {"type": "once", "at": "2099-01-01T09:00Z"}},
        {"trigger": {"type": "interval", "every": "2h garbage"}},
        {"trigger": {"type": "interval", "every": 45}},
        {"trigger": {"type": "interval_range", "every": "30m", "between": "18:00", "and": "09:00"}},
        {"trigger": {"type": "interval_range", "every": "30m", "between": "09:00", "and": "18:00", "timezone": "UTC"}},
        {"trigger": {"type": "mqtt", "topic": "alerts", "payload_regex": "["}},
    ],
)
async def test_invalid_writes_are_rejected(seeded_tools: ActionTools, operation: str, invalid: dict) -> None:
    before = seeded_tools.schedules_file.read_bytes()
    args = (
        {"name": "Monitor"}
        if operation == "update"
        else {"name": "New", "trigger": {"type": "interval", "every": "1h"}, "prompt": "test"}
    )
    result = await seeded_tools.execute_tool(f"internal__{operation}_action", {**args, **invalid})
    assert result.startswith("Error:"), result
    assert seeded_tools.schedules_file.read_bytes() == before


async def test_enable_expired_once_and_delete_typo(seeded_tools: ActionTools) -> None:
    path = seeded_tools.schedules_file
    data = json.loads(path.read_text())
    data["actions"][0].update(enabled=False, trigger={"type": "once", "at": "2000-01-01T09:00"})
    path.write_text(json.dumps(data))
    before = path.read_bytes()
    for tool, extra in [("enable", {"enabled": True}), ("delete", {"extra": 1})]:
        result = await seeded_tools.execute_tool(f"internal__{tool}_action", {"name": "Monitor", **extra})
        assert result.startswith("Error:")
        assert path.read_bytes() == before


async def test_schedule_rejects_ignored_fields(tools: ActionTools) -> None:
    from ai_assist.schedule_action_tools import ScheduleActionTools

    for spec in [
        "in 0 hours",
        "in 1 month",
        "17:00 UTC",
        "tomorrow at 13pm",
        "25:99",
        "2099-02-30",
        "next friday 24:00",
        "in 999999999999 days",
        "today at 00:00",
    ]:
        result = await ScheduleActionTools(tools).execute_tool(
            "internal__schedule_action", {"prompt": "test", "time_spec": spec}
        )
        assert result.startswith("Error:"), spec
    result = await ScheduleActionTools(tools).execute_tool(
        "internal__schedule_action", {"prompt": "test", "time_spec": "tomorrow 12:00", "timezone": "UTC"}
    )
    assert result.startswith("Error:") and "timezone" in result
    assert not tools.schedules_file.exists()


async def test_invalid_existing_file_is_not_replaced(tools: ActionTools) -> None:
    tools.schedules_file.write_text("{")
    result = await tools.execute_tool(
        "internal__create_action", {"name": "new", "prompt": "ok", "trigger": {"type": "interval", "every": "1h"}}
    )
    assert result.startswith("Error:")
    assert tools.schedules_file.read_text() == "{"


async def test_missing_awl_and_unknown_mcp_fail(tools: ActionTools, tmp_path: Path) -> None:
    from unittest.mock import AsyncMock

    tools.confirm = AsyncMock(return_value=True)
    tools.known_mcp_servers = {"configured"}
    for prompt in [str(tmp_path / "missing.awl"), "mcp://missing/run"]:
        result = await tools.execute_tool(
            "internal__create_action",
            {"name": "missing", "trigger": {"type": "interval", "every": "1h"}, "prompt": prompt},
        )
        assert result.startswith("Error:") and "missing" in result
    assert not tools.schedules_file.exists()


async def test_schedule_roundtrip_preserves_unrelated_entries(seeded_tools: ActionTools) -> None:
    path = seeded_tools.schedules_file
    data = json.loads(path.read_text())
    data["actions"].append({"name": "legacy", "trigger": {"type": "unknown"}, "enabled": False})
    path.write_text(json.dumps(data))
    trigger = {"type": "schedule", "at": "12:15", "days": "daily", "timezone": "UTC"}
    result = await seeded_tools.execute_tool("internal__update_action", {"name": "Monitor", "trigger": trigger})
    assert result.startswith("Updated")
    updated = json.loads(path.read_text())
    assert updated["actions"][0]["trigger"] == trigger
    assert updated["actions"][1:] == data["actions"][1:]


@pytest.mark.parametrize(
    "trigger",
    [
        {"type": "once", "at": "2099-05-07T14:00:00"},
        {"type": "interval", "every": "5m"},
        {"type": "interval_range", "every": "30m", "between": "09:00", "and": "18:00"},
        {"type": "startup"},
        {"type": "mqtt", "topic": "alerts/#"},
        {"type": "dbus", "interface": "org.example.Test", "signal": "Changed"},
        {"type": "file", "path": "~/incoming"},
        {"type": "mcp", "server": "demo", "event": "update"},
    ],
)
async def test_timezone_rejected_outside_schedule(tools: ActionTools, trigger: dict) -> None:
    args = {"name": "demo", "prompt": "test", "trigger": trigger}
    for request in [{**args, "timezone": "UTC"}, {**args, "trigger": {**trigger, "timezone": "UTC"}}]:
        error = await tools.execute_tool("internal__create_action", request)
        assert error.startswith("Error:") and "timezone" in error
        assert not tools.schedules_file.exists()


async def test_create_then_reject_misspelled_timezone(tools: ActionTools) -> None:
    trigger = {"type": "schedule", "at": "12:15", "days": "daily", "timezone": "UTC"}
    args = {"name": "demo", "prompt": "test", "trigger": trigger}
    result = await tools.execute_tool("internal__create_action", args)
    assert result.startswith("Created")
    path = tools.schedules_file
    before = path.read_bytes()
    for typo in ["tz", "time_zone", "timeZone", "timezonee"]:
        result = await tools.execute_tool(
            "internal__update_action", {"name": "demo", "trigger": {**trigger, typo: "UTC"}}
        )
        assert result.startswith("Error:") and typo in result
        assert path.read_bytes() == before


async def test_event_source_must_exist(tools: ActionTools) -> None:
    result = await tools.execute_tool(
        "internal__create_action",
        {"name": "unreachable", "prompt": "test", "trigger": {"type": "mqtt", "topic": "alerts/#"}},
    )
    assert result.startswith("Error:") and "event_sources" in result
    assert not tools.schedules_file.exists()


async def test_live_server_list(make_replay_agent) -> None:
    agent = await make_replay_agent([])
    tools = agent.action_tools
    tools.schedules_file.write_text(json.dumps({"event_sources": {"mcp": {}}, "actions": []}))
    args = {
        "name": "messages",
        "trigger": {"type": "mcp", "event": "channel.message", "server": "chat"},
        "prompt": "test",
    }
    agent.config.mcp_servers = {}
    error = await tools.execute_tool("internal__create_action", args)
    assert error.startswith("Error:") and "chat" in error
    from ai_assist.config import MCPServerConfig

    agent.config.mcp_servers = {"chat": MCPServerConfig(command="test")}
    assert (await tools.execute_tool("internal__create_action", args)).startswith("Created")
    agent.config.mcp_servers = {}
    assert (await tools.execute_tool("internal__enable_action", {"name": "messages", "enabled": True})).startswith(
        "Error:"
    )
