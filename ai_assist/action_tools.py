"""Agent tools for managing actions in event-schedules.json"""

import json
import logging
import re
from collections.abc import Awaitable, Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from .action_loader import ActionLoader
from .action_model import ActionDefinition
from .awl_parser import ParseError
from .config import get_config_dir
from .tool_disclosure import check_arguments

logger = logging.getLogger(__name__)


_CONDITION_FIELDS = {
    "notify": ("message", "level"),
    "log": ("message", "file"),
    "create_google_doc": ("title", "folder"),
}


class ActionTools:
    """Agent tools for CRUD operations on actions"""

    def __init__(
        self,
        schedules_file: Path | None = None,
        known_mcp_servers: set[str] | Callable[[], set[str]] | None = None,
        confirm: Callable[[str], Awaitable[bool]] | None = None,
    ) -> None:
        """
        Args:
            confirm: asks the user to approve an action that runs an AWL script
                (its commands run without further confirmation). Without it,
                such actions are refused.
        """
        if schedules_file is None:
            schedules_file = get_config_dir() / "event-schedules.json"
        self.schedules_file = Path(schedules_file).expanduser()
        self.schedules_file.parent.mkdir(parents=True, exist_ok=True)
        self.known_mcp_servers = known_mcp_servers
        self.confirm = confirm

    async def _confirm_awl_prompt(self, name: str, prompt: str) -> str | None:
        """Return an error unless the user approves an action running an AWL script.

        Covers a prompt that is a script path and one that names scripts: the
        action runs those with their commands authorized (see is_trusted_by_action).
        """
        from .awl_executor import awl_paths_in

        scripts = [prompt] if prompt.endswith(".awl") else awl_paths_in(prompt)
        if not scripts:
            return None
        listed = ", ".join(dict.fromkeys(scripts))
        if self.confirm is None:
            return f"Error: Action '{name}' runs an AWL script and requires user confirmation, which is not available."
        description = (
            f"Schedule action '{name}' running AWL script {listed} "
            "(commands written in the script will run without further confirmation)"
        )
        if not await self.confirm(description):
            return f"Error: Action '{name}' running {listed} was rejected by the user."
        return None

    def get_tool_definitions(self) -> list[dict]:
        tools: list[dict[str, Any]] = [
            {
                "name": "internal__create_action",
                "_readonly": False,
                "description": (
                    "Create an event-driven action with an advanced trigger (file, mcp, interval_range). "
                    "For recurring actions in a specific time zone, use type 'schedule' with at (HH:MM), "
                    "days (daily, weekdays or comma-separated day names) and timezone (UTC or an IANA name). "
                    "For simple daily/hourly recurring monitors, prefer internal__create_monitor. "
                    "For one-time future actions, prefer internal__schedule_action. "
                    "Trigger types: 'file' (path: '~/.ai-assist/watch/*'), 'mcp' (server, event), "
                    "'interval_range' (every: '1h', between: '9:00', and: '18:00')."
                ),
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "description": "Unique action name"},
                        "trigger": {
                            "type": "object",
                            "description": "Trigger configuration with 'type' field",
                        },
                        "prompt": {
                            "type": "string",
                            "description": "Prompt to execute. Formats: 'mcp://server/prompt', path.awl, or natural language.",
                        },
                        "prompt_arguments": {"type": "object", "description": "Arguments for MCP prompts"},
                        "enabled": {"type": "boolean", "description": "Whether action is enabled (default: true)"},
                        "notify": {"type": "boolean", "description": "Send notification on completion"},
                    },
                    "required": ["name", "trigger", "prompt"],
                },
                "_server": "internal",
            },
            {
                "name": "internal__list_actions",
                "_readonly": True,
                "description": "List all configured actions with their triggers and status.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "trigger_type": {
                            "type": "string",
                            "description": "Filter by trigger type (interval, schedule, file, mcp, once, etc.)",
                        },
                    },
                },
                "_server": "internal",
            },
            {
                "name": "internal__update_action",
                "_readonly": False,
                "description": "Update an existing action's properties.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "description": "Name of the action to update"},
                        "trigger": {
                            "type": "object",
                            "description": "New trigger configuration. For schedule, timezone is optional (UTC or IANA name).",
                        },
                        "prompt": {"type": "string", "description": "New prompt"},
                        "prompt_arguments": {"type": "object"},
                        "enabled": {"type": "boolean"},
                        "notify": {"type": "boolean"},
                    },
                    "required": ["name"],
                },
                "_server": "internal",
            },
            {
                "name": "internal__delete_action",
                "_readonly": False,
                "description": "Delete an action by name.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "description": "Name of the action to delete"},
                    },
                    "required": ["name"],
                },
                "_server": "internal",
            },
            {
                "name": "internal__enable_action",
                "_readonly": False,
                "description": "Enable or disable an action.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "description": "Action name"},
                        "enabled": {"type": "boolean", "description": "true to enable, false to disable"},
                    },
                    "required": ["name", "enabled"],
                },
                "_server": "internal",
            },
            {
                "name": "internal__get_action",
                "_readonly": True,
                "description": "Get full details of an action including prompt, trigger, conditions, and notification settings.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "description": "Action name"},
                    },
                    "required": ["name"],
                },
                "_server": "internal",
            },
            {
                "name": "internal__get_action_status",
                "_readonly": True,
                "description": "Get execution history and current state of an action.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "description": "Action name"},
                        "history_limit": {"type": "integer", "description": "Max history entries (default: 5)"},
                    },
                    "required": ["name"],
                },
                "_server": "internal",
            },
        ]

        for tool in tools:
            schema = tool["input_schema"]
            schema["additionalProperties"] = False
            if tool["name"] in {"internal__create_action", "internal__update_action"}:
                schema["properties"].update(
                    {
                        "max_turns": {"type": "integer", "minimum": 1},
                        "reminder": {"type": "boolean"},
                        "notification_channels": {"type": "array", "items": {"enum": ["console", "file", "desktop"]}},
                        "conditions": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "required": ["if", "then"],
                                "additionalProperties": False,
                                "properties": {
                                    "if": {
                                        "type": "string",
                                        "pattern": r"^\s*\w+\s*(?:>=|<=|==|!=|>|<| contains | not_contains )\s*\S+",
                                    },
                                    "then": {
                                        "oneOf": [
                                            {
                                                "type": "object",
                                                "required": ["action"],
                                                "additionalProperties": False,
                                                "properties": {
                                                    "action": {"const": name},
                                                    **{key: {"type": "string"} for key in fields},
                                                },
                                            }
                                            for name, fields in _CONDITION_FIELDS.items()
                                        ]
                                    },
                                },
                            },
                        },
                    }
                )
        return tools

    async def execute_tool(self, tool_name: str, arguments: dict[str, Any]) -> str:
        handlers = {
            "internal__create_action": self._create_action,
            "internal__list_actions": self._list_actions,
            "internal__update_action": self._update_action,
            "internal__delete_action": self._delete_action,
            "internal__enable_action": self._enable_action,
            "internal__get_action": self._get_action,
            "internal__get_action_status": self._get_action_status,
        }
        handler = handlers.get(tool_name)
        if handler is None:
            return f"Unknown tool: {tool_name}"
        schema = next(t["input_schema"] for t in self.get_tool_definitions() if t["name"] == tool_name)
        errors = check_arguments(schema, arguments)
        if errors:
            return "Error: Invalid action arguments: " + ", ".join(errors)
        try:
            return await handler(arguments)
        except (KeyError, ValueError, TypeError, OverflowError, OSError, re.error, ParseError) as exc:
            logger.exception("Action request failed")
            return f"Error: Invalid action or schedule file: {exc}"

    def _validate_execution(self, action: ActionDefinition, data: dict[str, Any]) -> None:
        if action.is_event_based and action.enabled:
            sources = data.get("event_sources")
            if not isinstance(sources, dict) or not isinstance(sources.get(action.trigger_type), dict):
                raise ValueError(f"Missing event_sources.{action.trigger_type} configuration")
        known = self.known_mcp_servers
        if known is not None:
            servers = set()
            if action.trigger_type == "mcp":
                servers.add(action.trigger["server"])
            if not action.reminder and action.is_mcp_prompt:
                servers.add(action.parse_mcp_prompt()[0])
            unknown = servers - (known() if callable(known) else known)
            if unknown:
                raise ValueError(f"Unknown MCP server: {', '.join(sorted(unknown))}")
        if not action.reminder and action.prompt.endswith(".awl"):
            from .awl_executor import get_missing_variables, load_awl_workflow

            workflow, path = load_awl_workflow(action.prompt)
            missing = get_missing_variables(workflow, action.prompt_arguments, path)
            if missing:
                raise ValueError(f"Missing AWL inputs: {', '.join(sorted(missing))}")

    async def _create_action(self, args: dict[str, Any]) -> str:
        action = ActionDefinition.from_dict(args)
        action.validate_for_save()
        if action.trigger_type == "once":
            action.created_by = "agent"
            action.created_at = datetime.now()
            action.status = "pending"
        loader = ActionLoader(self.schedules_file)
        data = loader.load_for_edit()
        if any(a["name"] == action.name for a in data["actions"]):
            return f"Error: Action '{action.name}' already exists. Use update_action to modify it."
        confirm_error = await self._confirm_awl_prompt(action.name, action.prompt)
        if confirm_error:
            return confirm_error
        self._validate_execution(action, data)
        data["actions"].append(action.to_dict())
        loader.save_json(data)
        return f"Created action '{action.name}' with trigger type '{action.trigger_type}'"

    async def _list_actions(self, args: dict[str, Any]) -> str:
        loader = ActionLoader(self.schedules_file)
        actions = loader.load_actions()

        trigger_filter = args.get("trigger_type")
        if trigger_filter:
            actions = [a for a in actions if a.trigger_type == trigger_filter]

        if not actions:
            return "No actions configured."

        lines = []
        for a in actions:
            status = "enabled" if a.enabled else "disabled"
            trigger_info = json.dumps(a.trigger, separators=(",", ":"))
            lines.append(f"- {a.name} [{status}] trigger={trigger_info} prompt={a.prompt[:60]}")

        return "\n".join(lines)

    async def _update_action(self, args: dict[str, Any]) -> str:
        name = args["name"]
        if len(args) == 1:
            return "Error: Invalid update: provide at least one field to change"
        loader = ActionLoader(self.schedules_file)
        data = loader.load_for_edit()
        for existing in data["actions"]:
            if existing["name"] != name:
                continue
            target = ActionDefinition.from_dict({**existing, **args})
            disabling = args == {"name": name, "enabled": False}
            if not disabling:
                target.validate_for_save()
            if target.prompt != existing["prompt"]:
                confirm_error = await self._confirm_awl_prompt(name, target.prompt)
                if confirm_error:
                    return confirm_error
            if not disabling:
                self._validate_execution(target, data)
            existing.update(args)
            loader.save_json(data)
            return f"Updated action '{name}'"
        return f"Error: Action '{name}' not found."

    async def _delete_action(self, args: dict[str, Any]) -> str:
        name = args["name"]
        loader = ActionLoader(self.schedules_file)
        data = loader.load_for_edit()
        kept = [a for a in data["actions"] if a["name"] != name]
        if len(kept) == len(data["actions"]):
            return f"Error: Action '{name}' not found."
        data["actions"] = kept
        loader.save_json(data)
        return f"Deleted action '{name}'"

    async def _enable_action(self, args: dict[str, Any]) -> str:
        result = await self._update_action(args)
        if result.startswith("Error:"):
            return result
        state = "enabled" if args["enabled"] else "disabled"
        return f"Action '{args['name']}' {state}"

    async def _get_action(self, args: dict[str, Any]) -> str:
        name = args["name"]
        loader = ActionLoader(self.schedules_file)
        actions = loader.load_actions()

        for a in actions:
            if a.name == name:
                return json.dumps(a.to_dict(), indent=2)

        return f"Action '{name}' not found."

    async def _get_action_status(self, args: dict[str, Any]) -> str:
        from .action_engine import ActionEngine
        from .state import StateManager

        name = args["name"]
        limit = args.get("history_limit", 5)

        loader = ActionLoader(self.schedules_file)
        actions = loader.load_actions()

        target = None
        for a in actions:
            if a.name == name:
                target = a
                break

        if target is None:
            return f"Action '{name}' not found."

        state_key = ActionEngine._state_key(target)
        state_manager = StateManager()

        state = state_manager.get_monitor_state(state_key)
        history = state_manager.get_history(state_key, limit=limit)

        lines = [f"Action: {name}", f"Trigger: {json.dumps(target.trigger)}", f"Enabled: {target.enabled}"]

        if state.last_check:
            lines.append(f"Last run: {state.last_check.isoformat()}")
            lines.append(f"Last success: {state.last_results.get('last_success', 'unknown')}")

        if history:
            lines.append(f"\nRecent history ({len(history)} entries):")
            for entry in history:
                result = entry.get("result", entry)
                ts = entry.get("timestamp", "?")
                success = result.get("success", "?")
                lines.append(f"  {ts}: success={success}")

        return "\n".join(lines)
