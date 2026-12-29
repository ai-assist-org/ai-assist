"""Internal tool for scheduling one-shot future actions"""

import logging
import re
from datetime import datetime, timedelta

from ai_assist.action_tools import ActionTools
from ai_assist.tool_disclosure import check_arguments

logger = logging.getLogger(__name__)


class ScheduleActionTools:
    """internal__schedule_action: a one-time action in event-schedules.json, from a natural time spec"""

    def __init__(self, action_tools: ActionTools):
        self.action_tools = action_tools

    def get_tool_definitions(self) -> list[dict]:
        """Return tool definitions for agent"""
        return [
            {
                "name": "internal__schedule_action",
                "_readonly": False,
                "description": (
                    "Schedule a one-time action to execute at a future time. "
                    "You decide whether the action needs to execute a query or is just a simple reminder. "
                    "Actions execute in the background /monitor process."
                ),
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "prompt": {
                            "type": "string",
                            "description": "The action/query to execute (e.g., 'Check unread Gmail emails' or 'Time to watch TV')",
                        },
                        "time_spec": {
                            "type": "string",
                            "description": (
                                "When to execute the action. Examples: "
                                "'in 2 hours', 'in 30 minutes', 'at 5pm', '5pm', 'at 17:00', "
                                "'today at 5pm', 'tomorrow at 9am', 'next monday 10:00', 'in 1 day'"
                            ),
                        },
                        "description": {
                            "type": "string",
                            "description": "Optional human-readable description of why this is scheduled",
                        },
                        "execute_query": {
                            "type": "boolean",
                            "description": (
                                "Whether to execute the prompt via the agent to get results. "
                                "Set to true for queries that need data (e.g., 'check Gmail', 'search DCI jobs'). "
                                "Set to false for simple reminders (e.g., 'time to watch TV'). "
                                "Default: false (simple reminder)."
                            ),
                        },
                        "notify": {
                            "type": "boolean",
                            "description": ("Whether to send a notification when complete. " "Default: true."),
                        },
                        "create_report": {
                            "type": "boolean",
                            "description": ("Whether to save results to a report file. " "Default: false."),
                        },
                    },
                    "additionalProperties": False,
                    "required": ["prompt", "time_spec"],
                },
            }
        ]

    async def execute_tool(self, tool_name: str, arguments: dict) -> str:
        """Execute schedule action tool"""
        if tool_name == "internal__schedule_action":
            errors = check_arguments(self.get_tool_definitions()[0]["input_schema"], arguments)
            if errors:
                return "Error: Invalid schedule arguments: " + ", ".join(errors)
            return await self.schedule_action(
                prompt=arguments["prompt"],
                time_spec=arguments["time_spec"],
                description=arguments.get("description"),
                execute_query=arguments.get("execute_query", False),
                notify=arguments.get("notify", True),
                create_report=arguments.get("create_report", False),
            )

        return f"Unknown tool: {tool_name}"

    async def schedule_action(
        self,
        prompt: str,
        time_spec: str,
        description: str | None = None,
        execute_query: bool = False,
        notify: bool = True,
        create_report: bool = False,
    ) -> str:
        """Schedule a future action based on agent's decision"""

        if create_report and not execute_query:
            return "Error: create_report requires execute_query=true."
        if not execute_query and not notify:
            return "Error: a reminder requires notify=true."
        # Parse time specification
        scheduled_at = parse_time_spec(time_spec)
        if not scheduled_at:
            return (
                f"Error: Could not parse time specification '{time_spec}'\n\n"
                "Supported formats:\n"
                "  - Relative: 'in 2 hours', 'in 30 minutes', 'in 1 day'\n"
                "  - Today: 'at 5pm', '5pm', 'at 17:00', '17:00', 'today at 5pm'\n"
                "  - Tomorrow: 'tomorrow at 9am', 'tomorrow at 14:30'\n"
                "  - Next week: 'next monday 10:00', 'next friday 14:30'"
            )

        action_prompt = prompt
        if execute_query and create_report:
            action_prompt += "\n\nSave the result as a report with internal__write_report."

        # The time keeps names unique when the same reminder is scheduled again.
        label = (description or prompt)[:100]
        result = await self.action_tools.execute_tool(
            "internal__create_action",
            {
                "name": f"{label} ({scheduled_at.strftime('%Y-%m-%d %H:%M')})",
                "trigger": {"type": "once", "at": scheduled_at.isoformat(timespec="seconds")},
                "prompt": action_prompt,
                "reminder": not execute_query,
                "notify": notify,
                "notification_channels": ["desktop", "file"] if notify else [],
            },
        )
        if not result.startswith("Created action"):
            return result if result.startswith("Error:") else f"Error: {result}"

        # Format response
        time_until = scheduled_at - datetime.now()
        hours = int(time_until.total_seconds() / 3600)
        minutes = int((time_until.total_seconds() % 3600) / 60)

        output_mode = []
        if notify:
            output_mode.append("Desktop notification + file log")
        if create_report:
            output_mode.append("Create report")
        if not output_mode:
            output_mode.append("Silent execution")

        return (
            f"✓ Scheduled action for {scheduled_at.strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"  ({hours}h {minutes}m from now)\n\n"
            f"Action: {prompt}\n"
            f"Output: {', '.join(output_mode)}\n"
            f"(notify={notify}, create_report={create_report} based on intent)\n\n"
            f"The /monitor process will execute this and send notifications.\n"
            f"⚠️  Note: /monitor process must be running for scheduled actions to execute.\n"
            f"   Start it with: ai-assist /monitor"
        )


def parse_time_spec(spec: str) -> datetime | None:
    """Parse natural language time specification into datetime

    Supports:
    - "in X hours/minutes/days"
    - "at 5pm", "at 17:00", "5pm", "17:00"
    - "today at 5pm"
    - "tomorrow at HH:MM"
    - "next monday HH:MM"
    - Relative times
    """
    now = datetime.now()
    spec = spec.lower().strip()
    try:
        relative = re.fullmatch(r"in (\d+)\s*(hours?|minutes?|days?|h|m|d)", spec)
        if relative:
            amount = int(relative[1])
            unit = {"h": "hours", "m": "minutes", "d": "days"}[relative[2][0]]
            return now + timedelta(**{unit: amount}) if amount else None

        match = re.fullmatch(
            r"(?:(today|tomorrow|next (?:monday|tuesday|wednesday|thursday|friday|saturday|sunday))\s+)?"
            r"(?:at\s+)?(\d{1,2})(?::(\d{2}))?\s*(am|pm)?",
            spec,
        )
        if not match:
            return None
        day, hour_text, minute_text, meridiem = match.groups()
        hour = int(hour_text)
        if meridiem:
            if not 1 <= hour <= 12:
                return None
            hour = hour % 12 + (12 if meridiem == "pm" else 0)
        target = now.replace(hour=hour, minute=int(minute_text or 0), second=0, microsecond=0)
        if day and day.startswith("next "):
            weekdays = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
            target += timedelta(days=(weekdays.index(day[5:]) - now.weekday()) % 7 or 7)
        elif day == "tomorrow" or (not day and target <= now):
            target += timedelta(days=1)
        return target
    except ValueError, OverflowError:
        logger.exception("Invalid time specification")
        return None
