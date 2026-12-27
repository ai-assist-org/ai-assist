import asyncio
import json
import time
from contextlib import suppress
from typing import Any

from .audit import record_authorization_event
from .event_inbox import EventInbox

_FIELDS = {
    "publish": (
        "Publish a JSON event. With coalesce_key, same-keyed pending events are replaced by this one.",
        "channel event coalesce_key?",
    ),
    "consume": (
        "Claim one event, waiting indefinitely by default. Ack or nack its event_id.",
        "channel timeout_seconds?",
    ),
    "ack": ("Complete a claimed event", "event_id"),
    "nack": ("Retry or reject a claimed event", "event_id retry"),
    "list": ("Inspect queue counts and waiting consumers", "channel?"),
    "peek": ("Preview pending events without claiming", "channel limit?"),
    "purge": ("Preview removal, or request approval with confirm=true", "channel state confirm?"),
}
_TYPES = {
    "event": "object",
    "retry": "boolean",
    "timeout_seconds": "number",
    "limit": "integer",
    "confirm": "boolean",
    "coalesce_key": "string",
}


class EventsTools:
    def __init__(self, queue: EventInbox, agent: Any) -> None:
        self.queue = queue
        self.agent = agent

    def get_tool_definitions(self) -> list[dict]:
        result = []
        for action, (description, fields) in _FIELDS.items():
            names = [field.rstrip("?") for field in fields.split()]
            props: dict[str, Any] = {name: {"type": _TYPES.get(name, "string")} for name in names}
            if "timeout_seconds" in props:
                props["timeout_seconds"] = {"type": ["number", "null"], "minimum": 0}
            if "state" in props:
                props["state"]["enum"] = ["inbox", "dead", "done"]
            result.append(
                {
                    "name": "internal__events_" + action,
                    "description": description,
                    "_server": "internal",
                    "_original_name": "events_" + action,
                    "_readonly": action in ("list", "peek"),
                    "input_schema": {
                        "type": "object",
                        "properties": props,
                        "required": [f for f in fields.split() if not f.endswith("?")],
                    },
                }
            )
        return result

    async def execute_tool(self, tool_name: str, arguments: dict[str, Any]) -> str:
        action = tool_name.removeprefix("events_")
        if action == "consume":
            async with self.agent.exempt_enclosing_queries_from_timeout():
                item = await self.queue.consume(arguments["channel"], arguments.get("timeout_seconds"))
            return json.dumps(item) if item else "no events"
        if action == "purge" and arguments.get("confirm") is True:
            prompt = f"Delete {arguments['state']} events in {arguments['channel']}?"
            confirm = self.agent.filesystem_tools.confirm
            if not confirm or not await confirm(prompt):
                record_authorization_event("events-purge", prompt, "refused")
                return "Error: purge refused"
        return json.dumps(await asyncio.to_thread(self._run, action, arguments))

    def _run(self, action: str, args: dict[str, Any]) -> Any:
        queue = self.queue
        if action == "publish":
            kwargs: dict[str, Any] = {}
            if args.get("coalesce_key") is not None:
                kwargs["coalesce_key"] = args["coalesce_key"]
            return {"id": queue.publish(args["channel"], args["event"], **kwargs)}
        if action in ("ack", "nack"):
            queue.finish(args["event_id"], args["retry"] if action == "nack" else None)
            return {"status": "ok"}
        if action == "list":
            channels = (
                [args["channel"]] if args.get("channel") else [p.name for p in queue.root.glob("*") if p.is_dir()]
            )
            result = {}
            for name in channels:
                base = queue.directory(name, create=False)
                counts = {
                    state: len(list((base / state).glob("[0-9]*.json")))
                    for state in ("inbox", "processing", "dead", "done")
                }
                waiting = []
                for path in (base / "consumers").glob("*.json"):
                    with suppress(FileNotFoundError):
                        heartbeat = path.stat().st_mtime
                        pid, started, _ = path.stem.split("-", 2)
                        waiting.append(
                            {
                                "consumer": path.stem,
                                "pid": int(pid),
                                "since": int(started) / 1e9,
                                "heartbeat": heartbeat,
                                "stale": time.time() - heartbeat > 2 * queue.interval,
                            }
                        )
                processing = []
                for path in (base / "processing").glob("*.json"):
                    with suppress(FileNotFoundError):
                        processing.append(
                            {"id": path.stem.split("_")[1], "lease_age": time.time() - path.stat().st_mtime}
                        )
                result[name] = dict(counts, waiting=waiting, claims=processing)
            return result
        base = queue.directory(args["channel"], create=False)
        state = args["state"] if action == "purge" else "inbox"
        if state not in ("inbox", "dead", "done"):
            raise ValueError("Invalid state")
        paths = sorted(p for p in (base / state).glob("[0-9]*.json") if not p.is_symlink())
        if action == "peek":
            return [json.loads(p.read_text()) for p in paths[: args.get("limit", 10)]]
        if action != "purge":
            raise ValueError("Unknown action")
        selected = [p for p in paths if json.loads(p.read_text()).get("type") != "control"]
        if args.get("confirm") is True:
            for path in selected:
                path.unlink(missing_ok=True)
        return {"count": len(selected), "preview": args.get("confirm") is not True}
