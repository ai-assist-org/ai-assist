import asyncio
import json
from pathlib import Path

import pytest

from ai_assist.event_inbox import EventInbox


@pytest.mark.asyncio
async def test_delivery(tmp_path: Path) -> None:
    queue = EventInbox(tmp_path)
    wait = asyncio.create_task(queue.consume("ci", 2))
    await asyncio.sleep(0.05)
    queue.publish("ci", {"dedupe_key": "a"})
    item = await wait
    assert item
    queue.finish(item["event_id"], True)
    again = await queue.consume("ci", 0)
    assert again and again["event_id"] != item["event_id"]
    queue.finish(again["event_id"])
    queue.publish("ci", {"dedupe_key": "a"})
    assert await queue.consume("ci", 0) is None


@pytest.mark.asyncio
async def test_control(tmp_path: Path) -> None:
    queue = EventInbox(tmp_path, retries=1)
    queue.publish("ci", {})
    queue.publish("ci", {"type": "control", "action": "exit"})
    item = await queue.consume("ci", 0)
    assert item and item["action"] == "exit"
    queue.finish(item["event_id"], False)
    again = await queue.consume("ci", 0)
    assert again and again["action"] == "exit"


@pytest.mark.asyncio
async def test_loop(tmp_path: Path) -> None:
    from contextlib import nullcontext
    from types import SimpleNamespace

    from ai_assist.awl_parser import AWLParser
    from ai_assist.awl_runtime import AWLRuntime
    from ai_assist.events_tools import EventsTools

    queue = EventInbox(tmp_path)
    tools = EventsTools(queue, SimpleNamespace(exempt_enclosing_queries_from_timeout=nullcontext))

    async def dispatch(name: str, args: dict) -> str:
        return await tools.execute_tool(name.removeprefix("internal__"), args)

    queue.publish("ci", {"type": "control", "action": "exit"})
    queue.publish("ci", {"n": 123})
    workflow = AWLParser('@start\n@loop events("ci") as event limit=2\n@end\n@end').parse()
    result = await AWLRuntime(SimpleNamespace(_execute_tool=dispatch)).execute(workflow)
    assert result.return_value == "event_exit"
    assert len(list((queue.directory("ci") / "inbox").glob("*.json"))) == 1
    assert len(list((queue.directory("ci") / "done").glob("*.json"))) == 1


@pytest.mark.asyncio
async def test_competing_consumers(tmp_path: Path) -> None:
    queue = EventInbox(tmp_path)
    base = queue.directory("ci")
    for i in range(200):
        queue.publish("ci", {"i": i})

    def drain() -> list[int]:
        seen = []
        while item := queue.claim(base):
            seen.append(item["i"])
            queue.finish(item["event_id"])
        return seen

    results = await asyncio.gather(*(asyncio.to_thread(drain) for _ in range(4)))
    assert sorted(i for group in results for i in group) == list(range(200))


def test_expiry(tmp_path: Path) -> None:
    import os

    queue = EventInbox(tmp_path, retries=2)
    base = queue.directory("ci")
    queue.publish("ci", {})
    item = queue.claim(base)
    assert item
    os.utime(queue.root / "ci/processing" / item["event_id"].split("/")[1], (0, 0))
    second = queue.claim(base)
    assert second
    with pytest.raises(FileNotFoundError):
        queue.finish(item["event_id"])
    queue.finish(second["event_id"], True)
    assert len(list((base / "dead").iterdir())) == 1
    with pytest.raises(ValueError):
        queue.directory("../")


@pytest.mark.asyncio
async def test_operator(tmp_path: Path) -> None:
    import json

    from ai_assist.events_tools import EventsTools

    tools = EventsTools(EventInbox(tmp_path), None)
    args = {"channel": "ci"}
    await tools.execute_tool("events_publish", dict(args, event={"a": 1}))
    assert json.loads(await tools.execute_tool("events_peek", args)) == [{"a": 1}]
    assert json.loads(await tools.execute_tool("events_purge", dict(args, state="inbox")))["preview"]
    assert json.loads(await tools.execute_tool("events_list", args))["ci"]["inbox"] == 1


@pytest.mark.asyncio
async def test_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import MagicMock

    observer = MagicMock()
    observer.schedule.side_effect = OSError("unavailable")
    monkeypatch.setattr("ai_assist.event_inbox._get_shared_observer", lambda folder: observer)
    queue = EventInbox(tmp_path, interval=0.05)
    pending = asyncio.create_task(queue.consume("ci"))
    await asyncio.sleep(0.02)
    queue.publish("ci", {"i": 1})
    item = await asyncio.wait_for(pending, 2)
    assert item and item["i"] == 1
    assert not list((queue.directory("ci") / "consumers").iterdir())


@pytest.mark.asyncio
async def test_cancel(tmp_path: Path) -> None:
    queue = EventInbox(tmp_path)
    pending = asyncio.create_task(queue.consume("ci"))
    await asyncio.sleep(0.1)
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending
    assert not list((queue.directory("ci") / "consumers").iterdir())


@pytest.mark.asyncio
async def test_agent_loop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from ai_assist.agent import AiAssistAgent
    from ai_assist.awl_parser import AWLParser
    from ai_assist.awl_runtime import AWLRuntime
    from ai_assist.config import AiAssistConfig

    monkeypatch.setenv("AI_ASSIST_CONFIG_DIR", str(tmp_path))
    agent = AiAssistAgent(AiAssistConfig(anthropic_api_key="test"))
    agent._register_builtin_tools(advertise=True)
    agent.plan_mode = True
    args = {"channel": "ci", "event": {"n": 1}}
    assert "plan mode" in await agent._execute_tool("internal__events_publish", args)
    agent.plan_mode = False
    assert agent._is_repeatable_tool("internal__events_publish")
    await agent._execute_tool("internal__events_publish", args)
    workflow = AWLParser('@start\n@loop events("ci") as event limit=1\n@continue processed\n@end\n@end').parse()
    result = await asyncio.wait_for(AWLRuntime(agent).execute(workflow), 3)
    assert result.variables["event"]["n"] == 1
    assert len(list((tmp_path / "events/ci/done").iterdir())) == 1


@pytest.mark.asyncio
async def test_idle_and_recovery(tmp_path: Path) -> None:
    import time

    queue = EventInbox(tmp_path, ttl=0.5)
    base = queue.directory("ci")
    (base / "inbox" / ".tmp-incomplete.json").write_text("{")
    queue.publish("ci", {"type": "control", "action": "exit"})
    abandoned = queue.claim(base)
    assert abandoned
    waiting = asyncio.create_task(queue.consume("ci", 2))
    await asyncio.sleep(0.1)
    start = time.process_time()
    await asyncio.sleep(0.25)
    assert time.process_time() - start < 0.1
    recovered = await asyncio.wait_for(waiting, 1)
    assert recovered and recovered["event_id"] != abandoned["event_id"]
    assert recovered["action"] == "exit"


@pytest.mark.asyncio
async def test_unknown_control_and_purge(tmp_path: Path) -> None:
    from contextlib import nullcontext
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from ai_assist.awl_parser import AWLParser
    from ai_assist.awl_runtime import AWLRuntime
    from ai_assist.events_tools import EventsTools

    queue = EventInbox(tmp_path)
    confirm = AsyncMock(return_value=False)
    agent = SimpleNamespace(
        exempt_enclosing_queries_from_timeout=nullcontext, filesystem_tools=SimpleNamespace(confirm=confirm)
    )
    tools = EventsTools(queue, agent)

    async def dispatch(name: str, args: dict) -> str:
        return await tools.execute_tool(name.removeprefix("internal__"), args)

    agent._execute_tool = dispatch
    queue.publish("ci", {"type": "control", "action": "future"})
    queue.publish("ci", {"n": 1})
    args = {"channel": "ci", "state": "inbox", "confirm": True}
    assert "refused" in await tools.execute_tool("events_purge", args)
    workflow = AWLParser('@start\n@loop events("ci") as event limit=1 max_time=2\n@end\n@end').parse()
    result = await AWLRuntime(agent).execute(workflow)
    assert result.variables["event"]["n"] == 1
    queue.publish("ci", {"type": "control", "action": "exit"})
    queue.publish("ci", {"n": 2})
    confirm.return_value = True
    await tools.execute_tool("events_purge", args)
    assert len(list((queue.directory("ci") / "inbox").iterdir())) == 1


def test_coalesce(tmp_path: Path) -> None:
    queue = EventInbox(tmp_path)
    base = queue.directory("ci")
    queue.publish("ci", {"dedupe_key": "d1"}, coalesce_key="repo#1")
    queue.publish("ci", {"dedupe_key": "d2"}, coalesce_key="repo#1")
    queue.publish("ci", {"dedupe_key": "d3"}, coalesce_key="repo#2")
    pending = [json.loads(p.read_text()) for p in sorted((base / "inbox").glob("*.json"))]
    # latest-wins: the superseded repo#1 event is gone, the others stay
    assert [e["dedupe_key"] for e in pending] == ["d2", "d3"]
    assert [e["coalesce_key"] for e in pending] == ["repo#1", "repo#2"]


def test_coalesce_ignores_processing_and_keyless(tmp_path: Path) -> None:
    queue = EventInbox(tmp_path)
    base = queue.directory("ci")
    queue.publish("ci", {"n": 1}, coalesce_key="repo#1")
    # claim the pending event, then publish a same-keyed successor
    item = queue.claim(base)
    assert item and item["n"] == 1
    queue.publish("ci", {"n": 2}, coalesce_key="repo#1")
    # a plain event without a coalesce key is never removed
    queue.publish("ci", {"n": 3})
    inbox = [json.loads(p.read_text())["n"] for p in sorted((base / "inbox").glob("*.json"))]
    assert inbox == [2, 3]
    assert len(list((base / "processing").glob("*.json"))) == 1
