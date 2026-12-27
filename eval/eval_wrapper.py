#!/usr/bin/env python3
"""Eval harness wrapper for ai-assist agent.

Bridges the agent-eval-harness CLI runner interface to ai-assist's agent API.
Reads input.yaml from workspace, runs a query, and writes structured output
(response, tool calls, metrics) to the output directory.
"""

import argparse
import asyncio
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml


async def run(workspace: Path, output_dir: Path, model: str, timeout: int):
    # Isolate from the user's installed agent config
    eval_config_dir = workspace / ".ai-assist"
    eval_config_dir.mkdir(exist_ok=True)
    os.environ["AI_ASSIST_CONFIG_DIR"] = str(eval_config_dir)
    os.environ["AI_ASSIST_REPORTS_DIR"] = str(workspace / "reports")

    # Record/replay mode: "live" (default, real API), "record" (real API +
    # capture cassette), or "replay" (offline, deterministic; no API key).
    mode = os.environ.get("AI_ASSIST_EVAL_MODE", "live").lower()
    if mode == "replay":
        # Replay never calls the API. Force a dummy key so the run is hermetic:
        # a non-empty ANTHROPIC_API_KEY makes config.use_vertex False (config.py
        # line 247), so the plain Anthropic client is selected with an
        # unusable key. Even if the fake-client swap were bypassed, no real API
        # call could succeed (no accidental cost/network). Set before importing
        # config so its .env load (override=False) cannot overwrite it.
        os.environ["ANTHROPIC_API_KEY"] = "replay-dummy"
    cassette_path = Path(
        os.environ.get("AI_ASSIST_EVAL_CASSETTE")
        or (Path(__file__).resolve().parent / "dataset" / "cases" / workspace.name / "cassette.json")
    )

    # Resolve {workspace} placeholders in installed-skills.json cache paths
    skills_file = eval_config_dir / "installed-skills.json"
    if skills_file.exists():
        raw = skills_file.read_text()
        if "{workspace}" in raw:
            skills_file.write_text(raw.replace("{workspace}", str(workspace)))

    from ai_assist.agent import AiAssistAgent
    from ai_assist.config import AiAssistConfig
    from ai_assist.knowledge_graph import KnowledgeGraph
    from ai_assist.testing import FakeAnthropicClient, RecordingClient, load_cassette

    # Read input
    input_file = workspace / "input.yaml"
    if not input_file.exists():
        print(f"ERROR: {input_file} not found", file=sys.stderr)
        sys.exit(1)

    with open(input_file) as f:
        input_data = yaml.safe_load(f)
    prompt = input_data.get("prompt", "")
    if not prompt:
        print("ERROR: input.yaml has no 'prompt' field", file=sys.stderr)
        sys.exit(1)

    # Create temporary KG in workspace for isolation
    kg_path = str(workspace / "knowledge_graph.db")
    kg = KnowledgeGraph(db_path=kg_path)
    entity_ids: dict[str, str] = {}
    for item in input_data.get("knowledge", []):
        entity_ids[item["key"]] = kg.insert_knowledge(
            entity_type=item["entity_type"],
            key=item["key"],
            content=item["content"],
            confidence=item.get("confidence", 1.0),
        )
    for rel in input_data.get("relationships", []):
        properties = {"description": rel["description"]} if rel.get("description") else {}
        kg.insert_relationship(
            rel_type=rel.get("rel_type", "relates_to"),
            source_id=entity_ids[rel["source"]],
            target_id=entity_ids[rel["target"]],
            valid_from=datetime.now(),
            properties=properties,
        )

    # Notifications only reach the agent in interactive mode, and only when recent
    notifications = input_data.get("notifications", [])
    if notifications:
        with open(eval_config_dir / "notifications.jsonl", "w") as f:
            for entry in notifications:
                f.write(json.dumps({**entry, "timestamp": datetime.now().isoformat()}) + "\n")

    # Minimal config: internal tools only, no MCP servers
    case_config = input_data.get("config", {})
    config = AiAssistConfig(
        model=model,
        mcp_servers={},
        allow_skill_script_execution=case_config.get("allow_skill_script_execution", False),
        # Let filesystem tools operate on the workspace, like a real agent run in
        # the user's working directory. Without this they default to /tmp/ai-assist
        # and every read/write/edit of a workspace file is rejected.
        allowed_paths=[str(workspace)],
    )
    agent = AiAssistAgent(config, knowledge_graph=kg)
    agent.interactive_mode = bool(notifications)

    # Register internal tools (connect_to_servers populates available_tools)
    await agent.connect_to_servers()

    # Swap the LLM client for record/replay if requested.
    recorder = None
    if mode == "replay":
        if not cassette_path.exists():
            print(f"ERROR: replay mode but no cassette at {cassette_path}", file=sys.stderr)
            sys.exit(1)
        agent.anthropic = FakeAnthropicClient(load_cassette(cassette_path))
        agent._chat_provider = agent.anthropic

        # Replay must NOT execute tools. In replay the next assistant turn always
        # comes from the cassette, so tool *outputs* are irrelevant; executing
        # real tools (execute_command, write_file, ...) driven by committed
        # cassette data would be a code-execution risk. Record the tool
        # selection (what the judges check) but skip every side effect.
        async def _replay_execute_tool(tool_name, arguments):
            original = tool_name.split("__", 1)[-1]
            agent.last_tool_calls.append(
                {
                    "tool_name": tool_name,
                    "original_tool_name": original,
                    "arguments": dict(arguments),
                    "result": "[replay: tool not executed]",
                    "timestamp": datetime.now(),
                }
            )
            return "[replay: tool not executed]"

        agent._execute_tool = _replay_execute_tool  # type: ignore[method-assign]
    elif mode == "record":
        from ai_assist.providers import client_for

        recorder = RecordingClient(client_for(agent))
        if config.provider == "openai":
            agent._chat_provider = recorder
        else:
            agent.anthropic = recorder

    # Build messages: optional history + current prompt
    history = input_data.get("history", [])
    messages = [{"role": m["role"], "content": m["content"]} for m in history]
    messages.append({"role": "user", "content": prompt})

    # Run query
    start_time = time.time()
    response = await agent.query(messages=messages, max_time_seconds=timeout)

    # Capture trace (must happen before clear_tool_calls)
    trace = agent.capture_trace(prompt, response, start_time)

    # Extract tool calls with full detail. Include the (truncated) result so
    # judges can tell whether a call actually succeeded rather than guessing
    # from the arguments alone.
    def _truncate(value, limit=2000):
        text = str(value)
        return text if len(text) <= limit else text[:limit] + "… [truncated]"

    tool_calls = [
        {
            "name": tc["tool_name"],
            "input": tc["arguments"],
            "meta_params": tc.get("meta_params") or {},
            "result": _truncate(tc.get("result", "")),
        }
        for tc in agent.last_tool_calls
    ]

    # Write outputs
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "response.txt").write_text(response)
    (output_dir / "tool_calls.json").write_text(json.dumps(tool_calls, indent=2, default=str))

    metrics = {
        "token_usage": {
            "input": trace.total_input_tokens,
            "output": trace.total_output_tokens,
        },
        "num_turns": trace.turn_count,
        "model": trace.model,
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics))

    # Persist the captured cassette for later offline replay.
    if recorder is not None:
        recorder.save(cassette_path)

    # Print response to stdout (captured by harness)
    print(response)

    # Clean up KG
    kg.conn.close()


def main():
    parser = argparse.ArgumentParser(description="ai-assist eval wrapper")
    parser.add_argument("--workspace", required=True, help="Workspace directory")
    parser.add_argument("--output-dir", required=True, help="Output directory")
    parser.add_argument("--model", default="claude-sonnet-4-6", help="Model to use")
    parser.add_argument("--timeout", type=int, default=120, help="Timeout in seconds")
    args = parser.parse_args()

    asyncio.run(
        run(
            workspace=Path(args.workspace),
            output_dir=Path(args.output_dir),
            model=args.model,
            timeout=args.timeout,
        )
    )


if __name__ == "__main__":
    main()
