"""Main entry point for ai-assist"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
from datetime import datetime
from typing import TYPE_CHECKING, Any

from .commands import get_command_suggestion, is_valid_cli_command, is_valid_interactive_command
from .config import EFFORT_SETTINGS, PROVIDERS, EffortSetting, _split_model_effort, get_config, get_config_dir
from .effort import effort_output_config
from .identity import AssistantIdentity, Identity, UserIdentity, get_identity
from .kg_queries import KnowledgeGraphQueries
from .knowledge_graph import KnowledgeGraph
from .mcp_runtime import MCPRuntimeIdentity, MCPServerLease, format_lease_owner
from .prompt_utils import extract_prompt_messages
from .service import SUBCOMMANDS, install_service, remove_service, service_logs, service_status, service_systemctl
from .state import StateManager

if TYPE_CHECKING:
    from .agent import AiAssistAgent

logger = logging.getLogger(__name__)


def _pop_effort_override(argv: list[str]) -> EffortSetting | None:
    """Remove and validate an optional --effort value from argv."""
    if "--effort" not in argv:
        return None
    idx = argv.index("--effort")
    if idx + 1 >= len(argv) or argv[idx + 1].startswith("-"):
        raise ValueError("--effort requires one of: " + ", ".join(EFFORT_SETTINGS))
    value = argv[idx + 1]
    if value not in EFFORT_SETTINGS:
        raise ValueError(f"Invalid --effort value '{value}'. Choose one of: " + ", ".join(EFFORT_SETTINGS))
    del argv[idx : idx + 2]
    return value


def set_terminal_title(title: str):
    """Set the terminal and/or tmux window title."""
    if not sys.stdout.isatty():
        return
    sys.stdout.write(f"\033]0;{title}\007")
    sys.stdout.flush()
    if os.environ.get("TMUX"):
        import subprocess

        subprocess.run(["tmux", "rename-window", title], check=False, capture_output=True)
    if os.environ.get("ZELLIJ"):
        import subprocess

        subprocess.run(["zellij", "action", "rename-tab", title], check=False, capture_output=True)
    if os.environ.get("STY"):
        sys.stdout.write(f"\033k{title}\033\\")
        sys.stdout.flush()


def reset_terminal_title():
    """Restore default terminal/multiplexer title behavior."""
    if not sys.stdout.isatty():
        return
    sys.stdout.write("\033]0;\007")
    sys.stdout.flush()
    if os.environ.get("TMUX"):
        import subprocess

        subprocess.run(["tmux", "set-option", "-w", "automatic-rename", "on"], check=False, capture_output=True)
    if os.environ.get("ZELLIJ"):
        import subprocess

        subprocess.run(["zellij", "action", "rename-tab", ""], check=False, capture_output=True)
    if os.environ.get("STY"):
        sys.stdout.write("\033k\033\\")
        sys.stdout.flush()


async def handle_prompt_command_basic(command: str, agent: AiAssistAgent, conversation_history: list, identity) -> bool:
    """Handle /server/prompt slash commands for basic mode

    Returns True if command was a prompt command (handled or error)
    Returns False if not a prompt command (continue normal processing)
    """
    # Parse /server/prompt pattern
    parts = command.strip("/").split("/")

    if len(parts) != 2:
        return False  # Not a prompt command

    server_name, prompt_name = parts

    # Validate server exists
    if server_name not in agent.sessions:
        print(f"Unknown MCP server: {server_name}")
        print(f"Connected servers: {', '.join(agent.sessions.keys())}")
        return True

    # Validate server has prompts
    if server_name not in agent.available_prompts:
        print(f"Server '{server_name}' has no prompts")
        return True

    # Validate prompt exists
    if prompt_name not in agent.available_prompts[server_name]:
        print(f"Unknown prompt: {prompt_name}")
        prompts = agent.available_prompts[server_name].keys()
        print(f"Available prompts from {server_name}: {', '.join(prompts)}")
        print("\nTip: Use /prompts to see all available prompts")
        return True

    # Get prompt definition to check for arguments
    prompt_def = agent.available_prompts[server_name][prompt_name]

    # Collect arguments if needed
    arguments = None
    if hasattr(prompt_def, "arguments") and prompt_def.arguments:
        print(f"\nPrompt '{prompt_name}' requires arguments:")
        print("Press Enter without a value to cancel\n")

        arguments = {}
        for arg in prompt_def.arguments:
            required_marker = "*" if arg.required else ""

            try:
                value = input(f"{arg.name}{required_marker}> ").strip()

                # If empty and required, cancel
                if not value and arg.required:
                    print(f"\nCancelled: '{arg.name}' is required\n")
                    return True

                # If empty and optional, skip
                if not value:
                    continue

                arguments[arg.name] = value

            except KeyboardInterrupt, EOFError:
                print("\nCancelled\n")
                return True

        print()  # Blank line after input

    # Execute the prompt
    try:
        session = agent.sessions[server_name]
        result = await session.get_prompt(prompt_name, arguments=arguments)

        # Convert prompt messages to conversation messages
        extract_prompt_messages(result, conversation_history)

        # Display prompt loaded
        print(f"\n✓ Loaded prompt: {prompt_name} from {server_name}")
        print(f"  Messages added: {len(result.messages)}\n")

        # Trim messages after MCP prompt injection to prevent context overflow
        # Get adaptive limits from agent based on current context window
        limits = agent.get_truncation_limits()
        MAX_MESSAGE_CHARS = limits["max_message_chars"]
        MAX_TOTAL_MESSAGE_CHARS = limits["max_total_chars"]

        # Truncate large individual messages
        from .message_utils import truncate_large_messages

        truncate_large_messages(conversation_history, MAX_MESSAGE_CHARS)

        # Trim total if needed (character-based limit, scales with context)
        total_chars = sum(len(str(m.get("content", ""))) for m in conversation_history)
        if total_chars > MAX_TOTAL_MESSAGE_CHARS and len(conversation_history) > 2:
            while total_chars > MAX_TOTAL_MESSAGE_CHARS and len(conversation_history) > 2:
                conversation_history.pop(0)
                total_chars = sum(len(str(m.get("content", ""))) for m in conversation_history)
            print(f"[Trimmed messages to fit context window: {total_chars:,} / {MAX_TOTAL_MESSAGE_CHARS:,} chars]\n")

        # Automatically send the loaded prompt to Claude
        print(f"{identity.assistant.nickname}: ", end="", flush=True)

        # Query with the messages that now include the prompt
        response = await agent.query(messages=conversation_history)
        print(response)
        print()

        # Don't add API errors to the history (prevents poisoning the conversation)
        from .message_utils import is_api_error

        if not is_api_error(response):
            conversation_history.append({"role": "assistant", "content": response})

    except Exception as e:
        logger.exception("Error executing prompt: %s", e)
        print("Error executing prompt.")

    return True


def should_use_tui():
    """Auto-detect TUI capability"""
    import sys

    # Check if terminal
    if not sys.stdin.isatty():
        return False

    # Check environment variable
    mode = os.getenv("AI_ASSIST_INTERACTIVE_MODE", "tui").lower()
    if mode == "basic":
        return False

    # Check libraries available
    import importlib.util

    return importlib.util.find_spec("prompt_toolkit") is not None and importlib.util.find_spec("rich") is not None


async def interactive_mode(agent: AiAssistAgent, state_manager: StateManager, use_tui: bool | None = None):
    """Run in interactive mode with TUI or basic fallback"""
    from .awl_executor import allow_session_tmpdir

    allow_session_tmpdir(agent)
    if use_tui is None:
        use_tui = should_use_tui()

    if use_tui:
        try:
            from .tui_interactive import tui_interactive_mode

            await tui_interactive_mode(agent, state_manager)
        except ImportError:
            print("TUI libraries not available, using basic mode")
            print("Install with: pip install 'ai-assist[dev]' prompt-toolkit rich")
            await basic_interactive_mode(agent, state_manager)
    else:
        await basic_interactive_mode(agent, state_manager)


async def basic_interactive_mode(agent: AiAssistAgent, state_manager: StateManager):
    """Original simple interactive mode (fallback)"""
    agent.interactive_mode = True
    identity = get_identity()
    set_terminal_title(identity.assistant.nickname)

    print("\n" + "=" * 60)
    print(f"ai-assist - {identity.get_greeting()}")
    print("=" * 60)
    print("\nType your questions or commands.")
    print("Commands: /status, /history, /clear, /clear-cache, /prompts, /help")
    print("Type /exit or /quit to exit\n")

    conversation_context: list[dict] = []
    messages: list[dict] = []  # For prompt injection

    # Restore previous session context
    saved = state_manager.load_conversation_context("last_interactive_session")
    if saved and saved.get("messages"):
        conversation_context = saved["messages"]
        print(f"Restored {len(conversation_context)} exchange(s) from previous session")

    # Use the agent's renderer for inner execution visibility
    agent.on_inner_execution = agent.renderer.on_inner_execution

    while True:
        try:
            user_input = input("You: ").strip()

            if not user_input:
                continue

            if user_input.lower() in ["/exit", "/quit"]:
                state_manager.save_conversation_context("last_interactive_session", {"messages": conversation_context})
                print("Goodbye!")
                break

            # Handle prompt slash commands: /server/prompt
            if user_input.startswith("/"):
                if await handle_prompt_command_basic(user_input, agent, messages, identity):
                    # Prompt was loaded and sent to Claude, continue to next input
                    continue

            # Handle special commands
            if user_input.lower() == "/prompts":
                if not agent.available_prompts:
                    print("No prompts available from MCP servers\n")
                    continue

                print("\nAvailable MCP Prompts:")
                print("=" * 60)
                for server_name, prompts in agent.available_prompts.items():
                    print(f"\n{server_name}:")
                    for prompt_name, prompt in prompts.items():
                        command = f"/{server_name}/{prompt_name}"
                        description = prompt.description or "(no description)"
                        print(f"  {command:30s} - {description}")
                print()
                continue

            if user_input.lower() == "/status":
                stats = state_manager.get_stats()
                print("\nState Statistics:")
                for key, value in stats.items():
                    print(f"  {key}: {value}")
                print()
                continue

            if user_input.lower() == "/history":
                history = state_manager.get_history("jira_monitor", limit=5)
                print(f"\nRecent Jira checks: {len(history)}")
                for entry in history[-3:]:
                    print(f"  {entry.get('timestamp')}")
                print()
                continue

            if user_input.lower() == "/clear-cache":
                removed = state_manager.cleanup_expired_cache()
                print(f"\nCleared {removed} cache entries\n")
                continue

            if user_input.lower() == "/clear":
                messages.clear()
                conversation_context.clear()
                state_manager.save_conversation_context("last_interactive_session", {"messages": []})
                print("\n✓ Conversation history cleared\n")
                continue

            if user_input.lower() == "/help":
                print("\nai-assist Interactive Mode Help")
                print("=" * 60)
                print("Commands:")
                print("  /status           - Show state statistics")
                print("  /history          - Show recent monitoring history")
                print("  /clear            - Clear conversation history")
                print("  /clear-cache      - Clear expired cache")
                print("  /prompts          - List available MCP prompts")
                print("  /server/prompt    - Load an MCP prompt (e.g., /dci/rca)")
                print("  /exit, /quit      - Exit interactive mode")
                print("  /help             - Show this help")
                print("\nMCP Prompts:")
                print("  Use /prompts to see all available prompts")
                print("  Execute with /server_name/prompt_name")
                print("  If arguments needed, ai-assist will prompt you interactively")
                print("  Required arguments marked with * - press Enter to cancel")
                print()
                continue

            # Validate command before sending to agent
            if not is_valid_interactive_command(user_input):
                print(f"\n{get_command_suggestion(user_input, is_interactive=True)}\n")
                continue

            print(f"\n{identity.assistant.nickname}: ", end="", flush=True)

            # Add user message to messages list
            messages.append({"role": "user", "content": user_input})

            # Trim messages BEFORE query to prevent unbounded growth
            # Get adaptive limits from agent based on current context window
            limits = agent.get_truncation_limits()
            MAX_MESSAGE_CHARS = limits["max_message_chars"]
            MAX_TOTAL_MESSAGE_CHARS = limits["max_total_chars"]

            # Truncate individual messages first
            from .message_utils import truncate_large_messages

            truncate_large_messages(messages, MAX_MESSAGE_CHARS)

            # Then trim total if needed (character-based limit, scales with context)
            total_chars = sum(len(str(m.get("content", ""))) for m in messages)
            while total_chars > MAX_TOTAL_MESSAGE_CHARS and len(messages) > 2:
                messages.pop(0)
                total_chars = sum(len(str(m.get("content", ""))) for m in messages)

            # Query with full message history (including any injected prompts)
            response = await agent.query(messages=messages)
            print(response)
            print()

            # Check if response is an API error
            from .message_utils import is_api_error, is_context_overflow_error

            if is_api_error(response):
                # Don't append error to messages (prevents poisoning conversation)
                # Suggest /clear if context is too large
                if is_context_overflow_error(response):
                    print("💡 Tip: Use /clear to reset conversation history and recover from context overflow\n")
                # Don't track API errors in conversation context
            else:
                # Add assistant response to messages
                messages.append({"role": "assistant", "content": response})

                # Trim again after adding response (character-based limit)
                total_chars = sum(len(str(m.get("content", ""))) for m in messages)
                while total_chars > MAX_TOTAL_MESSAGE_CHARS and len(messages) > 2:
                    messages.pop(0)
                    total_chars = sum(len(str(m.get("content", ""))) for m in messages)

                # Track conversation
                conversation_context.append(
                    {"user": user_input, "assistant": response, "timestamp": str(asyncio.get_event_loop().time())}
                )

        except KeyboardInterrupt, EOFError:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            logger.exception("Error in interactive loop: %s", e)
            print(f"\nError: {e}\n")


async def monitoring_mode(agent: AiAssistAgent, config, state_manager: StateManager, knowledge_graph: KnowledgeGraph):
    """Run in monitoring mode"""
    from .monitors import MonitoringScheduler

    scheduler = MonitoringScheduler(agent, config, state_manager, knowledge_graph)

    try:
        await scheduler.start()
    except KeyboardInterrupt:
        print("\nStopping monitoring...")
        await scheduler.stop()


async def run_awl_script(agent: AiAssistAgent, script_path: str, variables: dict | None = None, verbose: bool = False):
    """Run an AWL workflow script"""
    from .awl_executor import _merge_all_variables, get_missing_variables, load_awl_workflow
    from .awl_executor import run_awl_script as _run_awl
    from .awl_runtime import _compute_input_variables

    try:
        workflow, awl_path = load_awl_workflow(script_path)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        sys.exit(1)

    missing_vars = get_missing_variables(workflow, variables, awl_path)
    if missing_vars:
        required_vars = _compute_input_variables(workflow)
        provided_vars = set(_merge_all_variables(variables, awl_path).keys())
        print(f"Error: Missing required input variables: {sorted(missing_vars)}")
        print(f"\nRequired variables: {sorted(required_vars)}")
        print(f"Provided variables: {sorted(provided_vars)}")
        print(f"\nUsage: ai-assist /run {awl_path.name} {' '.join(f'{v}=<value>' for v in sorted(missing_vars))}")
        sys.exit(1)

    print(f"Running AWL workflow: {awl_path.name}{' (verbose)' if verbose else ''}")
    try:
        # Started by the user from the CLI: the script's commands are trusted
        await _run_awl(script_path, agent, variables=variables, verbose=verbose, authorize_commands=True)
    except RuntimeError as e:
        print(f"\n{e}")
        sys.exit(1)


async def run_query(agent: AiAssistAgent, query: str):
    """Run a single query"""
    from .agent import QueryAPIError

    try:
        response = await agent.query(query, raise_on_api_error=True)
    except QueryAPIError as e:
        print(e)
        sys.exit(1)
    print(response)


def events_publish_command(args: list[str], stdin_text: str) -> int:
    """Handle ``ai-assist /events publish`` — an external producer entrypoint.

    Reads one JSON event from stdin and publishes it to an inbox channel.
    Needs no agent and no model credentials, so a producer sidecar (a container
    sharing only the events directory) can call it directly. ``--root`` selects
    the configuration directory holding the ``events/`` tree, for sidecars that
    do not see the agent's own config directory.
    """
    from pathlib import Path

    usage = "Usage: ai-assist /events publish --channel <name> [--root <dir>] [--coalesce-key <key>] < event.json"
    if not args or args[0] != "publish":
        print(usage)
        return 1
    channel = None
    root = None
    coalesce_key = None
    rest = args[1:]
    i = 0
    while i < len(rest):
        arg = rest[i]
        if arg in ("--channel", "-c") and i + 1 < len(rest):
            channel = rest[i + 1]
        elif arg == "--root" and i + 1 < len(rest):
            root = rest[i + 1]
        elif arg in ("--coalesce-key", "-k") and i + 1 < len(rest):
            coalesce_key = rest[i + 1]
        else:
            print(f"Error: unknown or incomplete argument '{arg}'\n{usage}")
            return 1
        i += 2
    if not channel:
        print(f"Error: --channel is required\n{usage}")
        return 1
    try:
        event = json.loads(stdin_text)
    except ValueError as exc:
        print(f"Error: invalid JSON on stdin: {exc}")
        return 1
    if not isinstance(event, dict):
        print("Error: expected a JSON object on stdin")
        return 1
    from .event_inbox import EventInbox

    queue = EventInbox(Path(root) if root else get_config_dir())
    try:
        uid = queue.publish(channel, event, coalesce_key)
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}")
        return 1
    print(uid)
    return 0


def _doctor_model_checks(agent: AiAssistAgent) -> list[tuple[str, str, str | None]]:
    """Return (label, model, effort) triples for every model the config will use.

    Every (model, effort) comes from the same resolvers the app runs with —
    ``resolve_tier`` for AWL tiers and ``agent._model_for`` for the synthesis and
    compaction roles — so doctor only checks, never reinterprets. Deduplicated by
    (model, effort) so an identical combination is only billed once; labels for
    the same combination are joined.
    """
    from .awl_runtime import resolve_tier

    config = agent.config
    # Default tier (None) plus each configured AWL tier, resolved exactly as runtime.
    checks: list[tuple[str, str, str | None]] = []
    for level in [None, *config.model_tiers]:
        model, effort = resolve_tier(config, level)
        checks.append(("default" if level is None else f"tier:{level}", model, effort))
    # synthesis/compaction run on their resolved model and effort (via _model_for /
    # _effort_for, as the engines do). Only add a distinct row when a dedicated model
    # is set; when unset _model_for returns the default model, already covered above.
    for role in ("synthesis", "compaction"):
        if getattr(config, f"{role}_model"):
            checks.append((role, agent._model_for(role), agent._effort_for(role)))

    from .providers import provider_for

    merged: dict[tuple[str, str, str | None], list[str]] = {}
    for label, model, effort in checks:
        merged.setdefault((provider_for(config, label), model, effort), []).append(label)
    checks = [(", ".join(labels), model, effort) for (_, model, effort), labels in merged.items()]
    if getattr(config, "vision_model", None):
        checks.append(("vision", agent._model_for("vision"), agent._effort_for("vision")))
    return checks


async def run_doctor(agent: AiAssistAgent) -> int:
    """Send a cheap real query to each configured model and report what works.

    Exercises the exact request shape ai-assist uses (including the configured
    effort), so a model that rejects a parameter is caught here instead of at
    runtime. Also probes the jev goal-success service when it is configured.
    Returns the number of checks that failed.
    """
    from .jev_client import jev_configured, jev_decide, noul

    print("\nai-assist doctor — checking configured models")
    print("=" * 50)
    failures = 0
    from .providers import client_for, provider_for

    for labels, model, effort in _doctor_model_checks(agent):
        role = labels.split(", ")[0]
        provider = provider_for(agent.config, role)
        output_config = effort_output_config(effort)
        # Only show an effort when one is actually sent ('no'/unset send nothing).
        suffix = f" (effort={effort})" if output_config else ""
        try:
            content: Any = "ping"
            max_tokens = 16
            if role == "vision":
                from PIL import Image

                from .vision_tools import VISION_MAX_TOKENS, image_block

                max_tokens = VISION_MAX_TOKENS

                content = [
                    {"type": "text", "text": "Name the color in one English word."},
                    image_block(Image.new("RGB", (64, 64), "red")),
                ]
            response = client_for(agent, role).messages.create(
                model=model,
                max_tokens=max_tokens,
                messages=[{"role": "user", "content": content}],
                **output_config,
            )
            if role == "vision" and not any(
                block.type == "text" and block.text.strip().lower().strip(".") == "red" for block in response.content
            ):
                if getattr(response, "stop_reason", None) == "max_tokens":
                    raise ValueError(f"Vision probe reached the {max_tokens}-token limit before answering")
                raise ValueError("Vision probe did not identify the red test image")
            print(f"  ✅ {labels:20s} {model}{suffix} [{provider}]")
        except Exception as e:  # noqa: BLE001 - report every failure, don't abort the sweep
            failures += 1
            message = getattr(e, "message", None) or str(e)
            print(f"  ❌ {labels:20s} {model}{suffix}\n       {message}")

    # jev is a separate service (not the Messages API); probe it with a cheap decision.
    if jev_configured(agent.config):
        label, model = "jev", agent.config.jev_model
        try:
            await jev_decide(agent.config, "ping", {"ping": noul("Is this a reachability check?")})
            print(f"  ✅ {label:20s} {model}")
        except Exception as e:  # noqa: BLE001 - report the failure, don't abort
            failures += 1
            message = getattr(e, "message", None) or str(e)
            print(f"  ❌ {label:20s} {model}\n       {message}")

    # The transform tool's child confinement: informational (it runs with weaker layers without it)
    from . import transform_tools

    confinement = await transform_tools.confinement_status()
    complete = not (confinement.startswith("unavailable") or "not blocked" in confinement)
    print(f"  {'✅' if complete else '⚠️ '} {'transform':20s} {confinement}")

    print("=" * 50)
    print("All checks passed" if not failures else f"{failures} check(s) failed — see above")
    return failures


def kg_stats_command(kg: KnowledgeGraph):
    """Show knowledge graph statistics"""
    stats = kg.get_stats()
    print("\nKnowledge Graph Statistics:")
    print("=" * 50)
    print(f"Database: {stats['db_path']}")
    print(f"Total entities: {stats['total_entities']}")
    print(f"Total relationships: {stats['total_relationships']}")
    print("\nEntities by type:")
    for entity_type, count in stats["entities_by_type"].items():
        print(f"  {entity_type:20s}: {count}")
    print("\nRelationships by type:")
    for rel_type, count in stats["relationships_by_type"].items():
        print(f"  {rel_type:20s}: {count}")
    print()


def kg_asof_command(kg: KnowledgeGraph, time_str: str):
    """Show what ai-assist knew at a specific time"""
    try:
        time = datetime.fromisoformat(time_str)
    except ValueError:
        print(f"Error: Invalid time format '{time_str}'. Use ISO format like '2026-02-04 14:00'")
        return

    queries = KnowledgeGraphQueries(kg)
    results = queries.what_did_we_know_at(time)

    print(f"\nWhat ai-assist knew at {time.isoformat()}:")
    print("=" * 50)
    print(f"Total entities: {len(results)}")
    for entity in results[:20]:  # Limit to 20 for display
        print(f"\n{entity['type']}: {entity['id']}")
        print(f"  Valid from: {entity['valid_from']}")
        print(f"  Known since: {entity['known_since']}")
        print(f"  Data: {json.dumps(entity['data'], indent=2)}")

    if len(results) > 20:
        print(f"\n... and {len(results) - 20} more entities")
    print()


def kg_late_command(kg: KnowledgeGraph, min_delay: int = 30):
    """Show entities discovered late"""
    queries = KnowledgeGraphQueries(kg)
    late = queries.find_late_discoveries(min_delay_minutes=min_delay)

    print(f"\nEntities discovered >{min_delay} minutes after they occurred:")
    print("=" * 50)
    print(f"Total: {len(late)}")
    for entity in late[:20]:
        print(f"\n{entity['type']}: {entity['id']}")
        print(f"  Valid from: {entity['valid_from']}")
        print(f"  Discovered: {entity['discovered_at']}")
        print(f"  Lag: {entity['lag_human']} ({entity['lag_minutes']} minutes)")
        print(f"  Data: {json.dumps(entity['data'], indent=2)}")

    if len(late) > 20:
        print(f"\n... and {len(late) - 20} more entities")
    print()


def kg_changes_command(kg: KnowledgeGraph, hours: int = 1):
    """Show recent changes"""
    queries = KnowledgeGraphQueries(kg)
    changes = queries.what_changed_recently(hours=hours)

    print(f"\nChanges in the last {hours} hour(s):")
    print("=" * 50)
    print(f"New entities: {changes['new_count']}")
    print(f"Corrected beliefs: {changes['corrected_count']}")

    if changes["new_entities"]:
        print("\nNew entities:")
        for entity in changes["new_entities"][:10]:
            print(f"  {entity['type']}: {entity['id']}")
            print(f"    Discovered: {entity['discovered_at']}")

    if changes["corrected_entities"]:
        print("\nCorrected beliefs:")
        for entity in changes["corrected_entities"][:10]:
            print(f"  {entity['type']}: {entity['id']}")
    print()


def kg_show_command(kg: KnowledgeGraph, entity_id: str):
    """Show entity details with context"""
    queries = KnowledgeGraphQueries(kg)

    # Check entity type first
    entity = kg.get_entity(entity_id)
    if not entity:
        print(f"Entity not found: {entity_id}")
        return

    context = queries.get_entity_with_context(entity_id)
    if context is None:
        print(f"Could not load context for entity: {entity_id}")
        return

    print(f"\n{entity.entity_type}: {context['id']}")
    print("=" * 50)
    for key, value in context["data"].items():
        print(f"{key}: {value}")
    print(f"Valid from: {context['valid_from']}")
    if context["valid_to"]:
        print(f"Valid to: {context['valid_to']}")
    print(f"Discovered: {context['discovered_at']}")
    print(f"Discovery lag: {context['discovery_lag']}")

    for rel_type, related_entities in context["related_by_type"].items():
        print(f"\n{rel_type} ({len(related_entities)}):")
        for rel in related_entities:
            label = rel["data"].get("key") or rel["data"].get("name") or rel["entity_id"]
            print(f"  - {label} ({rel['relationship']})")
    print()
    return

    # Fallback to basic entity lookup
    print(f"\nEntity: {entity.id}")
    print("=" * 50)
    print(f"Type: {entity.entity_type}")
    print(f"Valid from: {entity.valid_from.isoformat()}")
    if entity.valid_to:
        print(f"Valid to: {entity.valid_to.isoformat()}")
    print(f"Discovered: {entity.tx_from.isoformat()}")
    print(f"Data: {json.dumps(entity.data, indent=2)}")
    print()


def eval_stats_command():
    """Show evaluation metrics from query traces"""
    from .eval import QueryEvaluator, TraceStore

    store = TraceStore()
    traces = store.read_all()

    if not traces:
        print("\nNo query traces found yet.")
        print("Traces are captured automatically as you use the agent.\n")
        return

    metrics = QueryEvaluator.evaluate_traces(traces)

    print(f"\nEvaluation Metrics ({metrics.total_queries} queries)")
    print("=" * 50)
    print(f"  Avg citation ratio:     {metrics.avg_citation_ratio:.1%}")
    print(f"  Queries with citations: {metrics.queries_with_citations}")
    print(f"  Tool usage rate:        {metrics.tool_usage_rate:.1%}")
    print(f"  Avg tools per query:    {metrics.avg_tools_per_query:.1f}")
    print(f"  Avg turns:              {metrics.avg_turns:.1f}")
    print(f"  Avg total tokens:       {metrics.avg_total_tokens:,}")
    print(f"  Avg duration:           {metrics.avg_duration_seconds:.1f}s")
    print(f"  Total cost:             ${metrics.total_cost_usd:.4f}")
    print(f"  Avg cost per query:     ${metrics.avg_cost_per_query_usd:.4f}")
    print(f"  Avg duplicate calls:    {metrics.avg_duplicate_tool_calls:.1f}")
    print(f"  Queries with duplicates:{metrics.queries_with_duplicates}")
    print()


def cost_command(period: str | None = None):
    """Show token cost summary, optionally filtered by time period."""
    from .eval import compute_cost_summary

    result = compute_cost_summary(period)
    if isinstance(result, str):
        print(f"\n{result}\n")
        return

    print(f"\nCost Summary ({result.label}, {result.query_count} queries)")
    print("=" * 50)
    print(f"  Total cost:            ${result.total_cost:.4f}")
    print(f"  Avg cost/query:        ${result.avg_cost:.4f}")
    print(f"  Cost/day:              ${result.cost_per_day:.4f} ({result.num_days} days)")
    print(f"  Uncached input tokens: {result.total_input_tokens:,}")
    print(f"  Cache write tokens:    {result.total_cache_write_tokens:,}")
    print(f"  Cache read tokens:     {result.total_cache_read_tokens:,}")
    print(f"  Total output tokens:   {result.total_output_tokens:,}")

    if result.cost_by_model:
        print("\n  By model:")
        for model in sorted(result.cost_by_model, key=lambda m: result.cost_by_model[m], reverse=True):
            print(f"    {model}: ${result.cost_by_model[model]:.4f} ({result.queries_by_model[model]} queries)")

    if result.cost_by_script:
        print("\n  By script:")
        for script in sorted(result.cost_by_script, key=lambda s: result.cost_by_script[s], reverse=True):
            print(f"    {script}: ${result.cost_by_script[script]:.4f} ({result.queries_by_script[script]} queries)")
    print()


def identity_show_command():
    """Show current identity configuration"""
    identity = get_identity()

    print("\nCurrent Identity:")
    print("=" * 50)
    print(f"User: {identity.user.name}")
    print(f"Role: {identity.user.role}")
    if identity.user.organization:
        print(f"Organization: {identity.user.organization}")
    if identity.user.timezone:
        print(f"Timezone: {identity.user.timezone}")
    if identity.user.context:
        print("\nUser Context:")
        print(
            f"  {identity.user.context[:200]}..." if len(identity.user.context) > 200 else f"  {identity.user.context}"
        )

    print("\nAssistant:")
    print(f"  Nickname: {identity.assistant.nickname}")
    if identity.assistant.personality:
        print("  Custom Personality: Yes")

    print("\nPreferences:")
    print(f"  Formality: {identity.preferences.formality}")
    print(f"  Verbosity: {identity.preferences.verbosity}")
    print(f"  Emoji Usage: {identity.preferences.emoji_usage}")

    print("\nSystem Prompt Preview:")
    print("-" * 50)
    prompt = identity.get_system_prompt()
    # Truncate if too long for display
    if len(prompt) > 500:
        print(prompt[:500] + "...")
    else:
        print(prompt)
    print()


def identity_init_command():
    """Initialize identity interactively"""
    print("\nInitialize ai-assist Identity")
    print("=" * 50)

    # Gather information
    name = input("Your name: ").strip() or "there"
    role = input("Your role/title [Manager]: ").strip() or "Manager"
    organization = input("Organization (optional): ").strip() or None
    nickname = input("Assistant nickname [Nexus]: ").strip() or "Nexus"

    # Create identity
    identity = Identity(
        user=UserIdentity(name=name, role=role, organization=organization),
        assistant=AssistantIdentity(nickname=nickname),
    )

    # Save
    identity.save_to_file()
    print(f"\n✓ Identity saved to {get_config_dir() / 'identity.yaml'}")
    print(f"\n{identity.get_greeting()}")
    print()


async def main_async():
    """Async main function"""
    if sys.argv[1:2] == ["/events"]:
        # The external producer entrypoint touches no agent state and no
        # config directory — not even for logging setup — so it works in
        # hardened sidecar containers that only share the events directory.
        sys.exit(events_publish_command(sys.argv[2:], sys.stdin.read()))

    # Setup logging early
    from .config import setup_logging

    setup_logging()

    if sys.argv[1:] in (["/chatgpt-login"], ["/chatgpt-logout"], ["/chatgpt-models"]):
        from .providers import subscription

        directory = get_config_dir() / "chatgpt"
        try:
            if sys.argv[1] == "/chatgpt-login":
                await subscription.login(directory)
                print("ChatGPT plan authorized.")
            elif sys.argv[1] == "/chatgpt-models":
                print("\n".join(subscription.models(directory)))
            else:
                subscription.logout(directory)
                print("ChatGPT signed out.")
        except Exception:
            logger.exception("ChatGPT authorization failed")
            sys.exit("ChatGPT authorization failed. Check your network and plan permission.")
        return

    # Rotate old trace and audit entries on startup (best-effort)
    try:
        from .audit import AuditLogger
        from .eval import TraceStore

        TraceStore().cleanup()
        AuditLogger().cleanup()
    except Exception:
        pass

    # Check for --dev flag and enable code watching
    dev_mode = "--dev" in sys.argv
    if dev_mode:
        sys.argv.remove("--dev")
        from pathlib import Path

        from .code_watcher import CodeWatcher

        watcher = CodeWatcher(Path(__file__).parent)
        watcher.start()

    # Check for --model <id> flag to override the configured model
    model_override = None
    if "--model" in sys.argv:
        idx = sys.argv.index("--model")
        if idx + 1 < len(sys.argv):
            model_override = sys.argv[idx + 1]
            del sys.argv[idx : idx + 2]
        else:
            print("Error: --model requires a model id")
            sys.exit(1)

    try:
        effort_override = _pop_effort_override(sys.argv)
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)

    session_override = None
    session_flag_used = "--session" in sys.argv
    if session_flag_used:
        idx = sys.argv.index("--session")
        if idx + 1 >= len(sys.argv) or sys.argv[idx + 1].startswith("-"):
            print("Error: --session requires a session name")
            sys.exit(1)
        session_override = sys.argv[idx + 1]
        del sys.argv[idx : idx + 2]

    config = get_config()
    if "--provider" in sys.argv:
        idx = sys.argv.index("--provider")
        if idx + 1 >= len(sys.argv) or sys.argv[idx + 1] not in PROVIDERS:
            sys.exit("--provider requires anthropic, openai, responses or chatgpt")
        config.provider = PROVIDERS[sys.argv[idx + 1]]
        del sys.argv[idx : idx + 2]
    if model_override:
        model, model_effort = _split_model_effort(model_override)
        config.model = model or model_override
        config.model_default_effort = model_effort
        if not effort_override and not os.getenv("AI_ASSIST_EFFORT") and model_effort:
            config.effort = model_effort
    if effort_override:
        config.effort = effort_override

    # Initialize event-schedules.json (migrate from legacy formats if needed)
    from .action_loader import ActionLoader

    event_schedules_file = get_config_dir() / "event-schedules.json"
    action_loader = ActionLoader(event_schedules_file)
    action_loader.migrate_from_old_format(get_config_dir() / "schedules.json")
    action_loader.ensure_defaults()

    # Parse command - must start with /
    command = sys.argv[1] if len(sys.argv) > 1 else None

    if command and not command.startswith("/"):
        print("Error: Commands must start with /")
        print(f"Did you mean: /{command}?")
        print("\nRun 'ai-assist /help' to see available commands")
        sys.exit(1)

    if command:
        command = command[1:]  # Remove leading /

    # Validate command early - before initializing agent
    if command and not is_valid_cli_command(command):
        print(get_command_suggestion(f"/{command}", is_interactive=False))
        sys.exit(1)

    runtime_mode = command if command in {"monitor", "query", "run"} else "interactive"
    if session_flag_used and runtime_mode != "interactive":
        print("Error: --session is only valid with /interactive (or the default interactive mode)")
        sys.exit(1)
    session_name = (session_override or os.getenv("AI_ASSIST_SESSION_NAME")) if runtime_mode == "interactive" else None

    # Define which commands need the agent
    kg_commands = ["kg-stats", "kg-asof", "kg-late", "kg-changes", "kg-show", "kg-viz"]
    identity_commands = ["identity-show", "identity-init"]
    state_commands = ["status", "clear-cache"]
    eval_commands = ["eval-stats", "cost"]
    service_commands = ["service"]
    sandbox_commands = ["sandbox"]
    no_agent_commands = (
        kg_commands
        + identity_commands
        + state_commands
        + eval_commands
        + service_commands
        + sandbox_commands
        + ["events", "help"]
    )

    needs_agent = command not in no_agent_commands

    if (
        needs_agent
        and config.provider in ("openai", "responses")
        and not (config.openai_api_key or config.openai_base_url)
    ):
        sys.exit("Set OPENAI_API_KEY or OPENAI_BASE_URL")
    if (
        needs_agent
        and config.provider == "anthropic"
        and not config.anthropic_api_key
        and not config.vertex_project_id
        and not config.anthropic_base_url
    ):
        print("\n" + "=" * 60)
        print("ERROR: No LLM credentials configured")
        print("=" * 60)
        print("\nai-assist requires access to an Anthropic-Messages-compatible model.")
        print("\nYou have THREE options:")
        print("\n1. VERTEX AI (Google Cloud) - Recommended for enterprise:")
        print("   • Set environment variables:")
        print("     export ANTHROPIC_VERTEX_PROJECT_ID='your-gcp-project-id'")
        print("     # ANTHROPIC_VERTEX_REGION='us-east5'  # optional, usually not needed")
        print("   • Requires Google Cloud authentication (gcloud auth)")
        print("   • Used by Claude Code and enterprise deployments")
        print("\n2. DIRECT API KEY (Personal/Free tier):")
        print("   • Visit: https://console.anthropic.com/")
        print("   • Create an account and get your API key")
        print("   • Add to .env file: ANTHROPIC_API_KEY=your-key-here")
        print("   • Free tier: $5 credit for new accounts")
        print("\n3. CUSTOM ENDPOINT (OpenRouter / self-hosted vLLM, Ollama, llama.cpp / proxy):")
        print("   • Set environment variables:")
        print("     export ANTHROPIC_BASE_URL='https://openrouter.ai/api'  # or http://localhost:11434")
        print("     export AI_ASSIST_API_KEY='your-key'  # e.g. OpenRouter key, or 'ollama' placeholder")
        print("     export AI_ASSIST_MODEL='anthropic/claude-sonnet-4.6'  # provider-specific model id")
        print("   • For Chat Completions set AI_ASSIST_PROVIDER=openai, OPENAI_API_KEY,")
        print("     AI_ASSIST_MODEL and optionally OPENAI_BASE_URL.")
        print("\nFor more info, see: https://docs.anthropic.com/")
        print("=" * 60 + "\n")
        sys.exit(1)

    state_manager = StateManager()
    knowledge_graph = KnowledgeGraph() if needs_agent or command in kg_commands else None

    # Only initialize agent if needed (with knowledge graph for interactive learning).
    # Import lazily so no-agent commands (help, kg-*, service, etc.) avoid the heavy
    # anthropic/mcp import chain and keep the CLI cold-start fast.
    agent = None
    if needs_agent:
        assert knowledge_graph is not None
        if os.getenv("AI_ASSIST_SANDBOX", "").lower() != "true":
            print("Network egress is unmediated by the sandbox proxy.")
        from .agent import AiAssistAgent

        agent = AiAssistAgent(
            config,
            knowledge_graph=knowledge_graph,
            runtime_identity=MCPRuntimeIdentity(mode=runtime_mode, session_name=session_name),
        )

    from .awl_executor import cleanup_session_tmpdir, init_session_tmpdir

    # Commands that need the agent's LLM client but no MCP server connections.
    # Connecting (and tearing down, especially SSE) is wasteful and noisy for them.
    agent_only_commands = ["doctor"]

    try:
        init_session_tmpdir()

        if agent and command not in agent_only_commands:
            await agent.connect_to_servers()

        # Parse command line arguments
        if command:

            if command == "help":
                print("\nai-assist - AI Assistant for Knowledge Workers")
                print("=" * 60)
                print("\nAvailable commands:")
                print("  /monitor           - Start monitoring DCI and Jira")
                print("  /query '<text>'    - Run a one-time query")
                print("  /run <script.awl> [key=value ...]  - Run an AWL workflow script")
                print("  /interactive [--session NAME] - Interactive mode")
                print("  /status            - Show state statistics")
                print("  /events publish --channel <name> [--root <dir>] [--coalesce-key <key>]")
                print("                     - Publish a JSON event from stdin to an inbox channel")
                print("  /clear-cache       - Clear expired cache")
                print("  /doctor            - Check configured models and jev with cheap queries")
                print("  /identity-show     - Show current identity configuration")
                print("  /identity-init     - Initialize identity interactively")
                print("  /kg-stats          - Show knowledge graph statistics")
                print("  /kg-asof '<time>'  - What ai-assist knew at a specific time")
                print("  /kg-late [min]     - Show late discoveries (default: 30 min)")
                print("  /kg-changes [hrs]  - Show recent changes (default: 1 hour)")
                print("  /kg-show <id>      - Show entity details with context")
                print("  /kg-viz            - Visualize knowledge graph in browser")
                print("  /awl-viz [script]  - Visualize an AWL workflow in browser")
                print("  /eval-stats        - Show evaluation metrics from query traces")
                print("  /cost [period]     - Show token cost summary (e.g. /cost 7d)")
                print("  /sandbox <sub> [name] [args]  - Manage sandboxed instances")
                print("    init, run, stop, list, delete")
                print("  /service <sub> [dir] [rpts]   - Manage systemd user service")
                print("    install, remove, start, stop, restart, enable, disable, status, logs")
                print("\nRun without arguments for interactive mode\n")
                sys.exit(0)

            elif command == "monitor":
                assert agent is not None
                assert knowledge_graph is not None
                await monitoring_mode(agent, config, state_manager, knowledge_graph)
            elif command == "run":
                if len(sys.argv) < 3:
                    print("Usage: ai-assist /run <script.awl> [key=value ...]")
                    sys.exit(1)
                assert agent is not None
                variables = {}
                verbose = False
                for arg in sys.argv[3:]:
                    if arg in ("-v", "--verbose"):
                        verbose = True
                    elif "=" in arg:
                        k, _, v = arg.partition("=")
                        variables[k] = v
                await run_awl_script(agent, sys.argv[2], variables=variables or None, verbose=verbose)
            elif command == "query":
                if len(sys.argv) < 3:
                    print("Usage: ai-assist /query 'your question here'")
                    sys.exit(1)
                query = " ".join(sys.argv[2:])
                assert agent is not None
                await run_query(agent, query)
            elif command == "interactive":
                assert agent is not None
                await interactive_mode(agent, state_manager)
            elif command == "status":
                stats = state_manager.get_stats()
                print("\nai-assist State Statistics:")
                print("=" * 40)
                for key, value in stats.items():
                    print(f"{key:20s}: {value}")
                exclusive_servers = {
                    name: server for name, server in config.mcp_servers.items() if server.scope.exclusive
                }
                if exclusive_servers:
                    print("\nMCP exclusive leases:")
                    lease_dir = get_config_dir() / "state" / "mcp-leases"
                    for name in sorted(exclusive_servers):
                        owner = MCPServerLease.current_owner(lease_dir / f"{name}.json")
                        print(f"{name:20s}: {format_lease_owner(owner) if owner else 'not held'}")
                print()
            elif command == "clear-cache":
                removed = state_manager.cleanup_expired_cache()
                print(f"Cleared {removed} expired cache entries")
            elif command == "doctor":
                assert agent is not None
                sys.exit(1 if await run_doctor(agent) else 0)
            # Identity commands
            elif command == "identity-show":
                identity_show_command()
            elif command == "identity-init":
                identity_init_command()
            # Knowledge graph commands
            elif command == "kg-stats":
                assert knowledge_graph is not None
                kg_stats_command(knowledge_graph)
            elif command == "kg-asof":
                assert knowledge_graph is not None
                if len(sys.argv) < 3:
                    print("Usage: ai-assist /kg-asof '2026-02-04 14:00'")
                    sys.exit(1)
                time_str = sys.argv[2]
                kg_asof_command(knowledge_graph, time_str)
            elif command == "kg-late":
                assert knowledge_graph is not None
                min_delay = int(sys.argv[2]) if len(sys.argv) > 2 else 30
                kg_late_command(knowledge_graph, min_delay)
            elif command == "kg-changes":
                assert knowledge_graph is not None
                hours = int(sys.argv[2]) if len(sys.argv) > 2 else 1
                kg_changes_command(knowledge_graph, hours)
            elif command == "kg-show":
                assert knowledge_graph is not None
                if len(sys.argv) < 3:
                    print("Usage: ai-assist /kg-show <entity-id>")
                    sys.exit(1)
                entity_id = sys.argv[2]
                kg_show_command(knowledge_graph, entity_id)
            elif command == "kg-viz":
                assert knowledge_graph is not None
                from .kg_visualization import open_kg_visualization

                filepath = open_kg_visualization(knowledge_graph)
                print("Knowledge graph visualization opened in browser")
                print(f"File: {filepath}")
            elif command == "awl-viz":
                from pathlib import Path

                from .awl_visualization import discover_awl_scripts, open_awl_visualization

                if len(sys.argv) > 2:
                    filepath = open_awl_visualization(sys.argv[2])
                    print("AWL visualization opened in browser")
                    print(f"File: {filepath}")
                else:
                    scripts = discover_awl_scripts()
                    if not scripts:
                        print("No AWL scripts found.")
                        print("Usage: ai-assist /awl-viz <script.awl>")
                        sys.exit(0)
                    print("Available AWL scripts:")
                    for i, script in enumerate(scripts, 1):
                        try:
                            rel = script.relative_to(Path.cwd())
                        except ValueError:
                            rel = script
                        print(f"  {i}. {rel}")
                    choice = input(f"\nEnter number (1-{len(scripts)}) or 'q' to cancel: ").strip()
                    if choice.lower() in ("q", "quit", ""):
                        sys.exit(0)
                    idx = int(choice) - 1
                    if 0 <= idx < len(scripts):
                        filepath = open_awl_visualization(str(scripts[idx]))
                        print("AWL visualization opened in browser")
                        print(f"File: {filepath}")
                    else:
                        print("Invalid selection")
                        sys.exit(1)
            elif command == "eval-stats":
                eval_stats_command()
            elif command == "cost":
                period = sys.argv[2] if len(sys.argv) > 2 else None
                cost_command(period)
            # Sandbox commands
            elif command == "sandbox":
                from .sandbox import handle_sandbox_command

                await handle_sandbox_command(sys.argv[2:])
            # Service commands
            elif command == "service":
                subcmd = sys.argv[2] if len(sys.argv) > 2 else None
                if subcmd not in SUBCOMMANDS:
                    print("Usage: ai-assist /service <subcommand> [config-dir] [reports-dir]")
                    print(f"Subcommands: {', '.join(sorted(SUBCOMMANDS))}")
                    sys.exit(1)
                config_arg = sys.argv[3] if len(sys.argv) > 3 else None
                if subcmd == "install":
                    install_service(config_arg, sys.argv[4] if len(sys.argv) > 4 else None)
                elif subcmd == "remove":
                    remove_service(config_arg)
                elif subcmd == "status":
                    service_status(config_arg)
                elif subcmd == "logs":
                    if config_arg and config_arg.startswith("-"):
                        service_logs(None, sys.argv[3:])
                    else:
                        service_logs(config_arg, sys.argv[4:])
                else:
                    service_systemctl(subcmd, config_arg)
            # Note: Unknown commands are caught earlier, before agent initialization
        else:
            # Default to interactive mode
            assert agent is not None
            await interactive_mode(agent, state_manager)

    finally:
        cleanup_session_tmpdir()
        if knowledge_graph is not None:
            knowledge_graph.close()
        if agent:
            await agent.close()


def main():
    """Main entry point"""
    import atexit
    import signal

    _saved_terminal_attrs = None
    stdin_fd = None

    if sys.stdin.isatty():
        try:
            import termios

            stdin_fd = sys.stdin.fileno()
            _saved_terminal_attrs = termios.tcgetattr(stdin_fd)
        except ImportError, OSError, Exception:
            pass

    def _restore_terminal():
        if _saved_terminal_attrs is not None and stdin_fd is not None:
            try:
                import termios

                termios.tcsetattr(stdin_fd, termios.TCSADRAIN, _saved_terminal_attrs)
            except Exception:
                pass
        reset_terminal_title()

    atexit.register(_restore_terminal)

    def _signal_handler(signum, frame):
        _restore_terminal()
        signal.signal(signum, signal.SIG_DFL)
        os.kill(os.getpid(), signum)

    for sig in (signal.SIGTERM, signal.SIGHUP):
        try:
            signal.signal(sig, _signal_handler)
        except OSError, ValueError:
            pass

    try:
        asyncio.run(main_async())
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        _restore_terminal()


if __name__ == "__main__":
    main()
