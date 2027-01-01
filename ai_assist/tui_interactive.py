"""TUI-enhanced interactive mode for ai-assist"""

import asyncio
import json
import logging
import os
import re
import shlex
import signal
import sys
import threading
from collections.abc import Awaitable, Callable
from concurrent.futures import Future
from datetime import datetime
from pathlib import Path
from typing import Any, cast

from prompt_toolkit import PromptSession
from prompt_toolkit.filters import has_completions
from prompt_toolkit.history import FileHistory
from prompt_toolkit.key_binding import KeyBindings
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .agent import AiAssistAgent
from .background_tasks import in_background_task
from .commands import get_command_suggestion, is_valid_interactive_command
from .config import (
    DEFAULT_EXIT_EXTRACTION_TIMEOUT,
    EFFORT_SETTINGS,
    PROVIDERS,
    EffortSetting,
    _split_model_effort,
    get_config_dir,
)
from .config_watcher import ConfigWatcher
from .context import ConversationMemory, KnowledgeGraphContext
from .escape_watcher import EscapeWatcher
from .file_watchdog import FileWatchdog
from .identity import get_identity
from .knowledge_graph import KnowledgeGraph
from .main import reset_terminal_title, set_terminal_title
from .prompt_utils import extract_prompt_messages
from .providers import client_for
from .skill_performance import SkillPerformanceStore
from .state import StateManager
from .tui import AiAssistCompleter, format_tool_display_name

logger = logging.getLogger(__name__)


async def display_notification(console: Console, notification: dict):
    """Display a notification in the TUI"""
    # Icon based on level
    icons = {
        "info": "ℹ️",
        "success": "✅",
        "warning": "⚠️",
        "error": "❌",
    }
    icon = icons.get(notification.get("level", "info"), "🔔")

    # Color based on level
    colors = {
        "info": "cyan",
        "success": "green",
        "warning": "yellow",
        "error": "red",
    }
    color = colors.get(notification.get("level", "info"), "white")

    panel = Panel(
        f"{notification['message']}\n\n[dim]{notification['timestamp']}[/dim]",
        title=f"{icon} {notification['title']}",
        border_style=color,
    )

    console.print("\n")
    console.print(panel)
    console.print("\n")


# Returned by the prompt when a background task finished while it was idle
WAKE = object()


def wake_idle_prompt(session: Any) -> None:
    """End an idle, empty prompt with WAKE so the agent gets a finished background task's result.

    Never interrupts typing: the result then goes with the next message.
    """
    app = getattr(session, "app", None)
    if app is not None and app.is_running and not session.default_buffer.text:
        app.exit(result=WAKE)


class NotificationWatcher:
    """Watch notification log and display new notifications in TUI"""

    def __init__(self, console: Console):
        self.console = console
        from .config import get_config_dir

        self.notification_log = get_config_dir() / "notifications.jsonl"
        self.watchdog: FileWatchdog | None = None
        self.last_position = 0

        # Initialize last position to end of file
        if self.notification_log.exists():
            with open(self.notification_log) as f:
                f.seek(0, 2)  # Seek to end
                self.last_position = f.tell()

    async def on_file_change(self):
        """Called when notifications.log changes"""
        if not self.notification_log.exists():
            return

        try:
            with open(self.notification_log) as f:
                # Seek to last known position
                f.seek(self.last_position)

                # Read new lines
                new_lines = f.readlines()
                self.last_position = f.tell()

                # Display each new notification
                for line in new_lines:
                    try:
                        notification = json.loads(line.strip())
                        await display_notification(self.console, notification)
                    except json.JSONDecodeError:
                        pass  # Skip malformed lines
        except Exception:
            logger.exception("Error reading notification log")

    async def start(self):
        """Start watching notification log"""
        self.watchdog = FileWatchdog(self.notification_log, self.on_file_change, debounce_seconds=0.1)
        await self.watchdog.start()

    async def stop(self):
        """Stop watching notification log"""
        if self.watchdog:
            await self.watchdog.stop()


async def consume_streaming_response(
    agent: AiAssistAgent,
    renderer: Any,
    console: Console,
    cancel_event: threading.Event,
    prompt: str | None = None,
    messages: list[dict] | None = None,
    *,
    progress_callback: Any = None,
) -> str:
    """Consume an agent streaming response, dispatching chunks to a renderer.

    Returns the full text response.
    """
    full_response = ""
    try:
        async for chunk in agent.query_streaming(
            prompt=prompt,
            messages=messages,
            progress_callback=progress_callback,
            cancel_event=cancel_event,
        ):
            if isinstance(chunk, str):
                renderer.show_text_delta(chunk)
                full_response += chunk
            elif isinstance(chunk, dict):
                if chunk.get("type") == "tool_use":
                    renderer.show_tool_call(chunk["name"], chunk.get("input", {}))
                elif chunk.get("type") == "cancelled":
                    renderer.stop()
                    console.print("\n[yellow]Query cancelled[/yellow]")
                    break
                elif chunk.get("type") == "done":
                    renderer.show_text_done()
                    break
                elif chunk.get("type") == "error":
                    renderer.show_error(chunk.get("message", ""))
                    break
    except Exception as e:
        renderer.show_error(str(e))
    finally:
        renderer.stop()
    return full_response


async def query_with_feedback(
    agent: AiAssistAgent,
    prompt: str,
    console: Console,
    conversation_memory: ConversationMemory | None = None,
    kg_context: KnowledgeGraphContext | None = None,
) -> str:
    """Query the agent with real-time feedback and streaming display

    Args:
        agent: The AiAssistAgent instance
        prompt: User's current question
        console: Rich console for output
        conversation_memory: Optional conversation history for context
        kg_context: Optional knowledge graph context for prompt enrichment

    Returns:
        The assistant's response text
    """
    from ai_assist.output import RichRenderer

    identity = get_identity()

    # Detect @no-kg prefix: skip enrichment (agent handles flag and stripping)
    no_kg = prompt.lstrip().startswith("@no-kg")

    # Enrich prompt with knowledge graph context if available
    context_summary: list[str] = []
    if kg_context and not no_kg:
        prompt, context_summary = kg_context.enrich_prompt(prompt)

    # Create renderer and wire it up
    renderer = RichRenderer(console, assistant_name=identity.assistant.nickname)
    agent.renderer = renderer
    agent.on_inner_execution = renderer.on_inner_execution
    agent._active_live = None  # Renderer manages its own Live

    last_turn = 0

    def progress_callback(status: str, turn: int, max_turns: int, tool_name: str | None):
        nonlocal last_turn
        last_turn = turn
        detail = format_tool_display_name(tool_name or "") if tool_name else ""
        renderer.show_progress(status, detail)

    renderer.start()
    full_response = ""

    try:
        # Show knowledge graph context if any was added
        if context_summary:
            context_text = ", ".join(context_summary)
            console.print(f"[dim]🔍 Knowledge graph context: {context_text}[/dim]")

        # Build messages list with conversation history
        if conversation_memory:
            messages = conversation_memory.to_messages()
            messages.append({"role": "user", "content": prompt})

            from ai_assist.message_utils import truncate_large_messages

            limits = agent.get_truncation_limits()
            truncate_large_messages(messages, limits["max_message_chars"])

            if len(conversation_memory) > 0:
                console.print(f"[dim]💬 Using context from {len(conversation_memory)} previous exchange(s)[/dim]")
        else:
            messages = None

        cancel_event = threading.Event()
        escape_watcher = EscapeWatcher(cancel_event)
        agent._active_escape_watcher = escape_watcher
        with escape_watcher:
            full_response = await consume_streaming_response(
                agent,
                renderer,
                console,
                cancel_event,
                prompt=prompt if messages is None else None,
                messages=messages,
                progress_callback=progress_callback,
            )

    except Exception as e:
        renderer.show_error(str(e))
        renderer.stop()

    finally:
        agent._active_live = None
        agent._active_escape_watcher = None

        # Show KG save feedback if entities were saved
        kg_saved_count = agent.get_last_kg_saved_count()
        if kg_saved_count > 0:
            console.print(
                f"[dim]💾 Saved {kg_saved_count} entit{'y' if kg_saved_count == 1 else 'ies'} to knowledge graph[/dim]"
            )

        # Clear tool calls for next query
        agent.clear_tool_calls()

    return full_response


async def handle_skill_management_command(command: str, agent: AiAssistAgent, console: Console) -> bool:
    """Handle /skill/* management commands

    Returns True if command was handled
    """
    if not command.startswith("/skill/"):
        return False

    parts = command[7:].split(maxsplit=1)  # Remove '/skill/' prefix
    if not parts:
        console.print("[yellow]Usage: /skill/install <source>@<branch> or /skill/uninstall <name>[/yellow]")
        return True

    subcommand = parts[0]

    if subcommand == "install":
        _handle_skill_install(parts, agent, console)
    elif subcommand == "uninstall":
        _handle_skill_uninstall(parts, agent, console)
    elif subcommand == "update":
        _handle_skill_update(parts, agent, console)
    elif subcommand == "list":
        console.print(agent.skills_manager.list_installed())
    elif subcommand == "stats":
        _handle_skill_stats(agent, console)
    elif subcommand == "search":
        _handle_skill_search(parts, agent, console)
    elif subcommand == "add_env":
        _handle_skill_add_env(parts, agent, console)
    elif subcommand == "remove_env":
        _handle_skill_remove_env(parts, agent, console)
    elif subcommand == "list_env":
        _handle_skill_list_env(parts, agent, console)
    else:
        console.print(f"[yellow]Unknown skill command: {subcommand}[/yellow]")
        console.print(
            "Available: /skill/install, /skill/uninstall, /skill/update, /skill/list, /skill/stats, /skill/search, /skill/add_env, /skill/remove_env, /skill/list_env"
        )

    return True


def _handle_skill_stats(agent: AiAssistAgent, console: Console):
    if agent.knowledge_graph is None:
        console.print("[yellow]No knowledge graph available; skill usage is not tracked.[/yellow]")
        return

    stats = SkillPerformanceStore(agent.knowledge_graph).usage_stats()
    if not stats:
        console.print("No skill usage recorded yet.")
        return

    table = Table(title="Skill usage")
    table.add_column("Skill", style="cyan")
    table.add_column("Uses", justify="right")
    table.add_column("Last used")
    for perf in stats:
        last_used = perf.last_used.split("T")[0] if perf.last_used else "-"
        table.add_row(perf.name, str(perf.usage_count), last_used)
    console.print(table)


def _handle_skill_install(parts: list[str], agent: AiAssistAgent, console: Console):
    if len(parts) < 2:
        console.print("[yellow]Usage: /skill/install <source>@<branch>[/yellow]")
        console.print("Examples:")
        console.print("  /skill/install anthropics/skills/skills/pdf@main")
        console.print("  /skill/install /home/user/skills/perso@main")
        console.print("  /skill/install clawhub:skill-slug")
        console.print("  /skill/install clawhub:skill-slug@1.2.3")
        return

    source_spec = parts[1]
    with console.status(f"Installing skill from {source_spec}..."):
        result = agent.skills_manager.install_skill(source_spec)

    if result.startswith("Error"):
        console.print(f"[red]{result}[/red]")
    else:
        console.print(f"[green]{result}[/green]")


def _handle_skill_uninstall(parts: list[str], agent: AiAssistAgent, console: Console):
    if len(parts) < 2:
        console.print("[yellow]Usage: /skill/uninstall <skill-name>[/yellow]")
        return

    skill_name = parts[1]
    result = agent.skills_manager.uninstall_skill(skill_name)

    if result.startswith("Error"):
        console.print(f"[red]{result}[/red]")
    else:
        console.print(f"[green]{result}[/green]")


def _handle_skill_update(parts: list[str], agent: AiAssistAgent, console: Console):
    manager = agent.skills_manager
    if len(parts) >= 2 and parts[1].strip():
        names = [parts[1].strip()]
    else:
        names = [s.name for s in manager.installed_skills]
    if not names:
        console.print("[yellow]No skills installed.[/yellow]")
        return
    for name in names:
        with console.status(f"Updating skill {name}..."):
            result = manager.update_skill(name)
        color = "red" if result.startswith("Error") else "green"
        console.print(f"[{color}]{result}[/{color}]")


def _handle_skill_search(parts: list[str], agent: AiAssistAgent, console: Console):
    if len(parts) < 2:
        console.print("[yellow]Usage: /skill/search <query>[/yellow]")
        return

    query = parts[1]
    loader = agent.skills_manager.skills_loader

    with console.status(f"Searching registries for '{query}'..."):
        clawhub_result = loader.search_clawhub(query)
        skills_sh_result = loader.search_skills_sh(query)

    console.print(clawhub_result)
    console.print("")
    console.print(skills_sh_result)


def _handle_skill_add_env(parts: list[str], agent: AiAssistAgent, console: Console):
    if len(parts) < 2:
        console.print("[yellow]Usage: /skill/add_env <skill-name> <ENV_VAR>[/yellow]")
        console.print("Example: /skill/add_env gog GOOGLE_API_KEY")
        return

    args = parts[1].split()
    if len(args) < 2:
        console.print("[yellow]Usage: /skill/add_env <skill-name> <ENV_VAR>[/yellow]")
        return

    skill_name, env_var = args[0], args[1]
    from ai_assist.script_execution_tools import ScriptExecutionTools

    ScriptExecutionTools.save_skill_env(skill_name, env_var)
    console.print(f"[green]Allowed {env_var} for skill '{skill_name}'[/green]")


def _handle_skill_remove_env(parts: list[str], agent: AiAssistAgent, console: Console):
    if len(parts) < 2:
        console.print("[yellow]Usage: /skill/remove_env <skill-name> <ENV_VAR>[/yellow]")
        return

    args = parts[1].split()
    if len(args) < 2:
        console.print("[yellow]Usage: /skill/remove_env <skill-name> <ENV_VAR>[/yellow]")
        return

    skill_name, env_var = args[0], args[1]
    from ai_assist.script_execution_tools import ScriptExecutionTools

    if ScriptExecutionTools.remove_skill_env(skill_name, env_var):
        console.print(f"[green]Removed {env_var} from skill '{skill_name}'[/green]")
    else:
        console.print(f"[yellow]{env_var} was not configured for skill '{skill_name}'[/yellow]")


def _handle_skill_list_env(parts: list[str], agent: AiAssistAgent, console: Console):
    from ai_assist.script_execution_tools import ScriptExecutionTools

    skill_name = parts[1].strip() if len(parts) >= 2 and parts[1].strip() else None
    config = ScriptExecutionTools.list_skill_env(skill_name)

    if not config or all(not v for v in config.values()):
        console.print("[dim]No environment variables configured for skills[/dim]")
        console.print("[dim]Use /skill/add_env <skill-name> <ENV_VAR> to allow an env var[/dim]")
        return

    for name, env_vars in config.items():
        if env_vars:
            console.print(f"[bold]{name}[/bold]: {', '.join(env_vars)}")


async def handle_plugin_management_command(command: str, agent: AiAssistAgent, console: Console) -> bool:
    """Handle /plugin/* management commands.

    Returns True if the command was handled.
    """
    if not command.startswith("/plugin/"):
        return False

    parts = command[8:].split(maxsplit=1)  # Remove '/plugin/' prefix
    if not parts:
        console.print("[yellow]Usage: /plugin/install <source|name>@<branch> or /plugin/list[/yellow]")
        return True

    subcommand = parts[0]

    if subcommand == "install":
        await _handle_plugin_install(parts, agent, console)
    elif subcommand == "uninstall":
        await _handle_plugin_uninstall(parts, agent, console)
    elif subcommand == "update":
        await _handle_plugin_update(parts, agent, console)
    elif subcommand == "list":
        console.print(agent.plugins_manager.list_installed())
    elif subcommand == "search":
        _handle_plugin_search(parts, agent, console)
    elif subcommand == "marketplace":
        _handle_plugin_marketplace(parts, agent, console)
    else:
        console.print(f"[yellow]Unknown plugin command: {subcommand}[/yellow]")
        console.print(
            "Available: /plugin/install, /plugin/uninstall, /plugin/update, /plugin/list, /plugin/search, /plugin/marketplace"
        )

    return True


async def _handle_plugin_install(parts: list[str], agent: AiAssistAgent, console: Console):
    if len(parts) < 2:
        console.print("[yellow]Usage: /plugin/install <source|name>@<branch>[/yellow]")
        console.print("Examples:")
        console.print("  /plugin/install owner/repo@main")
        console.print("  /plugin/install /path/to/plugin@main")
        console.print("  /plugin/install my-plugin   (by name from a registered marketplace)")
        return

    source_spec = parts[1]
    with console.status(f"Installing plugin from {source_spec}..."):
        message, server_names = agent.plugins_manager.install_plugin(source_spec)

    if message.startswith("Error"):
        console.print(f"[red]{message}[/red]")
        return

    console.print(f"[green]{message}[/green]")
    await _confirm_and_connect_plugin_servers(agent, console, server_names)


# Control characters (except tab/newline) and invisible/bidi characters that can
# overwrite, hide, or visually reorder text in the terminal
_UNSAFE_DISPLAY_CHARS = re.compile("[\x00-\x08\x0b-\x1f\x7f-\x9f\u200b-\u200f\u202a-\u202e\u2060-\u2069\ufeff]")


def _approval_detail_text(detail: str) -> Text:
    """What an approval prompt shows: the complete text, no markup, control chars escaped."""
    visible = _UNSAFE_DISPLAY_CHARS.sub(lambda m: m.group().encode("unicode_escape").decode(), detail)
    return Text.assemble("  ", (visible, "bold"))


async def _review_tool_changes(agent: AiAssistAgent, console: Console, server: str | None):
    """Show changed MCP tool definitions and let the user approve them one by one."""
    from .security import describe_tool_change

    names = [server] if server else list(agent.pending_tool_changes)
    names = [name for name in names if agent.pending_tool_changes.get(name)]
    if not names:
        console.print("[dim]No MCP tool changes to review[/dim]")
        return
    for name in names:
        for change in list(agent.pending_tool_changes[name]):
            tool_name = change["tool"]["name"]
            # Server-provided text: print literally so it cannot hide parts of itself
            console.print(_approval_detail_text(describe_tool_change(change)))
            try:
                answer = await asyncio.to_thread(input, f"Approve {tool_name}? [y/N]: ")
            except EOFError, KeyboardInterrupt:
                answer = "n"
            if answer.strip().lower() in ("y", "yes"):
                agent.approve_tool_changes(name, {tool_name})
                console.print(f"[green]✓ {tool_name} approved[/green]")
            else:
                console.print(f"[dim]{tool_name} stays hidden[/dim]")


async def _confirm_and_connect_plugin_servers(agent: AiAssistAgent, console: Console, server_names: list[str]):
    """Confirm and connect a plugin's bundled MCP servers (they launch processes)."""
    if not server_names:
        return

    console.print(
        f"[yellow]⚠ This plugin bundles {len(server_names)} MCP server(s) that run external processes:[/yellow]"
    )
    for name in server_names:
        cfg = agent.plugins_manager.plugin_mcp_servers.get(name)
        detail = cfg.url or f"{cfg.command} {' '.join(cfg.args)}".strip() if cfg else ""
        console.print(Text.assemble("  ", (name, "bold"), ": "), _approval_detail_text(detail))

    try:
        answer = await asyncio.to_thread(input, "Connect these MCP servers now? [y/N]: ")
    except EOFError, KeyboardInterrupt:
        answer = "n"

    if answer.strip().lower() in ("y", "yes"):
        for name in server_names:
            agent.config.mcp_servers[name] = agent.plugins_manager.plugin_mcp_servers[name]
            console.print(f"[cyan]Connecting {name}...[/cyan]")
            connected = await agent._connect_server(name, agent.config.mcp_servers[name])
            if connected:
                tool_count = len([t for t in agent.available_tools if t.get("_server") == name])
                console.print(f"[green]✓ Connected {name} ({tool_count} tools)[/green]")
            else:
                console.print(f"[yellow]{name} did not initialize within timeout[/yellow]")
    else:
        console.print("[dim]MCP servers not connected. They will start on the next launch.[/dim]")


async def _handle_plugin_uninstall(parts: list[str], agent: AiAssistAgent, console: Console):
    if len(parts) < 2:
        console.print("[yellow]Usage: /plugin/uninstall <plugin-name>[/yellow]")
        return

    plugin_name = parts[1].strip()
    message, server_names = agent.plugins_manager.uninstall_plugin(plugin_name)

    if message.startswith("Error"):
        console.print(f"[red]{message}[/red]")
        return

    for name in server_names:
        agent._disconnect_server(name)
        agent.config.mcp_servers.pop(name, None)

    console.print(f"[green]{message}[/green]")


async def _handle_plugin_update(parts: list[str], agent: AiAssistAgent, console: Console):
    manager = agent.plugins_manager
    if len(parts) >= 2 and parts[1].strip():
        names = [parts[1].strip()]
    else:
        names = [p.name for p in manager.installed_plugins]
    if not names:
        console.print("[yellow]No plugins installed.[/yellow]")
        return

    for name in names:
        with console.status(f"Updating plugin {name}..."):
            message, to_disconnect, to_connect = manager.update_plugin(name)
        color = "red" if message.startswith("Error") else "green"
        console.print(f"[{color}]{message}[/{color}]")
        if message.startswith("Error"):
            continue
        for server in to_disconnect:
            agent._disconnect_server(server)
            agent.config.mcp_servers.pop(server, None)
        await _confirm_and_connect_plugin_servers(agent, console, to_connect)


def _handle_plugin_search(parts: list[str], agent: AiAssistAgent, console: Console):
    if len(parts) < 2:
        console.print("[yellow]Usage: /plugin/search <query>[/yellow]")
        return
    console.print(agent.plugins_manager.search(parts[1]))


def _handle_plugin_marketplace(parts: list[str], agent: AiAssistAgent, console: Console):
    args = parts[1].split(maxsplit=1) if len(parts) > 1 else []
    if not args:
        console.print("[yellow]Usage: /plugin/marketplace <add <repo> | update [name] | list>[/yellow]")
        return

    action = args[0]
    if action == "add":
        if len(args) < 2:
            console.print("[yellow]Usage: /plugin/marketplace add <owner/repo|/path>@<branch> [nickname][/yellow]")
            return
        add_args = args[1].split()
        source = add_args[0]
        nickname = add_args[1] if len(add_args) > 1 else None
        with console.status(f"Adding marketplace {source}..."):
            result = agent.plugins_manager.add_marketplace(source, nickname)
        color = "red" if result.startswith("Error") else "green"
        console.print(f"[{color}]{result}[/{color}]")
    elif action == "update":
        names = [args[1]] if len(args) > 1 else [m.name for m in agent.plugins_manager.marketplaces]
        if not names:
            console.print("[yellow]No marketplaces registered.[/yellow]")
            return
        for name in names:
            with console.status(f"Updating marketplace {name}..."):
                result = agent.plugins_manager.update_marketplace(name)
            color = "red" if result.startswith("Error") else "green"
            console.print(f"[{color}]{result}[/{color}]")
    elif action == "list":
        console.print(agent.plugins_manager.list_marketplaces())
    else:
        console.print(f"[yellow]Unknown marketplace action: {action}[/yellow]")


async def handle_prompt_command(
    command: str, agent: AiAssistAgent, conversation_history: list, console: Console, prompt_session: PromptSession
) -> bool:
    """Handle /server/prompt slash commands

    Returns True if command was a prompt command (handled or error)
    Returns False if not a prompt command (continue normal processing)
    """
    # Parse /server/prompt pattern
    # Must be exactly 2 parts to avoid conflicts with built-in commands
    parts = command.strip("/").split("/")

    if len(parts) != 2:
        return False  # Not a prompt command (could be /status, /help, etc.)

    server_name, prompt_name = parts

    # Validate server exists (connected MCP server)
    if server_name not in agent.sessions:
        console.print(f"[yellow]Unknown MCP server: {server_name}[/yellow]")
        console.print(f"Connected servers: {', '.join(agent.sessions.keys())}")
        return True

    # Validate server has prompts
    if server_name not in agent.available_prompts:
        console.print(f"[yellow]Server '{server_name}' has no prompts[/yellow]")
        return True

    # Validate prompt exists in this server
    if prompt_name not in agent.available_prompts[server_name]:
        console.print(f"[yellow]Unknown prompt: {prompt_name}[/yellow]")
        prompts = agent.available_prompts[server_name].keys()
        console.print(f"Available prompts from {server_name}: {', '.join(prompts)}")
        console.print("\nTip: Use /prompts to see all available prompts")
        return True

    # Get prompt definition to check for arguments
    prompt_def = agent.available_prompts[server_name][prompt_name]

    # Collect arguments if needed
    arguments = None
    if hasattr(prompt_def, "arguments") and prompt_def.arguments:
        console.print(f"\n[cyan]Prompt '{prompt_name}' requires arguments:[/cyan]")
        console.print("[dim]Press Enter without a value to cancel[/dim]\n")

        arguments = {}

        # Create a separate session for argument collection to avoid state pollution
        from prompt_toolkit import PromptSession as ArgPromptSession

        arg_session: Any = ArgPromptSession()

        for arg in prompt_def.arguments:
            # Use plain text for prompt_toolkit (no Rich markup)
            required_marker = "*" if arg.required else ""

            try:
                value = await arg_session.prompt_async(f"{arg.name}{required_marker}> ")
                value = value.strip()

                # If empty and required, cancel
                if not value and arg.required:
                    console.print(f"\n[yellow]Cancelled: '{arg.name}' is required[/yellow]\n")
                    return True

                # If empty and optional, skip
                if not value:
                    continue

                arguments[arg.name] = value

            except KeyboardInterrupt, EOFError:
                console.print("\n[yellow]Cancelled[/yellow]\n")
                return True

        console.print()  # Blank line after input

    # Execute the prompt
    try:
        session = agent.sessions[server_name]
        result = await session.get_prompt(prompt_name, arguments=arguments)

        # Convert prompt messages to conversation messages
        prompt_content = extract_prompt_messages(result, conversation_history)

        # Display prompt content to user
        console.print(
            Panel(
                (
                    f"[green]Injected prompt: {prompt_name}[/green]\n"
                    f"From: {server_name}\n"
                    f"Messages added: {len(result.messages)}\n\n"
                    f"[dim]{prompt_content[0][:200]}...[/dim]"
                    if prompt_content
                    else ""
                ),
                title="Prompt Loaded",
            )
        )

    except Exception as e:
        console.print(f"[red]Error executing prompt: {e}[/red]")

    return True


def substitute_skill_args(body: str, args: str) -> str:
    """Substitute argument placeholders in a skill body.

    - ``$ARGUMENTS`` -> the full raw argument string (verbatim).
    - ``$1``..``$9`` -> positional args parsed with ``shlex`` so quoted segments
      stay grouped (e.g. ``"us east"``). Missing positions become empty strings.
      Falls back to whitespace-split on unbalanced quotes.
    - If the body has no placeholder and args were given, append them.
    """
    try:
        positional = shlex.split(args)
    except ValueError:
        positional = args.split()

    has_placeholder = "$ARGUMENTS" in body or re.search(r"\$[1-9]", body) is not None

    def replace_positional(match: re.Match) -> str:
        idx = int(match.group(0)[1:])
        return positional[idx - 1] if idx - 1 < len(positional) else ""

    result = re.sub(r"\$[1-9]", replace_positional, body)
    result = result.replace("$ARGUMENTS", args)

    if not has_placeholder and args:
        result = f"{result}\n\nArguments: {args}"

    return result


async def handle_skill_invocation(
    user_input: str,
    agent: AiAssistAgent,
    console: Console,
    conversation_memory: ConversationMemory,
    kg_context: KnowledgeGraphContext | None,
) -> bool:
    """Handle ``/<skill-name> [args]`` as a user-invoked Agent Skill.

    Loads the skill's SKILL.md body, substitutes arguments, and runs it through
    the normal query path so it executes and streams like any other turn.

    Returns True if the input matched a user-invocable skill (and was run),
    False otherwise so the caller can fall through to normal handling.
    """
    if not user_input.startswith("/"):
        return False

    parts = user_input[1:].split(maxsplit=1)
    if not parts:
        return False

    name = parts[0]
    args = parts[1] if len(parts) > 1 else ""

    # /server/prompt tokens are handled by handle_prompt_command, not skills
    if "/" in name:
        return False

    loaded = agent.skills_manager.loaded_skills
    skill = loaded.get(name)

    # Bare-name fallback: resolve a unique namespaced plugin skill (plugin:skill)
    if skill is None and ":" not in name:
        matches = [key for key in loaded if key.endswith(f":{name}")]
        if len(matches) == 1:
            name = matches[0]
            skill = loaded[name]
        elif len(matches) > 1:
            console.print(f"[yellow]Ambiguous skill '{name}'. Matching plugins: {', '.join(matches)}[/yellow]")
            return True

    if skill is None or not skill.metadata.user_invocable:
        return False

    # Record the manual invocation (same signal as the model-invoked path).
    # Best-effort: never let logging break running the skill.
    if agent.knowledge_graph is not None:
        try:
            SkillPerformanceStore(agent.knowledge_graph).record_invocation(name)
        except Exception:
            logger.exception("Failed to record skill invocation for %r", name)

    prompt_text = substitute_skill_args(skill.body, args)
    console.print(f"[green]Running skill: {name}[/green]")
    await query_with_feedback(
        agent, prompt_text, console, conversation_memory=conversation_memory, kg_context=kg_context
    )
    return True


async def _save_exit_learnings(
    agent: AiAssistAgent,
    memory: ConversationMemory,
    restored: list[dict[str, str]],
    console: Console,
    timeout: float = DEFAULT_EXIT_EXTRACTION_TIMEOUT,
) -> None:
    exchanges = [
        ex
        for ex in memory.exchanges
        if ex["user"] != "[Conversation summary]" and all(ex is not old for old in restored)
    ]
    if not exchanges or not getattr(agent, "knowledge_graph", None):
        return

    console.print("[dim]Saving learnings from this session... (Ctrl-C to skip)[/dim]")
    try:
        client = client_for(agent, "compaction")
        model = agent._model_for("compaction")
        effort = agent._effort_for("compaction")
        result: Future[list[dict]] = Future()

        def extract() -> None:
            if not result.set_running_or_notify_cancel():
                return
            try:
                _, facts = memory.summarize_and_extract(client, model, exchanges, effort=effort)
                result.set_result(facts)
            except Exception as exc:
                logger.exception("Exit extraction failed")
                result.set_exception(exc)

        # asyncio.run joins default executor threads even after a timeout.
        # Only the pure model request can outlive this wait, never a graph write.
        loop = asyncio.get_running_loop()
        pending = asyncio.wrap_future(result)
        main_thread = threading.current_thread() is threading.main_thread()
        if main_thread:
            previous = signal.signal(signal.SIGINT, lambda *_: loop.call_soon_threadsafe(pending.cancel))
        try:
            threading.Thread(target=extract, daemon=True, name="exit-extraction").start()
            done, _ = await asyncio.wait({pending}, timeout=timeout)
        finally:
            if main_thread:
                signal.signal(signal.SIGINT, previous)
            if not pending.done():
                pending.cancel()

        if not done:
            logger.warning("Exit extraction timed out after %g seconds", timeout)
            console.print("[yellow]Skipped saving new learnings because the model timed out.[/yellow]")
            return
        if pending.cancelled():
            console.print("[yellow]Skipped saving new learnings.[/yellow]")
            return
        facts = pending.result()
        if facts:
            await asyncio.to_thread(agent._save_insights, facts, "exit_extraction")
    except Exception:
        logger.exception("Fact extraction on exit failed")


async def tui_interactive_mode(agent: AiAssistAgent, state_manager: StateManager):
    """Run interactive mode with TUI enhancements"""
    agent.interactive_mode = True
    console = Console()
    identity = get_identity()
    set_terminal_title(identity.assistant.nickname)

    # Save terminal state before prompt_toolkit changes it
    saved_terminal_attrs = None
    try:
        import termios

        saved_terminal_attrs = termios.tcgetattr(sys.stdin.fileno())
    except ImportError, termios.error, OSError:
        pass

    # Setup history file
    history_file = get_config_dir() / "interactive_history.txt"
    history_file.parent.mkdir(parents=True, exist_ok=True)

    # Create key bindings for better UX
    # - Enter submits the input (normal behavior)
    # - Meta-Enter (Alt-Enter) adds a newline for multi-line input
    kb = KeyBindings()

    @kb.add("escape", "enter")  # Esc-Enter adds newline
    @kb.add("c-j")  # Ctrl-J also adds newline (alternative)
    def _(event):
        event.current_buffer.insert_text("\n")

    @kb.add("enter", filter=has_completions)
    def _(event):
        event.current_buffer.complete_state = None

    @kb.add("tab")
    def _(event):
        b = event.current_buffer
        if b.complete_state is not None:
            current = b.complete_state.current_completion
            if current is not None and current.text.endswith("/"):
                b.complete_state = None
                b.start_completion()
            else:
                b.complete_next()
        else:
            b.start_completion()

    session: Any = PromptSession(
        message="You> ",
        multiline=False,  # Enter submits by default
        completer=AiAssistCompleter(agent=agent),
        complete_while_typing=True,
        history=FileHistory(str(history_file)),
        key_bindings=kb,
    )

    # Display welcome banner
    skills_status = (
        f"[dim]🚀 {len(agent.skills_manager.installed_skills)} Agent Skills loaded[/dim]\n"
        if agent.skills_manager.installed_skills
        else "[dim]💡 Install Agent Skills with /skill/install[/dim]\n"
    )

    console.print(
        Panel.fit(
            f"[bold cyan]ai-assist - {identity.get_greeting()}[/bold cyan]\n\n"
            "Type your questions or commands.\n"
            "Commands: [yellow]/status[/yellow], [yellow]/history[/yellow], "
            "[yellow]/clear-cache[/yellow], [yellow]/kg-save[/yellow], [yellow]/prompts[/yellow], "
            "[yellow]/skill/list[/yellow], [yellow]/help[/yellow]\n"
            "Type [yellow]/exit[/yellow] or [yellow]/quit[/yellow] to exit\n\n"
            "[dim]🧠 Auto-learning enabled - Tool results saved to knowledge graph[/dim]\n"
            "[dim]🎯 MCP prompts available - Use /prompts to see them[/dim]\n"
            f"{skills_status}"
            "[dim]Press Enter to submit • Esc-Enter for multi-line • Escape to cancel • Tab for completion[/dim]",
            border_style="cyan",
        )
    )

    # Initialize conversation memory for context-aware responses
    conversation_memory = ConversationMemory(max_exchanges=10)
    conversation_context: list[dict] = []  # For state manager persistence

    # Restore previous session context
    saved = state_manager.load_conversation_context("last_interactive_session")
    if saved and saved.get("messages"):
        conversation_context = saved["messages"]
        conversation_memory.load_exchanges(conversation_context)
        console.print(f"[dim]Restored {len(conversation_memory)} exchange(s) from previous session[/dim]\n")

    restored = list(conversation_memory.exchanges)

    # Enable agent introspection of conversation memory
    agent.set_conversation_memory(conversation_memory)

    def _launch_background_compaction(keep_recent: int = 4):
        """Compact conversation memory off the event loop.

        Summarizes the oldest exchanges and mines them for durable facts in a
        single background LLM call, so the next prompt appears immediately. The
        summarized exchanges are dropped by identity, preserving anything the
        user adds while the call is in flight. Extracted facts are saved to the
        KG as knowledge entities (retrieved automatically on later turns).
        """
        if not (conversation_memory.needs_compaction() and not conversation_memory.is_compacting()):
            return
        old = conversation_memory.exchanges[:-keep_recent]
        if not old:
            return
        old_ids = {id(ex) for ex in old}
        model = agent._model_for("compaction")
        gen = conversation_memory.generation
        conversation_memory.mark_compacting()

        async def _bg():
            try:
                summary, facts = await asyncio.to_thread(
                    conversation_memory.summarize_and_extract,
                    client_for(agent, "compaction"),
                    model,
                    old,
                    effort=agent._effort_for("compaction"),
                )
                # If /clear reset the conversation while we were summarizing,
                # discard the result rather than resurrecting stale exchanges.
                if conversation_memory.generation != gen:
                    return
                if summary:
                    conversation_memory.finish_compaction(old_ids, summary)
                if facts and agent.knowledge_graph:
                    await asyncio.to_thread(agent._save_insights, facts, "compaction_extraction")
            except Exception:
                logger.exception("Background compaction failed")
            finally:
                conversation_memory.clear_compacting()

        asyncio.create_task(_bg())

    def _launch_background_fact_extraction(exchanges: list[dict]):
        """Mine durable facts from exchanges about to be discarded (e.g. on /clear).

        Unlike compaction, this saves facts only — no summary is applied, since
        the conversation is being reset. Runs off the event loop so /clear stays
        instant.
        """
        if not exchanges or not agent.knowledge_graph:
            return
        model = agent._model_for("compaction")

        async def _bg():
            try:
                _summary, facts = await asyncio.to_thread(
                    conversation_memory.summarize_and_extract,
                    client_for(agent, "compaction"),
                    model,
                    exchanges,
                    effort=agent._effort_for("compaction"),
                )
                if facts:
                    await asyncio.to_thread(agent._save_insights, facts, "clear_extraction")
            except Exception:
                logger.exception("Background fact extraction on /clear failed")

        asyncio.create_task(_bg())

    # Initialize knowledge graph context for prompt enrichment
    try:
        kg = KnowledgeGraph()
        kg_context = KnowledgeGraphContext(kg)
    except Exception:
        # If KG fails to load, disable enrichment
        kg_context = KnowledgeGraphContext(None)

    # Start config watching (mcp_servers.yaml, identity.yaml, installed-skills.json)
    config_watcher = ConfigWatcher(agent)
    await config_watcher.start()

    # Start notification watching for cross-process notifications
    notification_watcher = NotificationWatcher(console)
    await notification_watcher.start()

    # Initialize background task manager for in-session background tasks
    from .background_task_tools import BackgroundTaskTools
    from .background_tasks import BackgroundTaskManager

    bg_manager = BackgroundTaskManager(
        agent=agent,
        console=console,
        notifications_file=notification_watcher.notification_log,
    )
    agent.background_task_tools = BackgroundTaskTools(bg_manager)
    # A finished task's result goes to the agent: at once if the prompt is idle
    bg_manager.on_finished = lambda: wake_idle_prompt(session)
    agent.available_tools.extend(agent.background_task_tools.get_tool_definitions())

    from .mcp_channel import MCPChannelRouter

    channel_router = MCPChannelRouter(bg_manager)
    channel_router.start(agent)

    # Inner execution uses the agent's renderer (set by query_with_feedback)
    agent.on_inner_execution = agent.renderer.on_inner_execution

    # Set up security confirmation callbacks for filesystem tools
    _approval_lock = asyncio.Lock()

    async def _prompt_user_approval(message: str, detail: str) -> str:
        """Common approval prompt logic. Returns user's choice string.

        Supports Escape and Ctrl-C to cancel the query.
        Uses a lock to serialize concurrent prompts (e.g. parallel tool calls).
        Time spent waiting here is excluded from the query's timeout budget.
        """
        async with _approval_lock, agent.pause_timeout():
            return await _prompt_user_approval_inner(message, detail)

    async def _prompt_user_approval_inner(message: str, detail: str) -> str:
        live = agent._active_live
        live_was_running = live and live._started
        if live_was_running:
            live.stop()

        # Also stop the renderer's spinner if it's running
        _renderer = getattr(agent, "renderer", None)
        renderer_was_running = _renderer is not None and getattr(_renderer, "_live_running", False)
        if renderer_was_running:
            assert _renderer is not None
            _renderer._live.stop()
            _renderer._live_running = False

        watcher = agent._active_escape_watcher
        watcher_was_running = watcher is not None and watcher._thread is not None
        if watcher_was_running:
            watcher.stop()

        console.print(f"\n[yellow]{message}[/yellow]")
        # Show everything that will run, literally: no truncation, markup, or control chars
        console.print(_approval_detail_text(detail))
        console.print()  # Blank line
        console.file.flush()  # Ensure Rich output is flushed before raw input

        reader_cancelled = threading.Event()

        def _raw_input(prompt_text: str) -> str:
            """Read input with Escape/Ctrl-C support using cbreak mode."""
            try:
                import termios
                import tty
            except ImportError:
                # Fallback to regular input on non-Unix
                return input(prompt_text)

            # Write prompt directly to stdout (not through Rich console)
            sys.stdout.write(prompt_text)
            sys.stdout.flush()

            stdin_fd = sys.stdin.fileno()
            old_attrs = termios.tcgetattr(stdin_fd)
            try:
                tty.setcbreak(stdin_fd)
                buf: list[str] = []
                while True:
                    # Do not block indefinitely in os.read().  The surrounding
                    # query can time out while this runs in a worker thread;
                    # polling lets cancellation restore terminal settings.
                    import select

                    ready, _, _ = select.select([stdin_fd], [], [], 0.1)
                    if reader_cancelled.is_set():
                        raise KeyboardInterrupt
                    if not ready:
                        continue
                    ch = os.read(stdin_fd, 1)
                    if ch == b"\x1b":
                        # Check for escape sequence vs bare Escape
                        ready, _, _ = select.select([stdin_fd], [], [], 0.05)
                        if ready:
                            os.read(stdin_fd, 16)  # Consume escape sequence
                            continue
                        # Bare Escape — cancel
                        sys.stdout.write("\n")
                        sys.stdout.flush()
                        raise KeyboardInterrupt
                    elif ch == b"\x03":  # Ctrl-C
                        sys.stdout.write("\n")
                        sys.stdout.flush()
                        raise KeyboardInterrupt
                    elif ch == b"\x04":  # Ctrl-D
                        sys.stdout.write("\n")
                        sys.stdout.flush()
                        raise EOFError
                    elif ch in (b"\r", b"\n"):  # Enter
                        sys.stdout.write("\n")
                        sys.stdout.flush()
                        return "".join(buf)
                    elif ch in (b"\x7f", b"\x08"):  # Backspace
                        if buf:
                            buf.pop()
                            sys.stdout.write("\b \b")
                            sys.stdout.flush()
                    elif 32 <= ch[0] < 127:  # Printable
                        buf.append(chr(ch[0]))
                        sys.stdout.write(chr(ch[0]))
                        sys.stdout.flush()
            finally:
                termios.tcsetattr(stdin_fd, termios.TCSADRAIN, old_attrs)

        try:
            # Write the prompt choices on a separate line for better visibility
            console.print("[dim]Options: y=yes, N=no (default), a=always allow, Esc=cancel[/dim]")
            console.file.flush()
            answer = await asyncio.to_thread(_raw_input, "Your choice: ")
            choice = answer.strip().lower()
        except EOFError:
            choice = "n"
        except KeyboardInterrupt:
            console.print("[yellow]Cancelled[/yellow]")
            choice = "c"
        except asyncio.CancelledError:
            reader_cancelled.set()
            raise
        finally:
            reader_cancelled.set()

        if watcher_was_running:
            watcher.start()
        if live_was_running:
            live.start()
        if renderer_was_running and _renderer is not None:
            _renderer._restart_spinner()

        return choice

    async def command_confirmation_callback(command: str) -> bool:
        """Prompt user to approve non-allowlisted commands or destructive actions"""
        if in_background_task():  # nobody can answer a background task's question
            logger.info("Security: auto-denied command in background task: %s", command[:200])
            return False
        logger.info("Security prompt: command approval requested: %s", command[:200])
        choice = await _prompt_user_approval("Security: The agent wants to run:", command)
        if choice in ("c", "cancel"):
            logger.info("Security prompt: command cancelled by user: %s", command[:200])
            if agent._cancel_event:
                agent._cancel_event.set()
            return False
        approved = choice in ("y", "yes", "a", "always")
        logger.info("Security prompt: command %s by user: %s", "approved" if approved else "denied", command[:200])
        if choice in ("a", "always"):
            prefix = agent.filesystem_tools.allowlist_entry_for(command)
            if prefix and prefix not in agent.filesystem_tools.allowed_commands:
                agent.filesystem_tools.add_permanent_allowed_command(prefix)
                console.print(f"[green]'{prefix}' permanently added to allowed commands[/green]")
            elif not prefix:
                console.print(
                    "[yellow]Approved this time only: no allowlist entry would permit just this command[/yellow]"
                )
        return approved

    async def path_confirmation_callback(description: str) -> bool:
        """Prompt user to approve access to a path outside allowed directories"""
        if in_background_task():  # nobody can answer a background task's question
            logger.info("Security: auto-denied path access in background task: %s", description[:200])
            return False
        logger.info("Security prompt: path approval requested: %s", description[:200])
        choice = await _prompt_user_approval("Security: The agent wants to access:", description)
        if choice in ("c", "cancel"):
            logger.info("Security prompt: path cancelled by user: %s", description[:200])
            if agent._cancel_event:
                agent._cancel_event.set()
            return False
        approved = choice in ("y", "yes", "a", "always")
        logger.info("Security prompt: path %s by user: %s", "approved" if approved else "denied", description[:200])
        if choice in ("a", "always"):
            # Extract path from description ("Access path: /foo/bar/file.txt").
            # The description may carry a trailing "\nReason: ..." line — keep
            # only the first line so the path resolves correctly.
            path_str = description.split("\n", 1)[0].replace("Access path: ", "")
            resolved_path = Path(path_str).resolve()
            # For regular files, save the parent directory; for anything else,
            # add_permanent_allowed_path falls back to the parent of a file
            # being created and refuses what does not exist (a sed program
            # prompted as a path is not an allowlist entry).
            save_path = str(resolved_path.parent) if resolved_path.is_file() else str(resolved_path)
            if agent.filesystem_tools.add_permanent_allowed_path(save_path):
                console.print(f"[green]'{save_path}' permanently added to allowed paths[/green]")
            else:
                console.print(
                    f"[yellow]'{save_path}' not added to allowed paths (nothing exists"
                    " there): approved this time only[/yellow]"
                )
        return approved

    async def approve_origin(scope: str) -> str:
        choice = await _prompt_user_approval("Security: Allow website screenshots and public page resources?", scope)
        if choice in ("c", "cancel") and agent._cancel_event:
            agent._cancel_event.set()
        return choice

    if getattr(agent, "vision_tools", None) is not None:
        agent.vision_tools.ask_origin = approve_origin
    agent.filesystem_tools.confirmation_callback = command_confirmation_callback
    agent.filesystem_tools.path_confirmation_callback = path_confirmation_callback

    try:
        while True:
            try:
                # A background task that finished during the last turn wakes the
                # agent before the prompt; one finishing at an idle prompt ends it
                entered = WAKE if bg_manager.has_finished() else await session.prompt_async()
                if entered is WAKE:
                    user_input = bg_manager.take_finished_note() or ""
                    if user_input:
                        console.print("\n[cyan]Background task finished: handing its result to the agent[/cyan]")
                else:
                    user_input = str(entered).strip()
                    if user_input and not user_input.startswith("/") and bg_manager.has_finished():
                        user_input = f"{bg_manager.take_finished_note()}\n\n{user_input}"

                if not user_input:
                    continue

                if user_input.lower() in ["/exit", "/quit"]:
                    state_manager.save_conversation_context(
                        "last_interactive_session", {"messages": conversation_context}
                    )
                    console.print("\n[cyan]Goodbye![/cyan]")
                    break

                # Handle slash commands
                if user_input.startswith("/"):
                    # Try skill management commands: /skill/install, /skill/uninstall, /skill/list
                    if await handle_skill_management_command(user_input, agent, console):
                        continue

                    # Try plugin management commands: /plugin/install, /plugin/list, ...
                    if await handle_plugin_management_command(user_input, agent, console):
                        continue

                    if user_input.lower().startswith("/mcp/review"):
                        parts = user_input.split(maxsplit=1)
                        await _review_tool_changes(agent, console, parts[1].strip() if len(parts) > 1 else None)
                        continue

                    # Handle /mcp/restart before prompt command (which would parse it as /mcp/restart)
                    if user_input.lower().startswith("/mcp/restart"):
                        parts = user_input.split(maxsplit=1)
                        if len(parts) < 2 or not parts[1].strip():
                            console.print("[yellow]Usage: /mcp/restart <server_name>[/yellow]")
                            server_names = list(agent.config.mcp_servers.keys())
                            if server_names:
                                console.print(f"Available servers: {', '.join(server_names)}")
                            else:
                                console.print("[dim]No MCP servers configured[/dim]")
                        else:
                            server_name = parts[1].strip()
                            try:
                                console.print(f"\n[cyan]Restarting MCP server '{server_name}'...[/cyan]")
                                await agent.restart_mcp_server(server_name)
                                console.print()
                            except ValueError as e:
                                console.print(f"\n[red]{e}[/red]\n")
                        continue

                    # Convert conversation_memory to messages for prompt injection
                    messages = conversation_memory.to_messages()
                    if await handle_prompt_command(user_input, agent, messages, console, session):
                        # Trim messages after MCP prompt injection to prevent context overflow
                        # Get adaptive limits from agent
                        limits = agent.get_truncation_limits()
                        MAX_MESSAGE_CHARS = limits["max_message_chars"]
                        MAX_TOTAL_MESSAGE_CHARS = limits["max_total_chars"]

                        # Truncate individual messages
                        from ai_assist.message_utils import truncate_large_messages

                        truncate_large_messages(messages, MAX_MESSAGE_CHARS)

                        # Trim total if needed
                        total_chars = sum(len(str(m.get("content", ""))) for m in messages)
                        if total_chars > MAX_TOTAL_MESSAGE_CHARS and len(messages) > 2:
                            while total_chars > MAX_TOTAL_MESSAGE_CHARS and len(messages) > 2:
                                messages.pop(0)
                                total_chars = sum(len(str(m.get("content", ""))) for m in messages)
                            console.print(
                                f"[dim]Trimmed messages to fit context window: {total_chars:,} / {MAX_TOTAL_MESSAGE_CHARS:,} chars[/dim]"
                            )

                        # Automatically send the loaded prompt to Claude
                        # The prompt has been injected into 'messages' and is the last user message
                        try:
                            console.print()  # Blank line before response

                            # Use streaming query with the messages that now include the prompt
                            full_response = ""
                            identity = get_identity()

                            cancel_event = threading.Event()
                            from ai_assist.output import RichRenderer

                            prompt_renderer = RichRenderer(console, assistant_name=identity.assistant.nickname)
                            prompt_renderer.start()
                            with EscapeWatcher(cancel_event):
                                full_response = await consume_streaming_response(
                                    agent,
                                    prompt_renderer,
                                    console,
                                    cancel_event,
                                    messages=messages,
                                )

                            # Show KG save feedback if entities were saved
                            kg_saved_count = agent.get_last_kg_saved_count()
                            if kg_saved_count > 0:
                                console.print(
                                    f"[dim]💾 Saved {kg_saved_count} entit{'y' if kg_saved_count == 1 else 'ies'} to knowledge graph[/dim]"
                                )

                            agent.clear_tool_calls()

                            # Extract the prompt content (last user message) for conversation tracking
                            prompt_content = (
                                messages[-1]["content"] if messages and messages[-1]["role"] == "user" else user_input
                            )

                            # Check if response is an API error
                            from ai_assist.message_utils import is_api_error, is_context_overflow_error

                            if is_api_error(full_response):
                                # Don't add API errors to conversation memory
                                if is_context_overflow_error(full_response):
                                    console.print(
                                        "\n[yellow]💡 Tip: Use /clear to reset conversation history and recover from context overflow[/yellow]\n"
                                    )
                            else:
                                # Add the exchange to conversation memory
                                conversation_memory.add_exchange(prompt_content, full_response)

                                # Compact conversation memory if threshold reached
                                # (runs in the background so the next prompt is not blocked)
                                _launch_background_compaction()

                                # Track for state manager
                                conversation_context.append(
                                    {
                                        "user": user_input,  # Original /dci/rca command
                                        "assistant": full_response,
                                        "timestamp": str(asyncio.get_event_loop().time()),
                                    }
                                )

                            # Save to knowledge graph for cross-session memory (fire-and-forget)
                            if kg_context and kg_context.knowledge_graph:

                                async def _save_conv2(kg=kg_context.knowledge_graph, u=user_input, r=full_response):
                                    try:
                                        await asyncio.to_thread(
                                            kg.insert_entity,
                                            entity_type="conversation",
                                            data={"user": u, "assistant": r},
                                            valid_from=datetime.now(),
                                        )
                                    except Exception:
                                        pass

                                asyncio.create_task(_save_conv2())

                        except Exception as e:
                            console.print(f"\n[red]Error: {e}[/red]\n")

                        continue

                # Handle commands
                if user_input.lower() == "/provider" or user_input.lower().startswith("/provider "):
                    if bg_manager.list_tasks("running") and len(user_input.split()) > 1:
                        console.print("[yellow]Finish background tasks before switching providers.[/yellow]")
                    elif await switch_provider(user_input, agent, console, session.prompt_async):
                        conversation_memory.clear()
                        conversation_context.clear()
                        state_manager.save_conversation_context("last_interactive_session", {"messages": []})
                    continue

                if user_input.lower() == "/model" or user_input.lower().startswith("/model "):
                    await handle_model_effort_command(user_input, agent, console)
                    continue

                if user_input.lower() == "/effort" or user_input.lower().startswith("/effort "):
                    await handle_model_effort_command(user_input, agent, console)
                    continue

                if user_input.lower() == "/mode" or user_input.lower().startswith("/mode "):
                    parts = user_input.split()
                    fs_tools = agent.filesystem_tools
                    if len(parts) == 1:
                        source = (
                            "environment default"
                            if fs_tools.permission_mode == fs_tools.default_permission_mode
                            else "session override"
                        )
                        console.print(f"\n[cyan]Permission mode: {fs_tools.permission_mode} ({source})[/cyan]\n")
                    elif len(parts) == 2:
                        mode_error = fs_tools.set_permission_mode(parts[1].lower())
                        if mode_error:
                            console.print(f"\n[red]{mode_error}[/red]\n")
                        else:
                            console.print(
                                f"\n[green]Permission mode set to {fs_tools.permission_mode} for this session[/green]\n"
                            )
                    else:
                        console.print("\n[red]Usage: /mode [manual|auto|autonomous][/red]\n")
                    continue

                if user_input.lower() == "/prompts":
                    await handle_prompts_command(agent, console)
                    continue

                if user_input.lower().startswith("/prompt-info "):
                    prompt_ref = user_input[13:].strip()  # Remove "/prompt-info "
                    await handle_prompt_info_command(agent, console, prompt_ref)
                    continue

                if user_input.lower() == "/status":
                    await handle_status_command(state_manager, console, agent)
                    continue

                if user_input.lower() == "/debug":
                    await handle_debug_command(agent, console)
                    continue

                if user_input.lower() == "/history":
                    await handle_history_command(state_manager, console)
                    continue

                if user_input.lower() == "/clear-cache":
                    await handle_clear_cache_command(state_manager, console)
                    continue

                if user_input.lower() == "/bg" or user_input.lower().startswith("/bg "):
                    await handle_bg_command(user_input, bg_manager, console)
                    continue

                if user_input.lower() == "/help":
                    await handle_help_command(console, agent)
                    continue

                if user_input.lower() == "/clear":
                    # Mine durable facts from the discarded history before wiping it
                    _launch_background_fact_extraction(list(conversation_memory.exchanges))
                    conversation_memory.clear()
                    conversation_context.clear()
                    state_manager.save_conversation_context("last_interactive_session", {"messages": []})
                    console.print("\n[green]✓ Conversation memory cleared[/green]\n")
                    continue

                if user_input.lower() == "/kg-viz":
                    await handle_kg_viz_command(kg_context.knowledge_graph if kg_context else None, console)
                    continue

                if user_input.lower().startswith("/awl-viz"):
                    await handle_awl_viz_command(user_input, console)
                    continue

                if user_input.lower().startswith("/kg-save"):
                    parts = user_input.split()
                    if len(parts) > 1:
                        if parts[1].lower() in ["on", "true", "1", "yes"]:
                            agent.kg_save_enabled = True
                            console.print("\n[green]✓ Knowledge graph auto-save enabled[/green]\n")
                        elif parts[1].lower() in ["off", "false", "0", "no"]:
                            agent.kg_save_enabled = False
                            console.print("\n[yellow]Knowledge graph auto-save disabled[/yellow]\n")
                        else:
                            console.print("\n[red]Usage: /kg-save [on|off][/red]\n")
                    else:
                        status = "enabled" if agent.kg_save_enabled else "disabled"
                        console.print(f"\n[cyan]Knowledge graph auto-save is currently {status}[/cyan]\n")
                    continue

                if user_input.lower() == "/eval-stats":
                    await handle_eval_stats_command(console)
                    continue

                if user_input.lower().startswith("/cost"):
                    parts = user_input.strip().split()
                    period = parts[1] if len(parts) > 1 else None
                    await handle_cost_command(console, period)
                    continue

                if user_input.lower().startswith("/plan "):
                    task = user_input[6:].strip()
                    if not task:
                        console.print("\n[red]Usage: /plan <task description>[/red]\n")
                        continue
                    await handle_plan_command(
                        task, agent, console, conversation_memory=conversation_memory, kg_context=kg_context
                    )
                    continue

                # User-invoked Agent Skills: /<skill-name> [args]
                if await handle_skill_invocation(
                    user_input, agent, console, conversation_memory=conversation_memory, kg_context=kg_context
                ):
                    continue

                # Validate command before sending to agent
                if not is_valid_interactive_command(user_input):
                    error_msg = get_command_suggestion(user_input, is_interactive=True)
                    console.print(f"\n[red]{error_msg}[/red]\n")
                    continue

                # Regular query
                try:
                    # Show feedback while processing and stream response
                    response = await query_with_feedback(
                        agent, user_input, console, conversation_memory=conversation_memory, kg_context=kg_context
                    )

                    # Response is already printed via streaming
                    # Just add final newline if not already there
                    if response and not response.endswith("\n"):
                        console.print()

                    # Check if response is an API error
                    from ai_assist.message_utils import is_api_error, is_context_overflow_error

                    if is_api_error(response):
                        # Don't add API errors to conversation memory (prevents poisoning)
                        if is_context_overflow_error(response):
                            console.print(
                                "\n[yellow]💡 Tip: Use /clear to reset conversation history and recover from context overflow[/yellow]\n"
                            )
                    else:
                        # Add to conversation memory for context
                        conversation_memory.add_exchange(user_input, response)

                        # Compact conversation memory if threshold reached
                        # (runs in the background so the next prompt is not blocked)
                        _launch_background_compaction()

                        # Track conversation in context list for state manager
                        conversation_context.append(
                            {
                                "user": user_input,
                                "assistant": response,
                                "timestamp": str(asyncio.get_event_loop().time()),
                            }
                        )

                    # Save to knowledge graph for cross-session memory (fire-and-forget)
                    if kg_context and kg_context.knowledge_graph:

                        async def _save_conv(kg=kg_context.knowledge_graph, u=user_input, r=response):
                            try:
                                await asyncio.to_thread(
                                    kg.insert_entity,
                                    entity_type="conversation",
                                    data={"user": u, "assistant": r},
                                    valid_from=datetime.now(),
                                )
                            except Exception:
                                pass

                        asyncio.create_task(_save_conv())

                except KeyboardInterrupt:
                    console.print("\n[yellow]Query cancelled[/yellow]")
                    raise
                except EOFError:
                    raise
                except Exception as e:
                    console.print(f"\n[red]Error: {e}[/red]\n")

            except EOFError, KeyboardInterrupt:
                state_manager.save_conversation_context("last_interactive_session", {"messages": conversation_context})
                console.print("\n[cyan]Goodbye![/cyan]")
                break
            except Exception as e:
                console.print(f"[red]Error: {e}[/red]\n")
    finally:
        await _save_exit_learnings(agent, conversation_memory, restored, console, agent.config.exit_extraction_timeout)

        # Cancel background tasks on exit
        cancelled = await bg_manager.cancel_all()
        if cancelled > 0:
            console.print(f"[yellow]Cancelled {cancelled} background task(s)[/yellow]")

        # Stop watchers on exit
        channel_router.stop()
        await config_watcher.stop()
        await notification_watcher.stop()

        # Restore terminal to the state saved before prompt_toolkit modified it
        if saved_terminal_attrs is not None:
            try:
                import termios

                termios.tcsetattr(sys.stdin.fileno(), termios.TCSANOW, saved_terminal_attrs)
            except ImportError, termios.error, OSError:
                pass
        reset_terminal_title()


async def handle_bg_command(user_input: str, bg_manager, console: Console):
    """Handle /bg commands for background task management"""
    parts = user_input.split()

    if len(parts) == 1:
        tasks = bg_manager.list_tasks()
        if not tasks:
            console.print("[yellow]No background tasks.[/yellow]")
            return
        for t in tasks:
            color = {"running": "cyan", "completed": "green", "failed": "red", "pending": "white"}.get(
                t.status, "white"
            )
            console.print(f"  [{color}][{t.status}][/{color}] {t.id}: {t.description}")
        return

    if parts[1].lower() == "cancel":
        if len(parts) == 3:
            cancelled = await bg_manager.cancel_task(parts[2])
            if cancelled:
                console.print(f"[yellow]Task {parts[2]} cancelled.[/yellow]")
            else:
                console.print(f"[red]Task not found or already completed: {parts[2]}[/red]")
        else:
            n = await bg_manager.cancel_all()
            console.print(f"[yellow]Cancelled {n} background task(s).[/yellow]")
        return

    task = bg_manager.get_task(parts[1])
    if task is None:
        console.print(f"[red]Task not found: {parts[1]}[/red]")
        return
    console.print_json(task.model_dump_json(indent=2))


async def handle_status_command(state_manager: StateManager, console: Console, agent: AiAssistAgent | None = None):
    """Handle /status command"""
    stats = state_manager.get_stats()

    console.print("\n[bold]State Statistics:[/bold]")
    for key, value in stats.items():
        console.print(f"  [cyan]{key}:[/cyan] {value}")
    if agent is not None:
        mcp_status = agent.get_mcp_connection_status()
        if mcp_status:
            console.print("\n[bold]MCP servers:[/bold]")
            for name, status in sorted(mcp_status.items()):
                console.print(f"  [cyan]{name}:[/cyan] {status}")
    console.print()


async def switch_provider(
    user_input: str, agent: AiAssistAgent, console: Console, ask: Callable[[str], Awaitable[str]]
) -> bool:
    config = agent.config
    parts = user_input.split()
    if len(parts) == 1:
        console.print(f"Provider: {config.provider} ({config.model})")
        return False
    if len(parts) != 3 or parts[1] not in PROVIDERS:
        console.print("Usage: /provider anthropic|openai|responses|chatgpt model")
        return False
    provider = parts[1]
    if provider in ("openai", "responses") and not (config.openai_api_key or config.openai_base_url):
        console.print("Set OPENAI_API_KEY or OPENAI_BASE_URL first.")
        return False
    if provider == "anthropic" and not (
        config.anthropic_api_key or config.vertex_project_id or config.anthropic_base_url
    ):
        console.print("Configure Anthropic credentials or an endpoint first.")
        return False
    answer = await ask(f"Clear this conversation and switch to {provider} ({parts[2]})? [y/N] ")
    if answer.strip().lower() not in {"y", "yes"}:
        return False
    model, effort = _split_model_effort(parts[2])
    config.provider = PROVIDERS[provider]
    config.model = model or parts[2]
    config.effort = config.model_default_effort = effort
    console.print(f"Using {config.provider} ({config.model}).")
    return True


async def handle_model_effort_command(user_input: str, agent: AiAssistAgent, console: Console) -> None:
    """Show or change the current session model and effort."""
    parts = user_input.split(maxsplit=1)
    command = parts[0].lower()
    value = parts[1].strip() if len(parts) > 1 else None

    if command == "/model":
        if not value:
            console.print(f"\n[cyan]Model: {agent.config.model}[/cyan]\n")
            return
        model, attached_effort = _split_model_effort(value)
        agent.config.model = model or value
        if attached_effort:
            agent.config.model_default_effort = attached_effort
            agent.config.effort = attached_effort
        console.print(f"\n[green]Model set to {agent.config.model} for this session[/green]\n")
        return

    if not value:
        current = agent.config.effort or "provider default"
        console.print(f"\n[cyan]Effort: {current}[/cyan]\n")
        return
    if value.lower() == "auto":
        agent.config.effort = getattr(agent.config, "model_default_effort", None)
        current = agent.config.effort or "provider default"
        console.print(f"\n[green]Effort reset to {current} for this session[/green]\n")
        return
    if value.lower() not in EFFORT_SETTINGS:
        console.print("\n[red]Usage: /effort [low|medium|high|xhigh|max|no|auto][/red]\n")
        return
    agent.config.effort = cast(EffortSetting, value.lower())
    console.print(f"\n[green]Effort set to {agent.config.effort} for this session[/green]\n")


async def handle_debug_command(agent: AiAssistAgent, console: Console):
    """Show safe progress metadata for an active query."""
    status = agent.get_query_diagnostics()
    if status is None:
        console.print("\n[dim]No query is currently active.[/dim]\n")
        return
    tool = f", tool={status['tool_name']}" if status.get("tool_name") else ""
    turn = f", turn={status['turn']}" if status.get("turn") is not None else ""
    console.print(
        f"\n[cyan]Query {status['query_id']}: {status['phase']} "
        f"({status['elapsed_seconds']:.1f}s{turn}{tool})[/cyan]\n"
    )


async def handle_history_command(state_manager: StateManager, console: Console):
    """Handle /history command"""
    history = state_manager.get_history("jira_monitor", limit=5)

    console.print(f"\n[bold]Recent Jira checks:[/bold] {len(history)}")
    for entry in history[-3:]:
        console.print(f"  {entry.get('timestamp')}")
    console.print()


async def handle_clear_cache_command(state_manager: StateManager, console: Console):
    """Handle /clear-cache command"""
    removed = state_manager.cleanup_expired_cache()
    console.print(f"\n[green]Cleared {removed} cache entries[/green]\n")


async def handle_prompts_command(agent: AiAssistAgent, console: Console):
    """Handle /prompts command - list available MCP prompts"""
    if not agent.available_prompts:
        console.print("[yellow]No prompts available from MCP servers[/yellow]\n")
        return

    table = Table(title="Available MCP Prompts")
    table.add_column("Command", style="cyan")
    table.add_column("Server", style="green")
    table.add_column("Description", style="white")
    table.add_column("Arguments", style="yellow")

    for server_name, prompts in agent.available_prompts.items():
        for prompt_name, prompt in prompts.items():
            command = f"/{server_name}/{prompt_name}"
            description = prompt.description or "(no description)"

            # Format arguments
            args_list = []
            if hasattr(prompt, "arguments") and prompt.arguments:
                for arg in prompt.arguments:
                    arg_name = arg.name
                    if arg.required:
                        args_list.append(f"{arg_name}* (required)")
                    else:
                        args_list.append(f"{arg_name} (optional)")

            args_display = "\n".join(args_list) if args_list else "-"
            table.add_row(command, server_name, description, args_display)

    console.print(table)
    console.print("\n[dim]* = required argument[/dim]")
    console.print("[dim]Use /server/prompt to execute (e.g., /dci/rca)[/dim]\n")


async def handle_prompt_info_command(agent: AiAssistAgent, console: Console, prompt_ref: str):
    """Handle /prompt-info <server/prompt> command - show detailed prompt information"""
    # Parse server/prompt
    parts = prompt_ref.strip("/").split("/")
    if len(parts) != 2:
        console.print("[yellow]Usage: /prompt-info <server>/<prompt>[/yellow]")
        console.print("[dim]Example: /prompt-info dci/rca[/dim]\n")
        return

    server_name, prompt_name = parts

    # Validate server and prompt exist
    if server_name not in agent.available_prompts:
        console.print(f"[yellow]Unknown server: {server_name}[/yellow]")
        console.print(f"Available servers: {', '.join(agent.available_prompts.keys())}\n")
        return

    if prompt_name not in agent.available_prompts[server_name]:
        console.print(f"[yellow]Unknown prompt: {prompt_name}[/yellow]")
        prompts = agent.available_prompts[server_name].keys()
        console.print(f"Available prompts: {', '.join(prompts)}\n")
        return

    # Get prompt definition
    prompt_def = agent.available_prompts[server_name][prompt_name]

    # Display prompt information
    console.print(f"\n[bold cyan]Prompt: {server_name}/{prompt_name}[/bold cyan]")
    console.print(f"[dim]MCP format: mcp://{server_name}/{prompt_name}[/dim]\n")

    if prompt_def.description:
        console.print(f"[white]{prompt_def.description}[/white]\n")

    # Display arguments
    if hasattr(prompt_def, "arguments") and prompt_def.arguments:
        console.print("[bold yellow]Arguments:[/bold yellow]")
        for arg in prompt_def.arguments:
            required = "[red]REQUIRED[/red]" if arg.required else "[dim]optional[/dim]"
            console.print(f"  • [cyan]{arg.name}[/cyan] ({required})")
            if arg.description:
                console.print(f"    [dim]{arg.description}[/dim]")
        console.print()
    else:
        console.print("[dim]No arguments required[/dim]\n")

    # Show example usage
    console.print("[bold]Example Usage:[/bold]")
    console.print(f"[dim]Interactive:[/dim] /{server_name}/{prompt_name}")
    if hasattr(prompt_def, "arguments") and prompt_def.arguments:
        example_args = {arg.name: f"<{arg.name}>" for arg in prompt_def.arguments if arg.required}
        console.print(f"[dim]In task:[/dim] mcp://{server_name}/{prompt_name}")
        console.print(f"[dim]Arguments:[/dim] {example_args}")
    console.print()


async def handle_eval_stats_command(console: Console):
    """Handle /eval-stats command - show evaluation metrics from traces"""
    from .eval import QueryEvaluator, TraceStore

    store = TraceStore()
    traces = store.read_all()

    if not traces:
        console.print(
            "\n[yellow]No query traces found yet. Traces are captured automatically as you use the agent.[/yellow]\n"
        )
        return

    metrics = QueryEvaluator.evaluate_traces(traces)

    table = Table(title=f"Evaluation Metrics ({metrics.total_queries} queries)")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")

    table.add_row("Total queries", str(metrics.total_queries))
    table.add_row("Avg citation ratio", f"{metrics.avg_citation_ratio:.1%}")
    table.add_row("Queries with citations", str(metrics.queries_with_citations))
    table.add_row("Tool usage rate", f"{metrics.tool_usage_rate:.1%}")
    table.add_row("Avg tools per query", f"{metrics.avg_tools_per_query:.1f}")
    table.add_row("Avg turns", f"{metrics.avg_turns:.1f}")
    table.add_row("Avg total tokens", f"{metrics.avg_total_tokens:,}")
    table.add_row("Avg duration", f"{metrics.avg_duration_seconds:.1f}s")
    table.add_row("Total cost", f"${metrics.total_cost_usd:.4f}")
    table.add_row("Avg cost per query", f"${metrics.avg_cost_per_query_usd:.4f}")
    table.add_row("Avg duplicate tool calls", f"{metrics.avg_duplicate_tool_calls:.1f}")
    table.add_row("Queries with duplicates", str(metrics.queries_with_duplicates))

    console.print()
    console.print(table)
    console.print()


async def handle_cost_command(console: Console, period: str | None = None):
    """Handle /cost command - show token cost summary"""
    from .eval import compute_cost_summary

    result = compute_cost_summary(period)
    if isinstance(result, str):
        console.print(f"\n[yellow]{result}[/yellow]\n")
        return

    table = Table(title=f"Cost Summary ({result.label}, {result.query_count} queries)")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")

    table.add_row("Total cost", f"${result.total_cost:.4f}")
    table.add_row("Avg cost/query", f"${result.avg_cost:.4f}")
    table.add_row("Cost/day", f"${result.cost_per_day:.4f} ({result.num_days} days)")
    table.add_row("Uncached input tokens", f"{result.total_input_tokens:,}")
    table.add_row("Cache write tokens", f"{result.total_cache_write_tokens:,}")
    table.add_row("Cache read tokens", f"{result.total_cache_read_tokens:,}")
    table.add_row("Total output tokens", f"{result.total_output_tokens:,}")

    console.print()
    console.print(table)

    if result.cost_by_model:
        model_table = Table(title="Cost by Model")
        model_table.add_column("Model", style="cyan")
        model_table.add_column("Cost", style="green")
        model_table.add_column("Queries", style="yellow")
        for model in sorted(result.cost_by_model, key=lambda m: result.cost_by_model[m], reverse=True):
            model_table.add_row(model, f"${result.cost_by_model[model]:.4f}", str(result.queries_by_model[model]))
        console.print(model_table)

    if result.cost_by_script:
        script_table = Table(title="Cost by Script")
        script_table.add_column("Script", style="cyan")
        script_table.add_column("Cost", style="green")
        script_table.add_column("Queries", style="yellow")
        for script in sorted(result.cost_by_script, key=lambda s: result.cost_by_script[s], reverse=True):
            script_table.add_row(script, f"${result.cost_by_script[script]:.4f}", str(result.queries_by_script[script]))
        console.print(script_table)

    console.print()


async def handle_kg_viz_command(kg, console: Console):
    """Handle /kg-viz command"""
    from .kg_visualization import open_kg_visualization

    if kg is None:
        console.print("\n[red]Knowledge graph not available[/red]\n")
        return
    filepath = open_kg_visualization(kg)
    console.print("\n[green]Knowledge graph visualization opened in browser[/green]")
    console.print(f"[dim]File: {filepath}[/dim]\n")


async def handle_awl_viz_command(user_input: str, console: Console):
    """Handle /awl-viz command"""
    from .awl_visualization import discover_awl_scripts, open_awl_visualization

    parts = user_input.split(maxsplit=1)
    if len(parts) > 1:
        script_path = parts[1].strip()
        try:
            filepath = open_awl_visualization(script_path)
            console.print("\n[green]AWL visualization opened in browser[/green]")
            console.print(f"[dim]File: {filepath}[/dim]\n")
        except FileNotFoundError:
            console.print(f"\n[red]AWL script not found: {script_path}[/red]\n")
        except Exception as e:
            console.print(f"\n[red]Error visualizing AWL script: {e}[/red]\n")
        return

    scripts = discover_awl_scripts()
    if not scripts:
        console.print("\n[yellow]No AWL scripts found.[/yellow]")
        console.print("[dim]Usage: /awl-viz <script.awl>[/dim]")
        console.print("[dim]Place .awl files in the current directory or ~/.ai-assist/[/dim]\n")
        return

    console.print("\n[cyan]Available AWL scripts:[/cyan]")
    for i, script in enumerate(scripts, 1):
        try:
            rel = script.relative_to(Path.cwd())
        except ValueError:
            rel = script
        console.print(f"  [bold]{i}[/bold]. {rel}")

    console.print(f"\n[dim]Enter number (1-{len(scripts)}) or 'q' to cancel:[/dim]")
    from prompt_toolkit import PromptSession as SelectSession

    select_session: Any = SelectSession()
    try:
        choice = await select_session.prompt_async(">> ")
        choice = choice.strip()
        if choice.lower() in ("q", "quit", ""):
            console.print("[dim]Cancelled[/dim]\n")
            return
        idx = int(choice) - 1
        if 0 <= idx < len(scripts):
            filepath = open_awl_visualization(str(scripts[idx]))
            console.print("\n[green]AWL visualization opened in browser[/green]")
            console.print(f"[dim]File: {filepath}[/dim]\n")
        else:
            console.print("[red]Invalid selection[/red]\n")
    except ValueError, EOFError, KeyboardInterrupt:
        console.print("[dim]Cancelled[/dim]\n")


async def handle_plan_command(
    task: str,
    agent: AiAssistAgent,
    console: Console,
    conversation_memory: ConversationMemory | None = None,
    kg_context: KnowledgeGraphContext | None = None,
) -> None:
    """Handle /plan command — explore then execute with user approval."""
    from prompt_toolkit import PromptSession as PlanPromptSession

    from ai_assist.plan_mode import get_execution_prompt, get_plan_system_prompt

    revision_feedback: str | None = None

    while True:
        planning_prompt = get_plan_system_prompt(task, revision_feedback=revision_feedback)

        console.print("\n[bold cyan]Planning...[/bold cyan] (read-only exploration)\n")
        agent.plan_mode = True
        try:
            plan_text = await query_with_feedback(
                agent, planning_prompt, console, conversation_memory=conversation_memory, kg_context=kg_context
            )
        finally:
            agent.plan_mode = False

        if not plan_text:
            console.print("\n[yellow]No plan was generated.[/yellow]\n")
            return

        from ai_assist.message_utils import is_api_error

        if is_api_error(plan_text):
            console.print("\n[yellow]No plan was generated (API error).[/yellow]\n")
            return

        if conversation_memory:
            conversation_memory.add_exchange(f"/plan {task}", plan_text)

        console.print("\n[bold green]--- Plan Ready ---[/bold green]")
        console.print(
            "[dim]Type [bold]a[/bold] to approve, [bold]r[/bold] to reject, or provide feedback to revise:[/dim]"
        )

        plan_session: Any = PlanPromptSession()
        try:
            choice = await plan_session.prompt_async("plan> ")
        except EOFError, KeyboardInterrupt:
            console.print("[dim]Plan cancelled[/dim]\n")
            return

        choice = choice.strip()
        if not choice or choice.lower() in ("r", "reject", "n", "no"):
            console.print("[dim]Plan rejected[/dim]\n")
            return

        if choice.lower() in ("a", "approve", "y", "yes"):
            console.print("\n[bold cyan]Executing approved plan...[/bold cyan]\n")
            execution_prompt = get_execution_prompt(plan_text)
            response = await query_with_feedback(
                agent, execution_prompt, console, conversation_memory=conversation_memory, kg_context=kg_context
            )
            if response and conversation_memory and not is_api_error(response):
                conversation_memory.add_exchange("(plan execution)", response)
            console.print()
            return

        revision_feedback = choice


async def handle_help_command(console: Console, agent: AiAssistAgent | None = None):
    """Handle /help command"""
    from .commands import get_interactive_commands

    cmd_lines = []
    for cmd in get_interactive_commands():
        if cmd.hidden:
            continue
        arg_display = f" {cmd.args}" if cmd.args else ""
        cmd_lines.append(f"- `{cmd.name}{arg_display}` - {cmd.description}")
    cmd_section = "\n".join(sorted(cmd_lines))

    # List user-invocable installed skills as /<skill-name> commands
    skill_lines = []
    if agent is not None:
        for name, skill in sorted(agent.skills_manager.loaded_skills.items()):
            if not skill.metadata.user_invocable:
                continue
            hint = f" {skill.metadata.argument_hint}" if skill.metadata.argument_hint else ""
            skill_lines.append(f"- `/{name}{hint}` - {skill.metadata.description}")
    skill_section = "\n".join(skill_lines) if skill_lines else "- _(none installed)_"

    help_text = f"""
# ai-assist Interactive Mode Help

## Commands
{cmd_section}
- `/server/prompt` - Load an MCP prompt (e.g., `/dci/rca`)

## Agent Skills 🚀
Install specialized skills from git repositories, local paths, or ClawHub:
- Use `/skill/list` to see installed skills
- Use `/skill/search <query>` to search ClawHub and skills.sh registries
- Install with `/skill/install <source>@<branch>`
  - Git: `/skill/install anthropics/skills/skills/pdf@main`
  - Local: `/skill/install /path/to/skill@main`
  - ClawHub: `/skill/install clawhub:skill-slug`
  - ClawHub (pinned): `/skill/install clawhub:skill-slug@1.2.3`
- Uninstall with `/skill/uninstall <skill-name>`
- Skills are automatically loaded into system prompt
- Follows agentskills.io specification

### Run a skill as a command
Type `/<skill-name> [args]` to run an installed skill directly. Arguments fill
`$ARGUMENTS` (full string) and `$1`, `$2`, ... (quoted segments stay grouped).
A skill can opt out with `user-invocable: false` in its frontmatter.

Installed skill commands:
{skill_section}

## Claude Code Plugins 🔌
Install Claude Code plugins to add their skills and bundled MCP servers:
- Add a marketplace: `/plugin/marketplace add <owner/repo>`
- Search: `/plugin/search <query>`
- Install: `/plugin/install <owner/repo|/path>@<branch>` or `/plugin/install <name>`
- List / uninstall: `/plugin/list`, `/plugin/uninstall <name>`
- Plugin skills are namespaced — run them as `/<plugin>:<skill>` (or `/<skill>`
  when the name is unique). Subagents and hooks are not supported.

## MCP Prompts 🎯
Load specialized prompts from MCP servers:
- Use `/prompts` to see all available prompts
- Execute with `/server_name/prompt_name` (e.g., `/dci/weekly`)
- If arguments needed, ai-assist will prompt you interactively
- Required arguments marked with `*` - press Enter to cancel
- Prompts inject expert context into the conversation
- Great for specialized workflows and analysis

## Conversation Memory 💬
ai-assist now remembers your conversation! Follow-up questions work naturally:
- "What are the latest DCI failures?" → ai-assist answers
- "Why did they fail?" → ai-assist knows what "they" refers to!
- Use `/clear` to start a fresh conversation

## Knowledge Graph Learning 🧠
ai-assist automatically saves tool results to the knowledge graph:
- When you query Jira or DCI, entities are saved
- Future queries can use cached data (faster!)
- See feedback: "💾 Saved 5 entities to knowledge graph"
- Toggle with `/kg-save on` or `/kg-save off`
- Prefix a query with `@no-kg` to suppress all KG context for that query

## Keyboard Shortcuts
- `Enter` - Submit your input
- `Esc-Enter` or `Ctrl-J` - Add newline for multi-line input
- `Escape` - Cancel current streaming query
- `Tab` - Auto-complete slash commands
- `Up/Down` - Navigate command history
- `Ctrl-R` - Search history (reverse search)
- `Ctrl-C` - Cancel current input or streaming query
- `Ctrl-D` - Exit

## Tips
- Just press Enter to submit single-line queries
- For multi-line input (paste code, etc.), use Esc-Enter to add newlines
- Tab completion works for all `/` commands
- History is saved across sessions at `~/.ai-assist/interactive_history.txt`
- Responses are formatted as Markdown when possible
- ai-assist remembers up to 10 recent exchanges for context
"""
    console.print(Markdown(help_text))
    console.print()
