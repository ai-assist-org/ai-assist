"""AWL runtime engine - executes AWL ASTs via agent reasoning"""

import asyncio
import json
import logging
import re
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from typing import Any

from .awl_ast import (
    ASTNode,
    BreakNode,
    ContinueNode,
    FailNode,
    GoalNode,
    IfNode,
    LoopNode,
    NotifyNode,
    ReturnNode,
    SetNode,
    TaskNode,
    WaitNode,
    WhileNode,
    WorkflowNode,
)
from .awl_expressions import AWLExpressionEvaluator
from .command_timeout import command_timeout_budget
from .config import EFFORT_SETTINGS, NO_TIME_LIMIT
from .filesystem_tools import extract_command_names
from .jev_client import JevError, jev_configured, jev_decide, noul, noul_probability
from .output import console_print
from .query_errors import QueryIncompleteError

logger = logging.getLogger(__name__)

# A jev Noul yes-probability at or above this counts as "success met".
_JEV_SUCCESS_THRESHOLD = 0.5


class AWLRuntimeError(Exception):
    pass


class _ReturnSignal(Exception):
    def __init__(self, value: Any):
        self.value = value


class _TaskFailedError(Exception):
    """Internal signal: top-level task failed, stop workflow."""

    pass


class _ContinueSignal(Exception):
    def __init__(self, message: str):
        self.message = message


class _BreakSignal(Exception):
    def __init__(self, message: str):
        self.message = message


@dataclass
class TaskOutcome:
    task_id: str
    status: str
    summary: str
    exposed: dict[str, Any] = field(default_factory=dict)
    expose_methods: dict[str, str] = field(default_factory=dict)
    # Optional jev verification of the task's Success: criterion (p(yes)), set
    # only when jev task verification is enabled. None means not checked.
    success_confidence: float | None = None


@dataclass
class WorkflowResult:
    success: bool
    return_value: Any = None
    variables: dict[str, Any] = field(default_factory=dict)
    task_outcomes: list[TaskOutcome] = field(default_factory=list)


@dataclass
class RuntimeLimits:
    max_steps: int = 50
    max_tool_calls: int = 100
    timeout: float = 300.0


AWL_MODEL_LEVELS: tuple[str, ...] = ("low", "medium", "high", "default")


@contextmanager
def _model_scope(agent: Any, level: str | None, model: str, effort: str | None) -> Iterator[None]:
    if hasattr(type(agent), "model_scope"):
        with agent.model_scope(level, model, effort):
            yield
        return
    saved = agent.config.model, getattr(agent.config, "effort", None)
    try:
        agent.config.model, agent.config.effort = model, effort
        yield
    finally:
        agent.config.model, agent.config.effort = saved


def _resolve_model_level(level: str | None, tiers: dict[str, str], default_model: str) -> str:
    """Resolve an AWL model level to a concrete model id.

    A task with no level (``None``) resolves to the ``default`` tier, i.e. the
    session model (``default_model``). A level not present in ``tiers`` (which
    only holds low/medium/high overrides) also falls back to ``default_model``.
    """
    return tiers.get(level or "default", default_model)


def resolve_tier(config: Any, level: str | None, task_effort: str | None = None) -> tuple[str, str | None]:
    """Resolve the ``(model, effort)`` a tier ``level`` uses.

    Single source of truth, shared by the AWL runtime (which applies it) and by
    ``/doctor`` (which only checks it, no reinterpretation). ``level`` ``None`` or
    ``"default"`` -> the session model and effort; ``"low"``/``"medium"``/``"high"``
    -> that tier's model and its effort, inheriting the session effort when the
    tier specifies none. A task ``effort=`` override (``task_effort``) wins. ``no``
    is a tier effort like any other here; callers pass the result through
    ``effort.effort_output_config`` to decide whether anything is sent.
    """
    model = _resolve_model_level(level, config.model_tiers, config.model)
    tier_efforts = getattr(config, "model_tier_efforts", None)
    tier_effort = tier_efforts.get(level or "default") if isinstance(tier_efforts, dict) else None
    effort = task_effort or tier_effort or getattr(config, "effort", None)
    return model, effort


def _validate_workflow_models(workflow: WorkflowNode, valid_levels: tuple[str, ...]) -> list[str]:
    """Check that every model= override is a valid level (low/medium/high)."""
    errors: list[str] = []

    def _walk(nodes: list[ASTNode]):
        for node in nodes:
            if isinstance(node, TaskNode) and node.model:
                if node.model not in valid_levels:
                    errors.append(
                        f"@task '{node.task_id}': model '{node.model}' is not a valid level; "
                        f"use one of: {', '.join(valid_levels)}"
                    )
            elif isinstance(node, IfNode):
                _walk(node.then_body)
                _walk(node.else_body)
            elif isinstance(node, LoopNode):
                _walk(node.body)
            elif isinstance(node, WhileNode):
                _walk(node.body)
            elif isinstance(node, GoalNode):
                _walk(node.body)

    _walk(workflow.body)
    return errors


def _validate_workflow_efforts(workflow: WorkflowNode) -> list[str]:
    """Check that every effort= override uses a supported effort level."""
    errors: list[str] = []

    def _walk(nodes: list[ASTNode]):
        for node in nodes:
            if isinstance(node, TaskNode) and node.effort and node.effort not in EFFORT_SETTINGS:
                errors.append(
                    f"@task '{node.task_id}': effort '{node.effort}' is not valid; "
                    f"use one of: {', '.join(EFFORT_SETTINGS)}"
                )
            elif isinstance(node, IfNode):
                _walk(node.then_body)
                _walk(node.else_body)
            elif isinstance(node, LoopNode):
                _walk(node.body)
            elif isinstance(node, WhileNode):
                _walk(node.body)
            elif isinstance(node, GoalNode):
                _walk(node.body)

    _walk(workflow.body)
    return errors


def _extract_commands_from_text(text: str) -> set[str]:
    """Extract command names from backtick-enclosed commands in ``text``."""
    commands: set[str] = set()
    for match in re.findall(r"`([^`]+)`", text):
        commands.update(extract_command_names(match))
    # Filter out markers like <shell-expansion>
    return {cmd for cmd in commands if not cmd.startswith("<")}


def _extract_commands_from_workflow(workflow: WorkflowNode) -> set[str]:
    """Extract command names from commands in AWL task/goal text.

    Looks for commands in two forms:
    - Backtick-enclosed: `git fetch origin`
    - Indented command lines: lines starting with whitespace followed by a command

    Commands explicitly written in AWL scripts are trusted and should be
    auto-authorized during workflow execution.
    """
    commands: set[str] = set()

    def _extract_from_text(text: str):
        commands.update(_extract_commands_from_text(text))

    def _visit(nodes: list[ASTNode]):
        for node in nodes:
            if isinstance(node, TaskNode):
                _extract_from_text(node.goal)
                if node.context:
                    _extract_from_text(node.context)
            elif isinstance(node, GoalNode):
                _extract_from_text(node.success_criteria)
                _visit(node.body)
            elif isinstance(node, IfNode):
                _visit(node.then_body)
                _visit(node.else_body)
            elif isinstance(node, LoopNode):
                _visit(node.body)
            elif isinstance(node, WhileNode):
                _visit(node.body)

    _visit(workflow.body)
    # Commands containing ${var} can only be resolved once the variable is
    # known; they are authorized per task, after interpolation.
    return {cmd for cmd in commands if "${" not in cmd}


def _compute_input_variables(workflow: WorkflowNode) -> set[str]:
    """Compute variables that are expected as external inputs.

    These are variables referenced in the workflow but never produced
    internally (via Expose:, @set, or @loop item_var/collect).
    They are expected to be injected at runtime via CLI or the variables dict.
    """
    interpolation_re = re.compile(r"\$\{(\w+)\}")
    from .awl_expressions import AWLExpressionEvaluator

    expr_eval = AWLExpressionEvaluator()
    used: set[str] = set()
    defined: set[str] = set()

    def _collect_from_text(text: str | None) -> None:
        if text:
            used.update(interpolation_re.findall(text))

    def _collect_from_expr(expression: str) -> None:
        used.update(expr_eval.extract_variables(expression))

    def _walk(nodes: list[ASTNode]) -> None:
        for node in nodes:
            if isinstance(node, TaskNode):
                for text in (node.goal, node.context, node.constraints, node.success):
                    _collect_from_text(text)
                defined.update(node.expose)
            elif isinstance(node, SetNode):
                _collect_from_text(node.value)
                defined.add(node.variable)
            elif isinstance(node, IfNode):
                _collect_from_expr(node.expression)
                _walk(node.then_body)
                _walk(node.else_body)
            elif isinstance(node, LoopNode):
                used.add(node.collection)
                defined.add(node.item_var)
                if node.collect:
                    defined.add(node.collect)
                _walk(node.body)
            elif isinstance(node, ReturnNode):
                _collect_from_expr(node.expression)
            elif isinstance(node, GoalNode):
                _walk(node.body)
            elif isinstance(node, WhileNode):
                _collect_from_expr(node.expression)
                _walk(node.body)
            elif isinstance(node, NotifyNode):
                _collect_from_text(node.message)
            elif isinstance(node, (ContinueNode, BreakNode)):
                _collect_from_text(node.message)

    _walk(workflow.body)
    return used - defined


def _collect_exposed_vars(nodes: list[ASTNode]) -> set[str]:
    """Recursively collect all variable names exposed by tasks in a node list."""
    exposed: set[str] = set()
    for node in nodes:
        if isinstance(node, TaskNode):
            exposed.update(node.expose)
        elif isinstance(node, IfNode):
            exposed.update(_collect_exposed_vars(node.then_body))
            exposed.update(_collect_exposed_vars(node.else_body))
        elif isinstance(node, LoopNode):
            exposed.update(_collect_exposed_vars(node.body))
    return exposed


def validate_workflow_variables(workflow: WorkflowNode, initial_variables: set[str] | None = None) -> list[str]:
    """Static analysis: detect variables used before they are defined.

    Walks the AST in execution order, tracking which variables have been
    defined at each point.  Returns a list of warning strings for any
    variable that is referenced before it could have been set.

    When ``initial_variables`` is not provided, the function automatically
    identifies expected input variables (those referenced but never produced
    internally) and excludes them from warnings.

    Key rules:
    - ``@set`` and ``Expose:`` define variables for subsequent nodes.
    - ``@loop collection as item collect=result`` makes ``item`` available
      inside the body, but ``result`` is only available *after* the loop.
    - ``@if`` branches may or may not run, so variables defined inside are
      treated as *possibly* defined (warnings are still emitted if a variable
      is used only after an @if branch that might not execute, but that level
      of analysis is deferred — we optimistically add them).
    """
    interpolation_re = re.compile(r"\$\{(\w+)")
    from .awl_expressions import AWLExpressionEvaluator

    expr_eval = AWLExpressionEvaluator()

    defined: set[str] = set(initial_variables) if initial_variables else set()
    warnings: list[str] = []

    def _check_used(text: str | None, context: str) -> None:
        if not text:
            return
        for var in interpolation_re.findall(text):
            if var not in defined:
                warnings.append(f"{context}: variable '{var}' used before definition")

    def _check_expr(expression: str, context: str) -> None:
        for var in expr_eval.extract_variables(expression):
            if var not in defined:
                warnings.append(f"{context}: variable '{var}' used before definition")

    def _walk(nodes: list[ASTNode]) -> None:
        for node in nodes:
            if isinstance(node, TaskNode):
                for text in (node.goal, node.context, node.constraints, node.success):
                    _check_used(text, f"@task '{node.task_id}'")
                defined.update(node.expose)
            elif isinstance(node, SetNode):
                _check_used(node.value, f"@set '{node.variable}'")
                defined.add(node.variable)
            elif isinstance(node, IfNode):
                _check_expr(node.expression, "@if")
                _walk(node.then_body)
                _walk(node.else_body)
            elif isinstance(node, LoopNode):
                if not node.channel and node.collection not in defined:
                    warnings.append(f"@loop: collection variable '{node.collection}' used before definition")
                # item_var is available inside the body
                defined.add(node.item_var)
                # collect is NOT available inside the body
                _walk(node.body)
                # collect becomes available after the loop
                if node.collect:
                    defined.add(node.collect)
                # Check that collect_fields are actually exposed by tasks in the loop body
                if node.collect_fields:
                    body_exposed: set[str] = _collect_exposed_vars(node.body)
                    missing = [f for f in node.collect_fields if f not in body_exposed]
                    if missing:
                        warnings.append(
                            f"@loop collect={node.collect}: field(s) {', '.join(missing)} "
                            f"not exposed by any task in the loop body"
                        )
            elif isinstance(node, ReturnNode):
                _check_expr(node.expression, "@return")
            elif isinstance(node, GoalNode):
                _walk(node.body)
            elif isinstance(node, WhileNode):
                _check_expr(node.expression, "@while")
                _walk(node.body)
            elif isinstance(node, NotifyNode):
                _check_used(node.message, "@notify")
            elif isinstance(node, ContinueNode):
                _check_used(node.message, "@continue")
            elif isinstance(node, BreakNode):
                _check_used(node.message, "@break")
            elif isinstance(node, FailNode):
                _check_used(node.message, "@fail")

    _walk(workflow.body)
    return warnings


# What a ${var} may expand to inside a command path: no spaces or shell syntax
_SAFE_INTERPOLATED_PATH = re.compile(r"^[\w./~+-]+$")


def _interpolated_command(template: str, value: str) -> str | None:
    """Return the command a `${var}/script` template resolves to, if it is safe.

    The variable may only choose a directory: the script name must be written
    literally in the AWL text, and the value must be a plain path.
    """
    if "${" in template.rsplit("/", 1)[-1] or not _SAFE_INTERPOLATED_PATH.match(value):
        return None
    return value


class AWLRuntime:
    def __init__(
        self,
        agent: Any,
        limits: RuntimeLimits | None = None,
        verbose: bool = False,
        authorize_commands: bool = False,
        script_path: str = "",
    ):
        """
        Args:
            authorize_commands: auto-authorize the commands written in the script.
                Only for scripts the user started (CLI, user-approved actions),
                never for scripts the model chose to run.
            script_path: the script being run; the audit log attributes each
                task's tool calls to it.
        """
        self._agent = agent
        self._script_path = script_path
        self._authorize_commands = authorize_commands
        self._limits = limits or RuntimeLimits()
        self._variables: dict[str, Any] = {}
        self._expr = AWLExpressionEvaluator()
        self._steps = 0
        self._loop_depth = 0
        self._task_outcomes: list[TaskOutcome] = []
        self._verbose = verbose

    async def execute(self, workflow: WorkflowNode, variables: dict[str, Any] | None = None) -> WorkflowResult:
        self._variables = dict(variables) if variables else {}
        self._steps = 0
        self._task_outcomes = []
        return_value = None

        # Static validation: warn about variables used before definition
        var_warnings = validate_workflow_variables(workflow, set(self._variables.keys()))
        for w in var_warnings:
            logger.warning("AWL validation: %s", w)
            console_print(f"  [!] {w}")

        # Validate model levels (low/medium/high); resolution happens per-task.
        model_errors = _validate_workflow_models(workflow, AWL_MODEL_LEVELS)
        for err in model_errors:
            raise AWLRuntimeError(f"Model validation failed: {err}")

        effort_errors = _validate_workflow_efforts(workflow)
        for err in effort_errors:
            raise AWLRuntimeError(f"Effort validation failed: {err}")

        if workflow.max_steps is not None:
            self._limits.max_steps = workflow.max_steps

        # Auto-authorize commands explicitly mentioned in the AWL script
        awl_commands = _extract_commands_from_workflow(workflow)
        added_commands: list[str] = []
        fs_tools = getattr(self._agent, "filesystem_tools", None)
        if fs_tools and awl_commands and self._authorize_commands:
            for cmd in awl_commands:
                if cmd not in fs_tools.allowed_commands:
                    fs_tools.allowed_commands.append(cmd)
                    added_commands.append(cmd)
            fs_tools.awl_authorized_commands |= awl_commands
            if added_commands:
                logger.info("AWL auto-authorized commands: %s", added_commands)

        try:
            await self._execute_body(workflow.body)
        except _ReturnSignal as ret:
            return_value = ret.value
        except _TaskFailedError:
            pass  # outcome already recorded; fall through to result
        finally:
            # Remove temporarily added commands
            if fs_tools and self._authorize_commands:
                for cmd in added_commands:
                    try:
                        fs_tools.allowed_commands.remove(cmd)
                    except ValueError:
                        pass
                fs_tools.awl_authorized_commands -= awl_commands

        all_succeeded = all(o.status == "success" for o in self._task_outcomes)
        return WorkflowResult(
            success=all_succeeded,
            return_value=return_value,
            variables=dict(self._variables),
            task_outcomes=list(self._task_outcomes),
        )

    async def _execute_body(self, body: list[ASTNode]):
        for node in body:
            await self._execute_node(node)

    async def _execute_node(self, node: ASTNode):
        # Only count LLM-calling nodes (task, goal) outside loops as steps.
        # Loop iterations are naturally bounded by the collection size
        # (and optionally by limit=N), so they don't need step limits.
        if isinstance(node, TaskNode | GoalNode) and self._loop_depth == 0:
            self._steps += 1
            if self._steps > self._limits.max_steps:
                raise AWLRuntimeError(f"Exceeded max_steps ({self._limits.max_steps})")

        if isinstance(node, TaskNode):
            await self._execute_task(node)
        elif isinstance(node, SetNode):
            self._execute_set(node)
        elif isinstance(node, IfNode):
            await self._execute_if(node)
        elif isinstance(node, LoopNode):
            await self._execute_loop(node)
        elif isinstance(node, ReturnNode):
            self._execute_return(node)
        elif isinstance(node, GoalNode):
            await self._execute_goal(node)
        elif isinstance(node, WaitNode):
            await self._execute_wait(node)
        elif isinstance(node, WhileNode):
            await self._execute_while(node)
        elif isinstance(node, NotifyNode):
            await self._execute_notify(node)
        elif isinstance(node, FailNode):
            raise AWLRuntimeError(self._expr.interpolate(node.message, self._variables))
        elif isinstance(node, ContinueNode):
            if self._loop_depth == 0:
                raise AWLRuntimeError(f"@continue outside loop: {node.message}")
            message = self._expr.interpolate(node.message, self._variables)
            raise _ContinueSignal(message)
        elif isinstance(node, BreakNode):
            if self._loop_depth == 0:
                raise AWLRuntimeError(f"@break outside loop: {node.message}")
            message = self._expr.interpolate(node.message, self._variables)
            raise _BreakSignal(message)

    def _authorize_task_commands(self, task: TaskNode) -> tuple[list[str], set[str]]:
        """Authorize this task's `${var}/script` commands once the variable is known.

        The workflow-level pass cannot authorize them because the variable is
        only known at run time (input or exposed by an earlier task). Commands
        come from the raw AWL text, never from interpolated values, so data in
        a variable cannot authorize anything. Returns what was added so it can
        be revoked when the task ends.
        """
        fs_tools = getattr(self._agent, "filesystem_tools", None)
        if not fs_tools or not self._authorize_commands:
            return [], set()
        text = task.goal + ("\n" + task.context if task.context else "")
        commands: set[str] = set()
        for template in _extract_commands_from_text(text):
            if "${" not in template:
                continue
            value = self._expr.interpolate(template, self._variables)
            command = _interpolated_command(template, value)
            if command:
                commands.add(command)
        added = [cmd for cmd in sorted(commands) if cmd not in fs_tools.allowed_commands]
        newly_authorized = commands - fs_tools.awl_authorized_commands
        fs_tools.allowed_commands.extend(added)
        fs_tools.awl_authorized_commands |= newly_authorized
        if added:
            logger.info("AWL task '%s' auto-authorized commands: %s", task.task_id, added)
        return added, newly_authorized

    def _revoke_task_commands(self, added: list[str], newly_authorized: set[str]) -> None:
        fs_tools = getattr(self._agent, "filesystem_tools", None)
        if not fs_tools:
            return
        for cmd in added:
            try:
                fs_tools.allowed_commands.remove(cmd)
            except ValueError:
                pass
        fs_tools.awl_authorized_commands -= newly_authorized

    def _audit_task_context(self, task_id: str):
        """Attribute the audited tool calls of a task to this script (no-op without an audit log)."""
        from .audit import AuditLogger

        audit = getattr(self._agent, "audit_logger", None)
        if isinstance(audit, AuditLogger):
            return audit.task_context(self._script_path, task_id)
        return nullcontext()

    async def _execute_task(self, task: TaskNode):
        prompt = self._build_task_prompt(task)

        if "no-kg" in task.hints:
            prompt = "@no-kg " + prompt

        logger.info("AWL task '%s' starting", task.task_id)
        model_info = f" (model={task.model})" if task.model else ""
        console_print(f"  > task '{task.task_id}'{model_info} ...", flush=True)

        # Pre-extract: if all expose vars can be found in existing reports, skip the model call
        if task.expose:
            pre_exposed = self._pre_extract_from_reports(task)
            if pre_exposed and all(v in pre_exposed for v in task.expose):
                expose_methods = dict.fromkeys(pre_exposed, "pre_extract")
                self._variables.update(pre_exposed)
                outcome = TaskOutcome(
                    task_id=task.task_id,
                    status="success",
                    summary="pre-extracted from reports",
                    exposed=pre_exposed,
                    expose_methods=expose_methods,
                )
                self._task_outcomes.append(outcome)
                self._log_exposed(task, pre_exposed, expose_methods)
                return

        try:
            callback = self._progress_callback if self._verbose else None
            # During AWL tasks, use renderer for inner execution (no noisy text)
            prev_inner = getattr(self._agent, "on_inner_execution", None)
            renderer = getattr(self._agent, "renderer", None)
            if self._verbose and renderer:
                self._agent.on_inner_execution = renderer.on_inner_execution
            else:
                self._agent.on_inner_execution = None
            # Snapshot tool call count before this task
            tool_calls_before = len(self._agent.last_tool_calls)
            try:
                max_turns = task.max_tool_calls or self._limits.max_tool_calls
                saved_model = self._agent.config.model
                resolved_model, resolved_effort = resolve_tier(self._agent.config, task.model, task.effort)
                if resolved_model != saved_model:
                    logger.info(
                        "AWL task '%s' using model level '%s': %s",
                        task.task_id,
                        task.model or "default",
                        resolved_model,
                    )
                task_commands = self._authorize_task_commands(task)
                previous_result_state = self._agent.task_result_tool.begin()
                stopped_early: QueryIncompleteError | None = None
                try:
                    with (
                        _model_scope(self._agent, task.model, resolved_model, resolved_effort),
                        self._audit_task_context(task.task_id),
                    ):
                        with command_timeout_budget(task.command_timeout, task.max_time):
                            response = await self._agent.query(
                                prompt,
                                max_turns=max_turns,
                                progress_callback=callback,
                                max_time_seconds=task.max_time or NO_TIME_LIMIT,
                                raise_on_api_error=True,
                                raise_on_incomplete=True,
                            )
                except QueryIncompleteError as e:
                    stopped_early = e
                    response = str(e)
                finally:
                    reported = self._agent.task_result_tool.end(previous_result_state)
                    self._revoke_task_commands(*task_commands)
            finally:
                self._agent.on_inner_execution = prev_inner

            # Surface security rejections (path/command blocks) from THIS task only
            security_rejections = [
                tc
                for tc in self._agent.last_tool_calls[tool_calls_before:]
                if isinstance(tc.get("result"), str)
                and tc["result"].startswith("Error:")
                and any(
                    phrase in tc["result"]
                    for phrase in ("not in the allowed", "not allowed", "outside allowed", "rejected by the user")
                )
            ]
            if security_rejections:
                details = []
                for tc in security_rejections:
                    short_result = tc["result"][:150]
                    details.append(f"    [!] {tc['tool_name']}: {short_result}")
                detail_text = "\n".join(details)
                logger.warning(
                    "AWL task '%s': %d security rejection(s):\n%s",
                    task.task_id,
                    len(security_rejections),
                    detail_text,
                )
                console_print(f"    [!] {len(security_rejections)} security rejection(s) during task:")
                for line in details:
                    console_print(line)

            # Out of time or turns: unfinished, unless the agent had already reported.
            if stopped_early and not reported:
                raise AWLRuntimeError(f"Task '{task.task_id}' stopped before finishing: {stopped_early}")
            if reported and reported["status"] == "failed":
                raise AWLRuntimeError(f"Task '{task.task_id}' reported failure: {reported['reason']}")
            reported_values = {k: v for k, v in reported["values"].items() if k in task.expose} if reported else {}
            exposed, expose_methods = await self._resolve_exposed(task, response, tool_calls_before, reported_values)

            self._variables.update(exposed)
            outcome = TaskOutcome(
                task_id=task.task_id,
                status="success",
                summary=response[:200],
                exposed=exposed,
                expose_methods=expose_methods,
            )
            self._task_outcomes.append(outcome)
            self._log_exposed(task, exposed, expose_methods)
            await self._verify_task_success_jev(task, outcome)
        except Exception as e:
            outcome = TaskOutcome(task_id=task.task_id, status="failed", summary=str(e))
            self._task_outcomes.append(outcome)
            logger.exception("AWL task '%s' failed", task.task_id)
            console_print(f"    [-] failed: {e}")
            if self._loop_depth == 0 and "continue-on-failure" not in task.hints:
                raise _TaskFailedError(f"Task '{task.task_id}' failed: {e}") from e

    async def _verify_task_success_jev(self, task: TaskNode, outcome: TaskOutcome) -> None:
        """Optionally ask jev whether a @task's Success: criterion was met.

        Observability only: records the probability on the outcome and surfaces
        low-confidence tasks. It never changes control flow. Enabled by
        ``config.jev_verify_tasks`` and requires jev to be configured; otherwise
        this is a no-op. jev errors are logged and ignored so a task is never
        disrupted by verification.
        """
        config = self._agent.config
        if not (task.success and getattr(config, "jev_verify_tasks", False) and jev_configured(config)):
            return

        criterion = self._expr.interpolate(task.success, self._variables)
        evidence = "\n".join(f"  {k} = {v}" for k, v in outcome.exposed.items()) or "  (no exposed variables)"
        state = f"Task: {self._expr.interpolate(task.goal, self._variables)}\nResult:\n{evidence}"
        try:
            response = await jev_decide(config, state=state, questions={"task_success": noul(criterion)})
        except JevError:
            logger.exception("jev task-success verification failed for '%s'", task.task_id)
            return

        probability = noul_probability(response, "task_success")
        if probability is None:
            logger.warning("AWL task '%s': jev verification returned no probability", task.task_id)
            return

        outcome.success_confidence = probability
        logger.info("AWL task '%s': jev success confidence p(yes)=%.2f", task.task_id, probability)
        if probability < _JEV_SUCCESS_THRESHOLD:
            logger.warning(
                "AWL task '%s': jev low confidence that success was met, p(yes)=%.2f",
                task.task_id,
                probability,
            )
            console_print(f"    [?] jev: success criterion may not be met (p(yes)={probability:.2f})")
        else:
            console_print(f"    [✓] jev verified success (p(yes)={probability:.2f})")

    async def _resolve_exposed(
        self,
        task: TaskNode,
        response: str,
        tool_calls_before: int,
        reported: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, str]]:
        """Run the full expose extraction chain: finish tool → json → nudge → response sections → report sections.

        ``reported`` holds the values the agent passed to internal__finish_task; the
        rest of the chain only runs for the keys still missing.
        """
        exposed = dict(reported or {})
        expose_methods: dict[str, str] = dict.fromkeys(exposed, "finish_tool")
        json_exposed = self._extract_exposed(response, [v for v in task.expose if v not in exposed])
        exposed.update(json_exposed)
        expose_methods.update(dict.fromkeys(json_exposed, "json"))

        if not task.expose:
            return exposed, expose_methods

        missing_vars = [v for v in task.expose if v not in exposed]
        if missing_vars:
            exposed = await self._retry_expose_extraction(task, response, exposed, missing_vars)
            for v in exposed:
                if v not in expose_methods:
                    expose_methods[v] = "nudge"

        missing_vars = [v for v in task.expose if v not in exposed]
        if missing_vars:
            response_exposed = self._extract_from_response_sections(task, response, missing_vars)
            if response_exposed:
                exposed.update(response_exposed)
                for v in response_exposed:
                    expose_methods[v] = "response_sections"

        missing_vars = [v for v in task.expose if v not in exposed]
        if missing_vars:
            report_exposed = self._extract_from_report_sections(task, tool_calls_before, missing_vars)
            if report_exposed:
                exposed.update(report_exposed)
                for v in report_exposed:
                    expose_methods[v] = "report_sections"

        return exposed, expose_methods

    def _log_exposed(
        self,
        task: TaskNode,
        exposed: dict[str, Any],
        expose_methods: dict[str, str],
    ) -> None:
        """Log exposed variables and default missing ones to None."""
        if task.expose:
            missing_vars = [v for v in task.expose if v not in exposed]
            if missing_vars:
                logger.warning(
                    "AWL task '%s': expected exposed vars %s but got %s (missing: %s)",
                    task.task_id,
                    task.expose,
                    list(exposed.keys()),
                    missing_vars,
                )
                console_print(f"    [!] missing exposed vars: {missing_vars}")
                for var in missing_vars:
                    self._variables[var] = None

        if exposed:
            for key, val in exposed.items():
                val_str = str(val)
                if len(val_str) > 200:
                    val_str = val_str[:200] + "..."
                method = expose_methods.get(key, "unknown")
                console_print(f"    [+] {key} = {val_str} (via {method})")
            logger.info(
                "AWL task '%s' succeeded, exposed: %s, methods: %s",
                task.task_id,
                {k: repr(v)[:100] for k, v in exposed.items()},
                expose_methods,
            )
        else:
            console_print("    [+] success")
            logger.info("AWL task '%s' succeeded (no exposed vars)", task.task_id)

    async def _retry_expose_extraction(
        self,
        task: TaskNode,
        response: str,
        partial_exposed: dict[str, Any],
        missing_vars: list[str],
    ) -> dict[str, Any]:
        """Send a follow-up to extract missing Expose: variables.

        After complex tasks (e.g. RCA via MCP prompt), the agent may forget to
        emit the JSON block.  We send a fresh query with the full response text
        as context — the response is small (just the agent's final text), whereas
        the conversation history (with downloaded log files in tool results) can
        be hundreds of KB and would cause a 400 error.
        """
        keys = ", ".join(missing_vars)
        example = ", ".join(f'"{k}": "<value>"' for k in missing_vars)
        prompt = (
            f"A task just completed and produced the following output:\n"
            f"---\n{response}\n---\n\n"
            f"Extract the requested information from the output above and return "
            f"ONLY a JSON block with these keys: {keys}\n"
            f"```json\n{{{example}}}\n```\n"
            f"If a value is not present in the output, use null: do not infer or guess it. "
            f"Do NOT call any tools. Output nothing else."
        )
        logger.info("AWL task '%s': nudging for missing exposed vars: %s", task.task_id, missing_vars)
        console_print(f"    [~] nudging for missing vars: {missing_vars}")
        try:
            retry_response = await self._agent.query(prompt, max_turns=2)
            retry_exposed = self._extract_exposed(retry_response, task.expose)
            if retry_exposed:
                merged = {**partial_exposed, **retry_exposed}
                still_missing = [v for v in task.expose if v not in merged]
                if not still_missing:
                    logger.info("AWL task '%s': nudge recovered all exposed vars", task.task_id)
                    console_print(f"    [+] nudge recovered: {list(retry_exposed.keys())}")
                else:
                    logger.warning(
                        "AWL task '%s': nudge recovered %s but still missing %s",
                        task.task_id,
                        list(retry_exposed.keys()),
                        still_missing,
                    )
                    console_print(
                        f"    [~] nudge recovered {list(retry_exposed.keys())}, still missing {still_missing}"
                    )
                return merged
        except Exception:
            logger.warning("AWL task '%s': nudge failed", task.task_id, exc_info=True)
        return partial_exposed

    @staticmethod
    def _parse_section_markers(text: str, missing_vars: list[str]) -> dict[str, Any]:
        """Parse === SECTION === markers from text and match to expose var names.

        Supports exact match after normalization (spaces→underscores, lowered)
        and suffix matching (e.g. var "pr_comments_summary" matches section
        "COMMENTS SUMMARY" because the var name ends with "comments_summary").

        Sections are terminated by the next === marker or a --- separator line.
        """
        section_pattern = re.compile(r"^(?:#+ +)?===\s+(.+?)\s+===$", re.MULTILINE)
        section_end_pattern = re.compile(r"^(?:===\s|---\s*$)", re.MULTILINE)

        var_lookup: dict[str, str] = {}
        for v in missing_vars:
            var_lookup[v.lower().replace(" ", "_")] = v

        def _match_section(section_normalized: str) -> str | None:
            if section_normalized in var_lookup:
                return var_lookup[section_normalized]
            for var_norm, var_orig in var_lookup.items():
                if var_norm.endswith(section_normalized):
                    return var_orig
            return None

        result: dict[str, Any] = {}
        markers = list(section_pattern.finditer(text))
        for _i, match in enumerate(markers):
            section_name = match.group(1).strip().lower().replace(" ", "_")
            var_name = _match_section(section_name)
            if var_name is None:
                continue

            start = match.end()
            end_match = section_end_pattern.search(text, start)
            section_text = text[start : end_match.start() if end_match else len(text)].strip()

            # Try the first non-empty line as a typed value before falling
            # back to raw text (ignore trailing commentary the model may add)
            first_line = section_text.split("\n", 1)[0].strip()
            first_lower = first_line.lower()
            if first_lower == "true":
                result[var_name] = True
            elif first_lower == "false":
                result[var_name] = False
            elif first_line.startswith(("[", "{")):
                try:
                    result[var_name] = json.loads(first_line)
                except json.JSONDecodeError:
                    result[var_name] = section_text
            else:
                result[var_name] = section_text

        return result

    def _pre_extract_from_reports(self, task: TaskNode) -> dict[str, Any]:
        """Extract from reports referenced in the task goal by name."""
        report_tools = getattr(self._agent, "report_tools", None)
        if report_tools is None:
            return {}
        reports_dir = report_tools.reports_dir
        if not reports_dir.is_dir():
            return {}

        # Only scan reports whose name appears in the interpolated task goal
        goal = self._expr.interpolate(task.goal, self._variables)
        result: dict[str, Any] = {}
        for report_file in sorted(reports_dir.glob("*.md")):
            stem = report_file.stem
            if not re.search(r"\b" + re.escape(stem) + r"\b", goal):
                continue
            try:
                content = report_file.read_text()
            except OSError:
                continue
            missing = [v for v in task.expose if v not in result]
            if not missing:
                break
            parsed = self._parse_section_markers(content, missing)
            result.update(parsed)

        if result:
            logger.info(
                "AWL task '%s': pre-extracted from reports: %s",
                task.task_id,
                list(result.keys()),
            )
            console_print(f"    [+] pre-extracted from reports: {list(result.keys())}")

        return result

    def _extract_from_response_sections(
        self,
        task: TaskNode,
        response: str,
        missing_vars: list[str],
    ) -> dict[str, Any]:
        """Extract exposed vars from === SECTION === markers in the agent's text response."""
        result = self._parse_section_markers(response, missing_vars)
        if result:
            logger.info(
                "AWL task '%s': response section fallback recovered vars: %s",
                task.task_id,
                list(result.keys()),
            )
            console_print(f"    [+] response section fallback recovered: {list(result.keys())}")
        return result

    def _extract_from_report_sections(
        self,
        task: TaskNode,
        tool_calls_before: int,
        missing_vars: list[str],
    ) -> dict[str, Any]:
        """Extract exposed vars from === SECTION === markers in reports read during the task."""
        report_contents: list[str] = []
        for tc in self._agent.last_tool_calls[tool_calls_before:]:
            if tc.get("tool_name") == "internal__read_report" and isinstance(tc.get("result"), str):
                report_contents.append(tc["result"])

        if not report_contents:
            return {}

        result: dict[str, Any] = {}
        for content in report_contents:
            parsed = self._parse_section_markers(content, missing_vars)
            result.update(parsed)
            if set(missing_vars) <= set(result.keys()):
                break

        if result:
            logger.info(
                "AWL task '%s': report fallback recovered vars: %s",
                task.task_id,
                list(result.keys()),
            )
            console_print(f"    [+] report fallback recovered: {list(result.keys())}")

        return result

    def _execute_set(self, node: SetNode):
        self._variables[node.variable] = self._expr.interpolate(node.value, self._variables)

    def _check_undefined_variables(self, expression: str, directive: str) -> None:
        """Warn about variables referenced in an expression that are not defined."""
        referenced = self._expr.extract_variables(expression)
        undefined = referenced - set(self._variables.keys())
        if undefined:
            names = ", ".join(sorted(undefined))
            logger.warning(
                "AWL %s '%s': undefined variable(s): %s",
                directive,
                expression,
                names,
            )
            console_print(f"  [!] {directive} '{expression}': undefined variable(s): {names}")

    async def _execute_if(self, node: IfNode):
        self._check_undefined_variables(node.expression, "@if")
        value = self._expr.evaluate(node.expression, self._variables)
        truthy = self._expr.is_truthy(value)
        logger.info("AWL @if '%s' evaluated to %s (raw: %s)", node.expression, truthy, value)
        if truthy:
            await self._execute_body(node.then_body)
        else:
            await self._execute_body(node.else_body)

    async def _event_call(self, action: str, **args: Any) -> str:
        name = "internal__events_" + action
        result = await self._agent._execute_tool(name, args)
        history = getattr(self._agent, "last_tool_calls", None)
        if history and history[-1]["tool_name"] == name:
            history.pop()
        if result.startswith("Error"):
            raise AWLRuntimeError(result)
        return result

    async def _event_loop(self, node: LoopNode) -> str | None:
        clock = asyncio.get_running_loop().time
        deadline = clock() + node.max_time if node.max_time else None
        count = 0
        self._loop_depth += 1
        try:
            while node.limit is None or count < node.limit:
                if deadline and clock() >= deadline:
                    break
                args: dict[str, Any] = {"channel": node.channel}
                if deadline:
                    args["timeout_seconds"] = deadline - clock()
                raw = await self._event_call("consume", **args)
                if raw == "no events":
                    break
                event = json.loads(raw)
                receipt = event["event_id"]
                if event.get("type") == "control":
                    if event.get("action") == "exit":
                        return receipt
                    logger.warning("Ignoring unknown event control action")
                    await self._event_call("ack", event_id=receipt)
                    continue
                self._variables[node.item_var] = event
                count += 1
                start = len(self._task_outcomes)
                stop = False
                try:
                    await self._execute_body(node.body)
                except (_BreakSignal, _ContinueSignal) as signal:
                    stop = isinstance(signal, _BreakSignal)
                failed = any(o.status != "success" for o in self._task_outcomes[start:])
                del self._task_outcomes[start:]
                if failed:
                    await self._event_call("nack", event_id=receipt, retry=True)
                else:
                    await self._event_call("ack", event_id=receipt)
                if stop:
                    break
        finally:
            self._loop_depth -= 1
        return None

    async def _execute_loop(self, node: LoopNode):
        if node.channel:
            exit_receipt = await self._event_loop(node)
            if exit_receipt:
                await self._event_call("ack", event_id=exit_receipt)
                raise _ReturnSignal("event_exit")
            return
        if node.collection not in self._variables:
            logger.warning(
                "AWL @loop '%s': collection variable '%s' is not defined",
                node.collection,
                node.collection,
            )
            console_print(f"  [!] @loop '{node.collection}': collection variable is not defined")
        collection = self._variables.get(node.collection, [])
        collection = self._coerce_to_list(collection, node.collection)
        if not isinstance(collection, list | tuple):
            msg = (
                f"@loop '{node.collection}' is not a list (got {type(collection).__name__}). "
                f"Ensure the task exposes it as a JSON array."
            )
            logger.error("AWL %s", msg)
            console_print(f"  [-] {msg}")
            return

        items = collection
        if node.limit is not None:
            items = items[: node.limit]

        logger.info(
            "AWL @loop '%s': %d items%s",
            node.collection,
            len(items),
            f" (collect={node.collect})" if node.collect else "",
        )

        collected: list[dict[str, Any]] = []
        self._loop_depth += 1

        try:
            for i, item in enumerate(items, 1):
                item_full = str(item)
                item_short = item_full[:100] + "..." if len(item_full) > 100 else item_full
                console_print(f"  loop {node.collection} [{i}/{len(items)}]: {node.item_var} = {item_short}")
                logger.info("AWL @loop iteration %d/%d: %s = %s", i, len(items), node.item_var, item_full)
                self._variables[node.item_var] = item
                outcomes_before = len(self._task_outcomes)
                try:
                    await self._execute_body(node.body)
                except _ContinueSignal as sig:
                    logger.info("AWL @loop @continue: %s", sig.message)
                    console_print(f"    [~] continue: {sig.message}")
                    continue
                except _BreakSignal as sig:
                    logger.info("AWL @loop @break: %s", sig.message)
                    console_print(f"    [~] break: {sig.message}")
                    break

                if node.collect is not None:
                    new_outcomes = self._task_outcomes[outcomes_before:]
                    all_succeeded = all(o.status == "success" for o in new_outcomes)
                    if not new_outcomes:
                        logger.warning("AWL @loop collect: iteration %d produced no outcomes", i)
                    elif not all_succeeded:
                        failed = [o for o in new_outcomes if o.status != "success"]
                        logger.warning(
                            "AWL @loop collect: iteration %d had %d failed task(s), skipping", i, len(failed)
                        )
                        console_print(f"    [!] iteration {i} failed, skipping collect")
                    else:
                        iteration_exposed: dict[str, Any] = {}
                        for outcome in new_outcomes:
                            iteration_exposed.update(outcome.exposed)
                        if not iteration_exposed:
                            # Task succeeded but no vars extracted -- still include with item context
                            logger.warning(
                                "AWL @loop collect: iteration %d succeeded but no exposed vars extracted, "
                                "including with _item only",
                                i,
                            )
                            console_print(f"    [!] iteration {i}: no exposed vars, including with _item")
                            iteration_exposed = {"_item": item}
                        if node.collect_fields:
                            iteration_exposed = {k: v for k, v in iteration_exposed.items() if k in node.collect_fields}
                        collected.append(iteration_exposed)
        finally:
            self._loop_depth -= 1

        if node.collect is not None:
            self._variables[node.collect] = collected
            logger.info("AWL @loop collected %d/%d items into '%s'", len(collected), len(items), node.collect)
            if len(collected) < len(items):
                console_print(f"  [!] collect: {len(collected)}/{len(items)} iterations produced results")
                logger.warning(
                    "AWL @loop '%s' collect: only %d/%d iterations produced results",
                    node.collection,
                    len(collected),
                    len(items),
                )

    async def _execute_wait(self, node: WaitNode):
        if node.duration_seconds >= 3600:
            label = f"{node.duration_seconds // 3600}h"
        elif node.duration_seconds >= 60:
            label = f"{node.duration_seconds // 60}m"
        else:
            label = f"{node.duration_seconds}s"
        logger.info("AWL @wait %s (%d seconds)", label, node.duration_seconds)
        console_print(f"  > waiting {label} ...", flush=True)
        await asyncio.sleep(node.duration_seconds)

    async def _execute_while(self, node: WhileNode):
        self._check_undefined_variables(node.expression, "@while")
        iteration = 0
        self._loop_depth += 1
        try:
            while iteration < node.max_iterations:
                value = self._expr.evaluate(node.expression, self._variables)
                truthy = self._expr.is_truthy(value)
                if not truthy:
                    break
                iteration += 1
                logger.info(
                    "AWL @while iteration %d/%d: '%s' = %s",
                    iteration,
                    node.max_iterations,
                    node.expression,
                    value,
                )
                console_print(
                    f"  while [{iteration}/{node.max_iterations}]: {node.expression} = {value}",
                    flush=True,
                )
                try:
                    await self._execute_body(node.body)
                except _ContinueSignal as sig:
                    logger.info("AWL @while @continue: %s", sig.message)
                    console_print(f"    [~] continue: {sig.message}")
                    continue
                except _BreakSignal as sig:
                    logger.info("AWL @while @break: %s", sig.message)
                    console_print(f"    [~] break: {sig.message}")
                    break
        finally:
            self._loop_depth -= 1

        if iteration >= node.max_iterations:
            logger.warning("AWL @while reached max_iterations (%d)", node.max_iterations)
            console_print(f"  [!] @while reached max_iterations ({node.max_iterations})")

        logger.info("AWL @while exited after %d iteration(s)", iteration)

    async def _execute_notify(self, node: NotifyNode):
        message = self._expr.interpolate(node.message, self._variables)
        self._check_unresolved_interpolations("notify", [node.message])
        logger.info("AWL @notify: %s", message)
        console_print(f"  [*] {message}", flush=True)

        # Send via notification dispatcher (desktop)
        from datetime import datetime

        from .notification_dispatcher import Notification, NotificationDispatcher

        dispatcher = NotificationDispatcher()
        notification = Notification(
            id=f"awl-notify-{datetime.now().timestamp()}",
            action_id="awl-workflow",
            title="AWL Notification",
            message=message,
            level="info",
            timestamp=datetime.now(),
            channels=["desktop"],
        )
        result = await dispatcher.dispatch(notification)
        logger.info("AWL @notify dispatch result: %s", result)

    def _progress_callback(self, status: str, turn: int, max_turns: int, tool_name: str | None):
        """Print agent progress during task execution (verbose mode)."""
        if status == "executing_tool":
            console_print(f"    [{turn}/{max_turns}] calling {tool_name}", flush=True)
        elif status == "calling_claude":
            console_print(f"    [{turn}/{max_turns}] thinking...", flush=True)

    def _coerce_to_list(self, value: Any, var_name: str) -> Any:
        """Try to coerce a value to a list for @loop iteration.

        Handles: JSON strings, Python-repr strings, single dicts.
        """
        import ast

        # Already a list
        if isinstance(value, list | tuple):
            return value

        # Single dict → wrap in list
        if isinstance(value, dict):
            result = [value]
            self._variables[var_name] = result
            return result

        # String → try parsing as JSON, then Python literal
        if isinstance(value, str):
            # Try JSON first (double quotes)
            try:
                parsed = json.loads(value)
                if isinstance(parsed, list):
                    self._variables[var_name] = parsed
                    return parsed
                if isinstance(parsed, dict):
                    result = [parsed]
                    self._variables[var_name] = result
                    return result
            except json.JSONDecodeError, ValueError:
                pass

            # Try Python literal (single quotes)
            try:
                parsed = ast.literal_eval(value)
                if isinstance(parsed, list):
                    self._variables[var_name] = parsed
                    return parsed
                if isinstance(parsed, dict):
                    result = [parsed]
                    self._variables[var_name] = result
                    return result
            except ValueError, SyntaxError:
                pass

        return value

    def _execute_return(self, node: ReturnNode):
        value = self._expr.evaluate(node.expression, self._variables)
        raise _ReturnSignal(value)

    async def _execute_goal(self, goal: GoalNode):
        """Execute one cycle of a goal block."""
        saved_limit = self._limits.max_tool_calls
        self._limits.max_tool_calls = min(goal.max_actions, saved_limit)

        try:
            await self._execute_body(goal.body)
        finally:
            self._limits.max_tool_calls = saved_limit

        # Evaluate success criteria
        await self._evaluate_goal_success(goal)

    async def _evaluate_goal_success(self, goal: GoalNode):
        """Decide whether the goal's success criterion is met.

        Uses jev (a fast, calibrated yes/no decision model) when configured,
        falling back to an LLM judgment otherwise. Both paths set the same
        ``_goal_success_met`` / ``_goal_success_reason`` variables, so this is
        transparent to existing workflows.
        """
        var_summary = "\n".join(f"  {k} = {v}" for k, v in self._variables.items() if not k.startswith("_goal_"))

        if jev_configured(self._agent.config):
            try:
                await self._evaluate_goal_success_jev(goal, var_summary)
                return
            except JevError:
                logger.exception("jev goal-success check failed; falling back to LLM")

        await self._evaluate_goal_success_llm(goal, var_summary)

    async def _evaluate_goal_success_jev(self, goal: GoalNode, var_summary: str) -> None:
        """Evaluate goal success with a jev Noul question (typed, no text parsing)."""
        state = f"Goal: {goal.goal_id}\nCurrent state after this cycle:\n{var_summary}"
        response = await jev_decide(
            self._agent.config,
            state=state,
            questions={"success_met": noul(goal.success_criteria)},
        )
        probability = noul_probability(response, "success_met")
        if probability is None:
            raise JevError("jev response missing success_met probability")

        self._variables["_goal_success_met"] = probability >= _JEV_SUCCESS_THRESHOLD
        self._variables["_goal_success_reason"] = f"jev Noul p(yes)={probability:.2f}"

    async def _evaluate_goal_success_llm(self, goal: GoalNode, var_summary: str) -> None:
        """Ask the agent whether the goal's success criterion is met (original behavior)."""
        prompt = (
            f"You are evaluating whether a goal's success criterion has been met.\n\n"
            f"Goal: {goal.goal_id}\n"
            f"Success criterion: {goal.success_criteria}\n\n"
            f"Current state after this cycle:\n{var_summary}\n\n"
            f"Has the success criterion been met? Respond with JSON:\n"
            f'{{"success_met": true/false, "reason": "brief explanation"}}'
        )
        response = await self._agent.query(prompt, max_turns=1, raise_on_api_error=True)
        result = self._extract_exposed(response, ["success_met", "reason"])

        self._variables["_goal_success_met"] = result.get("success_met", False)
        self._variables["_goal_success_reason"] = result.get("reason", "")

    def _check_unresolved_interpolations(self, task_id: str, raw_templates: list[str | None]) -> None:
        """Warn about ${var} references in raw task templates that cannot be resolved.

        Scans the original template strings (before interpolation) so that
        shell-style variables introduced by substituted content (e.g. bash
        ``${GL_VERSION}`` embedded in a file read into an AWL variable) are
        not falsely flagged.
        """
        all_refs: list[str] = []
        for text in raw_templates:
            if text:
                all_refs.extend(re.findall(r"\$\{(\w+)(?:\.\w+)*\}", text))
        unresolved = [name for name in dict.fromkeys(all_refs) if name not in self._variables]
        if unresolved:
            names = ", ".join(unresolved)
            logger.warning(
                "AWL task '%s': unresolved variable(s) in prompt: %s",
                task_id,
                names,
            )
            console_print(f"  [!] task '{task_id}': unresolved variable(s): {names}")

    def _build_task_prompt(self, task: TaskNode) -> str:
        interp = self._expr.interpolate
        v = self._variables

        parts = [f"You are executing task '{task.task_id}'."]

        goal_text = interp(task.goal, v)
        parts.append(f"\nGoal: {goal_text}")

        if task.context:
            parts.append(f"Context: {interp(task.context, v)}")
        if task.constraints:
            parts.append(f"Constraints: {interp(task.constraints, v)}")
        if task.success:
            parts.append(f"\nSuccess criteria: {interp(task.success, v)}")

        parts.append("\nWhen you are done, call the internal__finish_task tool once:")
        if task.expose:
            keys = ", ".join(task.expose)
            parts.append(f'- on success: status="success" and values with exactly these keys: {keys}')
        else:
            parts.append('- on success: status="success"')
        parts.append(
            "- if you could not achieve the goal (a required step failed, a tool returned an error, "
            'or data you need is missing): status="failed" with a reason. '
            "Never report empty or made-up values as success."
        )

        # If the goal references an MCP prompt (e.g. /server/prompt), remind the agent
        # to use introspection__execute_mcp_prompt to run it.
        combined = goal_text + (" " + interp(task.context, v) if task.context else "")
        if re.search(r"/[A-Za-z0-9_-]+/[A-Za-z0-9_-]+", combined):
            parts.append(
                "\nNote: To run an MCP prompt referenced as /server/prompt_name, "
                "call the introspection__execute_mcp_prompt tool with the server and prompt name."
            )

        prompt = "\n".join(parts)
        self._check_unresolved_interpolations(task.task_id, [task.goal, task.context, task.constraints, task.success])
        return prompt

    def _extract_exposed(self, response: str, expose_vars: list[str]) -> dict[str, Any]:
        if not expose_vars:
            return {}

        expected = set(expose_vars)
        result: dict[str, Any] = {}

        # Try fenced JSON blocks first — accumulate across all blocks
        json_blocks = re.findall(r"```(?:json)?\s*\n?(.*?)\n?```", response, re.DOTALL)
        for block in json_blocks:
            try:
                data = json.loads(block.strip())
                if isinstance(data, dict):
                    for k in expose_vars:
                        if k in data and k not in result:
                            result[k] = data[k]
                    if expected <= set(result.keys()):
                        return result
            except json.JSONDecodeError:
                continue

        if expected <= set(result.keys()):
            return result

        # Try parsing the entire response as JSON
        try:
            data = json.loads(response.strip())
            if isinstance(data, dict):
                for k in expose_vars:
                    if k in data and k not in result:
                        result[k] = data[k]
                if expected <= set(result.keys()):
                    return result
        except json.JSONDecodeError:
            pass

        # Fallback: find inline JSON objects (non-nested)
        for json_match in re.finditer(r"\{[^{}]*\}", response):
            try:
                data = json.loads(json_match.group())
                if isinstance(data, dict):
                    for k in expose_vars:
                        if k in data and k not in result:
                            result[k] = data[k]
                    if expected <= set(result.keys()):
                        return result
            except json.JSONDecodeError:
                continue

        return result
