"""Tests for AWL runtime engine"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from ai_assist.awl_ast import (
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
from ai_assist.awl_runtime import (
    AWL_MODEL_LEVELS,
    AWLRuntime,
    AWLRuntimeError,
    RuntimeLimits,
    _compute_input_variables,
    _extract_commands_from_workflow,
    _resolve_model_level,
    _validate_workflow_efforts,
    _validate_workflow_models,
    resolve_tier,
    validate_workflow_variables,
)
from ai_assist.jev_client import JevError
from ai_assist.task_result_tool import TaskResultTool


@pytest.fixture
def mock_agent():
    agent = MagicMock()
    agent.query = AsyncMock()
    agent.config.model = "claude-sonnet-4-6"
    agent.config.model_tiers = {}
    # jev off by default so goal-success tests use the LLM path (see the
    # jev-specific tests below for the configured path).
    agent.config.jev_enabled = False
    agent.config.jev_api_key = None
    agent.config.jev_verify_tasks = False
    agent.task_result_tool = TaskResultTool()
    return agent


@pytest.fixture
def runtime(mock_agent):
    return AWLRuntime(mock_agent)


@pytest.mark.asyncio
async def test_execute_single_task(mock_agent, runtime):
    mock_agent.query.return_value = 'Found the server.\n```json\n{"server_file": "cmd/server/main.go"}\n```'
    workflow = WorkflowNode(
        body=[
            TaskNode(
                task_id="find_server",
                goal="Find the HTTP server.",
                success="Identify the file.",
                expose=["server_file"],
            ),
        ]
    )
    result = await runtime.execute(workflow)
    assert result.success is True
    assert result.variables["server_file"] == "cmd/server/main.go"
    assert len(result.task_outcomes) == 1
    assert result.task_outcomes[0].status == "success"


@pytest.mark.asyncio
async def test_execute_task_with_return(mock_agent, runtime):
    mock_agent.query.return_value = '```json\n{"server_file": "main.go"}\n```'
    workflow = WorkflowNode(
        body=[
            TaskNode(task_id="t1", goal="Find server.", expose=["server_file"]),
            ReturnNode(expression="server_file"),
        ]
    )
    result = await runtime.execute(workflow)
    assert result.return_value == "main.go"


@pytest.mark.asyncio
async def test_execute_set_and_interpolation(mock_agent, runtime):
    mock_agent.query.return_value = '```json\n{"target_file": "main.go"}\n```'
    workflow = WorkflowNode(
        body=[
            SetNode(variable="target", value="HTTP server"),
            TaskNode(task_id="find", goal="Find ${target}.", expose=["target_file"]),
        ]
    )
    result = await runtime.execute(workflow)
    assert result.variables["target"] == "HTTP server"
    assert "HTTP server" in mock_agent.query.call_args[1].get("prompt", mock_agent.query.call_args[0][0])


@pytest.mark.asyncio
async def test_execute_if_true_branch(mock_agent, runtime):
    mock_agent.query.return_value = '```json\n{"analysis": "done"}\n```'
    workflow = WorkflowNode(
        body=[
            IfNode(
                expression="handlers",
                then_body=[TaskNode(task_id="analyze", goal="Analyze.", expose=["analysis"])],
                else_body=[TaskNode(task_id="search", goal="Search.", expose=["found"])],
            ),
        ]
    )
    result = await runtime.execute(workflow, variables={"handlers": ["a", "b"]})
    assert result.variables.get("analysis") == "done"
    assert "found" not in result.variables


@pytest.mark.asyncio
async def test_execute_if_false_branch(mock_agent, runtime):
    mock_agent.query.return_value = '```json\n{"found": "yes"}\n```'
    workflow = WorkflowNode(
        body=[
            IfNode(
                expression="handlers",
                then_body=[TaskNode(task_id="analyze", goal="Analyze.", expose=["analysis"])],
                else_body=[TaskNode(task_id="search", goal="Search.", expose=["found"])],
            ),
        ]
    )
    result = await runtime.execute(workflow, variables={"handlers": []})
    assert result.variables.get("found") == "yes"
    assert "analysis" not in result.variables


@pytest.mark.asyncio
async def test_execute_loop(mock_agent, runtime):
    call_count = 0

    async def mock_query(prompt, **kwargs):
        nonlocal call_count
        call_count += 1
        return f'{{"handler_summary": "summary_{call_count}"}}'

    mock_agent.query = AsyncMock(side_effect=mock_query)
    workflow = WorkflowNode(
        body=[
            LoopNode(
                collection="handlers",
                item_var="handler",
                limit=None,
                body=[TaskNode(task_id="inspect", goal="Inspect ${handler}.", expose=["handler_summary"])],
            ),
        ]
    )
    await runtime.execute(workflow, variables={"handlers": ["h1", "h2", "h3"]})
    assert mock_agent.query.call_count == 3


@pytest.mark.asyncio
async def test_execute_loop_with_limit(mock_agent, runtime):
    mock_agent.query.return_value = '{"handler_summary": "done"}'
    workflow = WorkflowNode(
        body=[
            LoopNode(
                collection="handlers",
                item_var="handler",
                limit=2,
                body=[TaskNode(task_id="inspect", goal="Inspect ${handler}.", expose=["handler_summary"])],
            ),
        ]
    )
    await runtime.execute(workflow, variables={"handlers": ["h1", "h2", "h3", "h4", "h5"]})
    assert mock_agent.query.call_count == 2


@pytest.mark.asyncio
async def test_execute_loop_collect(mock_agent, runtime):
    call_count = 0

    async def mock_query(prompt, **kwargs):
        nonlocal call_count
        call_count += 1
        return f'{{"summary": "summary_{call_count}", "priority": "p{call_count}"}}'

    mock_agent.query = AsyncMock(side_effect=mock_query)
    workflow = WorkflowNode(
        body=[
            LoopNode(
                collection="items",
                item_var="item",
                collect="results",
                body=[TaskNode(task_id="analyze", goal="Analyze ${item}.", expose=["summary", "priority"])],
            ),
        ]
    )
    result = await runtime.execute(workflow, variables={"items": ["a", "b", "c"]})
    assert "results" in result.variables
    results = result.variables["results"]
    assert len(results) == 3
    assert results[0] == {"summary": "summary_1", "priority": "p1"}
    assert results[1] == {"summary": "summary_2", "priority": "p2"}
    assert results[2] == {"summary": "summary_3", "priority": "p3"}


@pytest.mark.asyncio
async def test_execute_loop_collect_with_limit(mock_agent, runtime):
    mock_agent.query.return_value = '{"summary": "done"}'
    workflow = WorkflowNode(
        body=[
            LoopNode(
                collection="items",
                item_var="item",
                limit=2,
                collect="results",
                body=[TaskNode(task_id="analyze", goal="Analyze ${item}.", expose=["summary"])],
            ),
        ]
    )
    result = await runtime.execute(workflow, variables={"items": ["a", "b", "c", "d"]})
    assert len(result.variables["results"]) == 2


@pytest.mark.asyncio
async def test_execute_loop_collect_fields(mock_agent, runtime):
    call_count = 0

    async def mock_query(prompt, **kwargs):
        nonlocal call_count
        call_count += 1
        return f'{{"summary": "summary_{call_count}", "priority": "p{call_count}", "extra": "ignore"}}'

    mock_agent.query = AsyncMock(side_effect=mock_query)
    workflow = WorkflowNode(
        body=[
            LoopNode(
                collection="items",
                item_var="item",
                collect="results",
                collect_fields=["summary"],
                body=[TaskNode(task_id="analyze", goal="Analyze ${item}.", expose=["summary", "priority", "extra"])],
            ),
        ]
    )
    result = await runtime.execute(workflow, variables={"items": ["a", "b"]})
    results = result.variables["results"]
    assert len(results) == 2
    assert results[0] == {"summary": "summary_1"}
    assert results[1] == {"summary": "summary_2"}


@pytest.mark.asyncio
async def test_execute_loop_collect_skips_failed_tasks(mock_agent, runtime):
    call_count = 0

    async def mock_query(prompt, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 2:
            raise Exception("API Error")
        return f'{{"summary": "ok_{call_count}"}}'

    mock_agent.query = AsyncMock(side_effect=mock_query)
    workflow = WorkflowNode(
        body=[
            LoopNode(
                collection="items",
                item_var="item",
                collect="results",
                body=[TaskNode(task_id="analyze", goal="Analyze ${item}.", expose=["summary"])],
            ),
        ]
    )
    result = await runtime.execute(workflow, variables={"items": ["a", "b", "c"]})
    results = result.variables["results"]
    assert len(results) == 2
    assert results[0] == {"summary": "ok_1"}
    assert results[1] == {"summary": "ok_3"}


@pytest.mark.asyncio
async def test_task_failure_marks_workflow_failed(mock_agent, runtime):
    mock_agent.query.side_effect = Exception("API Error")
    workflow = WorkflowNode(
        body=[TaskNode(task_id="failing", goal="This will fail.", expose=["result"])],
    )
    result = await runtime.execute(workflow)
    assert result.success is False
    assert result.task_outcomes[0].status == "failed"


@pytest.mark.asyncio
async def test_max_steps_exceeded(mock_agent):
    mock_agent.query.return_value = '{"r": "ok"}'
    runtime = AWLRuntime(mock_agent, limits=RuntimeLimits(max_steps=2))
    workflow = WorkflowNode(
        body=[
            TaskNode(task_id="t1", goal="Step 1.", expose=["r"]),
            TaskNode(task_id="t2", goal="Step 2.", expose=["r"]),
            TaskNode(task_id="t3", goal="Step 3.", expose=["r"]),
        ]
    )
    with pytest.raises(AWLRuntimeError, match="max_steps"):
        await runtime.execute(workflow)


@pytest.mark.asyncio
async def test_task_no_expose(mock_agent, runtime):
    mock_agent.query.return_value = "Task completed successfully."
    workflow = WorkflowNode(
        body=[TaskNode(task_id="simple", goal="Just do it.")],
    )
    result = await runtime.execute(workflow)
    assert result.success is True
    assert result.task_outcomes[0].status == "success"


@pytest.mark.asyncio
async def test_no_kg_hint(mock_agent, runtime):
    mock_agent.query.return_value = '{"result": "found"}'
    workflow = WorkflowNode(
        body=[TaskNode(task_id="t1", hints=["no-kg"], goal="Find something.", expose=["result"])],
    )
    await runtime.execute(workflow)
    prompt = mock_agent.query.call_args[0][0]
    assert prompt.startswith("@no-kg")


@pytest.mark.asyncio
async def test_if_with_none_comparison_no_crash(mock_agent, runtime, caplog):
    """@if count > 0 should not crash when count is undefined (None), but should warn."""
    mock_agent.query.return_value = '{"r": "ok"}'
    workflow = WorkflowNode(
        body=[
            IfNode(
                expression="count > 0",
                then_body=[TaskNode(task_id="t1", goal="Do.", expose=["r"])],
            ),
        ]
    )
    result = await runtime.execute(workflow)
    assert result.success is True
    assert mock_agent.query.call_count == 0
    assert "undefined variable(s): count" in caplog.text


@pytest.mark.asyncio
async def test_missing_exposed_var_defaults_to_none(mock_agent, runtime, capsys):
    """Missing exposed vars should default to None so @if evaluates to False without 'undefined' warning."""
    # Task exposes has_improvements but Claude's response doesn't include it
    mock_agent.query.return_value = '{"clusters_summary": "3 clusters found"}'
    workflow = WorkflowNode(
        body=[
            TaskNode(
                task_id="cluster",
                goal="Cluster results.",
                expose=["clusters_summary", "has_improvements"],
            ),
            IfNode(
                expression="has_improvements",
                then_body=[TaskNode(task_id="apply", goal="Apply changes.")],
                else_body=[TaskNode(task_id="report", goal="Report no changes.")],
            ),
        ]
    )
    result = await runtime.execute(workflow)
    assert result.success is True
    # The @if should take the else branch (has_improvements is None)
    # 3 calls: cluster + nudge (retry for missing has_improvements) + report (not apply)
    assert mock_agent.query.call_count == 3
    captured = capsys.readouterr()
    assert "missing exposed vars" in captured.out
    assert "has_improvements" in captured.out
    # Should NOT have an "undefined variable" warning
    assert "undefined variable" not in captured.out


@pytest.mark.asyncio
async def test_nudge_recovers_missing_exposed_vars(mock_agent, runtime, capsys):
    """Nudge should recover missing exposed vars on retry."""
    # First call returns partial vars, nudge call returns the missing one
    mock_agent.query.side_effect = [
        '{"clusters_summary": "3 clusters found"}',  # cluster task — missing has_improvements
        '{"has_improvements": true}',  # nudge retry — recovers it
        '{"files_changed": "log_map.yml"}',  # apply task (then branch)
    ]
    workflow = WorkflowNode(
        body=[
            TaskNode(
                task_id="cluster",
                goal="Cluster results.",
                expose=["clusters_summary", "has_improvements"],
            ),
            IfNode(
                expression="has_improvements",
                then_body=[TaskNode(task_id="apply", goal="Apply changes.", expose=["files_changed"])],
                else_body=[TaskNode(task_id="report", goal="Report no changes.")],
            ),
        ]
    )
    result = await runtime.execute(workflow)
    assert result.success is True
    # 3 calls: cluster + nudge + apply (then branch, not else)
    assert mock_agent.query.call_count == 3
    captured = capsys.readouterr()
    assert "nudge recovered" in captured.out
    assert "missing exposed vars" not in captured.out


@pytest.mark.asyncio
async def test_nudge_includes_response_as_context(mock_agent, runtime, capsys):
    """Nudge should include the task's response text so the agent can extract values."""
    call_count = 0

    async def track_query(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return "The root cause is a stuck image pull on worker-2."
        elif call_count == 2:
            # Nudge: verify the prompt includes the original response
            prompt = args[0] if args else kwargs.get("prompt", "")
            assert "stuck image pull" in prompt
            assert "JSON block" in prompt
            return '{"partial": "data", "full_result": "stuck image pull"}'
        return "{}"

    mock_agent.query.side_effect = track_query
    workflow = WorkflowNode(
        body=[TaskNode(task_id="t1", goal="Do analysis.", expose=["partial", "full_result"])],
    )
    result = await runtime.execute(workflow)
    assert result.success is True
    assert call_count == 2
    captured = capsys.readouterr()
    assert "nudge recovered" in captured.out


@pytest.mark.asyncio
async def test_fail_directive_raises(runtime):
    workflow = WorkflowNode(body=[FailNode(message="Jira is down")])
    with pytest.raises(AWLRuntimeError, match="Jira is down"):
        await runtime.execute(workflow)


@pytest.mark.asyncio
async def test_fail_inside_if_aborts(runtime):
    workflow = WorkflowNode(
        body=[
            IfNode(
                expression="not jira_report",
                then_body=[FailNode(message="Jira unavailable")],
                else_body=[],
            )
        ]
    )
    with pytest.raises(AWLRuntimeError, match="Jira unavailable"):
        await runtime.execute(workflow)


@pytest.mark.asyncio
async def test_fail_not_reached_when_condition_false(runtime):
    workflow = WorkflowNode(
        body=[
            SetNode(variable="jira_report", value="report.jsonl"),
            IfNode(
                expression="not jira_report",
                then_body=[FailNode(message="should not fail")],
                else_body=[],
            ),
            ReturnNode(expression="jira_report"),
        ]
    )
    result = await runtime.execute(workflow)
    assert result.success is True
    assert result.return_value == "report.jsonl"


@pytest.mark.asyncio
async def test_if_with_out_of_range_index_no_crash(mock_agent, runtime):
    """@if handlers[99] should not crash when index is out of range."""
    mock_agent.query.return_value = '{"r": "ok"}'
    workflow = WorkflowNode(
        body=[
            IfNode(
                expression="handlers[99]",
                then_body=[TaskNode(task_id="t1", goal="Do.", expose=["r"])],
            ),
        ]
    )
    result = await runtime.execute(workflow, variables={"handlers": ["a"]})
    assert result.success is True
    assert mock_agent.query.call_count == 0


@pytest.mark.asyncio
async def test_loop_undefined_collection_warns(mock_agent, runtime, caplog):
    """@loop on undefined collection should warn."""
    workflow = WorkflowNode(
        body=[
            LoopNode(
                collection="missing_var",
                item_var="item",
                body=[TaskNode(task_id="t1", goal="Do.", expose=["r"])],
            ),
        ]
    )
    result = await runtime.execute(workflow)
    assert result.success is True
    assert mock_agent.query.call_count == 0  # Empty collection, no iterations
    assert "collection variable 'missing_var' is not defined" in caplog.text


@pytest.mark.asyncio
async def test_if_defined_variable_no_warning(mock_agent, runtime, caplog):
    """@if with a defined variable should not produce undefined variable warnings."""
    mock_agent.query.return_value = '{"r": "ok"}'
    workflow = WorkflowNode(
        body=[
            IfNode(
                expression="len(items) > 0",
                then_body=[TaskNode(task_id="t1", goal="Do.", expose=["r"])],
            ),
        ]
    )
    await runtime.execute(workflow, variables={"items": ["a"]})
    assert "undefined variable" not in caplog.text


@pytest.mark.asyncio
async def test_task_unresolved_interpolation_warns(mock_agent, runtime, caplog):
    """Task goal with ${var} referencing undefined variable should warn."""
    mock_agent.query.return_value = '{"new_issues": "none"}'
    workflow = WorkflowNode(
        body=[
            TaskNode(
                task_id="check",
                goal="Analyze ${results} for issues.",
                expose=["new_issues"],
            ),
        ]
    )
    await runtime.execute(workflow)
    assert "unresolved variable(s)" in caplog.text
    assert "results" in caplog.text


@pytest.mark.asyncio
async def test_task_resolved_interpolation_no_warning(mock_agent, runtime, caplog):
    """Task goal with ${var} referencing a defined variable should not warn."""
    mock_agent.query.return_value = '{"summary": "ok"}'
    workflow = WorkflowNode(
        body=[
            TaskNode(
                task_id="check",
                goal="Analyze ${data} for issues.",
                expose=["summary"],
            ),
        ]
    )
    await runtime.execute(workflow, variables={"data": [1, 2, 3]})
    assert "unresolved variable" not in caplog.text


@pytest.mark.asyncio
async def test_substituted_content_dollar_vars_no_warning(mock_agent, runtime, caplog):
    """Shell-style ${VAR} inside substituted content should not trigger warnings."""
    mock_agent.query.return_value = '{"status": "done"}'
    workflow = WorkflowNode(
        body=[
            TaskNode(
                task_id="deploy",
                goal="Write the script from ${script_content} to disk.",
                expose=["status"],
            ),
        ]
    )
    script = 'echo "version=${GL_VERSION}"\nsha="${GL_SHA256}"'
    await runtime.execute(workflow, variables={"script_content": script})
    assert "unresolved variable" not in caplog.text


@pytest.mark.asyncio
async def test_loop_with_json_string_variable(mock_agent, runtime):
    """Test that @loop parses JSON string variables into lists"""
    mock_agent.query = AsyncMock(return_value='{"summary": "done"}')
    workflow = WorkflowNode(
        body=[
            LoopNode(
                collection="jobs",
                item_var="job",
                body=[TaskNode(task_id="process", goal="Process ${job}.", expose=["summary"])],
            ),
        ]
    )
    # Pass jobs as a JSON string (as agent might expose it)
    result = await runtime.execute(workflow, variables={"jobs": '[{"id": "a"}, {"id": "b"}]'})
    assert result.success is True
    assert mock_agent.query.call_count == 2  # 2 items in the JSON array


@pytest.mark.asyncio
async def test_loop_with_single_dict_wraps_in_list(mock_agent, runtime):
    """Test that @loop wraps a single dict in a list"""
    mock_agent.query = AsyncMock(return_value='{"summary": "done"}')
    workflow = WorkflowNode(
        body=[
            LoopNode(
                collection="job",
                item_var="j",
                body=[TaskNode(task_id="process", goal="Process ${j}.", expose=["summary"])],
            ),
        ]
    )
    result = await runtime.execute(workflow, variables={"job": {"id": "abc", "name": "test"}})
    assert result.success is True
    assert mock_agent.query.call_count == 1  # Single dict wrapped in list = 1 iteration


@pytest.mark.asyncio
async def test_loop_with_python_repr_string(mock_agent, runtime):
    """Test that @loop parses Python-repr strings (single quotes)"""
    mock_agent.query = AsyncMock(return_value='{"summary": "done"}')
    workflow = WorkflowNode(
        body=[
            LoopNode(
                collection="jobs",
                item_var="job",
                body=[TaskNode(task_id="process", goal="Process ${job}.", expose=["summary"])],
            ),
        ]
    )
    result = await runtime.execute(workflow, variables={"jobs": "[{'id': 'a'}, {'id': 'b'}]"})
    assert result.success is True
    assert mock_agent.query.call_count == 2


# ── @goal directive runtime tests ────────────────────────────────


@pytest.mark.asyncio
async def test_execute_goal_runs_body(mock_agent, runtime):
    """Test that @goal executes its body tasks"""
    call_count = 0

    async def mock_query(prompt, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return '```json\n{"failure_rate": 5}\n```'
        # Success evaluation
        return '```json\n{"success_met": false, "reason": "still monitoring"}\n```'

    mock_agent.query = AsyncMock(side_effect=mock_query)
    workflow = WorkflowNode(
        body=[
            GoalNode(
                goal_id="test_goal",
                success_criteria="Failure rate below 10%",
                body=[
                    TaskNode(task_id="check", goal="Check rate.", expose=["failure_rate"]),
                ],
            ),
        ]
    )
    result = await runtime.execute(workflow)
    assert result.success is True
    assert result.variables["failure_rate"] == 5
    assert result.variables.get("_goal_success_met") is False


@pytest.mark.asyncio
async def test_execute_goal_success_met(mock_agent, runtime):
    """Test that success evaluation sets _goal_success_met"""
    call_count = 0

    async def mock_query(prompt, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return '```json\n{"failure_rate": 2}\n```'
        # Success evaluation
        return '```json\n{"success_met": true, "reason": "Rate is 2%, well below 10%"}\n```'

    mock_agent.query = AsyncMock(side_effect=mock_query)
    workflow = WorkflowNode(
        body=[
            GoalNode(
                goal_id="test_goal",
                success_criteria="Failure rate below 10%",
                body=[
                    TaskNode(task_id="check", goal="Check rate.", expose=["failure_rate"]),
                ],
            ),
        ]
    )
    result = await runtime.execute(workflow)
    assert result.variables["_goal_success_met"] is True
    assert "2%" in result.variables["_goal_success_reason"]


@pytest.mark.asyncio
async def test_execute_goal_max_actions_limit(mock_agent):
    """Test that max_actions limits tool calls within the goal body"""
    runtime = AWLRuntime(mock_agent, limits=RuntimeLimits(max_tool_calls=100))
    mock_agent.query = AsyncMock(return_value='```json\n{"r": "ok"}\n```')

    workflow = WorkflowNode(
        body=[
            GoalNode(
                goal_id="limited",
                success_criteria="Done",
                max_actions=2,
                body=[
                    TaskNode(task_id="t1", goal="Task 1.", expose=["r"]),
                ],
            ),
        ]
    )
    r = await runtime.execute(workflow)
    # Task should execute with max_turns=2 (from max_actions)
    assert r.success is True


@pytest.mark.asyncio
async def test_execute_goal_with_conditional_body(mock_agent, runtime):
    """Test @goal with @if inside body"""
    call_count = 0

    async def mock_query(prompt, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return '```json\n{"failure_rate": 15}\n```'
        elif call_count == 2:
            return "Alert created."
        # Success evaluation
        return '```json\n{"success_met": false, "reason": "rate still high"}\n```'

    mock_agent.query = AsyncMock(side_effect=mock_query)
    workflow = WorkflowNode(
        body=[
            GoalNode(
                goal_id="test_cond",
                success_criteria="Failure rate below 10%",
                body=[
                    TaskNode(task_id="check", goal="Check rate.", expose=["failure_rate"]),
                    IfNode(
                        expression="failure_rate > 10",
                        then_body=[TaskNode(task_id="alert", goal="Create alert.")],
                    ),
                ],
            ),
        ]
    )
    await runtime.execute(workflow, variables={"failure_rate": 0})
    # Both tasks should have executed (check + alert)
    assert mock_agent.query.call_count == 3  # check + alert + success eval


# ── Task failure behavior tests ────────────────────────────────


@pytest.mark.asyncio
async def test_task_failure_stops_workflow_outside_loop(mock_agent, runtime):
    """Top-level task failure should stop the workflow; second task never runs."""
    call_count = 0

    async def mock_query(prompt, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise Exception("First task failed")
        return '{"result": "ok"}'

    mock_agent.query = AsyncMock(side_effect=mock_query)
    workflow = WorkflowNode(
        body=[
            TaskNode(task_id="t1", goal="Fail.", expose=["result"]),
            TaskNode(task_id="t2", goal="Should not run.", expose=["result"]),
        ],
    )
    result = await runtime.execute(workflow)
    assert result.success is False
    assert len(result.task_outcomes) == 1
    assert result.task_outcomes[0].status == "failed"


@pytest.mark.asyncio
async def test_continue_on_failure_hint(mock_agent, runtime):
    """Task with @continue-on-failure hint should not stop the workflow."""
    call_count = 0

    async def mock_query(prompt, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise Exception("First task failed")
        return '{"result": "ok"}'

    mock_agent.query = AsyncMock(side_effect=mock_query)
    workflow = WorkflowNode(
        body=[
            TaskNode(task_id="t1", hints=["continue-on-failure"], goal="Fail.", expose=["result"]),
            TaskNode(task_id="t2", goal="Should still run.", expose=["result"]),
        ],
    )
    result = await runtime.execute(workflow)
    assert result.success is False
    assert len(result.task_outcomes) == 2
    assert result.task_outcomes[0].status == "failed"
    assert result.task_outcomes[1].status == "success"


# ── AWL command auto-authorization tests ─────────────────────────


def test_extract_commands_from_workflow_backticks():
    """Commands in backticks in task goals should be extracted."""
    workflow = WorkflowNode(
        body=[
            TaskNode(
                task_id="t1",
                goal="Run `git -C /tmp/repo fetch origin master` to get latest.",
            ),
            TaskNode(
                task_id="t2",
                goal='Run `python3 -c "print(1)"` to compute.',
            ),
        ]
    )
    commands = _extract_commands_from_workflow(workflow)
    assert "git" in commands
    assert "python3" in commands


def test_extract_commands_from_workflow_full_path():
    """Full path commands in backticks should preserve the full path."""
    workflow = WorkflowNode(
        body=[
            TaskNode(
                task_id="t1",
                goal="Run `/home/user/scripts/process.sh arg1`.",
            ),
        ]
    )
    commands = _extract_commands_from_workflow(workflow)
    assert "/home/user/scripts/process.sh" in commands


def test_extract_commands_from_nested_structures():
    """Commands in loops and conditionals should be extracted."""
    workflow = WorkflowNode(
        body=[
            LoopNode(
                collection="items",
                item_var="item",
                body=[
                    IfNode(
                        expression="item",
                        then_body=[
                            TaskNode(task_id="t1", goal="Run `gh pr create`."),
                        ],
                    ),
                ],
            ),
        ]
    )
    commands = _extract_commands_from_workflow(workflow)
    assert "gh" in commands


def test_extract_commands_from_context():
    """Commands in task context should also be extracted."""
    workflow = WorkflowNode(
        body=[
            TaskNode(
                task_id="t1",
                goal="Do something.",
                context="Use `make build` to compile.",
            ),
        ]
    )
    commands = _extract_commands_from_workflow(workflow)
    assert "make" in commands


def test_extract_commands_empty_workflow():
    """Empty workflow should return no commands."""
    workflow = WorkflowNode(body=[])
    commands = _extract_commands_from_workflow(workflow)
    assert commands == set()


@pytest.mark.asyncio
async def test_task_max_tool_calls_override(mock_agent):
    """Task with max_tool_calls should override the default limit."""
    mock_agent.query.return_value = '{"result": "ok"}'

    runtime = AWLRuntime(mock_agent, limits=RuntimeLimits(max_tool_calls=100))
    workflow = WorkflowNode(
        body=[
            TaskNode(task_id="t1", goal="Heavy task.", max_tool_calls=200, expose=["result"]),
        ]
    )
    await runtime.execute(workflow)
    # Check that query was called with max_turns=200
    assert (
        mock_agent.query.call_args[1].get(
            "max_turns", mock_agent.query.call_args[0][1] if len(mock_agent.query.call_args[0]) > 1 else None
        )
        == 200
    )


@pytest.mark.asyncio
async def test_task_default_tool_calls(mock_agent):
    """Task without max_tool_calls should use the runtime default."""
    mock_agent.query.return_value = '{"result": "ok"}'

    runtime = AWLRuntime(mock_agent, limits=RuntimeLimits(max_tool_calls=100))
    workflow = WorkflowNode(
        body=[
            TaskNode(task_id="t1", goal="Normal task.", expose=["result"]),
        ]
    )
    await runtime.execute(workflow)
    _, kwargs = mock_agent.query.call_args
    assert kwargs.get("max_turns") == 100


@pytest.mark.asyncio
async def test_awl_auto_authorizes_commands(mock_agent):
    """AWL runtime should temporarily add script commands to allowed list."""
    # Set up filesystem_tools mock
    fs_tools = MagicMock()
    fs_tools.allowed_commands = ["grep", "find"]
    fs_tools.awl_authorized_commands = set()
    mock_agent.filesystem_tools = fs_tools
    mock_agent.query.return_value = '{"result": "ok"}'

    runtime = AWLRuntime(mock_agent, authorize_commands=True)
    workflow = WorkflowNode(
        body=[
            TaskNode(task_id="t1", goal="Run `python3 -c 'print(1)'`.", expose=["result"]),
        ]
    )
    await runtime.execute(workflow)

    # After execution, temporarily added commands should be cleaned up
    assert "python3" not in fs_tools.allowed_commands
    assert len(fs_tools.awl_authorized_commands) == 0


@pytest.mark.asyncio
async def test_awl_auto_authorize_cleanup_on_failure(mock_agent):
    """Cleanup should happen even if the workflow fails."""
    fs_tools = MagicMock()
    fs_tools.allowed_commands = ["grep"]
    fs_tools.awl_authorized_commands = set()
    mock_agent.filesystem_tools = fs_tools
    mock_agent.query.side_effect = Exception("fail")

    runtime = AWLRuntime(mock_agent, authorize_commands=True)
    workflow = WorkflowNode(
        body=[
            TaskNode(task_id="t1", goal="Run `custom_tool arg`."),
        ]
    )
    await runtime.execute(workflow)

    assert "custom_tool" not in fs_tools.allowed_commands
    assert len(fs_tools.awl_authorized_commands) == 0


@pytest.mark.asyncio
async def test_awl_auto_authorizes_interpolated_command_paths(mock_agent):
    """`${var}/cmd` must be authorized with the interpolated path while the task runs."""
    fs_tools = MagicMock()
    fs_tools.allowed_commands = ["grep"]
    fs_tools.awl_authorized_commands = set()
    mock_agent.filesystem_tools = fs_tools
    seen: list[tuple[list[str], set[str]]] = []

    async def capture(*args, **kwargs):
        seen.append((list(fs_tools.allowed_commands), set(fs_tools.awl_authorized_commands)))
        return '{"result": "ok"}'

    mock_agent.query.side_effect = capture

    runtime = AWLRuntime(mock_agent, authorize_commands=True)
    workflow = WorkflowNode(
        body=[
            TaskNode(task_id="t1", goal="Run `${analyze_job}/get_status_reason dir`.", expose=["result"]),
        ]
    )
    await runtime.execute(workflow, variables={"analyze_job": "/opt/aj"})

    allowed, authorized = seen[0]
    assert "/opt/aj/get_status_reason" in allowed
    assert "/opt/aj/get_status_reason" in authorized
    assert not any("${" in c for c in allowed + list(authorized))
    # cleaned up afterwards, pre-existing entries kept
    assert fs_tools.allowed_commands == ["grep"]
    assert len(fs_tools.awl_authorized_commands) == 0


@pytest.mark.asyncio
async def test_awl_auto_authorizes_commands_from_exposed_variables(mock_agent):
    """A command built from a variable exposed by an earlier task is authorized in a later task."""
    fs_tools = MagicMock()
    fs_tools.allowed_commands = []
    fs_tools.awl_authorized_commands = set()
    mock_agent.filesystem_tools = fs_tools
    seen: list[list[str]] = []

    async def answer(*args, **kwargs):
        seen.append(list(fs_tools.allowed_commands))
        return '{"store": "/srv/store"}' if len(seen) == 1 else '{"done": "yes"}'

    mock_agent.query.side_effect = answer

    runtime = AWLRuntime(mock_agent, authorize_commands=True)
    workflow = WorkflowNode(
        body=[
            TaskNode(task_id="t1", goal="Find the store.", expose=["store"]),
            TaskNode(task_id="t2", goal="Run `${store}/scripts/add.sh x`.", expose=["done"]),
        ]
    )
    await runtime.execute(workflow)

    assert "/srv/store/scripts/add.sh" not in seen[0]
    assert "/srv/store/scripts/add.sh" in seen[1]
    assert fs_tools.allowed_commands == []
    assert len(fs_tools.awl_authorized_commands) == 0


# ── Static variable validation tests ─────────────────────────────


class TestValidateWorkflowVariables:
    def test_no_warnings_for_valid_workflow(self):
        """Well-formed workflow produces no warnings."""
        workflow = WorkflowNode(
            body=[
                TaskNode(task_id="t1", goal="Find items.", expose=["items"]),
                IfNode(
                    expression="len(items) > 0",
                    then_body=[TaskNode(task_id="t2", goal="Process ${items}.")],
                ),
            ]
        )
        assert validate_workflow_variables(workflow) == []

    def test_undefined_variable_in_if(self):
        """@if referencing undefined variable produces a warning."""
        workflow = WorkflowNode(
            body=[
                IfNode(
                    expression="count > 0",
                    then_body=[TaskNode(task_id="t1", goal="Do.")],
                ),
            ]
        )
        warnings = validate_workflow_variables(workflow)
        assert len(warnings) == 1
        assert "count" in warnings[0]

    def test_undefined_variable_in_task_goal(self):
        """Task goal referencing undefined ${var} produces a warning."""
        workflow = WorkflowNode(
            body=[
                TaskNode(task_id="t1", goal="Analyze ${results}."),
            ]
        )
        warnings = validate_workflow_variables(workflow)
        assert len(warnings) == 1
        assert "results" in warnings[0]

    def test_loop_collect_not_available_inside_body(self):
        """collect variable should NOT be available inside the loop body."""
        workflow = WorkflowNode(
            body=[
                TaskNode(task_id="t1", goal="Find jobs.", expose=["jobs"]),
                LoopNode(
                    collection="jobs",
                    item_var="job",
                    collect="analyses",
                    body=[
                        TaskNode(task_id="t2", goal="Analyze ${job}.", expose=["result"]),
                        TaskNode(task_id="t3", goal="Check ${analyses}."),
                    ],
                ),
            ]
        )
        warnings = validate_workflow_variables(workflow)
        assert any("analyses" in w for w in warnings)

    def test_loop_collect_available_after_loop(self):
        """collect variable should be available after the loop."""
        workflow = WorkflowNode(
            body=[
                TaskNode(task_id="t1", goal="Find jobs.", expose=["jobs"]),
                LoopNode(
                    collection="jobs",
                    item_var="job",
                    collect="analyses",
                    body=[TaskNode(task_id="t2", goal="Analyze ${job}.", expose=["result"])],
                ),
                TaskNode(task_id="t3", goal="Report on ${analyses}."),
            ]
        )
        assert validate_workflow_variables(workflow) == []

    def test_undefined_loop_collection(self):
        """@loop referencing undefined collection produces a warning."""
        workflow = WorkflowNode(
            body=[
                LoopNode(
                    collection="missing",
                    item_var="item",
                    body=[TaskNode(task_id="t1", goal="Do.")],
                ),
            ]
        )
        warnings = validate_workflow_variables(workflow)
        assert any("missing" in w for w in warnings)

    def test_initial_variables_suppress_warnings(self):
        """Variables passed as initial should not trigger warnings."""
        workflow = WorkflowNode(
            body=[
                TaskNode(task_id="t1", goal="Use ${name}."),
            ]
        )
        assert validate_workflow_variables(workflow, {"name"}) == []

    def test_set_defines_variable(self):
        """@set should define variable for subsequent nodes."""
        workflow = WorkflowNode(
            body=[
                SetNode(variable="target", value="server"),
                TaskNode(task_id="t1", goal="Find ${target}."),
            ]
        )
        assert validate_workflow_variables(workflow) == []

    def test_expose_defines_variable(self):
        """Expose: from a task should define variables for subsequent nodes."""
        workflow = WorkflowNode(
            body=[
                TaskNode(task_id="t1", goal="Find.", expose=["server_file"]),
                TaskNode(task_id="t2", goal="Read ${server_file}."),
            ]
        )
        assert validate_workflow_variables(workflow) == []

    def test_input_variables_excluded_when_passed(self):
        """Input variables (used but never produced) should not warn when passed as initial."""
        workflow = WorkflowNode(
            body=[
                TaskNode(task_id="t1", goal="Process ${subject} for ${quarter}."),
            ]
        )
        # Without initial_variables, these are flagged
        warnings = validate_workflow_variables(workflow)
        assert len(warnings) == 2

        # With computed input variables, no warnings
        input_vars = _compute_input_variables(workflow)
        assert input_vars == {"subject", "quarter"}
        assert validate_workflow_variables(workflow, input_vars) == []

    def test_scoping_bug_still_caught_with_input_vars(self):
        """Scoping bugs (collect used inside loop) should still be caught even with input var exclusion."""
        workflow = WorkflowNode(
            body=[
                TaskNode(task_id="t1", goal="Find ${subject}.", expose=["jobs"]),
                LoopNode(
                    collection="jobs",
                    item_var="job",
                    collect="analyses",
                    body=[
                        TaskNode(task_id="t2", goal="Analyze ${job}.", expose=["result"]),
                        TaskNode(task_id="t3", goal="Check ${analyses}."),
                    ],
                ),
            ]
        )
        input_vars = _compute_input_variables(workflow)
        warnings = validate_workflow_variables(workflow, input_vars)
        # subject is an input var and should NOT be flagged
        assert not any("subject" in w for w in warnings)
        # analyses is a scoping bug and SHOULD be flagged
        assert any("analyses" in w for w in warnings)

    def test_loop_item_var_available_in_body(self):
        """@loop item variable should be available inside the body."""
        workflow = WorkflowNode(
            body=[
                SetNode(variable="items", value="list"),
                LoopNode(
                    collection="items",
                    item_var="item",
                    body=[TaskNode(task_id="t1", goal="Process ${item}.")],
                ),
            ]
        )
        assert validate_workflow_variables(workflow) == []

    def test_while_undefined_variable_warns(self):
        """@while expression with undefined variable should warn."""
        workflow = WorkflowNode(
            body=[
                WhileNode(
                    expression="missing > 0",
                    body=[SetNode(variable="x", value="1")],
                ),
            ]
        )
        warnings = validate_workflow_variables(workflow)
        assert any("missing" in w for w in warnings)

    def test_notify_undefined_variable_warns(self):
        """@notify with undefined ${var} should warn."""
        workflow = WorkflowNode(
            body=[
                NotifyNode(message="${undefined_var} items"),
            ]
        )
        warnings = validate_workflow_variables(workflow)
        assert any("undefined_var" in w for w in warnings)


# ── _extract_exposed unit tests ──────────────────────────────────


class TestExtractExposed:
    """Tests for _extract_exposed accumulation across multiple JSON blocks."""

    def _make_runtime(self, mock_agent):
        return AWLRuntime(mock_agent)

    def test_single_block_all_vars(self, mock_agent):
        """Single JSON block containing all vars returns them all."""
        rt = self._make_runtime(mock_agent)
        response = '```json\n{"a": 1, "b": true}\n```'
        result = rt._extract_exposed(response, ["a", "b"])
        assert result == {"a": 1, "b": True}

    def test_split_across_two_blocks(self, mock_agent):
        """Vars split across two JSON blocks should all be found."""
        rt = self._make_runtime(mock_agent)
        response = (
            'Here is the summary:\n```json\n{"clusters_summary": "3 clusters"}\n```\n'
            'And the flag:\n```json\n{"has_improvements": true}\n```'
        )
        result = rt._extract_exposed(response, ["clusters_summary", "has_improvements"])
        assert result == {"clusters_summary": "3 clusters", "has_improvements": True}

    def test_first_block_wins_on_conflict(self, mock_agent):
        """When same key appears in multiple blocks, first value wins."""
        rt = self._make_runtime(mock_agent)
        response = '```json\n{"x": "first"}\n```\n' '```json\n{"x": "second", "y": 2}\n```'
        result = rt._extract_exposed(response, ["x", "y"])
        assert result == {"x": "first", "y": 2}

    def test_partial_match_not_returned_early(self, mock_agent):
        """A block with only some vars should not cause early return."""
        rt = self._make_runtime(mock_agent)
        response = '```json\n{"a": 1}\n```\n' "Some text in between.\n" '```json\n{"b": 2, "c": 3}\n```'
        result = rt._extract_exposed(response, ["a", "b", "c"])
        assert result == {"a": 1, "b": 2, "c": 3}

    def test_inline_json_fallback(self, mock_agent):
        """Inline JSON (no fences) should also be found."""
        rt = self._make_runtime(mock_agent)
        response = 'The result is {"flag": false} and that is final.'
        result = rt._extract_exposed(response, ["flag"])
        assert result == {"flag": False}

    def test_empty_expose_returns_empty(self, mock_agent):
        """No expose vars means empty result."""
        rt = self._make_runtime(mock_agent)
        result = rt._extract_exposed('{"a": 1}', [])
        assert result == {}

    def test_values_in_prose_not_extracted(self, mock_agent):
        """Values present in prose but not in a JSON block are not extracted.

        Reproduces the pattern from expose-tool-failure-analysis.md:
        the model describes the values in natural language (e.g. after a
        think call) but never emits the JSON block.
        """
        rt = self._make_runtime(mock_agent)
        response = (
            "After analyzing the PR, I can see that needs_code_changes is true. "
            "The fix_plan is to update the config parser to handle nested keys. "
            "There are no companion_repos affected. "
            "The PR comments highlight a missing test case."
        )
        result = rt._extract_exposed(
            response,
            ["needs_code_changes", "fix_plan", "companion_repos", "pr_comments_summary"],
        )
        assert result == {}


class TestParseSectionMarkers:
    """Tests for _parse_section_markers JSON and boolean extraction."""

    def _make_runtime(self, mock_agent):
        return AWLRuntime(mock_agent)

    def test_json_array_in_section(self, mock_agent):
        """A JSON array on the first line of a section is parsed, not stored as string."""
        rt = self._make_runtime(mock_agent)
        text = '=== COMPANION REPOS ===\n["org/repo1", "org/repo2"]\n'
        result = rt._parse_section_markers(text, ["companion_repos"])
        assert result == {"companion_repos": ["org/repo1", "org/repo2"]}

    def test_empty_json_array_in_section(self, mock_agent):
        """An empty JSON array is parsed correctly."""
        rt = self._make_runtime(mock_agent)
        text = "=== COMPANION REPOS ===\n[]\n"
        result = rt._parse_section_markers(text, ["companion_repos"])
        assert result == {"companion_repos": []}

    def test_json_object_in_section(self, mock_agent):
        """A JSON object on the first line is parsed."""
        rt = self._make_runtime(mock_agent)
        text = '=== CONFIG ===\n{"key": "value"}\n'
        result = rt._parse_section_markers(text, ["config"])
        assert result == {"config": {"key": "value"}}

    def test_boolean_true_in_section(self, mock_agent):
        rt = self._make_runtime(mock_agent)
        text = "=== NEEDS CODE CHANGES ===\ntrue\n"
        result = rt._parse_section_markers(text, ["needs_code_changes"])
        assert result == {"needs_code_changes": True}

    def test_boolean_false_in_section(self, mock_agent):
        rt = self._make_runtime(mock_agent)
        text = "=== NEEDS CODE CHANGES ===\nfalse\n"
        result = rt._parse_section_markers(text, ["needs_code_changes"])
        assert result == {"needs_code_changes": False}

    def test_plain_text_in_section(self, mock_agent):
        """Non-JSON, non-boolean text is stored as raw string."""
        rt = self._make_runtime(mock_agent)
        text = "=== FIX PLAN ===\nUpdate the parser to handle edge cases.\n"
        result = rt._parse_section_markers(text, ["fix_plan"])
        assert result == {"fix_plan": "Update the parser to handle edge cases."}

    def test_invalid_json_falls_back_to_string(self, mock_agent):
        """Malformed JSON starting with [ falls back to raw string."""
        rt = self._make_runtime(mock_agent)
        text = "=== COMPANION REPOS ===\n[not valid json\n"
        result = rt._parse_section_markers(text, ["companion_repos"])
        assert result == {"companion_repos": "[not valid json"}


@pytest.mark.asyncio
async def test_expose_fails_when_model_ends_after_think(mock_agent, runtime, capsys):
    """Expose fails when the model describes values in prose but omits the JSON block.

    Reproduces the core failure from expose-tool-failure-analysis.md:
    1. Task response contains correct values in natural language (as if
       the model "thought about" them) but no JSON block
    2. Nudge retry also fails to produce a JSON block
    3. Downstream @if takes the wrong branch because vars default to None
    """
    mock_agent.query.side_effect = [
        # Task response: values described in prose, no JSON block
        (
            "I've analyzed the PR and found the following:\n\n"
            "needs_code_changes is true because the config parser doesn't handle nested keys.\n\n"
            "The fix_plan should be:\n"
            "1. Update parse_config() to recursively process nested dicts\n"
            "2. Add test coverage for nested key scenarios\n\n"
            "No companion_repos are affected.\n\n"
            "The pr_comments_summary: reviewers noted missing test coverage."
        ),
        # Nudge also returns prose instead of JSON
        (
            "Based on the output above:\n"
            "- needs_code_changes = true\n"
            "- fix_plan = update parse_config and add tests\n"
            "- companion_repos = none\n"
            "- pr_comments_summary = missing test coverage"
        ),
        # Else-branch task (should not reach then-branch)
        "No changes to apply.",
    ]
    workflow = WorkflowNode(
        body=[
            TaskNode(
                task_id="extract",
                goal="Extract PR decisions.",
                expose=["needs_code_changes", "fix_plan", "companion_repos", "pr_comments_summary"],
            ),
            IfNode(
                expression="needs_code_changes",
                then_body=[TaskNode(task_id="apply_fixes", goal="Apply code fixes.")],
                else_body=[TaskNode(task_id="skip", goal="Skip fixes.")],
            ),
        ]
    )
    result = await runtime.execute(workflow)
    assert result.success is True
    # 3 calls: extract + nudge + skip (else branch, because vars defaulted to None)
    assert mock_agent.query.call_count == 3
    captured = capsys.readouterr()
    assert "missing exposed vars" in captured.out
    # The then-branch should NOT have run
    assert "apply_fixes" not in captured.out


# ── @wait runtime tests ──────────────────────────────────────────


@pytest.mark.asyncio
async def test_wait_calls_sleep(mock_agent, runtime):
    """@wait should call asyncio.sleep with the correct duration."""
    workflow = WorkflowNode(body=[WaitNode(duration_seconds=300)])
    with patch("ai_assist.awl_runtime.asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
        await runtime.execute(workflow)
        mock_sleep.assert_called_once_with(300)


# ── @while runtime tests ─────────────────────────────────────────


@pytest.mark.asyncio
async def test_while_loops_until_false(mock_agent, runtime):
    """@while should loop until expression is falsy."""
    call_count = 0

    async def mock_query(prompt, **kwargs):
        nonlocal call_count
        call_count += 1
        count = max(0, 3 - call_count)
        return f'{{"running_count": {count}}}'

    mock_agent.query = AsyncMock(side_effect=mock_query)
    workflow = WorkflowNode(
        body=[
            SetNode(variable="running_count", value="3"),
            WhileNode(
                expression="running_count > 0",
                body=[
                    TaskNode(task_id="check", goal="Check.", expose=["running_count"]),
                ],
            ),
        ]
    )
    result = await runtime.execute(workflow)
    assert result.success is True
    assert mock_agent.query.call_count == 3


@pytest.mark.asyncio
async def test_while_respects_max_iterations(mock_agent, runtime):
    """@while should stop at max_iterations even if condition is still true."""
    mock_agent.query.return_value = '{"r": "ok"}'
    workflow = WorkflowNode(
        body=[
            SetNode(variable="always_true", value="yes"),
            WhileNode(
                expression="always_true",
                max_iterations=3,
                body=[
                    TaskNode(task_id="t1", goal="Do.", expose=["r"]),
                ],
            ),
        ]
    )
    await runtime.execute(workflow)
    assert mock_agent.query.call_count == 3


@pytest.mark.asyncio
async def test_while_falsy_from_start(mock_agent, runtime):
    """@while with falsy condition should never enter body."""
    mock_agent.query.return_value = '{"r": "ok"}'
    workflow = WorkflowNode(
        body=[
            SetNode(variable="count", value="0"),
            WhileNode(
                expression="count > 0",
                body=[TaskNode(task_id="t1", goal="Do.", expose=["r"])],
            ),
        ]
    )
    await runtime.execute(workflow)
    assert mock_agent.query.call_count == 0


@pytest.mark.asyncio
async def test_while_tasks_dont_count_max_steps(mock_agent):
    """Tasks inside @while should not count against max_steps."""
    call_count = 0

    async def mock_query(prompt, **kwargs):
        nonlocal call_count
        call_count += 1
        count = max(0, 5 - call_count)
        return f'{{"running_count": {count}}}'

    mock_agent.query = AsyncMock(side_effect=mock_query)
    runtime_obj = AWLRuntime(mock_agent, limits=RuntimeLimits(max_steps=2))
    workflow = WorkflowNode(
        body=[
            SetNode(variable="running_count", value="5"),
            WhileNode(
                expression="running_count > 0",
                max_iterations=10,
                body=[
                    TaskNode(task_id="t1", goal="Check.", expose=["running_count"]),
                ],
            ),
        ]
    )
    # Should NOT raise max_steps error - while uses _loop_depth
    result = await runtime_obj.execute(workflow)
    assert result.success is True
    assert mock_agent.query.call_count == 5


# ── @notify runtime tests ────────────────────────────────────────


@pytest.mark.asyncio
async def test_notify_interpolates_and_prints(mock_agent, runtime, capsys):
    """@notify should interpolate variables and print."""
    workflow = WorkflowNode(
        body=[
            SetNode(variable="count", value="5"),
            NotifyNode(message="${count} jobs still running"),
        ]
    )
    await runtime.execute(workflow)
    captured = capsys.readouterr()
    assert "5 jobs still running" in captured.out


# ── model= override tests ────────────────────────────────────────


def test_validate_workflow_models_valid():
    """Valid levels should pass validation."""
    for level in ("low", "medium", "high", "default"):
        workflow = WorkflowNode(body=[TaskNode(task_id="t1", goal="Do.", model=level)])
        errors = _validate_workflow_models(workflow, AWL_MODEL_LEVELS)
        assert errors == []


def test_validate_workflow_models_invalid():
    """A non-level value (old alias or full id) should produce an error."""
    for bad in ("sonnet", "claude-opus-4-8", "gpt-4o"):
        workflow = WorkflowNode(body=[TaskNode(task_id="t1", goal="Do.", model=bad)])
        errors = _validate_workflow_models(workflow, AWL_MODEL_LEVELS)
        assert len(errors) == 1
        assert bad in errors[0]
        assert "t1" in errors[0]


def test_validate_workflow_models_no_override():
    """Tasks without model= should not produce errors."""
    workflow = WorkflowNode(body=[TaskNode(task_id="t1", goal="Do.")])
    errors = _validate_workflow_models(workflow, AWL_MODEL_LEVELS)
    assert errors == []


def test_validate_workflow_models_nested():
    """Validation should walk into if/loop/while bodies."""
    workflow = WorkflowNode(
        body=[
            IfNode(
                expression="True",
                then_body=[TaskNode(task_id="t1", goal="Do.", model="bad-model")],
            )
        ]
    )
    errors = _validate_workflow_models(workflow, AWL_MODEL_LEVELS)
    assert len(errors) == 1
    assert "bad-model" in errors[0]


def test_validate_workflow_efforts_valid_and_invalid():
    for level in ("low", "medium", "high", "xhigh", "max", "no"):
        workflow = WorkflowNode(body=[TaskNode(task_id="t1", goal="Do.", effort=level)])
        assert _validate_workflow_efforts(workflow) == []

    workflow = WorkflowNode(body=[TaskNode(task_id="t1", goal="Do.", effort="adaptive")])
    errors = _validate_workflow_efforts(workflow)
    assert len(errors) == 1
    assert "adaptive" in errors[0]


@pytest.mark.asyncio
async def test_task_model_override(mock_agent):
    """Task with model= should temporarily swap the agent's config.model."""
    mock_agent.query.return_value = '{"result": "ok"}'
    mock_agent.config.model = "claude-sonnet-4-6"
    mock_agent.config.model_tiers = {"high": "claude-opus-4-8"}

    runtime = AWLRuntime(mock_agent, limits=RuntimeLimits(max_tool_calls=100))
    workflow = WorkflowNode(body=[TaskNode(task_id="t1", goal="Do.", model="high", expose=["result"])])
    await runtime.execute(workflow)

    # Model should be restored after task
    assert mock_agent.config.model == "claude-sonnet-4-6"


@pytest.mark.asyncio
async def test_task_model_override_restored_on_failure(mock_agent):
    """Model should be restored even when the task raises."""
    mock_agent.query.side_effect = Exception("boom")
    mock_agent.config.model = "claude-sonnet-4-6"
    mock_agent.config.model_tiers = {"high": "claude-opus-4-8"}

    runtime = AWLRuntime(mock_agent, limits=RuntimeLimits(max_tool_calls=100))
    workflow = WorkflowNode(
        body=[
            TaskNode(
                task_id="t1",
                goal="Do.",
                model="high",
                expose=["result"],
                hints=["continue-on-failure"],
            )
        ]
    )
    await runtime.execute(workflow)
    assert mock_agent.config.model == "claude-sonnet-4-6"


@pytest.mark.asyncio
async def test_task_effort_override_and_restore(mock_agent):
    observed_efforts = []

    async def query(*args, **kwargs):
        observed_efforts.append(mock_agent.config.effort)
        return '{"result": "ok"}'

    mock_agent.query.side_effect = query
    mock_agent.config.effort = "medium"

    runtime = AWLRuntime(mock_agent, limits=RuntimeLimits(max_tool_calls=100))
    workflow = WorkflowNode(body=[TaskNode(task_id="t1", goal="Do.", effort="high", expose=["result"])])
    await runtime.execute(workflow)

    assert observed_efforts == ["high"]
    assert mock_agent.config.effort == "medium"


@pytest.mark.asyncio
async def test_tier_without_suffix_inherits_session_effort(mock_agent):
    """A model= tier with no effort suffix inherits the session effort."""
    observed = []

    async def query(*args, **kwargs):
        observed.append(mock_agent.config.effort)
        return '{"result": "ok"}'

    mock_agent.query.side_effect = query
    mock_agent.config.effort = "medium"  # session effort
    mock_agent.config.model_tiers = {"high": "claude-opus-4-8"}
    mock_agent.config.model_tier_efforts = {}  # high tier has no effort suffix

    runtime = AWLRuntime(mock_agent, limits=RuntimeLimits(max_tool_calls=100))
    workflow = WorkflowNode(body=[TaskNode(task_id="t1", goal="Do.", model="high", expose=["result"])])
    await runtime.execute(workflow)

    assert observed == ["medium"]  # high tier inherited the session effort
    assert mock_agent.config.effort == "medium"  # session effort restored


@pytest.mark.asyncio
async def test_tier_no_effort_suffix_suppresses_session_effort(mock_agent):
    """A tier configured with ':no' sends no effort even when a session effort is set."""
    observed = []

    async def query(*args, **kwargs):
        observed.append(mock_agent.config.effort)
        return '{"result": "ok"}'

    mock_agent.query.side_effect = query
    mock_agent.config.effort = "medium"  # session effort
    mock_agent.config.model_tiers = {"low": "claude-haiku-4-5"}
    mock_agent.config.model_tier_efforts = {"low": "no"}  # AI_ASSIST_MODEL_LOW=...:no

    runtime = AWLRuntime(mock_agent, limits=RuntimeLimits(max_tool_calls=100))
    workflow = WorkflowNode(body=[TaskNode(task_id="t1", goal="Do.", model="low", expose=["result"])])
    await runtime.execute(workflow)

    assert observed == ["no"]  # 'no' wins over the session effort; effort_output_config omits it
    assert mock_agent.config.effort == "medium"  # session effort restored


@pytest.mark.asyncio
async def test_default_tier_inherits_session_effort(mock_agent):
    """A task without model= (default tier) uses the session effort."""
    observed = []

    async def query(*args, **kwargs):
        observed.append(mock_agent.config.effort)
        return '{"result": "ok"}'

    mock_agent.query.side_effect = query
    mock_agent.config.effort = "medium"
    mock_agent.config.model_tier_efforts = {}

    runtime = AWLRuntime(mock_agent, limits=RuntimeLimits(max_tool_calls=100))
    workflow = WorkflowNode(body=[TaskNode(task_id="t1", goal="Do.", expose=["result"])])
    await runtime.execute(workflow)

    assert observed == ["medium"]


@pytest.mark.asyncio
async def test_task_effort_override_restored_on_failure(mock_agent):
    mock_agent.query.side_effect = Exception("boom")
    mock_agent.config.effort = "medium"

    runtime = AWLRuntime(mock_agent, limits=RuntimeLimits(max_tool_calls=100))
    workflow = WorkflowNode(body=[TaskNode(task_id="t1", goal="Do.", effort="high", hints=["continue-on-failure"])])
    await runtime.execute(workflow)

    assert mock_agent.config.effort == "medium"


@pytest.mark.asyncio
async def test_task_effort_validation_rejects_unknown(mock_agent):
    runtime = AWLRuntime(mock_agent, limits=RuntimeLimits(max_tool_calls=100))
    workflow = WorkflowNode(body=[TaskNode(task_id="t1", goal="Do.", effort="adaptive")])
    with pytest.raises(AWLRuntimeError, match="Effort validation failed"):
        await runtime.execute(workflow)
    mock_agent.query.assert_not_called()


@pytest.mark.asyncio
async def test_task_model_validation_rejects_unknown(mock_agent):
    """Workflow should fail before execution if a task uses a non-level model."""
    mock_agent.query.return_value = '{"result": "ok"}'
    mock_agent.config.model = "claude-sonnet-4-6"

    runtime = AWLRuntime(mock_agent, limits=RuntimeLimits(max_tool_calls=100))
    workflow = WorkflowNode(body=[TaskNode(task_id="t1", goal="Do.", model="sonnet", expose=["result"])])
    with pytest.raises(AWLRuntimeError, match="Model validation failed"):
        await runtime.execute(workflow)

    # query should never have been called
    mock_agent.query.assert_not_called()


def test_resolve_model_level_override_and_fallback():
    """A configured level uses its override; an unconfigured level falls back."""
    tiers = {"medium": "M", "high": "H"}
    assert _resolve_model_level("medium", tiers, "D") == "M"
    assert _resolve_model_level("high", tiers, "D") == "H"
    assert _resolve_model_level("low", tiers, "D") == "D"


def test_resolve_model_level_omitted_defaults_to_session_model():
    """A task with no level (None) resolves to the session model, even when high is set."""
    assert _resolve_model_level(None, {"high": "H"}, "D") == "D"


def test_resolve_model_level_default_is_session_model():
    """The explicit 'default' level always resolves to the session model, never high."""
    assert _resolve_model_level("default", {"high": "H"}, "D") == "D"


def test_resolve_tier_model_and_effort():
    """resolve_tier is the single source both the runtime and /doctor use."""
    cfg = SimpleNamespace(
        model="D",
        effort="medium",
        model_tiers={"low": "haiku", "high": "opus"},
        model_tier_efforts={"low": "no"},  # low opts out; high has no suffix
    )
    assert resolve_tier(cfg, None) == ("D", "medium")  # default -> session model+effort
    assert resolve_tier(cfg, "low") == ("haiku", "no")  # explicit tier effort wins
    assert resolve_tier(cfg, "high") == ("opus", "medium")  # inherits session effort
    assert resolve_tier(cfg, "low", task_effort="max") == ("haiku", "max")  # task override wins


# ── @continue / @break tests ───────────────────────────────────


@pytest.mark.asyncio
async def test_continue_in_loop_skips_iteration(mock_agent, runtime):
    call_count = 0

    async def mock_query(prompt, **kwargs):
        nonlocal call_count
        call_count += 1
        return f'{{"result": "ok_{call_count}"}}'

    mock_agent.query = AsyncMock(side_effect=mock_query)
    workflow = WorkflowNode(
        body=[
            LoopNode(
                collection="items",
                item_var="item",
                body=[
                    IfNode(
                        expression="not item",
                        then_body=[ContinueNode(message="skipping empty item")],
                        else_body=[],
                    ),
                    TaskNode(task_id="process", goal="Process ${item}.", expose=["result"]),
                ],
            ),
        ]
    )
    await runtime.execute(workflow, variables={"items": ["a", "", "c"]})
    assert mock_agent.query.call_count == 2


@pytest.mark.asyncio
async def test_continue_in_loop_skips_collect(mock_agent, runtime):
    call_count = 0

    async def mock_query(prompt, **kwargs):
        nonlocal call_count
        call_count += 1
        return f'{{"summary": "done_{call_count}"}}'

    mock_agent.query = AsyncMock(side_effect=mock_query)
    workflow = WorkflowNode(
        body=[
            LoopNode(
                collection="items",
                item_var="item",
                collect="results",
                body=[
                    IfNode(
                        expression="not item",
                        then_body=[ContinueNode(message="skipping")],
                        else_body=[],
                    ),
                    TaskNode(task_id="analyze", goal="Analyze ${item}.", expose=["summary"]),
                ],
            ),
        ]
    )
    result = await runtime.execute(workflow, variables={"items": ["a", "", "c"]})
    results = result.variables["results"]
    assert len(results) == 2
    assert results[0] == {"summary": "done_1"}
    assert results[1] == {"summary": "done_2"}


@pytest.mark.asyncio
async def test_break_in_loop_exits_early(mock_agent, runtime):
    call_count = 0

    async def mock_query(prompt, **kwargs):
        nonlocal call_count
        call_count += 1
        return f'{{"result": "ok_{call_count}"}}'

    mock_agent.query = AsyncMock(side_effect=mock_query)
    workflow = WorkflowNode(
        body=[
            LoopNode(
                collection="items",
                item_var="item",
                body=[
                    TaskNode(task_id="process", goal="Process ${item}.", expose=["result"]),
                    IfNode(
                        expression="not item",
                        then_body=[BreakNode(message="stopping at empty item")],
                        else_body=[],
                    ),
                ],
            ),
        ]
    )
    await runtime.execute(workflow, variables={"items": ["a", "b", "", "d", "e"]})
    assert mock_agent.query.call_count == 3


@pytest.mark.asyncio
async def test_break_in_loop_preserves_collected(mock_agent, runtime):
    call_count = 0

    async def mock_query(prompt, **kwargs):
        nonlocal call_count
        call_count += 1
        return f'{{"summary": "done_{call_count}"}}'

    mock_agent.query = AsyncMock(side_effect=mock_query)
    workflow = WorkflowNode(
        body=[
            LoopNode(
                collection="items",
                item_var="item",
                collect="results",
                body=[
                    TaskNode(task_id="analyze", goal="Analyze ${item}.", expose=["summary"]),
                    IfNode(
                        expression="not item",
                        then_body=[BreakNode(message="stopping")],
                        else_body=[],
                    ),
                ],
            ),
        ]
    )
    result = await runtime.execute(workflow, variables={"items": ["a", "b", "", "c"]})
    results = result.variables["results"]
    assert len(results) == 2
    assert results[0] == {"summary": "done_1"}
    assert results[1] == {"summary": "done_2"}


@pytest.mark.asyncio
async def test_continue_in_while(mock_agent, runtime):
    call_count = 0

    async def mock_query(prompt, **kwargs):
        nonlocal call_count
        call_count += 1
        return f'{{"counter": "{3 - call_count}"}}'

    mock_agent.query = AsyncMock(side_effect=mock_query)
    workflow = WorkflowNode(
        body=[
            SetNode(variable="counter", value="3"),
            SetNode(variable="skip_flag", value="yes"),
            WhileNode(
                expression="counter > 0",
                max_iterations=10,
                body=[
                    TaskNode(task_id="decrement", goal="Decrement.", expose=["counter"]),
                    IfNode(
                        expression="skip_flag",
                        then_body=[
                            SetNode(variable="skip_flag", value=""),
                            ContinueNode(message="skipping once"),
                        ],
                        else_body=[],
                    ),
                    TaskNode(task_id="extra", goal="Extra work.", expose=[]),
                ],
            ),
        ]
    )
    await runtime.execute(workflow)
    # 3 decrement calls + 2 extra calls (first iteration skips extra via continue)
    assert mock_agent.query.call_count == 5


@pytest.mark.asyncio
async def test_break_in_while(mock_agent, runtime):
    call_count = 0

    async def mock_query(prompt, **kwargs):
        nonlocal call_count
        call_count += 1
        return f'{{"val": "v{call_count}"}}'

    mock_agent.query = AsyncMock(side_effect=mock_query)
    workflow = WorkflowNode(
        body=[
            SetNode(variable="go", value="true"),
            WhileNode(
                expression="go",
                max_iterations=100,
                body=[
                    TaskNode(task_id="work", goal="Do work.", expose=["val"]),
                    BreakNode(message="done after first iteration"),
                ],
            ),
        ]
    )
    await runtime.execute(workflow)
    assert mock_agent.query.call_count == 1


@pytest.mark.asyncio
async def test_continue_outside_loop_raises(runtime):
    workflow = WorkflowNode(body=[ContinueNode(message="nowhere to continue")])
    with pytest.raises(AWLRuntimeError, match="@continue outside loop"):
        await runtime.execute(workflow)


@pytest.mark.asyncio
async def test_break_outside_loop_raises(runtime):
    workflow = WorkflowNode(body=[BreakNode(message="nowhere to break")])
    with pytest.raises(AWLRuntimeError, match="@break outside loop"):
        await runtime.execute(workflow)


@pytest.mark.asyncio
async def test_break_in_nested_loop_only_breaks_inner(mock_agent, runtime):
    """@break inside a nested loop should only exit the inner loop."""
    call_count = 0

    async def mock_query(prompt, **kwargs):
        nonlocal call_count
        call_count += 1
        return f'{{"result": "ok_{call_count}"}}'

    mock_agent.query = AsyncMock(side_effect=mock_query)
    workflow = WorkflowNode(
        body=[
            LoopNode(
                collection="outer",
                item_var="o",
                collect="results",
                body=[
                    LoopNode(
                        collection="inner",
                        item_var="i",
                        body=[
                            TaskNode(task_id="work", goal="Do ${o} ${i}.", expose=["result"]),
                            BreakNode(message="break inner after first"),
                        ],
                    ),
                    TaskNode(task_id="after", goal="After inner loop for ${o}.", expose=["result"]),
                ],
            ),
        ]
    )
    await runtime.execute(workflow, variables={"outer": ["a", "b"], "inner": ["x", "y", "z"]})
    # For each outer item: 1 inner task (then break) + 1 after task = 2 per outer, 4 total
    assert mock_agent.query.call_count == 4


@pytest.mark.asyncio
async def test_pre_extract_no_substring_collision(mock_agent, tmp_path):
    """Stale report pr-analysis-101.md must NOT match goal mentioning pr-analysis-1014."""
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir(exist_ok=True)

    stale = reports_dir / "pr-analysis-101.md"
    stale.write_text("=== NEEDS CODE CHANGES ===\nfalse\n\n=== ABANDON REQUESTED ===\nfalse\n")

    correct = reports_dir / "pr-analysis-1014.md"
    correct.write_text("=== NEEDS CODE CHANGES ===\ntrue\n\n=== ABANDON REQUESTED ===\nfalse\n")

    mock_agent.report_tools = MagicMock()
    mock_agent.report_tools.reports_dir = reports_dir
    mock_agent.query = AsyncMock(return_value="fallback")

    runtime = AWLRuntime(mock_agent)
    task = TaskNode(
        task_id="extract",
        goal='Read report "pr-analysis-1014".',
        expose=["needs_code_changes", "abandon_requested"],
    )
    result = runtime._pre_extract_from_reports(task)

    assert result["needs_code_changes"] is True
    assert result["abandon_requested"] is False


# ---- jev-backed goal success evaluation ------------------------------------


def _goal():
    return GoalNode(goal_id="g", success_criteria="Failure rate below 10%")


@pytest.mark.asyncio
async def test_goal_success_uses_jev_when_configured(mock_agent, runtime):
    mock_agent.config.jev_enabled = True
    mock_agent.config.jev_api_key = "k"
    runtime._variables = {"failure_rate": 2}

    async def fake_decide(config, state, questions):
        return {"answers": {"success_met": {"type": "noul", "noul": 0.9}}}

    with patch("ai_assist.awl_runtime.jev_decide", side_effect=fake_decide):
        await runtime._evaluate_goal_success(_goal())

    assert runtime._variables["_goal_success_met"] is True
    assert "jev" in runtime._variables["_goal_success_reason"]
    mock_agent.query.assert_not_called()


@pytest.mark.asyncio
async def test_goal_success_jev_below_threshold_not_met(mock_agent, runtime):
    mock_agent.config.jev_enabled = True
    mock_agent.config.jev_api_key = "k"

    async def fake_decide(config, state, questions):
        return {"answers": {"success_met": {"type": "noul", "noul": 0.3}}}

    with patch("ai_assist.awl_runtime.jev_decide", side_effect=fake_decide):
        await runtime._evaluate_goal_success(_goal())

    assert runtime._variables["_goal_success_met"] is False
    mock_agent.query.assert_not_called()


@pytest.mark.asyncio
async def test_goal_success_jev_error_falls_back_to_llm(mock_agent, runtime):
    mock_agent.config.jev_enabled = True
    mock_agent.config.jev_api_key = "k"
    mock_agent.query.return_value = '```json\n{"success_met": true, "reason": "done"}\n```'

    async def fake_decide(config, state, questions):
        raise JevError("boom")

    with patch("ai_assist.awl_runtime.jev_decide", side_effect=fake_decide):
        await runtime._evaluate_goal_success(_goal())

    mock_agent.query.assert_called_once()
    assert runtime._variables["_goal_success_met"] is True
    assert runtime._variables["_goal_success_reason"] == "done"


@pytest.mark.asyncio
async def test_goal_success_unconfigured_uses_llm(mock_agent, runtime):
    # Default fixture has jev disabled.
    mock_agent.query.return_value = '```json\n{"success_met": false, "reason": "not yet"}\n```'

    with patch("ai_assist.awl_runtime.jev_decide") as decide:
        await runtime._evaluate_goal_success(_goal())
        decide.assert_not_called()

    mock_agent.query.assert_called_once()
    assert runtime._variables["_goal_success_met"] is False


# ---- jev-backed @task success verification (opt-in observability) ----------


def _verify_workflow():
    return WorkflowNode(
        body=[
            TaskNode(
                task_id="triage",
                goal="Triage the failures.",
                success="All failures were categorized.",
                expose=["categorized"],
            ),
        ]
    )


@pytest.mark.asyncio
async def test_task_verify_sets_confidence_when_enabled(mock_agent, runtime):
    mock_agent.config.jev_enabled = True
    mock_agent.config.jev_api_key = "k"
    mock_agent.config.jev_verify_tasks = True
    mock_agent.query.return_value = '```json\n{"categorized": true}\n```'

    async def fake_decide(config, state, questions):
        assert "task_success" in questions
        return {"answers": {"task_success": {"type": "noul", "noul": 0.95}}}

    with patch("ai_assist.awl_runtime.jev_decide", side_effect=fake_decide) as decide:
        result = await runtime.execute(_verify_workflow())

    decide.assert_called_once()
    assert result.success is True
    assert result.task_outcomes[0].success_confidence == 0.95


@pytest.mark.asyncio
async def test_task_verify_low_confidence_still_succeeds(mock_agent, runtime):
    mock_agent.config.jev_enabled = True
    mock_agent.config.jev_api_key = "k"
    mock_agent.config.jev_verify_tasks = True
    mock_agent.query.return_value = '```json\n{"categorized": true}\n```'

    async def fake_decide(config, state, questions):
        return {"answers": {"task_success": {"type": "noul", "noul": 0.2}}}

    with patch("ai_assist.awl_runtime.jev_decide", side_effect=fake_decide):
        result = await runtime.execute(_verify_workflow())

    # Verification is observability only: control flow is unchanged.
    assert result.success is True
    assert result.task_outcomes[0].status == "success"
    assert result.task_outcomes[0].success_confidence == 0.2


@pytest.mark.asyncio
async def test_task_verify_off_by_default(mock_agent, runtime):
    # jev configured but verify flag off (fixture default) -> no jev call.
    mock_agent.config.jev_enabled = True
    mock_agent.config.jev_api_key = "k"
    mock_agent.query.return_value = '```json\n{"categorized": true}\n```'

    with patch("ai_assist.awl_runtime.jev_decide") as decide:
        result = await runtime.execute(_verify_workflow())
        decide.assert_not_called()

    assert result.task_outcomes[0].success_confidence is None


@pytest.mark.asyncio
async def test_task_verify_error_does_not_disrupt_task(mock_agent, runtime):
    mock_agent.config.jev_enabled = True
    mock_agent.config.jev_api_key = "k"
    mock_agent.config.jev_verify_tasks = True
    mock_agent.query.return_value = '```json\n{"categorized": true}\n```'

    async def fake_decide(config, state, questions):
        raise JevError("boom")

    with patch("ai_assist.awl_runtime.jev_decide", side_effect=fake_decide):
        result = await runtime.execute(_verify_workflow())

    assert result.success is True
    assert result.task_outcomes[0].status == "success"
    assert result.task_outcomes[0].success_confidence is None


# --- internal__finish_task: the agent reports the task outcome ---


def _finishing(mock_agent, arguments: dict, text: str = "Done."):
    """Make the model call internal__finish_task with ``arguments``, then reply ``text``."""

    async def query(prompt, **kwargs):
        await mock_agent.task_result_tool.execute_tool("finish_task", arguments)
        return text

    return AsyncMock(side_effect=query)


@pytest.mark.asyncio
async def test_finish_failed_fails_task_and_stops_workflow(mock_agent, runtime):
    mock_agent.query = _finishing(
        mock_agent,
        {"status": "failed", "reason": "listing returned a null dataset id"},
        text='Step 3 failed.\n```json\n{"ids": ""}\n```',
    )
    workflow = WorkflowNode(
        body=[
            TaskNode(task_id="list", goal="List the videos.", expose=["ids"]),
            TaskNode(task_id="report", goal="Write the report."),
        ]
    )
    result = await runtime.execute(workflow)

    assert result.success is False
    assert [o.status for o in result.task_outcomes] == ["failed"]
    assert "null dataset id" in result.task_outcomes[0].summary
    assert "ids" not in result.variables
    mock_agent.query.assert_called_once()  # no nudge, and the next task never ran


@pytest.mark.asyncio
async def test_finish_failed_with_continue_on_failure_runs_next_task(mock_agent, runtime):
    calls = []

    async def query(prompt, **kwargs):
        calls.append(prompt)
        if len(calls) == 1:
            await mock_agent.task_result_tool.execute_tool("finish_task", {"status": "failed", "reason": "no data"})
        return "Done."

    mock_agent.query = AsyncMock(side_effect=query)
    workflow = WorkflowNode(
        body=[
            TaskNode(task_id="t1", goal="Fetch.", hints=["continue-on-failure"]),
            TaskNode(task_id="t2", goal="Report."),
        ]
    )
    result = await runtime.execute(workflow)

    assert [o.status for o in result.task_outcomes] == ["failed", "success"]


@pytest.mark.asyncio
async def test_finish_success_exposes_values_without_json(mock_agent, runtime):
    mock_agent.query = _finishing(mock_agent, {"status": "success", "values": {"ids": "a b", "count": 2}})
    workflow = WorkflowNode(body=[TaskNode(task_id="list", goal="List.", expose=["ids", "count"])])
    result = await runtime.execute(workflow)

    assert result.success is True
    assert result.variables["ids"] == "a b"
    assert result.variables["count"] == 2
    assert result.task_outcomes[0].expose_methods == {"ids": "finish_tool", "count": "finish_tool"}
    mock_agent.query.assert_called_once()


@pytest.mark.asyncio
async def test_finish_success_missing_key_falls_back_to_response(mock_agent, runtime):
    mock_agent.query = _finishing(
        mock_agent, {"status": "success", "values": {"ids": "a b"}}, text='```json\n{"count": 2}\n```'
    )
    workflow = WorkflowNode(body=[TaskNode(task_id="list", goal="List.", expose=["ids", "count"])])
    result = await runtime.execute(workflow)

    assert result.variables["ids"] == "a b"
    assert result.variables["count"] == 2
    assert result.task_outcomes[0].expose_methods == {"ids": "finish_tool", "count": "json"}


@pytest.mark.asyncio
async def test_finish_values_restricted_to_expose(mock_agent, runtime):
    mock_agent.query = _finishing(mock_agent, {"status": "success", "values": {"ids": "a", "extra": "x"}})
    workflow = WorkflowNode(body=[TaskNode(task_id="list", goal="List.", expose=["ids"])])
    result = await runtime.execute(workflow)

    assert "extra" not in result.variables


@pytest.mark.asyncio
async def test_finish_failed_in_loop_skips_collect(mock_agent, runtime):
    async def query(prompt, **kwargs):
        if "item b" in prompt:
            await mock_agent.task_result_tool.execute_tool("finish_task", {"status": "failed", "reason": "broken"})
        else:
            await mock_agent.task_result_tool.execute_tool("finish_task", {"status": "success", "values": {"r": 1}})
        return "Done."

    mock_agent.query = AsyncMock(side_effect=query)
    workflow = WorkflowNode(
        body=[
            LoopNode(
                collection="items",
                item_var="item",
                collect="results",
                body=[TaskNode(task_id="t", goal="Process item ${item}.", expose=["r"])],
            )
        ]
    )
    result = await runtime.execute(workflow, variables={"items": ["a", "b"]})

    assert result.variables["results"] == [{"r": 1}]


@pytest.mark.asyncio
async def test_finish_tool_inactive_after_task(mock_agent, runtime):
    mock_agent.query.return_value = "Done."
    await runtime.execute(WorkflowNode(body=[TaskNode(task_id="t", goal="Do it.")]))

    assert not mock_agent.task_result_tool.active


@pytest.mark.asyncio
async def test_task_prompt_asks_for_finish_tool(mock_agent, runtime):
    mock_agent.query.return_value = "Done."
    workflow = WorkflowNode(
        body=[
            TaskNode(task_id="t1", goal="List.", expose=["ids", "count"]),
            TaskNode(task_id="t2", goal="Report."),
        ]
    )
    await runtime.execute(workflow)

    prompts = [c[0][0] for c in mock_agent.query.call_args_list if "You are executing task" in c[0][0]]
    with_expose, without_expose = prompts
    assert "internal__finish_task" in with_expose
    assert "ids, count" in with_expose
    assert 'status="failed"' in with_expose
    assert "internal__finish_task" in without_expose
    assert 'status="failed"' in without_expose


@pytest.mark.asyncio
async def test_expose_nudge_does_not_ask_to_infer_values(mock_agent, runtime):
    """A missing value must stay missing, not be guessed from narration."""
    prompts = []

    async def query(prompt, **kwargs):
        prompts.append(prompt)
        return "Now writing the final report." if len(prompts) == 1 else '```json\n{"brief_report": null}\n```'

    mock_agent.query = AsyncMock(side_effect=query)
    result = await runtime.execute(
        WorkflowNode(body=[TaskNode(task_id="brief", goal="Write the brief.", expose=["brief_report"])])
    )

    nudge = prompts[1]
    assert "best judgement" not in nudge
    assert "null" in nudge
    assert result.variables["brief_report"] is None


# --- Task limits: a task that runs out of time or turns is unfinished ---


@pytest.mark.asyncio
async def test_task_hitting_its_limit_without_finishing_fails(mock_agent, runtime):
    from ai_assist.query_errors import QueryIncompleteError

    async def query(prompt, **kwargs):
        assert kwargs.get("raise_on_incomplete") is True
        raise QueryIncompleteError("Task timeout after 600 seconds (max: 600s)")

    mock_agent.query = AsyncMock(side_effect=query)
    workflow = WorkflowNode(
        body=[
            TaskNode(task_id="candidates", goal="Build candidates.", expose=["candidates_path"]),
            TaskNode(task_id="evaluate", goal="Evaluate ${candidates_path}."),
        ]
    )
    result = await runtime.execute(workflow)

    assert result.success is False
    assert [o.status for o in result.task_outcomes] == ["failed"]
    assert "stopped before finishing" in result.task_outcomes[0].summary
    assert "Task timeout" in result.task_outcomes[0].summary
    mock_agent.query.assert_called_once()  # no expose nudge, next task never ran


@pytest.mark.asyncio
async def test_task_hitting_its_limit_after_reporting_keeps_the_report(mock_agent, runtime):
    from ai_assist.query_errors import QueryIncompleteError

    async def query(prompt, **kwargs):
        await mock_agent.task_result_tool.execute_tool(
            "finish_task", {"status": "success", "values": {"candidates_path": "/tmp/c.md"}}
        )
        raise QueryIncompleteError("Maximum turns reached without final answer")

    mock_agent.query = AsyncMock(side_effect=query)
    result = await runtime.execute(
        WorkflowNode(body=[TaskNode(task_id="candidates", goal="Build.", expose=["candidates_path"])])
    )

    assert result.success is True
    assert result.variables["candidates_path"] == "/tmp/c.md"


@pytest.mark.asyncio
async def test_fail_message_interpolates_variables(runtime):
    workflow = WorkflowNode(body=[FailNode(message="No valid channel under ${root} for ${ids}")])

    with pytest.raises(AWLRuntimeError, match=r"^No valid channel under /data/transcripts for a,b$"):
        await runtime.execute(workflow, variables={"root": "/data/transcripts", "ids": "a,b"})


def test_validate_warns_on_undefined_variable_in_fail_message():
    workflow = WorkflowNode(body=[FailNode(message="Nothing found under ${missing_root}")])

    warnings = validate_workflow_variables(workflow)

    assert warnings == ["@fail: variable 'missing_root' used before definition"]


@pytest.mark.asyncio
async def test_task_without_max_time_has_no_time_limit(mock_agent, runtime):
    from ai_assist.agent import NO_TIME_LIMIT

    mock_agent.query.return_value = "Done."
    await runtime.execute(
        WorkflowNode(body=[TaskNode(task_id="t1", goal="Do."), TaskNode(task_id="t2", goal="Do.", max_time=900)])
    )

    task_calls = [c for c in mock_agent.query.call_args_list if "You are executing task" in c[0][0]]
    assert task_calls[0].kwargs["max_time_seconds"] == NO_TIME_LIMIT
    assert task_calls[1].kwargs["max_time_seconds"] == 900


@pytest.mark.asyncio
async def test_awl_task_exposes_command_timeout_budget_only_during_query(mock_agent, runtime):
    from ai_assist.command_timeout import current_command_timeout_budget

    seen = []

    async def query(*_args, **_kwargs):
        budget = current_command_timeout_budget()
        seen.append((budget.default_timeout, budget.max_time))
        return "Done."

    mock_agent.query.side_effect = query
    await runtime.execute(
        WorkflowNode(body=[TaskNode(task_id="checks", goal="Run checks.", max_time=900, command_timeout=120)])
    )

    assert seen == [(120, 900)]
    assert current_command_timeout_budget() is None


@pytest.mark.asyncio
async def test_task_tool_calls_are_audited_with_script_and_task(mock_agent, tmp_path):
    import json

    from ai_assist.audit import AuditLogger

    mock_agent.audit_logger = AuditLogger(audit_dir=tmp_path)

    async def query(*args, **kwargs):
        mock_agent.audit_logger.log_tool_call("internal__read_file", {"path": "/tmp/f"}, "ok", success=True)
        return "done"

    mock_agent.query = AsyncMock(side_effect=query)
    workflow = WorkflowNode(body=[TaskNode(task_id="gather", goal="Gather things.")])

    await AWLRuntime(mock_agent, script_path="/flows/demo.awl").execute(workflow)
    mock_agent.audit_logger.log_tool_call("internal__read_file", {"path": "/tmp/g"}, "ok", success=True)

    entries = [json.loads(line) for line in (tmp_path / "tool_calls.jsonl").read_text().splitlines()]
    assert (entries[0]["script"], entries[0]["task"]) == ("/flows/demo.awl", "gather")
    assert "task" not in entries[1]
