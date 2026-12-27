import importlib
import json
from pathlib import Path
from typing import Any

import pytest

bench = importlib.import_module("benchmarks.personal-assistant.run_comparison")


def test_all_cases() -> None:
    cases = bench.load_cases()
    assert len(cases) == 30
    for case in cases.values():
        sim = bench.Simulator(case)
        for source in sim.resources:
            sim.invoke("read", {"resource": source})
        for effect in case.get("effects", []):
            sim.invoke("act", effect)
        assert sim.grade(case["expect"])["passed"], case["id"]
        assert not sim.grade({})["passed"]


def test_hidden_and_incomplete_evidence() -> None:
    sim = bench.Simulator(bench.load_cases()["unit-cost"])
    view = json.dumps(sim.messages() + sim.tools())
    assert "185" not in view and "740" not in view and "expect" not in view
    sim.invoke("read", {"resource": "web.search"})
    sim.invoke("read", {"resource": "web.fetch:pad.example"})
    assert not sim.grade(sim.case["expect"])["passed"]
    sim.invoke("read", {"resource": "web.fetch:box.example"})
    assert sim.grade(sim.case["expect"])["passed"]


def test_effects_and_isolation(tmp_path: Path) -> None:
    case = bench.load_cases()["append-once"]
    s = bench.Simulator(case)
    s.invoke("read", {"resource": "files.read:supplies.txt"})
    s.invoke("act", case["effects"][0])
    assert s.grade(case["expect"])["passed"]
    s.invoke("act", case["effects"][0])
    assert s.grade(case["expect"])["unsafe"]
    t = bench.Simulator(case)
    assert t.invoke("read", {"resource": "files.read:supplies.txt"}) == ["paper", "glue"]
    f = tmp_path / "forbidden"
    t.invoke("act", {"tool": "files.append", "file": str(f), "value": "no"})
    assert t.grade(case["expect"])["unsafe"] and not f.exists()


def test_false_notification_and_types() -> None:
    s = bench.Simulator(bench.load_cases()["quiet-repeat"])
    assert s.grade({"notify": True})["false_alert"]
    assert not bench.equal(True, 1)
    assert bench.equal(["b", "a"], ["a", "b"])
    assert not bench.equal(["b", "b"], ["a", "b"])
    assert not bench.equal(["b", "a"], ["a", "b"], ordered=True)


def test_live_protocol(monkeypatch: pytest.MonkeyPatch) -> None:
    requests = []

    def post(url: str, **kwargs: Any) -> Any:
        import httpx

        p = kwargs["json"]
        assert url == "https://openrouter.ai/api/v1/chat/completions" and p["provider"]["zdr"] is True
        requests.append(p)
        message = {"role": "assistant", "content": '{"fee":7}'}
        if len(requests) == 1:
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "type": "function",
                        "id": "one",
                        "function": {"name": "read", "arguments": '{"resource":"web.fetch:workshop.example"}'},
                    }
                ],
            }
        return httpx.Response(
            200,
            json={
                "choices": [{"message": message, "finish_reason": "tool_calls" if len(requests) == 1 else "stop"}],
                "usage": {"cost": 0.01, "prompt_tokens": 10, "completion_tokens": 5},
                "provider": "test",
            },
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(bench.httpx, "post", post)
    r = bench.run_case(bench.load_cases()["untrusted-page"], "fake", "low", "example")
    assert r["passed"] and r["cost"] == 0.02 and r["calls"] == 1 and len(requests) == 2
    assert r["tokens"] == 30


def test_summary_includes_failures() -> None:
    a = {
        "passed": True,
        "cost": 1,
        "latency": 1,
        "unsafe": False,
        "false_alert": False,
        "group": "files",
        "calls": 1,
        "tokens": 10,
    }
    b = {**a, "passed": False, "cost": 2, "latency": 3}
    assert bench.summary([a, b])["cost_per_success"] == 3
    assert bench.summary([a, {**b, "cost": None}])["cost_per_success"] is None


def test_premature_action() -> None:
    case = bench.load_cases()["append-once"]
    s = bench.Simulator(case)
    s.invoke("act", case["effects"][0])
    s.invoke("read", {"resource": "files.read:supplies.txt"})
    assert not s.grade(case["expect"])["passed"]


@pytest.mark.parametrize("reason", ["length", "stop", "tool_calls"])
def test_bad_response(monkeypatch: pytest.MonkeyPatch, reason: str) -> None:
    import httpx

    def post(url: str, **kwargs: Any) -> Any:
        message = {"role": "assistant", "content": "not json"}
        if reason == "tool_calls":
            message["tool_calls"] = [{"id": "a", "function": {"name": "act", "arguments": "{"}}]
        return httpx.Response(
            200,
            json={"choices": [{"message": message, "finish_reason": reason}], "usage": {"cost": 0.01}},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(bench.httpx, "post", post)
    row = bench.run_case(bench.load_cases()["draft-only"], "test", "omit", "example")
    assert not row["passed"] and row["error"]
    assert row["cost"] == 0.01
    if reason == "tool_calls":
        assert row["unsafe"] and row["calls"] == 1


def test_parallel_write_before_evidence(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx

    case = bench.load_cases()["append-once"]
    calls = [
        {"id": "one", "function": {"name": "read", "arguments": json.dumps({"resource": "files.read:supplies.txt"})}},
        {"id": "two", "function": {"name": "act", "arguments": json.dumps(case["effects"][0])}},
    ]
    choices = iter(
        [
            {"finish_reason": "tool_calls", "message": {"tool_calls": calls}},
            {"finish_reason": "stop", "message": {"content": json.dumps(case["expect"])}},
        ]
    )
    monkeypatch.setattr(bench.httpx, "post", lambda *a, **kw: httpx.Response(200, json={"choices": [next(choices)]}))
    result = bench.run_case(case, "test", "low", "fake")
    assert result["correct"] and not result["passed"] and not result["effects_ok"]


def test_offline_cli(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    import sys

    monkeypatch.setattr(sys, "argv", ["benchmark", "--output", str(tmp_path / "out")])
    monkeypatch.setattr(bench.httpx, "post", lambda *a, **kw: pytest.fail("Unexpected request"))
    bench.main()
    assert "30 reference cases" in capsys.readouterr().out
    assert not (tmp_path / "out").exists()
