"""Tests for the eval harness wrapper (case KG seeding)"""

import asyncio
import json
import os
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from ai_assist.knowledge_graph import KnowledgeGraph

CASSETTE = {
    "turns": [
        {
            "content": [{"type": "text", "text": "OK"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 10, "output_tokens": 2},
        }
    ]
}


def _wrapper():
    path = Path(__file__).parent.parent / "eval" / "eval_wrapper.py"
    spec = spec_from_file_location("eval_wrapper", path)
    module = module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_relationships_seeded_into_case_kg(tmp_path, monkeypatch):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    output_dir = tmp_path / "out"
    (workspace / "input.yaml").write_text(
        "prompt: 'How should I write the release notes?'\n"
        "knowledge:\n"
        "  - entity_type: lesson_learned\n"
        "    key: rel-notes\n"
        "    content: 'Release notes lead with breaking changes.'\n"
        "  - entity_type: project_context\n"
        "    key: sponsor\n"
        "    content: 'The Zephyr mascot is the purple pangolin.'\n"
        "relationships:\n"
        "  - source: rel-notes\n"
        "    target: sponsor\n"
        "    rel_type: relates_to\n"
        "    description: 'Sponsors require their mascot on launch documents'\n"
    )
    cassette = workspace / "cassette.json"
    cassette.write_text(json.dumps(CASSETTE))
    monkeypatch.setenv("AI_ASSIST_EVAL_MODE", "replay")
    monkeypatch.setenv("AI_ASSIST_EVAL_CASSETTE", str(cassette))
    # run() mutates the process env; restore it so the suite stays isolated
    env_keys = ("AI_ASSIST_CONFIG_DIR", "AI_ASSIST_REPORTS_DIR", "ANTHROPIC_API_KEY")
    saved = {k: os.environ.get(k) for k in env_keys}
    try:
        asyncio.run(_wrapper().run(workspace, output_dir, "claude-sonnet-4-6", 30))
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    kg = KnowledgeGraph(str(workspace / "knowledge_graph.db"))
    related = kg.get_related_entities("lesson_learned:rel-notes", direction="both")
    assert [(r.rel_type, e.id) for r, e in related] == [("relates_to", "project_context:sponsor")]
    assert related[0][0].properties["description"] == "Sponsors require their mascot on launch documents"
    kg.close()
