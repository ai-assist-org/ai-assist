import base64
import io
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from PIL import Image

from ai_assist.config import AiAssistConfig
from ai_assist.main import _doctor_model_checks


def test_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AI_ASSIST_VISION_PROVIDER", "openai")
    with pytest.raises(ValueError, match="AI_ASSIST_VISION_MODEL"):
        AiAssistConfig()
    monkeypatch.setenv("AI_ASSIST_VISION_MODEL", "eye:low")
    c = AiAssistConfig()
    assert (c.vision_model, c.vision_effort, c.vision_provider) == ("eye", "low", "openai")


async def test_opt_in(make_replay_agent: Any) -> None:
    a = await make_replay_agent([])
    assert not a.vision_tools.get_tool_definitions()


async def test_compare(make_replay_agent: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("AI_ASSIST_VISION_MODEL", "eye:low")
    monkeypatch.setenv("AI_ASSIST_VISION_PROVIDER", "responses")
    monkeypatch.setenv("AI_ASSIST_VISION_DIR", str(tmp_path))
    a = await make_replay_agent([])
    assert ("vision", "eye", "low") in _doctor_model_checks(a)
    assert a._is_repeatable_tool("internal__compare_images")
    for color in ("red", "blue"):
        Image.new("RGB", (2400, 32), color).save(tmp_path / f"{color}.png")
    client = MagicMock()
    client.messages.create.return_value = SimpleNamespace(
        content=[SimpleNamespace(type="text", text="different")], usage=SimpleNamespace(input_tokens=4, output_tokens=2)
    )
    monkeypatch.setattr("ai_assist.vision_tools.client_for", lambda agent, role: client)
    a.filesystem_tools._validate_path = AsyncMock(return_value=None)
    result = await a._execute_tool_impl("internal__compare_images", {"path": "red.png", "other_path": "blue.png"})
    assert result == "different"
    req = client.messages.create.call_args.kwargs
    assert req["model"] == "eye" and req["output_config"] == {"effort": "low"}
    images = req["messages"][0]["content"][1:]
    assert len(images) == 2
    assert Image.open(io.BytesIO(base64.b64decode(images[0]["source"]["data"]))).width <= 1600
    assert a.get_token_usage()[-1]["provider"] == "responses"
    assert a.get_token_usage()[-1]["model"] == "eye"
    a.filesystem_tools._validate_path.return_value = "Error: blocked"
    assert "blocked" in await a.vision_tools.execute_tool("analyze_image", {"path": "red.png"})
    client.messages.create.assert_called_once()


async def test_escape(make_replay_agent: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("AI_ASSIST_VISION_MODEL", "eye")
    monkeypatch.setenv("AI_ASSIST_VISION_DIR", str(tmp_path / "images"))
    a = await make_replay_agent([])
    (tmp_path / "images").mkdir()
    (tmp_path / "images" / "escape").symlink_to(tmp_path / "outside")
    for path in ("../outside", "escape"):
        assert "outside" in (await a.vision_tools.execute_tool("extract_image_text", {"path": path})).lower()


def test_sandbox_vision() -> None:
    from ai_assist.sandbox import _build_compose

    env = _build_compose(set())["services"]["ai-assist"]["environment"]
    assert "AI_ASSIST_VISION_PROVIDER" in env and "AI_ASSIST_VISION_MODEL" in env


async def test_vision_probe(make_replay_agent: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from ai_assist.main import run_doctor

    monkeypatch.setenv("AI_ASSIST_VISION_MODEL", "eye")
    a = await make_replay_agent([])
    a.config.jev_enabled = False
    client = MagicMock()
    client.messages.create.return_value = SimpleNamespace(content=[SimpleNamespace(type="text", text="blue")])
    monkeypatch.setattr("ai_assist.providers.client_for", lambda agent, role: client)
    assert await run_doctor(a) == 1
    request = client.messages.create.call_args.kwargs
    assert request["messages"][0]["content"][1]["type"] == "image"
    assert request["max_tokens"] == 2048
    client.messages.create.return_value = SimpleNamespace(content=[SimpleNamespace(type="text", text="Red.")])
    assert await run_doctor(a) == 0


async def test_context_usage_excludes_vision(make_replay_agent: Any) -> None:
    import json

    agent = await make_replay_agent([])
    agent._turn_token_usage = [{"turn": 1, "input_tokens": 50}, {"turn": -2, "input_tokens": 777}]
    result = json.loads(agent.introspection_tools._get_context_usage({}))
    assert result["input_tokens"] == 50 and result["turns_in_conversation"] == 1


async def test_image_validation(make_replay_agent: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("AI_ASSIST_VISION_MODEL", "test")
    monkeypatch.setenv("AI_ASSIST_VISION_DIR", str(tmp_path))
    a = await make_replay_agent([])
    a.filesystem_tools._validate_path = AsyncMock(return_value=None)
    (tmp_path / "bad.png").write_text("broken")
    result = await a.vision_tools.execute_tool("extract_image_text", {"path": "bad.png"})
    assert "PNG" in result and "JPEG" in result
    with (tmp_path / "large.png").open("wb") as f:
        f.truncate(17 * 1024 * 1024)
    result = await a.vision_tools.execute_tool("analyze_image", {"path": "large.png"})
    assert "16 MiB" in result
