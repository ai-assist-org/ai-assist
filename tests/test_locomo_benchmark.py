"""Tests for the locomo benchmark helpers"""

import importlib
from types import SimpleNamespace
from unittest.mock import MagicMock

ingest = importlib.import_module("benchmarks.locomo.ingest")


class _FakeResponse:
    def __init__(self, text: str | None):
        if text is None:
            self.content = []
        else:
            self.content = [SimpleNamespace(text=text)]


def _fake_client(responses: list[_FakeResponse]) -> MagicMock:
    client = MagicMock()
    client.messages.create.side_effect = responses
    return client


def test_llm_json_parses_first_try():
    client = _fake_client([_FakeResponse('```json\n{"insights": []}\n```')])

    assert ingest._llm_json(client, "model", "prompt") == {"insights": []}
    assert client.messages.create.call_count == 1


def test_llm_json_retries_once_on_malformed_json():
    client = _fake_client([_FakeResponse("not json at all"), _FakeResponse('{"insights": [1]}')])

    assert ingest._llm_json(client, "model", "prompt") == {"insights": [1]}
    assert client.messages.create.call_count == 2


def test_llm_json_returns_none_after_two_failures():
    client = _fake_client([_FakeResponse("nope"), _FakeResponse("still nope")])

    assert ingest._llm_json(client, "model", "prompt") is None
    assert client.messages.create.call_count == 2


def test_llm_json_retries_on_empty_content():
    client = _fake_client([_FakeResponse(None), _FakeResponse('{"insights": []}')])

    assert ingest._llm_json(client, "model", "prompt") == {"insights": []}
    assert client.messages.create.call_count == 2


def test_llm_json_strips_code_fence():
    client = _fake_client([_FakeResponse('```json\n{"connections": []}\n```')])

    assert ingest._llm_json(client, "model", "prompt") == {"connections": []}
