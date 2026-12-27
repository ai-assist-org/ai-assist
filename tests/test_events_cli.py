"""Tests for the /events publish CLI entrypoint."""

import json

from ai_assist.main import events_publish_command


def _publish(tmp_path, args, payload='{"n": 1}'):
    return events_publish_command(["publish", "--root", str(tmp_path), *args], payload)


def test_publish_writes_to_channel(tmp_path):
    assert _publish(tmp_path, ["--channel", "ci"]) == 0
    inbox = tmp_path / "events" / "ci" / "inbox"
    files = list(inbox.glob("*.json"))
    assert len(files) == 1
    assert json.loads(files[0].read_text()) == {"n": 1}


def test_publish_coalesce_key_replaces_pending(tmp_path):
    assert _publish(tmp_path, ["--channel", "ci", "--coalesce-key", "repo#1"], '{"n": 1}') == 0
    assert _publish(tmp_path, ["--channel", "ci", "--coalesce-key", "repo#1"], '{"n": 2}') == 0
    files = list((tmp_path / "events" / "ci" / "inbox").glob("*.json"))
    assert len(files) == 1
    assert json.loads(files[0].read_text())["n"] == 2


def test_publish_requires_channel(tmp_path):
    assert _publish(tmp_path, []) == 1


def test_publish_rejects_bad_subcommand(tmp_path):
    assert events_publish_command(["peek"], "{}") == 1


def test_publish_rejects_unknown_argument(tmp_path):
    assert _publish(tmp_path, ["--channel", "ci", "--bogus"]) == 1


def test_publish_rejects_invalid_json(tmp_path):
    assert _publish(tmp_path, ["--channel", "ci"], "not json") == 1


def test_publish_rejects_non_object_json(tmp_path):
    assert _publish(tmp_path, ["--channel", "ci"], "[1, 2]") == 1
