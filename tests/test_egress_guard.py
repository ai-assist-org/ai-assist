import gzip
import hashlib
import json
import os
import re
import zlib
from pathlib import Path

import pytest

from ai_assist.config import AiAssistConfig
from ai_assist.egress_guard import git_pack_diagnostics, git_rejection, inspect_body
from ai_assist.filesystem_tools import FilesystemTools


@pytest.mark.parametrize(
    "profile,body,rule",
    [
        ("full_dlp", b"CONFIDENTIAL_INTERNAL_PROJECT", "internal-marker"),
        ("full_dlp", b"CILAB-123", "internal-ticket"),
        ("full_dlp", b"See [details](https://redhat.atlassian.net/browse/EXAMPLE-1)", None),
        ("full_dlp", b"https://REDHAT.ATLASSIAN.NET/", None),
        ("full_dlp", b"https://other.atlassian.net/", None),
        ("secrets_only", b"https://redhat.atlassian.net/", None),
        ("secrets_only", b"CILAB-123", None),
        ("secrets_only", b"AKIA" + b"A" * 16, "aws-key"),
        ("none", b"AKIA" + b"A" * 16, None),
    ],
)
def test_inspection_profiles(profile: str, body: bytes, rule: str | None) -> None:
    assert inspect_body(profile, gzip.compress(body), "gzip") == rule


@pytest.mark.parametrize("profile", ["secrets_only", "full_dlp"])
def test_api_secret_does_not_match_inside_disk_filename(profile: str) -> None:
    filename = b"machine-config/01-disk-" + b"a" * 28 + b".yaml"
    assert inspect_body(profile, filename) is None
    assert inspect_body(profile, b"api_key=sk-" + b"a" * 28) == "api-secret"


def test_coding_agent_api_secret_policy_has_same_boundary() -> None:
    policy = json.loads((Path(__file__).parents[1] / "examples/coding-agent-egress.json").read_text())
    pattern = re.compile(policy["credentials"]["api-secret"].encode())
    assert pattern.search(b"machine-config/01-disk-" + b"a" * 28 + b".yaml") is None
    assert pattern.search(b"Bearer sk-ant-api03-" + b"a" * 28)


def test_invalid_encoding_refused() -> None:
    assert inspect_body("full_dlp", b"invalid", "gzip") == "not-inspected"


def test_uninspectable_git_push_reports_proxy_failure() -> None:
    command = b"refs/heads/main\0report-status side-band-64k\n"
    body = f"{len(command) + 4:04x}".encode() + command + b"0000"
    rejection = git_rejection("not-inspected", body)
    assert rejection and b"could not inspect a Git object" in rejection
    content_rejection = git_rejection("internal-ticket", body)
    assert content_rejection and b"--no-thin" not in content_rejection


def test_pack_scans_reconstructed_delta() -> None:
    base = b"CILAB"
    blob = b"blob 5\0" + base
    ref = hashlib.sha1(blob, usedforsecurity=False).digest()
    delta = bytes([5, 9, 0x90, 5, 4]) + b"-123"
    pack = (
        b"PACK"
        + (2).to_bytes(4)
        + (2).to_bytes(4)
        + bytes([0x35])
        + zlib.compress(base)
        + bytes([0x70 | len(delta)])
        + ref
        + zlib.compress(delta)
    )
    pack += hashlib.sha1(pack, usedforsecurity=False).digest()
    assert inspect_body("full_dlp", b"0000" + pack, git_push=True) == "internal-ticket"


def test_thin_pack_resolves_and_scans_remote_base() -> None:
    base = b"CILAB"
    ref = hashlib.sha1(b"blob 5\0" + base, usedforsecurity=False).digest()
    delta = bytes([5, 9, 0x90, 5, 4]) + b"-123"
    pack = b"PACK" + (2).to_bytes(4) + (1).to_bytes(4)
    pack += bytes([0x70 | len(delta)]) + ref + zlib.compress(delta)
    pack += hashlib.sha1(pack, usedforsecurity=False).digest()
    body = b"0000" + pack

    assert inspect_body("full_dlp", body, git_push=True) == "not-inspected"
    assert inspect_body("full_dlp", body, git_push=True, base_resolver=lambda sha: (3, base)) == "internal-ticket"
    assert inspect_body("full_dlp", body, git_push=True, base_resolver=lambda sha: (3, b"wrong")) == "not-inspected"


def test_thin_pack_tree_base_is_resolved_before_content_scan() -> None:
    base = b"100644 old\0" + b"a" * 20
    ref = hashlib.sha1(b"tree " + str(len(base)).encode() + b"\0" + base, usedforsecurity=False).digest()
    delta = bytes([len(base), len(base) + 1, 0x90, len(base), 1]) + b"x"
    sensitive = b"CILAB-123"
    pack = b"PACK" + (2).to_bytes(4) + (2).to_bytes(4)
    pack += bytes([0x70 | len(delta)]) + ref + zlib.compress(delta)
    pack += bytes([0x30 | len(sensitive)]) + zlib.compress(sensitive)
    pack += hashlib.sha1(pack, usedforsecurity=False).digest()

    assert inspect_body("full_dlp", b"0000" + pack, git_push=True) == "not-inspected"
    assert (
        inspect_body("full_dlp", b"0000" + pack, git_push=True, base_resolver=lambda sha: (2, base))
        == "internal-ticket"
    )


def test_pack_with_many_small_objects_is_inspected() -> None:
    object_count = 100_000
    objects = b"\x30" + zlib.compress(b"")
    pack = b"PACK" + (2).to_bytes(4) + object_count.to_bytes(4) + objects * object_count
    pack += hashlib.sha1(pack, usedforsecurity=False).digest()

    assert inspect_body("full_dlp", b"0000" + pack, git_push=True) is None


def test_pack_scans_git_protocol_v2_push_framing() -> None:
    content = b"CILAB-123"
    pack = b"PACK" + (2).to_bytes(4) + (1).to_bytes(4) + bytes([0x30 | len(content)])
    pack += zlib.compress(content)
    pack += hashlib.sha1(pack, usedforsecurity=False).digest()

    def packet(payload: bytes) -> bytes:
        return f"{len(payload) + 4:04x}".encode() + payload

    body = packet(b"version 2\n") + b"0000"
    body += packet(b"command=push\n") + packet(b"agent=git/2.0\n") + b"0000"
    body += pack

    assert inspect_body("full_dlp", body, git_push=True) == "internal-ticket"


def test_delete_only_git_push_does_not_require_a_pack() -> None:
    command = b"0" * 40 + b" " + b"0" * 40 + b" refs/heads/old-branch\0report-status\n"
    body = f"{len(command) + 4:04x}".encode() + command + b"0000"

    assert inspect_body("full_dlp", body, git_push=True) is None


def test_git_pack_diagnostics_are_structural_only() -> None:
    body = b"0000not-a-pack"

    assert git_pack_diagnostics(body) == {"pack_found": False}


def test_git_pack_diagnostics_reports_corrupt_object_without_raising() -> None:
    pack = b"PACK" + (2).to_bytes(4) + (1).to_bytes(4) + bytes([0x33]) + b"not-zlib"
    pack += hashlib.sha1(pack, usedforsecurity=False).digest()

    result = git_pack_diagnostics(b"0000" + pack)

    assert result["scan_status"] == "not-inspected"
    assert result["diagnostics_error"] == "error"


@pytest.mark.asyncio
@pytest.mark.parametrize("verb", ["api --input", "pr comment --body-file"])
async def test_allowed_gh_file_command_reaches_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, verb: str
) -> None:
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    shim = tmp_path / "gh"
    shim.write_text('#!/bin/sh\nfor arg do :; done\ncat "$arg" > received\n')
    shim.chmod(0o755)
    body = b"public Markdown with `code` and $5"
    (tmp_path / "body.md").write_bytes(body)
    tools = FilesystemTools(
        AiAssistConfig(allowed_commands=["gh"], allowed_paths=[str(tmp_path)]), load_user_config=False
    )
    await tools.execute_tool("execute_command", {"command": f"gh {verb} body.md", "working_directory": str(tmp_path)})
    assert (tmp_path / "received").read_bytes() == body
