import base64
import hashlib
import json

import pytest

from ai_assist.github_egress import github_object_resolver, github_request_allowed, github_request_diagnostics


def test_thin_pack_blob_lookup_uses_pinned_api_and_git_credential(monkeypatch):
    requests = []

    class Response:
        status = 200

        def getheader(self, name, default=""):
            return default

        def read(self, limit):
            return b"remote base"

    class Connection:
        def __init__(self, address):
            assert address == "192.0.2.10"

        def request(self, method, target, headers):
            requests.append((method, target, headers))

        def getresponse(self):
            return Response()

        def close(self):
            pass

    monkeypatch.setattr("ai_assist.github_egress._PinnedGitHubConnection", Connection)
    credential = "Basic " + base64.b64encode(b"fixture:fixture-token").decode()
    resolver = github_object_resolver("/team/repo.git/git-receive-pack", credential, "192.0.2.10", 100)
    assert resolver is not None
    ref = bytes.fromhex("12" * 20)
    assert resolver(ref) == (3, b"remote base")
    assert resolver(ref) == (3, b"remote base")
    assert requests == [
        (
            "GET",
            f"/repos/team/repo/git/blobs/{ref.hex()}",
            {
                "Accept": "application/vnd.github.raw+json",
                "User-Agent": "ai-assist-egress",
                "Authorization": "Bearer fixture-token",
            },
        )
    ]
    assert github_object_resolver("/team/repo/git-receive-pack", "", "192.0.2.10", 100) is not None
    assert github_object_resolver("/team/repo.git/git-receive-pack", "", None, 100) is None


def test_thin_pack_tree_lookup_reconstructs_verified_git_tree(monkeypatch):
    blob = bytes.fromhex("a" * 40)
    subtree = bytes.fromhex("b" * 40)
    tree = b"100644 file.txt\0" + blob + b"40000 src\0" + subtree
    ref = hashlib.sha1(b"tree " + str(len(tree)).encode() + b"\0" + tree, usedforsecurity=False).digest()
    requests = []

    class Response:
        def __init__(self, status, body):
            self.status = status
            self.body = body

        def getheader(self, name, default=""):
            return default

        def read(self, limit):
            return self.body[:limit]

    class Connection:
        def __init__(self, address):
            assert address == "192.0.2.10"

        def request(self, method, target, headers):
            requests.append((method, target, headers))
            self.target = target

        def getresponse(self):
            if "/git/blobs/" in self.target:
                return Response(404, b"")
            return Response(
                200,
                json.dumps(
                    {
                        "sha": ref.hex(),
                        "truncated": False,
                        "tree": [
                            {"path": "src", "mode": "040000", "type": "tree", "sha": subtree.hex()},
                            {"path": "file.txt", "mode": "100644", "type": "blob", "sha": blob.hex()},
                        ],
                    }
                ).encode(),
            )

        def close(self):
            pass

    monkeypatch.setattr("ai_assist.github_egress._PinnedGitHubConnection", Connection)
    resolver = github_object_resolver("/team/repo.git/git-receive-pack", "", "192.0.2.10", 1000)

    assert resolver is not None
    assert resolver(ref) == (2, tree)
    assert len(requests) == 2
    assert requests[0][1].endswith("/git/blobs/" + ref.hex())
    assert requests[1][1].endswith("/git/trees/" + ref.hex())
    assert resolver(ref) == (2, tree)
    assert len(requests) == 2


@pytest.mark.parametrize(
    "method,path,allowed",
    [
        ("GET", "/repos/team/project/git/refs/heads/main", True),
        ("GET", "/repos/team/project/pulls/2/comments?page=2", True),
        ("POST", "/repos/team/project/pulls", True),
        ("PATCH", "/repos/team/project/pulls/2", True),
        ("POST", "/repos/team/project/issues/2/comments", True),
        ("POST", "/repos/team/project/pulls/2/reviews", True),
        ("PATCH", "/repos/team/project/pulls/comments/7", True),
        ("POST", "/repos/team/project/git/blobs", False),
        ("POST", "/repos/team/project/git/trees", False),
        ("POST", "/repos/team/project/git/commits", False),
        ("PATCH", "/repos/team/project/git/refs/heads/main", False),
        ("PUT", "/repos/team/project/contents/example", False),
        ("PUT", "/repos/team/project/pulls/2/merge", False),
        ("POST", "/repos/team/project/dispatches", False),
    ],
)
def test_rest_collaboration(method, path, allowed):
    body = b"" if method == "GET" else b"{}"
    assert github_request_allowed("api.github.com", method, path, (), "application/json", body) is allowed


@pytest.mark.parametrize(
    "payload,allowed",
    [
        ({"query": "query { viewer { login } }"}, True),
        ({"query": "mutation($i: AddCommentInput!) { posted: addComment(input: $i) { clientMutationId } }"}, True),
        (
            {
                "query": "mutation { a: addComment(input: {}) { clientMutationId } b: updateRef(input: {}) { ref { id } } }"
            },
            False,
        ),
        (
            {
                "query": "mutation { ...Writes } fragment Writes on Mutation { updateRef(input: {}) { clientMutationId } }"
            },
            False,
        ),
        ({"extensions": {}}, False),
        ([{"query": "query { viewer { login } }"}], False),
    ],
)
def test_graphql_operation_selection(payload, allowed):
    assert (
        github_request_allowed(
            "api.github.com", "POST", "/graphql", (), "application/json", json.dumps(payload).encode()
        )
        is allowed
    )


def test_git_transport_and_web_writes():
    for service in ("git-upload-pack", "git-receive-pack"):
        assert github_request_allowed(
            "github.com", "POST", f"/o/r.git/{service}", (), f"application/x-{service}-request", b"0000"
        )
    assert not github_request_allowed("github.com", "POST", "/o/r/edit/main/file", (), "application/json", b"{}")
    assert not github_request_allowed(
        "api.github.com", "GET", "/repos/o/r", ((b"X-HTTP-Method-Override", b"PUT"),), "", b""
    )


def test_git_request_diagnostics_redact_request_path_and_body():
    result = github_request_diagnostics(
        "github.com",
        "POST",
        "/internal-team/private-repo.git/git-receive-pack?service=git-receive-pack",
        headers=((b"Content-Length", b"123"), (b"Transfer-Encoding", b"chunked")),
        media_type="application/x-git-receive-pack-request",
        body_available=False,
        body_size=None,
        has_trailers=True,
    )

    assert result == {
        "method": "POST",
        "path_segments": 3,
        "path_endpoint": "git-receive-pack",
        "has_query": True,
        "media_type": "application/x-git-receive-pack-request",
        "content_length": "123",
        "transfer_encoding": "chunked",
        "content_encoding": "",
        "body_available": False,
        "body_size": None,
        "has_trailers": True,
    }
    assert "internal-team" not in str(result)
    assert "private-repo" not in str(result)
