"""Allow GitHub collaboration while reserving repository writes for inspected Git."""

import base64
import http.client
import json
import logging
import os
import re
import socket
import ssl
from collections.abc import Callable
from urllib.parse import parse_qsl, unquote

from graphql import FieldNode, FragmentDefinitionNode, GraphQLError, OperationDefinitionNode, OperationType, parse

_REPO = r"/repos/[\w.-]+/[\w.-]+"
_REST_WRITES = {
    "POST": (
        r"/markdown",
        _REPO + r"/pulls",
        _REPO + r"/issues/\d+/comments",
        _REPO + r"/pulls/\d+/(?:comments|reviews)",
        _REPO + r"/pulls/\d+/comments/\d+/replies",
        _REPO + r"/pulls/\d+/reviews/\d+/(?:events|comments)",
    ),
    "PATCH": (
        _REPO + r"/pulls/\d+",
        _REPO + r"/(?:issues|pulls)/comments/\d+",
    ),
    "PUT": (_REPO + r"/pulls/\d+/reviews/\d+(?:/dismissals)?",),
    "DELETE": (_REPO + r"/(?:issues|pulls)/comments/\d+", _REPO + r"/pulls/\d+/reviews/\d+"),
}
_EDITORIAL_MUTATIONS = {
    "addComment",
    "addPullRequestReview",
    "addPullRequestReviewComment",
    "addPullRequestReviewThread",
    "addPullRequestReviewThreadReply",
    "closePullRequest",
    "convertPullRequestToDraft",
    "createPullRequest",
    "deleteIssueComment",
    "deletePullRequestReview",
    "deletePullRequestReviewComment",
    "dismissPullRequestReview",
    "markPullRequestReadyForReview",
    "reopenPullRequest",
    "resolveReviewThread",
    "submitPullRequestReview",
    "unresolveReviewThread",
    "updateIssueComment",
    "updatePullRequest",
    "updatePullRequestReview",
    "updatePullRequestReviewComment",
}
_METHOD_HEADERS = {
    b"x-http-method-override",
    b"x-http-method",
    b"x-method-override",
    b"x-original-url",
    b"x-rewrite-url",
}


class _PinnedGitHubConnection(http.client.HTTPSConnection):
    def __init__(self, address: str) -> None:
        context = ssl.create_default_context(cafile=os.environ.get("SSL_CERT_FILE"))
        super().__init__("api.github.com", timeout=5, context=context)
        self.address = address
        self._ssl_context = context

    def connect(self) -> None:
        sock = socket.create_connection((self.address, 443), self.timeout)
        self.sock = self._ssl_context.wrap_socket(sock, server_hostname=self.host)


def _api_authorization(authorization: str) -> str:
    if not authorization.lower().startswith("basic "):
        return authorization
    try:
        token = base64.b64decode(authorization.split(" ", 1)[1], validate=True).partition(b":")[2]
        return "Bearer " + token.decode("ascii") if token else ""
    except ValueError, UnicodeDecodeError:
        return ""


def _git_tree_content(body: bytes, ref: bytes, limit: int) -> bytes | None:
    data = json.loads(body, object_pairs_hook=_unique_keys)
    if (
        not isinstance(data, dict)
        or data.get("sha") != ref.hex()
        or data.get("truncated") is not False
        or not isinstance(data.get("tree"), list)
    ):
        return None
    modes = {"100644": "blob", "100755": "blob", "120000": "blob", "040000": "tree", "160000": "commit"}
    entries: list[tuple[bytes, bytes]] = []
    seen: set[bytes] = set()
    for item in data["tree"]:
        if not isinstance(item, dict):
            return None
        name, mode, kind, sha = (item.get(key) for key in ("path", "mode", "type", "sha"))
        if (
            not isinstance(name, str)
            or not name
            or "/" in name
            or "\0" in name
            or not isinstance(mode, str)
            or modes.get(mode) != kind
            or not isinstance(sha, str)
            or not re.fullmatch(r"[0-9a-f]{40}", sha)
        ):
            return None
        raw_name = name.encode()
        if raw_name in seen:
            return None
        seen.add(raw_name)
        entry = mode.lstrip("0").encode() + b" " + raw_name + b"\0" + bytes.fromhex(sha)
        entries.append((raw_name + (b"/" if kind == "tree" else b""), entry))
    content = b"".join(entry for _, entry in sorted(entries))
    return content if len(content) <= limit else None


def github_object_resolver(
    target: str, authorization: str, address: str | None, limit: int
) -> Callable[[bytes], tuple[int, bytes] | None] | None:
    """Fetch a thin pack's existing GitHub blob or tree from the pinned API endpoint."""
    match = re.fullmatch(r"/([\w.-]+)/([\w.-]+)/git-receive-pack", target, re.ASCII)
    if not match or not address:
        return None
    owner, repo = match[1], match[2].removesuffix(".git")
    if not repo or owner in (".", "..") or repo in (".", ".."):
        return None
    cache: dict[bytes, tuple[int, bytes] | None] = {}
    auth = _api_authorization(authorization)

    def fetch(kind: str, ref: bytes, accept: str) -> tuple[int, bytes | None]:
        conn = _PinnedGitHubConnection(address)
        try:
            headers = {"Accept": accept, "User-Agent": "ai-assist-egress"}
            if auth:
                headers["Authorization"] = auth
            conn.request("GET", f"/repos/{owner}/{repo}/git/{kind}/{ref.hex()}", headers=headers)
            response = conn.getresponse()
            if response.status != 200 or int(response.getheader("Content-Length", "0")) > limit:
                return response.status, None
            body = response.read(limit + 1)
            return response.status, body if len(body) <= limit else None
        finally:
            conn.close()

    def resolve(ref: bytes) -> tuple[int, bytes] | None:
        if ref in cache:
            return cache[ref]
        if len(cache) >= 64:
            return None
        try:
            status, body = fetch("blobs", ref, "application/vnd.github.raw+json")
            if status == 200:
                result = (3, body) if body is not None else None
            elif status == 404:
                status, body = fetch("trees", ref, "application/vnd.github+json")
                tree = _git_tree_content(body, ref, limit) if status == 200 and body is not None else None
                result = (2, tree) if tree is not None else None
            else:
                result = None
        except OSError, ValueError, TypeError, UnicodeError, RecursionError, http.client.HTTPException:
            logging.getLogger(__name__).exception("GitHub Git object lookup failed")
            result = None
        cache[ref] = result
        return result

    return resolve


def _unique_keys(pairs: list) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return result


def _allowed_graphql(body: bytes) -> bool:
    try:
        payload = json.loads(body.decode("utf-8"), object_pairs_hook=_unique_keys)
        if not isinstance(payload, dict) or payload.keys() - {"query", "variables", "operationName"}:
            return False
        query = payload.get("query")
        if not isinstance(query, str):
            return False
        document = parse(query, no_location=True, max_tokens=20000)
    except ValueError, GraphQLError, RecursionError:
        return False
    for definition in document.definitions:
        if isinstance(definition, FragmentDefinitionNode):
            continue
        if not isinstance(definition, OperationDefinitionNode):
            return False
        if definition.operation == OperationType.QUERY:
            continue
        if definition.operation != OperationType.MUTATION or not all(
            isinstance(field, FieldNode) and field.name.value in _EDITORIAL_MUTATIONS
            for field in definition.selection_set.selections
        ):
            return False
    return True


def github_request_allowed(host: str, method: str, target: str, headers: tuple, media_type: str, body: bytes) -> bool:
    """Check the operation before the inspected request can open an upstream connection."""
    path, _, query = target.partition("?")
    if any(name.lower() in _METHOD_HEADERS for name, _ in headers):
        return False
    if any(key.lower() == "_method" for key, _ in parse_qsl(query)):
        return False
    if method in ("GET", "HEAD"):
        return not body and unquote(path).rstrip("/").lower() != "/graphql"
    if query or any(part in (".", "..") for part in path.split("/")):
        return False
    if host == "github.com":
        git = re.fullmatch(r"/[\w.-]+/[\w.-]+/(git-upload-pack|git-receive-pack)", path, re.ASCII)
        return bool(git and method == "POST" and media_type == f"application/x-{git[1]}-request")
    if host != "api.github.com" or media_type != "application/json" and (body or method != "DELETE"):
        return False
    if path == "/graphql":
        return method == "POST" and _allowed_graphql(body)
    return any(re.fullmatch(route, path, re.ASCII) for route in _REST_WRITES.get(method, ()))


def github_request_diagnostics(
    host: str,
    method: str,
    target: str,
    *,
    headers: tuple,
    media_type: str,
    body_available: bool,
    body_size: int | None,
    has_trailers: bool,
) -> dict[str, object] | None:
    """Return redacted metadata useful for diagnosing a refused GitHub request."""
    if host not in ("github.com", "api.github.com"):
        return None
    path, _, query = target.partition("?")
    parts = [part for part in path.split("/") if part]
    header_values = {name.lower(): value for name, value in headers}
    endpoint = parts[-1] if parts else ""
    return {
        "method": method,
        "path_segments": len(parts),
        "path_endpoint": endpoint,
        "has_query": bool(query),
        "media_type": media_type,
        "content_length": header_values.get(b"content-length", b"").decode("ascii", "replace"),
        "transfer_encoding": header_values.get(b"transfer-encoding", b"").decode("ascii", "replace"),
        "content_encoding": header_values.get(b"content-encoding", b"").decode("ascii", "replace"),
        "body_available": body_available,
        "body_size": body_size,
        "has_trailers": has_trailers,
    }
