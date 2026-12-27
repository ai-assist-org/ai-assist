"""Provision per-repo development stacks into the sandbox compose.

The manifests come from the repos the agent works on. Services and
environment are container-internal provisioning; packages and python
requirements build an extra image layer (cached by manifest hash and base
image id) applied at start time; egress requests take effect only through the
operator-curated ``stack_destinations`` allowlist of the egress policy — the
manifest alone never opens a hole. ``apply_stacks()`` re-renders compose.yaml
from the parameters recorded at ``/sandbox init`` plus the workspace manifests
before any container starts, so a moved or deleted manifest is reflected on
the next start.
"""

import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import yaml

from .stack_manifest import LoadedStack, RenderedStack, load_stacks

STATE_RELATIVE_PATH = "sandbox/.ai-assist/stack.json"
INIT_RELATIVE_PATH = "init.json"
POLICY_RELATIVE_PATH = "egress/policy/policy.json"
STACK_IMAGE_PREFIX = "ai-assist-stack"
# operator-owned sidecar services, re-read at every compose render
EXTRA_SERVICES_RELATIVE_PATH = "extra-services.yaml"

RESERVED_SERVICE_NAMES = {"ai-assist", "dci-mcp-server", "litellm", "egress-proxy"}
RESERVED_SERVICE_ENV_KEYS = {
    "TZ",
    "MCP_PORT",
    "MCP_HOST",
    "MCP_TRANSPORT",
    "HTTPS_PROXY",
    "HTTP_PROXY",
    "NO_PROXY",
    "SSL_CERT_FILE",
    "GIT_SSL_CAINFO",
    "REQUESTS_CA_BUNDLE",
    "NODE_EXTRA_CA_CERTS",
    "CURL_CA_BUNDLE",
}
RESERVED_ENV_PREFIXES = (
    "AI_ASSIST_",
    "ANTHROPIC_",
    "CLOUDSDK_",
    "DCI_",
    "DBUS_",
    "GH_",
    "GIT_",
    "GITHUB_",
    "GITLAB_",
    "GNUPGHOME",
    "JIRA_",
    "OPENAI_",
    "LITELLM_",
    "OFFLINE_",
    "SSH_",
)
RESERVED_ENV_KEYS = {"HOME", "PATH", "TZ", "PYTHONPATH", *RESERVED_SERVICE_ENV_KEYS}
HEALTH_TIMEOUT_SECONDS = 120
SEED_TIMEOUT_SECONDS = 300


def render_stack(instance: Path, stacks: list[LoadedStack]) -> RenderedStack:
    """Render manifests into compose parts, failing loudly on conflicts.

    Service names must not collide with each other, with the sandbox sidecars,
    or with the egress guard wrappers; environment keys must not shadow the
    sandbox's own runtime environment.
    """
    rendered = RenderedStack()
    env: dict[str, str] = {}
    extra_path: list[str] = []
    for stack in stacks:
        manifest = stack.manifest
        for name, service in manifest.services.items():
            if name in RESERVED_SERVICE_NAMES or name in rendered.services or name.endswith("-network"):
                raise SystemExit(
                    f"Sandbox cannot start: service name {name!r} of {stack.repo_path} collides with "
                    "another stack service or a sandbox service"
                )
            for key in service.env:
                if key in RESERVED_SERVICE_ENV_KEYS:
                    raise SystemExit(
                        f"Sandbox cannot start: service env {key!r} of {stack.repo}/{name} is reserved "
                        "for the sandbox runtime"
                    )
            if service.seed and not service.health:
                raise SystemExit(
                    f"Sandbox cannot start: service {name!r} of {stack.repo_path} declares a seed command "
                    "without a health command"
                )
            compose_service: dict = {
                "image": service.image,
                "restart": "unless-stopped",
                "environment": dict(service.env),
                "networks": ["mcp-net"],
            }
            if service.user is not None or service.cap_add is not None:
                compose_service["_stack_profile"] = {"user": service.user, "cap_add": service.cap_add or []}
            if service.health:
                compose_service["healthcheck"] = {
                    "test": ["CMD-SHELL", service.health],
                    "interval": "5s",
                    "timeout": "3s",
                    "retries": 30,
                }
            rendered.services[name] = compose_service
            if service.seed:
                rendered.seed_services[f"{name}-seed"] = {
                    "image": service.image,
                    "restart": "no",
                    "network_mode": f"service:{name}",
                    "volumes": [f"./{os.path.relpath(stack.repo_path, instance)}:/stack:ro,z"],
                    "depends_on": {name: {"condition": "service_healthy"}},
                    "command": service.seed,
                }
        for key, value in manifest.env.items():
            _check_env_key(key, env, stack)
            env[key] = value
        extra_path.extend(manifest.python.extra_path)
        rendered.packages.extend(manifest.packages)
        rendered.requirements.extend(manifest.python.requirements)
        for dest in manifest.egress:
            if dest.host in rendered.egress_requests and rendered.egress_requests[dest.host] != dest.profile:
                rendered.egress_requests[dest.host] = None
            else:
                rendered.egress_requests[dest.host] = dest.profile
        rendered.state.setdefault("manifests", []).append(
            {
                "repo": stack.repo,
                "path": f"/workspace/{stack.repo_path.relative_to(instance / 'sandbox')}",
                "checks": list(manifest.check),
            }
        )
    if extra_path:
        env["PYTHONPATH"] = ":".join(dict.fromkeys(extra_path))
    rendered.env = env
    rendered.packages = sorted(set(rendered.packages))
    rendered.requirements = sorted(set(rendered.requirements))
    rendered.state["applied_at"] = datetime.now(UTC).isoformat()
    rendered.state["services"] = {
        name: {
            "image": service["image"],
            "health": service["healthcheck"]["test"][1] if "healthcheck" in service else None,
            "status": None,
            "reason": None,
        }
        for name, service in rendered.services.items()
    }
    rendered.state["env"] = dict(env)
    return rendered


def _check_env_key(key: str, env: dict, stack: LoadedStack) -> None:
    if key in env and env[key] != stack.manifest.env[key]:
        raise SystemExit(f"Sandbox cannot start: env {key!r} declared twice with different values")
    if key in RESERVED_ENV_KEYS or key.startswith(RESERVED_ENV_PREFIXES):
        raise SystemExit(f"Sandbox cannot start: env {key!r} of {stack.repo_path} is reserved for the sandbox runtime")


def stack_image_hash(base: str, packages: list[str], requirements: list[str]) -> str:
    """Content-address the stack image layer: base image id plus the requests."""
    payload = json.dumps({"base": base, "packages": sorted(packages), "requirements": sorted(requirements)})
    return hashlib.sha256(payload.encode()).hexdigest()


def _podman_stdout(podman: str, args: list[str]) -> str:
    result = subprocess.run([podman, *args], capture_output=True, text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else ""


def _stack_containerfile(base: str, packages: list[str], requirements: list[str]) -> str:
    lines = [f"FROM {base}"]
    if packages:
        lines.append(f"RUN dnf install -y {' '.join(packages)} && dnf clean all")
    if requirements:
        lines.append(f"RUN python3.14 -m pip install --no-cache-dir {' '.join(requirements)}")
    return "\n".join(lines) + "\n"


def build_stack_image(base: str, packages: list[str], requirements: list[str]) -> tuple[str | None, dict]:
    """Build (or reuse) the image layer a manifest's packages and requirements need.

    The layer is cached by the manifest hash and the base image id, so the
    first start of a stack is slow and every later start — including on
    another instance with the same stack — is a podman label lookup. A build
    failure degrades to the base image: the outcome and reason are reported
    in the returned state instead of blocking the agent.
    """
    podman = shutil.which("podman") or "podman"
    base_id = _podman_stdout(podman, ["inspect", "-f", "{{.Id}}", base]) or base
    digest = stack_image_hash(base_id, packages, requirements)
    tag = f"{STACK_IMAGE_PREFIX}:{digest[:16]}"
    state = {
        "tag": tag,
        "hash": digest,
        "base": base,
        "packages": list(packages),
        "requirements": list(requirements),
        "status": None,
        "reason": None,
    }
    if _podman_stdout(podman, ["images", "-q", "--filter", f"label=io.ai-assist.stack-hash={digest}"]):
        state["status"] = "ready"
        return tag, state
    with tempfile.TemporaryDirectory() as context:
        result = subprocess.run(
            [
                podman,
                "build",
                "-t",
                tag,
                "--label",
                f"io.ai-assist.stack-hash={digest}",
                "--label",
                f"io.ai-assist.stack-base={base_id}",
                "-f",
                "-",
                context,
            ],
            input=_stack_containerfile(base, packages, requirements),
            capture_output=True,
            text=True,
            check=False,
        )
    if result.returncode == 0:
        state["status"] = "ready"
        return tag, state
    reason = next(
        (line.strip() for line in reversed(result.stderr.splitlines()) if line.strip()), "podman build failed"
    )
    state["status"] = "failed"
    state["reason"] = reason
    return None, state


def _write_policy(policy_path: Path, policy: dict) -> None:
    staging = policy_path.with_name(policy_path.name + ".tmp")
    staging.write_text(json.dumps(policy, indent=2))
    staging.chmod(stat.S_IMODE(policy_path.stat().st_mode))
    os.replace(staging, policy_path)


def _reconcile_egress(instance: Path, rendered: RenderedStack) -> None:
    """Apply the operator-approved egress requests of the workspace manifests.

    A manifest only *requests* destinations; the operator-curated
    ``stack_destinations`` allowlist of the egress policy grants them, so the
    manifest alone never takes effect. Granted hosts are pinned into
    policy.json — through the same validation as ``/sandbox init``
    destinations — and tagged ``stack``; the start-time refresh keeps them
    current, and a deleted or withdrawn request removes them again. Destinations
    the operator pinned at init are never touched. Everything refused is
    recorded with a reason so the agent can state the limitation.
    """
    requests = rendered.egress_requests
    policy_path = instance / POLICY_RELATIVE_PATH
    policy: dict | None = None
    if policy_path.is_file():
        try:
            policy = json.loads(policy_path.read_text())
        except json.JSONDecodeError as exc:
            raise SystemExit(f"Sandbox cannot start: invalid egress policy {policy_path}: {exc}") from exc
        destinations = policy.setdefault("destinations", {})
    elif not requests:
        return
    else:
        destinations = {}
    approved: list[dict] = []
    refused: list[dict] = []
    wanted: set[str] = set()
    changed = False
    allowlist = (policy or {}).get("stack_destinations", {})
    for host, profile in requests.items():
        if policy is None:
            refused.append({"host": host, "reason": "the instance has no egress proxy"})
        elif profile is None:
            refused.append({"host": host, "reason": "requested with conflicting profiles"})
        elif allowlist.get(host) != profile:
            refused.append({"host": host, "reason": f"not approved by the operator allowlist (profile {profile!r})"})
        else:
            wanted.add(host)
            entry = {"host": host, "profile": profile, "status": "ready", "reason": None}
            if host not in destinations:
                from .sandbox import _relay_config

                try:
                    destinations[host] = {**_relay_config([f"{host}:{profile}"])[host], "stack": True}
                except (ValueError, OSError) as exc:
                    entry["status"] = "unavailable"
                    entry["reason"] = str(exc)
                else:
                    changed = True
            approved.append(entry)
    stale = [host for host, entry in destinations.items() if entry.get("stack") and host not in wanted]
    for host in stale:
        del destinations[host]
    if policy is not None and (changed or stale):
        _write_policy(policy_path, policy)
    if approved or refused:
        rendered.state["egress"] = {"approved": approved, "refused": refused}
        for entry in refused:
            print(f"Warning: egress request {entry['host']} refused: {entry['reason']}", file=sys.stderr)
        for entry in approved:
            if entry["status"] != "ready":
                print(f"Warning: egress destination {entry['host']} unavailable: {entry['reason']}", file=sys.stderr)


def load_extra_services(instance: Path) -> dict[str, dict] | None:
    """Load the operator-owned sidecar services of an instance.

    ``extra-services.yaml`` next to compose.yaml declares containers that
    are not part of the agent's own workspace (an event-stream sidecar, a
    mirror, ...) but belong to the instance: they must start and stop with
    it and share its egress chain. The file is re-read at every compose
    render, so the services survive the regeneration that dev stacks
    apply. Like stack services they join mcp-net, so they are
    egress-wrapped (per-service guard, proxy environment, CA) when the
    egress-proxy feature is on.

    Return None when the file does not exist. Fail loudly on a malformed
    file, a reserved or invalid name, a missing image, or an environment
    key the egress wrapping owns.
    """
    path = instance / EXTRA_SERVICES_RELATIVE_PATH
    if not path.is_file():
        return None
    try:
        data = yaml.safe_load(path.read_text())
    except yaml.YAMLError as exc:
        raise SystemExit(f"Sandbox cannot start: {path}: invalid YAML: {exc}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict) or not isinstance(data.get("services"), dict):
        raise SystemExit(f"Sandbox cannot start: {path}: expected a top-level 'services' mapping")
    services: dict[str, dict] = {}
    for name, service in data["services"].items():
        if (
            not isinstance(name, str)
            or not re.fullmatch(r"[a-z0-9][a-z0-9_.-]*", name)
            or name in RESERVED_SERVICE_NAMES
            or name.endswith("-network")
        ):
            raise SystemExit(f"Sandbox cannot start: extra service name {name!r} is reserved or invalid")
        if not isinstance(service, dict) or not isinstance(service.get("image"), str) or not service["image"]:
            raise SystemExit(f"Sandbox cannot start: extra service {name!r} requires an image")
        environment = service.get("environment", {}) or {}
        if not isinstance(environment, dict):
            raise SystemExit(f"Sandbox cannot start: extra service {name!r} environment must be a mapping")
        for key in environment:
            if key in RESERVED_SERVICE_ENV_KEYS:
                raise SystemExit(
                    f"Sandbox cannot start: extra service {name!r} env {key!r} is reserved for the egress wrapping"
                )
        entry = dict(service)
        entry["environment"] = dict(environment)
        entry.setdefault("restart", "unless-stopped")
        entry["networks"] = ["mcp-net"]
        services[name] = entry
    return services


def apply_stacks(instance: Path) -> None:
    """Re-render compose.yaml from the init parameters and the workspace manifests.

    A no-op when no clone declares a stack and none was applied before; loud
    when a manifest cannot be provisioned. Compose is regenerated (not patched)
    so the egress guard wrappers and the seed ordering stay consistent, and so
    a deleted manifest removes its services on the next start.
    """
    from .sandbox import _build_compose

    init_file = instance / INIT_RELATIVE_PATH
    init = json.loads(init_file.read_text()) if init_file.is_file() else {}
    manifest = instance / "compose.yaml"
    services = yaml.safe_load(manifest.read_text()).get("services", {}) if manifest.is_file() else {}
    if "litellm" in init.get("features", []) or "litellm" in services:
        raise SystemExit(
            f"Sandbox cannot start: {instance.name} uses the removed LiteLLM sidecar. "
            "Create a new instance without litellm and configure AI_ASSIST_PROVIDER, "
            "AI_ASSIST_MODEL and endpoint credentials explicitly. See the sandbox migration guide."
        )
    state_file = instance / STATE_RELATIVE_PATH
    stacks = load_stacks(instance / "sandbox")
    extra_services = load_extra_services(instance)
    if not stacks and not state_file.is_file() and extra_services is None:
        return
    if not init_file.is_file():
        raise SystemExit(
            f"Sandbox cannot start: {instance.name} predates dev stacks; recreate the instance "
            "so its init parameters are recorded"
        )
    rendered = render_stack(instance, stacks) if stacks else RenderedStack()
    image = init["image"]
    if rendered.packages or rendered.requirements:
        stack_tag, image_state = build_stack_image(image, rendered.packages, rendered.requirements)
        rendered.state["image"] = image_state
        if stack_tag:
            image = stack_tag
        else:
            print(f"Warning: stack image unavailable ({image_state['reason']}); using the base image", file=sys.stderr)
    _reconcile_egress(instance, rendered)
    compose = _build_compose(
        set(init["features"]),
        image=image,
        timezone=init["timezone"],
        egress_hosts=init["egress_hosts"] or None,
        stack=rendered or None,
        extra_services=extra_services,
    )
    if init.get("egress_subnet"):
        from .sandbox_egress import configure_egress_subnet

        configure_egress_subnet(compose, init["egress_subnet"], instance.name)
    if init.get("egress_upstream_subnet"):
        from .sandbox_egress import private_bridge_subnet

        compose["networks"]["upstream"]["ipam"] = {
            "config": [{"subnet": str(private_bridge_subnet(init["egress_upstream_subnet"], 4))}]
        }
    _preserve_service_mutations(compose, yaml.safe_load((instance / "compose.yaml").read_text()))
    (instance / "compose.yaml").write_text(yaml.dump(compose, default_flow_style=False, sort_keys=False))
    if rendered.state:
        state_file.parent.mkdir(parents=True, exist_ok=True)
        state_file.write_text(json.dumps(rendered.state, indent=2))
    else:
        state_file.unlink(missing_ok=True)


def _preserve_service_mutations(compose: dict, current: dict) -> None:
    """Keep the changes made to compose.yaml after /sandbox init.

    Regeneration must not lose the /monitor command /sandbox service install
    writes, the read-only host mounts registered via /sandbox mount add (they
    live only in compose.yaml), or deployment tuning such as a pinned
    ``userns_mode``/``container_name`` — everything an operator or a later
    subcommand changed outside the generated shape.
    """
    previous_services = (current or {}).get("services", {})
    for name, service in compose["services"].items():
        previous = previous_services.get(name)
        if not isinstance(previous, dict):
            continue
        for key in ("userns_mode", "container_name"):
            if key in previous and previous[key] != service.get(key):
                service[key] = previous[key]
        if name != "ai-assist":
            continue
        if "command" in previous:
            service["command"] = previous["command"]
            service.pop("stdin_open", None)
            service.pop("tty", None)
        volumes = service.setdefault("volumes", [])
        volumes.extend(entry for entry in previous.get("volumes", []) if entry not in volumes)


def record_stack_status(instance: Path, compose: list[str]) -> None:
    """Fill the per-service health status into stack.json and warn about unavailable services.

    A stack service that cannot start must not block the agent: the status and
    reason are recorded so the agent (and the check commands) can state the
    limitation instead of discovering it by trial and error. Seed sidecars run
    once their service is healthy; their exit status is recorded the same way.
    """
    state_file = instance / STATE_RELATIVE_PATH
    if not state_file.is_file():
        return
    state = json.loads(state_file.read_text())
    podman = shutil.which("podman") or "podman"
    for name, service in state.get("services", {}).items():
        if not service.get("health"):
            continue
        ok, reason = _wait_until_healthy(podman, instance, name, service["health"])
        service["status"] = "ready" if ok else "unavailable"
        service["reason"] = reason
        if not ok:
            print(f"Warning: stack service {name} unavailable: {reason}", file=sys.stderr)
    compose_services = yaml.safe_load((instance / "compose.yaml").read_text())["services"]
    for name in state.get("services", {}):
        if state["services"][name]["status"] != "ready":
            continue
        if f"{name}-seed" not in compose_services:
            continue
        ok, reason = _run_seed(podman, instance, name, compose)
        state["services"][name]["seed_status"] = "seeded" if ok else "seed failed"
        if reason:
            state["services"][name]["seed_reason"] = reason
        if not ok:
            print(f"Warning: seeding stack service {name} failed: {reason}", file=sys.stderr)
    state_file.write_text(json.dumps(state, indent=2))


def _container_id(podman: str, instance: Path, service: str) -> str:
    result = subprocess.run(
        [
            podman,
            "ps",
            "-aq",
            "--filter",
            f"label=io.podman.compose.project={instance.name}",
            "--filter",
            f"label=io.podman.compose.service={service}",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip().splitlines()[0] if result.stdout.strip() else ""


def _wait_until_healthy(podman: str, instance: Path, service: str, health: str) -> tuple[bool, str | None]:
    deadline = time.monotonic() + HEALTH_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        container = _container_id(podman, instance, service)
        if container:
            result = subprocess.run([podman, "healthcheck", "run", container], capture_output=True, check=False)
            if result.returncode == 0:
                return True, None
        time.sleep(2)
    return False, f"unhealthy after {HEALTH_TIMEOUT_SECONDS}s (health: {health})"


def _run_seed(podman: str, instance: Path, name: str, compose: list[str]) -> tuple[bool, str | None]:
    subprocess.run([*compose, "up", "-d", f"{name}-seed"], cwd=instance, capture_output=True, check=False)
    container = _container_id(podman, instance, f"{name}-seed")
    if not container:
        return False, "seed container not found"
    deadline = time.monotonic() + SEED_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        result = subprocess.run(
            [podman, "inspect", "-f", "{{.State.Status}} {{.State.ExitCode}}", container],
            capture_output=True,
            text=True,
            check=False,
        )
        status, _, code = result.stdout.strip().partition(" ")
        if status == "exited":
            if code == "0":
                return True, None
            return False, f"seed exited with code {code}"
        time.sleep(2)
    return False, f"seed still running after {SEED_TIMEOUT_SECONDS}s"


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(f"usage: {sys.argv[0]} INSTANCE_DIR")
    apply_stacks(Path(sys.argv[1]).expanduser())
