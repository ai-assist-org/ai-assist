"""Provision per-repo development stacks into the sandbox compose.

The manifests come from the repos the agent works on, which are not trusted to
open egress holes: packages, python requirements and egress requests are
refused loudly until their slices exist, while services and environment are
container-internal provisioning. ``apply_stacks()`` re-renders compose.yaml
from the parameters recorded at ``/sandbox init`` plus the workspace manifests
before any container starts, so a moved or deleted manifest is reflected on
the next start.
"""

import json
import os
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import yaml

from .stack_manifest import LoadedStack, RenderedStack, load_stacks

STATE_RELATIVE_PATH = "sandbox/.ai-assist/stack.json"
INIT_RELATIVE_PATH = "init.json"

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
    "LITELLM_",
    "OFFLINE_",
    "SSH_",
)
RESERVED_ENV_KEYS = {"HOME", "PATH", "TZ", "PYTHONPATH", *RESERVED_SERVICE_ENV_KEYS}
HEALTH_TIMEOUT_SECONDS = 120
SEED_TIMEOUT_SECONDS = 300


def _reject_unsupported(stacks: list[LoadedStack]) -> None:
    for stack in stacks:
        manifest = stack.manifest
        if manifest.egress:
            hosts = ", ".join(dest.host for dest in manifest.egress)
            raise SystemExit(
                f"Sandbox cannot start: {stack.repo_path} requests egress destinations ({hosts}): "
                "egress requests need operator approval and are not supported yet"
            )
        if manifest.packages or manifest.python.requirements:
            raise SystemExit(
                f"Sandbox cannot start: {stack.repo_path} declares packages or python requirements: "
                "build-time image provisioning is not supported yet"
            )


def render_stack(instance: Path, stacks: list[LoadedStack]) -> RenderedStack:
    """Render manifests into compose parts, failing loudly on conflicts.

    Service names must not collide with each other, with the sandbox sidecars,
    or with the egress guard wrappers; environment keys must not shadow the
    sandbox's own runtime environment.
    """
    _reject_unsupported(stacks)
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
        rendered.state.setdefault("manifests", []).append(
            {
                "repo": stack.repo,
                "path": f"/workspace{stack.repo_path.relative_to(instance / 'sandbox')}",
                "checks": list(manifest.check),
            }
        )
    if extra_path:
        env["PYTHONPATH"] = ":".join(dict.fromkeys(extra_path))
    rendered.env = env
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


def apply_stacks(instance: Path) -> None:
    """Re-render compose.yaml from the init parameters and the workspace manifests.

    A no-op when no clone declares a stack and none was applied before; loud
    when a manifest cannot be provisioned. Compose is regenerated (not patched)
    so the egress guard wrappers and the seed ordering stay consistent, and so
    a deleted manifest removes its services on the next start.
    """
    from .sandbox import _build_compose

    state_file = instance / STATE_RELATIVE_PATH
    stacks = load_stacks(instance / "sandbox" / "workspace")
    if not stacks and not state_file.is_file():
        return
    init_file = instance / INIT_RELATIVE_PATH
    if not init_file.is_file():
        raise SystemExit(
            f"Sandbox cannot start: {instance.name} predates dev stacks; recreate the instance "
            "so its init parameters are recorded"
        )
    init = json.loads(init_file.read_text())
    rendered = render_stack(instance, stacks) if stacks else RenderedStack()
    compose = _build_compose(
        set(init["features"]),
        image=init["image"],
        timezone=init["timezone"],
        egress_hosts=init["egress_hosts"] or None,
        stack=rendered or None,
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
    """Keep the /monitor command /sandbox service install writes into compose."""
    previous = (current or {}).get("services", {}).get("ai-assist", {})
    ai_assist = compose["services"]["ai-assist"]
    if "command" in previous:
        ai_assist["command"] = previous["command"]
        ai_assist.pop("stdin_open", None)
        ai_assist.pop("tty", None)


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
