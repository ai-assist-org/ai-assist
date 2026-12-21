"""Sandbox management for isolated ai-assist instances via podman-compose"""

import ipaddress
import json
import logging
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import yaml
from dotenv import dotenv_values

from .egress_guard import PROFILES
from .output import console_print
from .sandbox_egress import (
    configure_egress_subnet,
    private_bridge_subnet,
    proxy_service,
    refresh_destinations,
    write_proxy,
)
from .sandbox_stack import apply_stacks, record_stack_status
from .stack_manifest import RenderedStack

logger = logging.getLogger(__name__)

TEMPLATES_DIR = Path(__file__).parent / "sandbox_templates"

ALL_FEATURES = {"ssh", "gpg", "git", "gh", "dci", "dbus", "litellm", "vertex", "web", "egress-proxy"}
DEFAULT_FEATURES = {"git", "dci", "vertex"}
# Features that widen what the sandbox can reach, read or do
HOST_ACCESS_WARNINGS = {
    "ssh": "the SSH agent lets the sandbox log in to every host your keys can reach",
    "dbus": "the session bus lets the sandbox start programs on the host (e.g. via systemd --user)",
    "gpg": "your GnuPG keyring is readable inside the sandbox",
    "gh": "your GitHub CLI credentials and GITHUB_TOKEN are usable inside the sandbox",
    "web": "web search and fetch send what the agent is working on to third-party providers",
}

SANDBOX_SUBDIRS = [
    ".ai-assist/state",
    ".ai-assist/logs",
    ".ai-assist/traces",
    ".ai-assist/audit",
    ".ai-assist/skills-cache",
    "reports",
    "workspace",
]

SANDBOX_TEMPLATE_FILES = {
    ".ai-assist/identity.yaml": "identity.yaml",
    ".ai-assist/mcp_servers.yaml": "mcp_servers.yaml",
    ".ai-assist/event-schedules.json": "event-schedules.json",
    ".ai-assist/allowed_commands.json": "allowed_commands.json",
    ".ai-assist/allowed_paths.json": "allowed_paths.json",
}


_LOCALTIME = Path("/etc/localtime")


def _host_timezone() -> str | None:
    """The host's IANA timezone, so the sandbox's schedules fire when the user expects.

    None when it cannot be determined: the container then keeps the image default (UTC).
    """
    if _LOCALTIME.is_symlink():
        parts = _LOCALTIME.resolve().parts
        if "zoneinfo" in parts:
            return "/".join(parts[parts.index("zoneinfo") + 1 :])
    return os.getenv("TZ") or None


def get_instances_dir() -> Path:
    """Resolve the instances root directory.

    Priority: AI_ASSIST_INSTANCES_DIR env var > ~/.ai-assist-instances
    """
    env = os.getenv("AI_ASSIST_INSTANCES_DIR")
    if env:
        return Path(env).expanduser().resolve()
    return Path.home() / ".ai-assist-instances"


def _instance_dir(name: str) -> Path:
    return get_instances_dir() / name


def _compose_cmd(instance_dir: Path) -> list[str]:
    return [
        "podman-compose",
        "--in-pod=false",
        "-f",
        str(instance_dir / "compose.yaml"),
    ]


DEFAULT_IMAGE = "ai-assist-sandbox:latest"
_UNSET = "\0unset"  # "use the host timezone", distinct from an explicit empty --timezone=
DCI_DOWNLOADS_DIR = "dci-files"
DCI_DOWNLOADS_PATH = "/tmp/dci"  # nosec B108 - inside the containers, bind-mounted from DCI_DOWNLOADS_DIR
DCI_DOWNLOADS_VOLUME = f"./sandbox/{DCI_DOWNLOADS_DIR}:{DCI_DOWNLOADS_PATH}:rw,z"


def _build_compose(
    features: set[str],
    image: str = DEFAULT_IMAGE,
    timezone: str | None = None,
    egress_hosts: list[str] | None = None,
    stack: RenderedStack | None = None,
) -> dict:
    """Build compose dict with only the requested features.

    The timezone goes to every container: it decides when the agent's scheduled
    actions fire, and keeps the clock of the files they share and of their logs
    the same.  Tools that must answer in UTC do so explicitly, whatever TZ says.

    ``stack`` renders the per-repo development stacks (see sandbox_stack.py)
    into the compose: its services join this network like the MCP sidecars —
    and are egress-guarded the same way when that feature is on — while its
    environment is exported to the ai-assist container.
    """
    volumes = [
        "./sandbox:/workspace:rw,z",
    ]
    environment: dict[str, str] = {
        "HOME": "/workspace",
        # HOME is /workspace, so a script installing a tool for the user (uv, pip --user)
        # lands in /workspace/.local/bin: without this nothing can run it afterwards
        "PATH": "/workspace/.local/bin:/usr/local/bin:/usr/bin:/usr/local/sbin:/usr/sbin",
        "AI_ASSIST_CONFIG_DIR": "/workspace/.ai-assist",
        "AI_ASSIST_REPORTS_DIR": "/workspace/reports",
        "FASTEMBED_CACHE_PATH": "/workspace/.ai-assist/fastembed-cache",
        "AI_ASSIST_SANDBOX": "true",
        "AI_ASSIST_PERMISSION_MODE": "${AI_ASSIST_PERMISSION_MODE:-manual}",
        "ANTHROPIC_API_KEY": "${ANTHROPIC_API_KEY:-}",
        "ANTHROPIC_VERTEX_PROJECT_ID": "${ANTHROPIC_VERTEX_PROJECT_ID:-}",
        "ANTHROPIC_VERTEX_REGION": "${ANTHROPIC_VERTEX_REGION:-}",
        # Custom Anthropic-Messages-compatible endpoint (EnMaaS, OpenRouter, a
        # local litellm proxy — see the "litellm" feature below, which wires
        # these two automatically instead of reading them from .env).
        "ANTHROPIC_BASE_URL": "${ANTHROPIC_BASE_URL:-}",
        "AI_ASSIST_API_KEY": "${AI_ASSIST_API_KEY:-}",
        "AI_ASSIST_MODEL": "${AI_ASSIST_MODEL:-}",
        "AI_ASSIST_MODEL_MAX_TOKENS": "${AI_ASSIST_MODEL_MAX_TOKENS:-}",
        "AI_ASSIST_MODEL_CONTEXT_WINDOW": "${AI_ASSIST_MODEL_CONTEXT_WINDOW:-}",
    }
    if stack:
        environment.update(stack.env)
    if "web" not in features:
        # An agent triaging private work would send it to search providers
        environment["AI_ASSIST_WEB_SEARCH_ENABLED"] = "false"
        environment["AI_ASSIST_WEB_FETCH_ENABLED"] = "false"

    security_opt = []

    if "vertex" in features:
        # Only the application default credentials, not the whole gcloud config
        # (other accounts, CLI tokens): google-auth reads it from CLOUDSDK_CONFIG.
        volumes.append(
            "${HOME}/.config/gcloud/application_default_credentials.json"
            ":/host-config/gcloud/application_default_credentials.json:ro,z"
        )
        environment["CLOUDSDK_CONFIG"] = "/host-config/gcloud"

    if "ssh" in features:
        volumes.append("${HOME}/.ssh:/host-config/ssh:ro,z")
        volumes.append("${SSH_AUTH_SOCK:-/dev/null}:/ssh-agent")
        environment["SSH_AUTH_SOCK"] = "/ssh-agent"
        environment["GIT_SSH_COMMAND"] = (
            "ssh -F /host-config/ssh/config -o UserKnownHostsFile=/host-config/ssh/known_hosts"
        )
        security_opt.append("label=disable")

    if "gpg" in features:
        volumes.append("${HOME}/.gnupg:/host-config/gnupg:ro,z")
        environment["GNUPGHOME"] = "/host-config/gnupg"

    if "git" in features:
        volumes.append("${HOME}/.gitconfig:/host-config/gitconfig:ro,z")
        environment["GIT_CONFIG_GLOBAL"] = "/host-config/gitconfig"

    if "gh" in features:
        volumes.append("${HOME}/.config/gh:/host-config/gh:ro,z")
        environment["GH_CONFIG_DIR"] = "/host-config/gh"
        environment["GITHUB_TOKEN"] = "${GITHUB_TOKEN:-}"

    if "dbus" in features:
        volumes.append("${XDG_RUNTIME_DIR:-/run/user/1000}/bus:/dbus-socket")
        environment["DBUS_SESSION_BUS_ADDRESS"] = "unix:path=/dbus-socket"
        if "label=disable" not in security_opt:
            security_opt.append("label=disable")
    ai_assist_service: dict = {
        "image": image,
        "userns_mode": "keep-id",
        "stdin_open": True,
        "tty": True,
        "volumes": volumes,
        "environment": environment,
        "working_dir": "/workspace",
        "networks": ["mcp-net"],
    }

    network: dict = {"driver": "bridge", "dns_enabled": True}
    if "egress-proxy" in features:
        network["internal"] = True
        security_opt.append("no-new-privileges:true")
        ai_assist_service["cap_drop"] = ["ALL"]
    if security_opt:
        ai_assist_service["security_opt"] = security_opt
    services: dict = {"ai-assist": ai_assist_service}
    if stack:
        services.update(stack.services)

    if "dci" in features:
        ai_assist_service.setdefault("depends_on", {})["dci-mcp-server"] = {"condition": "service_healthy"}
        # The agent reads what the server downloads (rca prompt): same /tmp/dci, and the
        # server's user (1001) mapped to the host user, as the ai-assist container is.
        volumes.append(DCI_DOWNLOADS_VOLUME)
        services["dci-mcp-server"] = {
            "image": "dci-mcp-server:latest",
            "restart": "unless-stopped",
            "userns_mode": "keep-id:uid=1001,gid=1001",
            "volumes": [DCI_DOWNLOADS_VOLUME],
            "healthcheck": {
                "test": [
                    "CMD",
                    "python3.14",
                    "-c",
                    "import socket; s=socket.socket(); s.settimeout(1); s.connect(('localhost',8000)); s.close()",
                ],
                "interval": "5s",
                "timeout": "3s",
                "retries": 5,
            },
            "environment": {
                "MCP_TRANSPORT": "sse",
                "UV_NO_SYNC": "1",
                "MCP_HOST": "0.0.0.0",
                "MCP_PORT": "8000",
                "DCI_CLIENT_ID": "${DCI_CLIENT_ID:-}",
                "DCI_API_SECRET": "${DCI_API_SECRET:-}",
                "DCI_CS_URL": "${DCI_CS_URL:-https://api.distributed-ci.io}",
                "JIRA_URL": "${JIRA_URL:-https://redhat.atlassian.net}",
                "JIRA_API_TOKEN": "${JIRA_API_TOKEN:-}",
                "JIRA_EMAIL": "${JIRA_EMAIL:-}",
                "JIRA_WRITE_ENABLED": "${JIRA_WRITE_ENABLED:-false}",
                "GITHUB_TOKEN": "${GITHUB_TOKEN:-}",
                "GITLAB_TOKEN": "${GITLAB_TOKEN:-}",
                "GITLAB_URL": "${GITLAB_URL:-https://gitlab.cee.redhat.com}",
                "OFFLINE_TOKEN": "${OFFLINE_TOKEN:-}",
                "DCI_DOWNLOAD_DIR_SHARED": "true",
            },
            "networks": ["mcp-net"],
        }

    if "litellm" in features:
        # Fronts non-Anthropic models (Gemini, OpenAI, ...) behind the same
        # Anthropic-Messages dialect ai-assist already speaks, so the
        # ai-assist container never sees real provider credentials — only
        # this proxy's own key. See litellm-proxy/ at the repo root for the
        # standalone (non-sandboxed) version of this same setup.
        ai_assist_service.setdefault("depends_on", {})["litellm"] = {"condition": "service_healthy"}
        ai_assist_service["environment"]["ANTHROPIC_BASE_URL"] = "http://litellm:4000"
        ai_assist_service["environment"]["AI_ASSIST_API_KEY"] = "${LITELLM_MASTER_KEY:-}"
        services["litellm"] = {
            "image": "ghcr.io/berriai/litellm:main-latest",
            "command": ["--config", "/app/config.yaml", "--port", "4000"],
            "restart": "unless-stopped",
            "volumes": ["./sandbox/.ai-assist/litellm_config.yaml:/app/config.yaml:ro,z"],
            "environment": {
                "GEMINI_API_KEY": "${GEMINI_API_KEY:-}",
                "OPENAI_API_KEY": "${OPENAI_API_KEY:-}",
                "LITELLM_MASTER_KEY": "${LITELLM_MASTER_KEY:-}",
            },
            "healthcheck": {
                "test": [
                    "CMD",
                    "python3",
                    "-c",
                    "import socket; s=socket.socket(); s.settimeout(1); s.connect(('localhost',4000)); s.close()",
                ],
                "interval": "5s",
                "timeout": "3s",
                "retries": 10,
            },
            "networks": ["mcp-net"],
        }

    networks = {"mcp-net": network}
    if egress_hosts and "egress-proxy" not in features:
        raise ValueError("--egress-host requires the egress-proxy feature")
    if "egress-proxy" in features:
        networks["upstream"] = {"driver": "bridge"}
        services["egress-proxy"] = proxy_service(services, [host.partition(":")[0] for host in egress_hosts or []])
    if stack and stack.services:
        # A service that declares its own runtime profile (user, capabilities)
        # opts out of the blanket workload hardening: its entrypoint manages
        # privileges itself, and its network namespace stays egress-guarded.
        for name in stack.services:
            service = services[name]
            profile = service.pop("_stack_profile", None)
            if profile is None:
                continue
            if profile["user"] is not None:
                service["user"] = profile["user"]
            service["cap_add"] = profile["cap_add"]
            service.pop("cap_drop", None)
            service["security_opt"] = [
                opt for opt in service.get("security_opt", []) if opt != "no-new-privileges:true"
            ]
            if not service["security_opt"]:
                del service["security_opt"]
    if stack and stack.seed_services:
        # Attached after the egress wrapping: a seed shares its service's
        # (guarded) network namespace, so it needs no guard of its own.
        services.update(stack.seed_services)
    if timezone:
        for service in services.values():
            service.setdefault("environment", {})["TZ"] = timezone

    return {
        "services": services,
        "networks": networks,
    }


FEATURE_COMMANDS: dict[str, list[str]] = {
    "ssh": ["ssh", "ssh-keygen", "ssh-add"],
    "gpg": ["gpg", "gpg2"],
    "git": ["git"],
    "gh": ["gh"],
}


def _write_allowed_commands(path: Path, features: set[str]) -> None:
    """Write allowed_commands.json based on enabled features."""
    import json

    commands: list[str] = []
    for feature in sorted(features):
        commands.extend(FEATURE_COMMANDS.get(feature, []))
    with open(path, "w") as f:
        json.dump(commands, f, indent=2)
        f.write("\n")


def _allow_path(path: Path, allowed: str) -> None:
    """Add a path to allowed_paths.json."""
    import json

    paths = json.loads(path.read_text())
    with open(path, "w") as f:
        json.dump([*paths, allowed], f, indent=2)
        f.write("\n")


def _write_command_env(path: Path, features: set[str]) -> None:
    """Let execute_command see GITHUB_TOKEN when the gh feature passes it in."""
    import json

    if "gh" in features:
        with open(path, "w") as f:
            json.dump(["GITHUB_TOKEN"], f, indent=2)
            f.write("\n")


def _write_mcp_servers(path: Path, features: set[str]) -> None:
    """Write mcp_servers.yaml based on enabled features."""
    if "dci" in features:
        shutil.copy2(TEMPLATES_DIR / "mcp_servers.yaml", path)
    else:
        with open(path, "w") as f:
            yaml.dump({"servers": {}}, f, default_flow_style=False)


def _write_litellm_config(path: Path, features: set[str]) -> None:
    """Copy the litellm proxy config into the instance when the feature is enabled."""
    if "litellm" in features:
        shutil.copy2(TEMPLATES_DIR / "litellm_config.yaml", path)


def _parse_features(feature_str: str | None) -> set[str]:
    """Parse comma-separated feature string, defaulting to DEFAULT_FEATURES."""
    if not feature_str:
        return set(DEFAULT_FEATURES)
    features = {f.strip() for f in feature_str.split(",")}
    unknown = features - ALL_FEATURES
    if unknown:
        console_print(f"Error: Unknown features: {', '.join(sorted(unknown))}")
        console_print(f"Available features: {', '.join(sorted(ALL_FEATURES))}")
        sys.exit(1)
    return features


def _validate_stack_destinations(stack_destinations: dict) -> None:
    """Validate the operator-curated egress allowlist for stack manifests."""
    from .stack_manifest import EGRESS_HOST_PATTERN

    if not isinstance(stack_destinations, dict):
        raise ValueError("stack_destinations must be a mapping of host to profile")
    for host, profile in stack_destinations.items():
        if not EGRESS_HOST_PATTERN.fullmatch(host):
            raise ValueError(f"Invalid stack destination hostname: {host!r}")
        if profile not in PROFILES:
            raise ValueError(f"Invalid stack destination profile: {host}:{profile}")


def _relay_config(hosts: list[str]) -> dict:
    from .stack_manifest import EGRESS_HOST_PATTERN

    policy = {}
    for spec in hosts:
        host, _, profile = spec.partition(":")
        if not EGRESS_HOST_PATTERN.fullmatch(host):
            raise ValueError(f"Invalid egress hostname: {host!r}")
        profile = profile or (
            "secrets_only"
            if host
            in {"api.enmaas.devshift.net", "api.anthropic.com", "api.openai.com", "generativelanguage.googleapis.com"}
            else "full_dlp"
        )
        if profile not in PROFILES or host in policy:
            raise ValueError(f"Invalid profile or duplicate host: {host}")
        addresses = sorted(set(socket.gethostbyname_ex(host)[2]))
        if not addresses or not all(ipaddress.ip_address(ip).is_global for ip in addresses):
            raise ValueError(f"Egress hostname must resolve to public IPv4 addresses: {host}")
        policy[host] = {"addresses": addresses, "profile": profile}
    return policy


def sandbox_init(
    name: str,
    features: set[str] | None = None,
    image: str = DEFAULT_IMAGE,
    timezone: str | None = _UNSET,
    egress_hosts: list[str] | None = None,
    egress_policy: str | None = None,
    *,
    egress_subnet: str | None = None,
    egress_upstream_subnet: str | None = None,
) -> None:
    """Scaffold a new sandbox instance directory."""
    if timezone is _UNSET:
        timezone = _host_timezone()
    if features is None:
        features = set(DEFAULT_FEATURES)
    if "egress-proxy" in features and features & {"ssh", "dbus"}:
        raise ValueError("The inspected sandbox cannot mount host SSH or D-Bus sockets")
    for feature in sorted(features & HOST_ACCESS_WARNINGS.keys()):
        console_print(f"Warning: feature '{feature}': {HOST_ACCESS_WARNINGS[feature]}.")

    instance = _instance_dir(name)
    if instance.exists():
        console_print(f"Error: Instance '{name}' already exists at {instance}")
        sys.exit(1)

    rules = {}
    if "egress-proxy" in features:
        source = (
            Path(egress_policy).expanduser()
            if egress_policy and egress_policy != "default"
            else TEMPLATES_DIR / "egress_rules.json"
        )
        rules = json.loads(source.read_text())
        if egress_policy:
            if egress_hosts:
                raise ValueError("Choose --egress-policy or --egress-host")
            egress_hosts = [f"{host}:{profile}" for host, profile in rules["destinations"].items()]
    elif egress_policy:
        raise ValueError("--egress-policy requires egress-proxy")
    compose = _build_compose(features, image=image, timezone=timezone, egress_hosts=egress_hosts)
    dci_github_tools = rules.get("dci_github_tools", True)
    if not isinstance(dci_github_tools, bool):
        raise ValueError("dci_github_tools must be a boolean")
    _validate_stack_destinations(rules.get("stack_destinations", {}))
    if "dci" in features and not dci_github_tools:
        # The DCI server registers its GitHub tools only when this token is set.
        compose["services"]["dci-mcp-server"]["environment"]["GITHUB_TOKEN"] = ""
    guidance = rules.get("agent_guidance", "")
    if not isinstance(guidance, str):
        raise ValueError("agent_guidance must be a string")
    if egress_subnet is not None:
        configure_egress_subnet(compose, egress_subnet, name)
    if egress_upstream_subnet is not None:
        if "egress-proxy" not in features:
            raise ValueError("--egress-upstream-subnet requires egress-proxy")
        upstream = private_bridge_subnet(egress_upstream_subnet, 4)
        if egress_subnet and upstream.overlaps(ipaddress.IPv4Network(egress_subnet)):
            raise ValueError("The internal and upstream egress subnets overlap")
        compose["networks"]["upstream"]["ipam"] = {"config": [{"subnet": str(upstream)}]}
    relay = _relay_config(egress_hosts) if egress_hosts else None
    sandbox = instance / "sandbox"
    if relay:
        from fastembed import TextEmbedding

        from .embedding import DEFAULT_EMBEDDING_MODEL

        instance.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=instance.parent) as staging:
            cache = Path(staging) / "cache"
            TextEmbedding(DEFAULT_EMBEDDING_MODEL, cache_dir=str(cache), threads=1)
            (sandbox / ".ai-assist").mkdir(parents=True)
            cache.rename(sandbox / ".ai-assist/fastembed-cache")
    if "egress-proxy" in features:
        write_proxy(instance, relay or {}, rules)
    for subdir in SANDBOX_SUBDIRS:
        (sandbox / subdir).mkdir(parents=True)

    for dest_rel, template_name in SANDBOX_TEMPLATE_FILES.items():
        src = TEMPLATES_DIR / template_name
        dst = sandbox / dest_rel
        shutil.copy2(src, dst)

    if guidance:
        path = sandbox / ".ai-assist/identity.yaml"
        identity = yaml.safe_load(path.read_text())
        personality = identity["assistant"]["personality"].rstrip()
        identity["assistant"]["personality"] = f"{personality}\n{guidance}"
        path.write_text(yaml.safe_dump(identity, sort_keys=False))

    with open(instance / "compose.yaml", "w") as f:
        yaml.dump(compose, f, default_flow_style=False, sort_keys=False)

    # The dev stacks start path re-renders compose.yaml from these parameters
    # plus the workspace stack manifests, so regeneration is deterministic.
    (instance / "init.json").write_text(
        json.dumps(
            {
                "features": sorted(features),
                "image": image,
                "timezone": timezone,
                "egress_hosts": egress_hosts,
                "egress_subnet": egress_subnet,
                "egress_upstream_subnet": egress_upstream_subnet,
            },
            indent=2,
        )
    )

    _write_allowed_commands(sandbox / ".ai-assist" / "allowed_commands.json", features)
    if "dci" in features:
        (sandbox / DCI_DOWNLOADS_DIR).mkdir()
        _allow_path(sandbox / ".ai-assist" / "allowed_paths.json", DCI_DOWNLOADS_PATH)
    _write_command_env(sandbox / ".ai-assist" / "command_env.json", features)
    _write_mcp_servers(sandbox / ".ai-assist" / "mcp_servers.yaml", features)
    _write_litellm_config(sandbox / ".ai-assist" / "litellm_config.yaml", features)

    shutil.copy2(TEMPLATES_DIR / ".env.example", instance / ".env.example")

    enabled = ", ".join(sorted(features)) if features else "none"
    console_print(f"Sandbox '{name}' initialized at {instance}")
    console_print(f"Image: {image}")
    console_print(f"Features: {enabled}")
    console_print(f"Timezone: {timezone or 'container default (UTC)'}")
    console_print("\nNext steps:")
    console_print("  1. Copy .env.example to .env and fill in credentials:")
    console_print(f"     cp {instance}/.env.example {instance}/.env")
    console_print("  2. Edit identity:")
    console_print(f"     $EDITOR {sandbox / '.ai-assist' / 'identity.yaml'}")
    console_print("  3. Run:")
    console_print(f"     ai-assist /sandbox run {name} /query 'hello'")


def _wait_for_mcp_servers(compose: list[str], instance: Path, timeout: int = 30) -> None:
    """Wait for MCP server containers to be ready by checking their TCP ports."""
    compose_file = instance / "compose.yaml"
    data = yaml.safe_load(compose_file.read_text())
    services = data.get("services", {})

    for svc_name, svc_config in services.items():
        if svc_name == "ai-assist":
            continue
        env = svc_config.get("environment", {})
        port = env.get("MCP_PORT")
        if not port:
            continue

        for _ in range(timeout):
            result = subprocess.run(
                [
                    *compose,
                    "exec",
                    svc_name,
                    "python",
                    "-c",
                    f"import socket; s=socket.socket(); s.settimeout(1); s.connect(('localhost',{port})); s.close()",
                ],
                cwd=instance,
                capture_output=True,
                check=False,
            )
            if result.returncode == 0:
                break
            time.sleep(1)
        else:
            logger.warning("%s did not become ready within %ss", svc_name, timeout)


def _get_mcp_services(instance: Path) -> list[str]:
    """Return the list of MCP server service names from compose.yaml."""
    compose_file = instance / "compose.yaml"
    data = yaml.safe_load(compose_file.read_text())
    return [name for name in data.get("services", {}) if name != "ai-assist"]


def _check_inspection_files(instance: Path, services: dict) -> None:
    if services.get("egress-proxy", {}).get("entrypoint") != ["python", "-B", "/policy/proxy.py"]:
        return
    for filename in (
        "egress/policy/policy.json",
        "egress/policy/proxy.py",
        "egress/ca/mitmproxy-ca.pem",
        "egress/public.pem",
    ):
        if not (instance / filename).is_file():
            raise SystemExit(f"Sandbox cannot start: missing inspection file {filename}")
    changed = refresh_destinations(instance)
    if changed:
        console_print(f"Refreshed egress destination addresses: {', '.join(sorted(changed))}")


def sandbox_run(name: str, mode_args: list[str]) -> None:
    """Start the compose stack and run ai-assist with the given mode."""
    instance = _instance_dir(name)
    if not instance.exists():
        console_print(f"Error: Instance '{name}' not found at {instance}")
        sys.exit(1)

    env_file = instance / ".env"
    if not env_file.exists():
        console_print(f"Error: {env_file} not found. Copy .env.example to .env and add credentials.")
        sys.exit(1)

    compose = _compose_cmd(instance)

    # Re-render compose for the workspace's stack manifests before anything
    # reads it; loud when a manifest cannot be provisioned.
    apply_stacks(instance)

    # The launcher loads its own .env. Pass the instance's service settings
    # explicitly so compose cannot substitute the launcher's model or tokens.
    declared = yaml.safe_load((instance / "compose.yaml").read_text())["services"]
    _check_inspection_files(instance, declared)
    service_keys = {key for service in declared.values() for key in service.get("environment", {})}
    compose_env = os.environ.copy()
    for key, value in dotenv_values(env_file).items():
        if key in service_keys and value is not None and key not in {"HOME", "PATH"}:
            compose_env[key] = value

    try:
        subprocess.run(
            [*compose, "down", "--remove-orphans"],
            cwd=instance,
            capture_output=True,
            check=False,
        )

        mcp_services = [name for name in _get_mcp_services(instance) if not name.endswith("-seed")]
        if mcp_services:
            subprocess.run(
                [*compose, "up", "-d", *mcp_services],
                cwd=instance,
                env=compose_env,
                check=True,
            )
            _wait_for_mcp_servers(compose, instance)
        # Health-gates the stack services and runs their seed sidecars; a
        # service that cannot start is recorded, not blocking.
        record_stack_status(instance, compose)

        run_flags = ["--rm"]
        if sys.stdin.isatty():
            run_flags.append("--service-ports")
        cmd = [*compose, "run", *run_flags, "ai-assist", *mode_args]
        subprocess.run(cmd, cwd=instance, env=compose_env, check=False)
    except KeyboardInterrupt:
        console_print("\nInterrupted, stopping stack...")
    finally:
        subprocess.run([*compose, "down"], cwd=instance, capture_output=True, check=False)


def sandbox_stop(name: str) -> None:
    """Stop a running sandbox stack."""
    instance = _instance_dir(name)
    if not instance.exists():
        console_print(f"Error: Instance '{name}' not found at {instance}")
        sys.exit(1)

    compose = _compose_cmd(instance)
    subprocess.run([*compose, "down"], cwd=instance, check=False)
    console_print(f"Sandbox '{name}' stopped.")


def sandbox_list() -> None:
    """List all sandbox instances."""
    instances_dir = get_instances_dir()
    if not instances_dir.exists():
        console_print("No instances found.")
        return

    instances = sorted(d.name for d in instances_dir.iterdir() if d.is_dir() and (d / "compose.yaml").exists())
    if not instances:
        console_print("No instances found.")
        return

    for name in instances:
        instance = instances_dir / name
        has_env = (instance / ".env").exists()
        svc_file = _sandbox_service_file(name)
        parts = []
        parts.append("configured" if has_env else "needs .env")
        if svc_file.exists():
            result = subprocess.run(
                ["systemctl", "--user", "is-active", _sandbox_service_name(name)],
                capture_output=True,
                text=True,
                check=False,
            )
            svc_status = result.stdout.strip()
            parts.append(f"service: {svc_status}")
        console_print(f"  {name:20s}  {', '.join(parts)}")


SERVICE_SUBCOMMANDS = {"install", "remove", "start", "stop", "restart", "status", "logs"}


def _sandbox_service_name(name: str) -> str:
    return f"ai-assist-sandbox-{name}"


def _sandbox_service_file(name: str) -> Path:
    return Path.home() / ".config" / "systemd" / "user" / f"{_sandbox_service_name(name)}.service"


def _mcp_ready_commands(instance: Path, compose_cmd: str) -> list[str]:
    """Unit lines bringing the MCP servers up and waiting until they are healthy.

    podman only creates the timer that runs a container's healthcheck when it is
    started from a session, not from a systemd service, so the compose
    "service_healthy" condition would never be met and ai-assist would never
    start.  Running the healthcheck here satisfies it.
    """
    compose_file = instance / "compose.yaml"
    services_data = yaml.safe_load(compose_file.read_text()).get("services", {})
    services = [name for name in services_data if name != "ai-assist"]
    if not services:
        return []
    podman = shutil.which("podman") or "podman"
    owners = [svc for svc in services if svc.endswith("-network") or svc == "egress-proxy"]
    # Seed sidecars start after their service is healthy; podman does not run
    # healthcheck timers under systemd, so the condition is met below instead.
    workloads = [svc for svc in services if svc not in owners and not svc.endswith("-seed")]
    seeds = sorted(svc for svc in services if svc.endswith("-seed"))
    healthchecked = {name for name, svc in services_data.items() if svc.get("healthcheck")}
    lines = []
    for service in owners + workloads:
        if owners and service == owners[0]:
            lines.append(f"ExecStartPre={compose_cmd} up -d {' '.join(owners)}")
        if workloads and service == workloads[0]:
            lines.append(f"ExecStartPre={compose_cmd} up -d {' '.join(workloads)}")
        if service not in healthchecked:
            continue
        # $$ is a literal $ for systemd; the container is found by its compose labels
        container = (
            f"$$({podman} ps -q --filter label=io.podman.compose.project={instance.name} "
            f"--filter label=io.podman.compose.service={service})"
        )
        lines.append(
            f"ExecStartPre=/bin/sh -c 'until c={container}; "
            f'[ -n "$$c" ] && {podman} healthcheck run "$$c" >/dev/null 2>&1; do sleep 2; done\''
        )
    if seeds:
        lines.append(f"ExecStartPre={compose_cmd} up -d {' '.join(seeds)}")
    return lines


def _sandbox_service_content(name: str, instance: Path) -> str:
    compose = _compose_cmd(instance)
    # systemd resolves the executable against its own PATH, not Environment=PATH below
    compose[0] = shutil.which(compose[0]) or compose[0]
    compose_cmd = " ".join(compose)
    current_path = os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin")
    # The Guard addon loads policy.json once at startup: re-resolve the pinned
    # destination addresses before the first container starts. The stack apply
    # must run before it: it re-renders compose.yaml for the workspace's dev
    # stack manifests, and everything below reads the regenerated file.
    prestart = [f"ExecStartPre={sys.executable} -m ai_assist.sandbox_stack {instance}"]
    services = yaml.safe_load((instance / "compose.yaml").read_text())["services"]
    if "egress-proxy" in services:
        prestart.append(f"ExecStartPre={sys.executable} -m ai_assist.sandbox_egress {instance}")

    lines = [
        "[Unit]",
        f"Description=ai-assist sandbox ({name})",
        "After=network-online.target",
        "Wants=network-online.target",
        "",
        "[Service]",
        "Type=simple",
        f"WorkingDirectory={instance}",
        f"Environment=PATH={current_path}",
        "Environment=PYTHONUNBUFFERED=1",
        *prestart,
        *_mcp_ready_commands(instance, compose_cmd),
        f"ExecStart={compose_cmd} up",
        f"ExecStop={compose_cmd} down",
        "Restart=on-failure",
        "RestartSec=10s",
        # The stack apply may build an image layer (dnf/pip) before starting.
        "TimeoutStartSec=900",
        "",
        "[Install]",
        "WantedBy=default.target",
    ]
    return "\n".join(lines) + "\n"


def sandbox_service(name: str, action: str, extra_args: list[str] | None = None) -> None:
    """Manage a sandbox instance as a systemd user service."""
    instance = _instance_dir(name)
    svc_name = _sandbox_service_name(name)
    svc_file = _sandbox_service_file(name)

    if action == "install":
        if not instance.exists():
            console_print(f"Error: Instance '{name}' not found at {instance}")
            sys.exit(1)
        env_file = instance / ".env"
        if not env_file.exists():
            console_print(f"Error: {env_file} not found. Configure credentials first.")
            sys.exit(1)

        # Set ai-assist command to /monitor in the compose
        apply_stacks(instance)
        compose_file = instance / "compose.yaml"
        data = yaml.safe_load(compose_file.read_text())
        _check_inspection_files(instance, data["services"])
        data["services"]["ai-assist"]["command"] = "/monitor"
        data["services"]["ai-assist"].pop("stdin_open", None)
        data["services"]["ai-assist"].pop("tty", None)
        with open(compose_file, "w") as f:
            yaml.dump(data, f, default_flow_style=False, sort_keys=False)

        svc_file.parent.mkdir(parents=True, exist_ok=True)
        svc_file.write_text(_sandbox_service_content(name, instance))
        subprocess.run(["systemctl", "--user", "daemon-reload"], check=True)
        subprocess.run(["systemctl", "--user", "enable", "--now", svc_name], check=True)
        console_print(f"Installed and started service {svc_name}")
        console_print(f"  Logs: ai-assist /sandbox service logs {name}")
        console_print(f"  Stop: ai-assist /sandbox service stop {name}")

    elif action == "remove":
        subprocess.run(["systemctl", "--user", "disable", "--now", svc_name], check=False)
        subprocess.run(["systemctl", "--user", "daemon-reload"], check=True)
        if svc_file.exists():
            svc_file.unlink()
        # Restore interactive settings in compose
        if instance.exists():
            compose_file = instance / "compose.yaml"
            if compose_file.exists():
                data = yaml.safe_load(compose_file.read_text())
                data["services"]["ai-assist"].pop("command", None)
                data["services"]["ai-assist"]["stdin_open"] = True
                data["services"]["ai-assist"]["tty"] = True
                with open(compose_file, "w") as f:
                    yaml.dump(data, f, default_flow_style=False, sort_keys=False)
        console_print(f"Removed service {svc_name}")

    elif action == "status":
        subprocess.run(["systemctl", "--user", "status", svc_name], check=False)

    elif action == "logs":
        subprocess.run(
            ["journalctl", "--user", "-u", svc_name] + (extra_args or []),
            check=False,
        )

    elif action in ("start", "stop", "restart", "enable", "disable"):
        subprocess.run(["systemctl", "--user", action, svc_name], check=True)

    else:
        console_print(f"Unknown service action: {action}")
        sys.exit(1)


def sandbox_delete(name: str) -> None:
    """Delete a sandbox instance directory."""
    instance = _instance_dir(name)
    if not instance.exists():
        console_print(f"Error: Instance '{name}' not found at {instance}")
        sys.exit(1)

    compose = _compose_cmd(instance)
    subprocess.run([*compose, "down"], cwd=instance, capture_output=True, check=False)

    answer = input(f"Delete instance '{name}' at {instance}? [y/N] ")
    if answer.lower() != "y":
        console_print("Cancelled.")
        return

    shutil.rmtree(instance)
    console_print(f"Instance '{name}' deleted.")


def _print_sandbox_status(name: str) -> None:
    instance = _instance_dir(name)
    path = instance / "egress/policy/policy.json"
    if not (instance / "compose.yaml").is_file():
        raise SystemExit(f"Instance not found: {name}")
    if not path.is_file():
        console_print("No inspection policy installed.")
    else:
        policy = json.loads(path.read_text())["destinations"]
        profiles = sorted({entry["profile"] for entry in policy.values()})
        console_print(
            f"Egress policy: {path} ({len(policy)} hosts; profiles: {', '.join(profiles) or 'none configured'})"
        )


async def handle_sandbox_command(args: list[str]) -> None:
    """Dispatch /sandbox subcommands."""
    if not args:
        _print_usage()
        sys.exit(1)

    subcmd = args[0]
    if subcmd == "init":
        if len(args) < 2:
            _print_init_usage()
            sys.exit(1)
        name = args[1]
        feature_str = None
        image = DEFAULT_IMAGE
        timezone: str | None = _UNSET
        egress_hosts = []
        egress_policy = None
        egress_subnet = None
        egress_upstream_subnet = None
        for arg in args[2:]:
            if arg.startswith("--features="):
                feature_str = arg.split("=", 1)[1]
            elif arg.startswith("--image="):
                image = arg.split("=", 1)[1]
            elif arg.startswith("--timezone="):
                timezone = arg.split("=", 1)[1]
            elif arg.startswith("--egress-host="):
                egress_hosts.append(arg.split("=", 1)[1].lower())
            elif arg.startswith("--egress-policy="):
                egress_policy = arg.split("=", 1)[1]
            elif arg.startswith("--egress-subnet="):
                egress_subnet = arg.split("=", 1)[1]
            elif arg.startswith("--egress-upstream-subnet="):
                egress_upstream_subnet = arg.split("=", 1)[1]
        features = _parse_features(feature_str)
        if egress_hosts or egress_policy or egress_subnet is not None or egress_upstream_subnet is not None:
            sandbox_init(
                name,
                features,
                image=image,
                timezone=timezone,
                egress_hosts=sorted(set(egress_hosts)),
                egress_policy=egress_policy,
                egress_subnet=egress_subnet,
                egress_upstream_subnet=egress_upstream_subnet,
            )
        else:
            sandbox_init(name, features, image=image, timezone=timezone)
    elif subcmd == "mount":
        _handle_mount_command(args[1:])
    elif subcmd == "run":
        if len(args) < 3:
            console_print("Usage: ai-assist /sandbox run <name> /mode [args...]")
            sys.exit(1)
        sandbox_run(args[1], args[2:])
    elif subcmd == "stop":
        if len(args) < 2:
            console_print("Usage: ai-assist /sandbox stop <name>")
            sys.exit(1)
        sandbox_stop(args[1])
    elif subcmd == "list":
        sandbox_list()
    elif subcmd == "status" and len(args) == 2:
        _print_sandbox_status(args[1])
    elif subcmd == "service":
        if len(args) < 3 or args[2] not in SERVICE_SUBCOMMANDS:
            console_print("Usage: ai-assist /sandbox service <name> <action>")
            console_print(f"Actions: {', '.join(sorted(SERVICE_SUBCOMMANDS))}")
            sys.exit(1)
        sandbox_name = args[1]
        action = args[2]
        extra = args[3:] if len(args) > 3 else None
        sandbox_service(sandbox_name, action, extra)
    elif subcmd == "delete":
        if len(args) < 2:
            console_print("Usage: ai-assist /sandbox delete <name>")
            sys.exit(1)
        sandbox_delete(args[1])
    else:
        console_print(f"Unknown sandbox command: {subcmd}")
        _print_usage()
        sys.exit(1)


def _handle_mount_command(args: list[str]) -> None:
    """Configure directory bindings; content lifecycle belongs to the host."""
    from .sandbox_mounts import add_readonly_mount, list_readonly_mounts, remove_readonly_mount

    usage = (
        "Usage: /sandbox mount add <instance> <host-directory> <container-path>\n"
        "       /sandbox mount remove <instance> <container-path>\n"
        "       /sandbox mount list <instance>"
    )
    try:
        if len(args) < 2 or args[0] not in {"add", "remove", "list"}:
            raise ValueError(usage)
        action, instance_name = args[:2]
        if not instance_name or instance_name in {".", ".."} or any(c in instance_name for c in "/\\"):
            raise ValueError("Invalid sandbox instance name")
        instance = _instance_dir(instance_name)
        if not (instance / "compose.yaml").exists():
            raise ValueError(f"Sandbox instance not found: {instance_name}")
        if action == "add":
            if len(args) != 4:
                raise ValueError(usage)
            add_readonly_mount(instance, Path(args[2]), args[3])
            console_print(f"Added read-only directory mount at {args[3]}")
        elif action == "remove":
            if len(args) != 3:
                raise ValueError(usage)
            remove_readonly_mount(instance, args[2])
            console_print(f"Removed directory mount at {args[2]}; host contents unchanged")
        else:
            if len(args) != 2:
                raise ValueError(usage)
            mounts = list_readonly_mounts(instance)
            for mount in mounts:
                console_print(f"{mount['source']} -> {mount['target']} (read-only)")
            if not mounts:
                console_print("No custom read-only directory mounts.")
        if action != "list":
            console_print("Recreate the sandbox containers to apply mount changes; active containers are unchanged.")
    except (ValueError, OSError) as exc:
        console_print(f"Error: {exc}")
        sys.exit(1)


def _print_init_usage():
    console_print("Usage: ai-assist /sandbox init <name> [--features=git,dci,vertex,...] [--image=NAME]")
    console_print()
    console_print(f"Available features: {', '.join(sorted(ALL_FEATURES))}")
    console_print(f"Default: {','.join(sorted(DEFAULT_FEATURES))}")
    console_print("ssh, gpg, gh and dbus give the sandbox host credentials or host control: enable them explicitly.")
    console_print()
    console_print(f"Default image: {DEFAULT_IMAGE}")
    console_print(f"Default timezone: the host's ({_host_timezone() or 'undetermined: UTC'}); --timezone= for UTC")
    console_print("Build custom images from sandbox/profiles/ (e.g. ai-assist-dev)")


def _print_usage():
    console_print("Usage: ai-assist /sandbox <command> [args...]")
    console_print()
    console_print("Commands:")
    console_print("  init <name> [options]                         Create a new sandbox instance")
    console_print(f"    --features=<list>  Features to enable (default: {','.join(sorted(DEFAULT_FEATURES))})")
    console_print("    --egress-host=<hostname>[:profile]  Allow inspected HTTPS (repeatable with egress-proxy)")
    console_print("    --egress-policy=default|PATH         Use the shipped or an operator-defined JSON policy")
    console_print("    --egress-upstream-subnet=CIDR        Select the proxy upstream bridge subnet")
    console_print("    --egress-subnet=CIDR                 Use fixed internal addresses on a bridge without DNS")
    console_print("  status <name>                                 Show the instance inspection policy")
    console_print(
        "    --image=NAME                                 Container image (default: ai-assist-sandbox:latest)"
    )
    console_print("  run <name> /mode [args...]                    Run ai-assist in a sandbox")
    console_print("  stop <name>                                   Stop a running sandbox")
    console_print("  list                                          List sandbox instances")
    console_print("  delete <name>                                 Delete a sandbox instance")
    console_print("  mount add|remove|list <name> ...              Inject read-only host directories")
    console_print("  service <name> <action>                       Manage as systemd service")
    console_print(f"    Actions: {', '.join(sorted(SERVICE_SUBCOMMANDS))}")
