"""Per-repo development stack manifests (``.ai-assist/stack.yml`` in a workspace clone).

A repo declares the development stack its tests need — extra compose services,
environment, and verification commands — so a sandbox is provisioned per-repo
instead of one-size-fits-all. See the dev stacks section of README.md for the
format and the trust model.
"""

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

MANIFEST_RELATIVE_PATH = ".ai-assist/stack.yml"
SUPPORTED_VERSION = 1
MANIFEST_GLOBS = ("workspace/*/*/" + MANIFEST_RELATIVE_PATH,)
EGRESS_HOST_PATTERN = re.compile(r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}")
PACKAGE_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]*")
REQUIREMENT_PATTERN = re.compile(
    r"[A-Za-z0-9][A-Za-z0-9._-]*(?:\[[A-Za-z0-9,._-]+\])?(?:[<>=!~][=.]?[A-Za-z0-9.*!+_,-]+)*"
)


class StackService(BaseModel):
    """A compose sidecar the repo's tests need.

    ``user`` and ``cap_add`` declare the service's own runtime profile: images
    whose entrypoint manages privileges (postgres, most databases) cannot run
    under the sandbox's blanket ``cap_drop: ALL`` + ``no-new-privileges``
    hardening, so declaring either opts the service out of it. The service is
    still egress-guarded like every workload.
    """

    model_config = ConfigDict(extra="forbid")

    image: str
    env: dict[str, str] = Field(default_factory=dict)
    health: str | None = None
    seed: str | None = None
    user: str | None = None
    cap_add: list[str] | None = None

    @field_validator("cap_add")
    @classmethod
    def _caps(cls, values: list[str] | None) -> list[str] | None:
        for cap in values or []:
            if not re.fullmatch(r"[A-Z][A-Z0-9_]*", cap):
                raise ValueError(f"invalid capability {cap!r}: use a plain CAP name such as CHOWN or SETUID")
        return values


class StackPython(BaseModel):
    model_config = ConfigDict(extra="forbid")

    requirements: list[str] = Field(default_factory=list)
    extra_path: list[str] = Field(default_factory=list)

    @field_validator("requirements")
    @classmethod
    def _requirements(cls, values: list[str]) -> list[str]:
        for req in values:
            if not REQUIREMENT_PATTERN.fullmatch(req):
                raise ValueError(f"invalid requirement {req!r}: use name, extras and version specifiers only")
        return values


class StackEgressDestination(BaseModel):
    model_config = ConfigDict(extra="forbid")

    host: str
    profile: str = "full_dlp"


class StackManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: int
    packages: list[str] = Field(default_factory=list)
    python: StackPython = Field(default_factory=StackPython)
    services: dict[str, StackService] = Field(default_factory=dict)
    env: dict[str, str] = Field(default_factory=dict)
    egress: list[StackEgressDestination] = Field(default_factory=list)
    check: list[str] = Field(default_factory=list)

    @field_validator("version")
    @classmethod
    def _supported_version(cls, value: int) -> int:
        if value != SUPPORTED_VERSION:
            raise ValueError(f"unsupported manifest version {value}: expected {SUPPORTED_VERSION}")
        return value

    @field_validator("packages")
    @classmethod
    def _package_names(cls, values: list[str]) -> list[str]:
        for name in values:
            if not PACKAGE_PATTERN.fullmatch(name):
                raise ValueError(f"invalid package name {name!r}: use a plain dnf package name")
        return values

    @field_validator("egress")
    @classmethod
    def _egress_hosts(cls, values: list[StackEgressDestination]) -> list[StackEgressDestination]:
        for dest in values:
            if not EGRESS_HOST_PATTERN.fullmatch(dest.host):
                raise ValueError(f"invalid egress host {dest.host!r}: use an exact hostname")
        return values

    @field_validator("services")
    @classmethod
    def _service_name(cls, services: dict[str, StackService]) -> dict[str, StackService]:
        for name in services:
            if not name.replace("-", "").isalnum() or not name.islower() or name.startswith("-") or len(name) > 39:
                raise ValueError(f"invalid service name {name!r}: use lowercase letters, digits and single dashes")
        return services


@dataclass
class LoadedStack:
    """One manifest, with the clone it came from."""

    repo: str
    repo_path: Path
    manifest: StackManifest


@dataclass
class RenderedStack:
    """The parts of a set of manifests that render into the sandbox compose.

    ``services`` join the sandbox network like the MCP sidecars (and get the
    same egress guarding when the instance has the egress-proxy feature);
    ``seed_services`` attach to their service's network namespace to seed it
    after it becomes healthy; ``env`` is exported to the ai-assist container;
    ``packages`` and ``requirements`` request an image layer built at start
    time; ``egress_requests`` maps each requested destination host to its
    profile (``None`` when manifests disagree); ``state`` is the
    machine-readable record written to ``sandbox/.ai-assist/stack.json``.
    """

    services: dict = field(default_factory=dict)
    seed_services: dict = field(default_factory=dict)
    env: dict = field(default_factory=dict)
    packages: list = field(default_factory=list)
    requirements: list = field(default_factory=list)
    egress_requests: dict = field(default_factory=dict)
    state: dict = field(default_factory=dict)


def parse_manifest(path: Path) -> StackManifest:
    """Parse one manifest file, failing loudly with its path."""
    try:
        data = yaml.safe_load(path.read_text())
    except yaml.YAMLError as exc:
        raise SystemExit(f"Sandbox cannot start: invalid stack manifest {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise SystemExit(f"Sandbox cannot start: invalid stack manifest {path}: expected a mapping")
    try:
        return StackManifest.model_validate(data)
    except Exception as exc:
        raise SystemExit(f"Sandbox cannot start: invalid stack manifest {path}: {exc}") from exc


def load_stacks(workspace: Path) -> list[LoadedStack]:
    """Return every stack manifest of the clones under the sandbox workspace.

    ``workspace`` is the host path of the container's /workspace (the agent's
    HOME): a clone lives at ``<workspace>/workspace/<org>/<repo>` — the
    container's ``/workspace/workspace/<org>/<repo>``. Manifests elsewhere are
    ignored so an arbitrary file dropped in the workspace cannot inject a
    stack.
    """
    stacks: list[LoadedStack] = []
    for pattern in MANIFEST_GLOBS:
        for path in sorted(workspace.glob(pattern)):
            repo = path.parent.parent
            stacks.append(LoadedStack(repo=repo.name, repo_path=repo, manifest=parse_manifest(path)))
    return stacks
