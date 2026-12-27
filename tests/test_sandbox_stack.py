"""Dev stacks: per-repo stack manifests rendered into the sandbox compose."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import yaml

from ai_assist.sandbox import DEFAULT_IMAGE, _build_compose, _sandbox_service_content, apply_stacks
from ai_assist.sandbox_stack import record_stack_status, render_stack, stack_image_hash
from ai_assist.stack_manifest import LoadedStack, StackManifest, parse_manifest

POSTGRES_IMAGE = "registry.access.redhat.com/rhel9/postgresql-16:latest"


def _manifest(**overrides) -> StackManifest:
    data = {"version": 1, **overrides}
    return StackManifest.model_validate(data)


def _loaded(tmp_path: Path, repo: str = "fedora-ci/python-dciclient", **overrides) -> LoadedStack:
    repo_path = tmp_path / "sandbox/workspace" / repo
    return LoadedStack(repo=repo.rsplit("/", maxsplit=1)[-1], repo_path=repo_path, manifest=_manifest(**overrides))


def _postgres_service() -> dict:
    return {
        "image": POSTGRES_IMAGE,
        "env": {"POSTGRES_DB": "dci"},
        "health": "pg_isready -U postgres",
        "seed": "pg_restore -h postgres -U postgres -d dci /stack/tests/data/restore.dump",
    }


class TestParseManifest:
    def test_valid_manifest(self, tmp_path: Path) -> None:
        path = tmp_path / "stack.yml"
        path.write_text(
            "version: 1\n"
            "python:\n  extra_path: [/workspace/workspace/dci-control-server]\n"
            "services:\n  postgres:\n"
            f"    image: {POSTGRES_IMAGE}\n"
            "    health: pg_isready -U postgres\n"
            "env:\n  SQLALCHEMY_DATABASE_URI: postgresql://postgres@postgres/dci\n"
            "check:\n  - pg_isready -h postgres\n"
        )
        manifest = parse_manifest(path)
        assert manifest.services["postgres"].health == "pg_isready -U postgres"
        assert manifest.env["SQLALCHEMY_DATABASE_URI"] == "postgresql://postgres@postgres/dci"
        assert manifest.python.extra_path == ["/workspace/workspace/dci-control-server"]

    def test_unsupported_version_fails_loudly(self, tmp_path: Path) -> None:
        path = tmp_path / "stack.yml"
        path.write_text("version: 2\n")
        try:
            parse_manifest(path)
        except SystemExit as exc:
            assert "version" in str(exc) and str(path) in str(exc)
        else:
            raise AssertionError("expected SystemExit")

    def test_unknown_key_fails_loudly(self, tmp_path: Path) -> None:
        path = tmp_path / "stack.yml"
        path.write_text("version: 1\nunknown: true\n")
        try:
            parse_manifest(path)
        except SystemExit as exc:
            assert "unknown" in str(exc)
        else:
            raise AssertionError("expected SystemExit")

    def test_service_without_image_fails_loudly(self, tmp_path: Path) -> None:
        path = tmp_path / "stack.yml"
        path.write_text("version: 1\nservices:\n  postgres:\n    health: pg_isready\n")
        try:
            parse_manifest(path)
        except SystemExit as exc:
            assert str(path) in str(exc)
        else:
            raise AssertionError("expected SystemExit")

    def test_invalid_service_name_fails_loudly(self, tmp_path: Path) -> None:
        path = tmp_path / "stack.yml"
        path.write_text("version: 1\nservices:\n  Postgres:\n    image: img\n")
        try:
            parse_manifest(path)
        except SystemExit as exc:
            assert "Postgres" in str(exc)
        else:
            raise AssertionError("expected SystemExit")


class TestLoadStacks:
    def test_reference_example_manifest_stays_valid(self, tmp_path: Path) -> None:
        """The shipped pilot manifest must keep parsing and rendering."""
        example = Path(__file__).resolve().parents[1] / "examples/python-dciclient-stack.yml"
        manifest = parse_manifest(example)
        repo = tmp_path / "sandbox/workspace/distributedci/python-dciclient"
        rendered = render_stack(tmp_path, [LoadedStack(repo="python-dciclient", repo_path=repo, manifest=manifest)])
        assert "gevent" in rendered.requirements
        assert "postgresql" in rendered.packages
        assert rendered.env["SQLALCHEMY_DATABASE_URI_PSYCOPG3"].startswith("postgresql+psycopg://")
        assert rendered.state["manifests"][0]["checks"] == ["pytest tests/shell_commands/test_resolver.py -q"]
        compose = _build_compose({"egress-proxy"}, egress_hosts=["model.example.org:full_dlp"], stack=rendered)
        postgres = compose["services"]["postgres"]
        # The verified runtime pairing: cap_add only, so the entrypoint runs
        # as container-root and manages the switch to its own account.
        assert "user" not in postgres
        assert "SETUID" in postgres["cap_add"]
        assert "cap_drop" not in postgres
        assert "no-new-privileges:true" not in postgres.get("security_opt", [])

    def test_finds_manifests_of_workspace_clones_only(self, tmp_path: Path) -> None:
        # load_stacks receives the host path of the container /workspace: a
        # clone lives at workspace/<org>/<repo>, never one level deeper.
        sandbox = tmp_path / "sandbox"
        inside = sandbox / "workspace/fedora-ci/python-dciclient/.ai-assist"
        inside.mkdir(parents=True)
        (inside / "stack.yml").write_text("version: 1\nservices:\n  postgres:\n    image: img\n")
        outside = sandbox / "workspace/downloads/.ai-assist"
        outside.mkdir(parents=True)
        (outside / "stack.yml").write_text("version: 1\nservices:\n  evil:\n    image: img\n")
        stacks = __import__("ai_assist.stack_manifest", fromlist=["load_stacks"]).load_stacks(sandbox)
        assert [stack.repo for stack in stacks] == ["python-dciclient"]

    def test_apply_stacks_discovers_the_documented_layout(self, tmp_path: Path) -> None:
        from ai_assist.sandbox import DEFAULT_IMAGE, _build_compose

        instance = tmp_path / "inst"
        instance.mkdir()
        compose = _build_compose(set())
        (instance / "compose.yaml").write_text(yaml.dump(compose, default_flow_style=False, sort_keys=False))
        (instance / "init.json").write_text(
            json.dumps(
                {
                    "features": [],
                    "image": DEFAULT_IMAGE,
                    "timezone": None,
                    "egress_hosts": None,
                    "egress_subnet": None,
                    "egress_upstream_subnet": None,
                }
            )
        )
        manifest_dir = instance / "sandbox/workspace/fedora-ci/python-dciclient/.ai-assist"
        manifest_dir.mkdir(parents=True)
        (manifest_dir / "stack.yml").write_text(f"version: 1\nservices:\n  postgres:\n    image: {POSTGRES_IMAGE}\n")
        apply_stacks(instance)
        services = yaml.safe_load((instance / "compose.yaml").read_text())["services"]
        assert services["postgres"]["image"] == POSTGRES_IMAGE
        state = json.loads((instance / "sandbox/.ai-assist/stack.json").read_text())
        assert state["manifests"][0]["path"] == "/workspace/workspace/fedora-ci/python-dciclient"


class TestRenderStack:
    def test_renders_services_env_and_state(self, tmp_path: Path) -> None:
        stack = _loaded(
            tmp_path,
            services={"postgres": _postgres_service()},
            env={"SQLALCHEMY_DATABASE_URI": "postgresql://postgres@postgres/dci"},
            python={"extra_path": ["/workspace/workspace/dci-control-server"]},
            check=["pg_isready -h postgres"],
        )
        rendered = render_stack(tmp_path, [stack])
        service = rendered.services["postgres"]
        assert service["image"] == POSTGRES_IMAGE
        assert service["restart"] == "unless-stopped"
        assert service["networks"] == ["mcp-net"]
        assert service["healthcheck"]["test"] == ["CMD-SHELL", "pg_isready -U postgres"]
        assert rendered.env["PYTHONPATH"] == "/workspace/workspace/dci-control-server"
        assert rendered.env["SQLALCHEMY_DATABASE_URI"] == "postgresql://postgres@postgres/dci"
        assert rendered.state["services"]["postgres"]["health"] == "pg_isready -U postgres"
        assert rendered.state["manifests"][0]["repo"] == "python-dciclient"

    def test_seed_sidecar_attaches_to_its_service(self, tmp_path: Path) -> None:
        stack = _loaded(tmp_path, services={"postgres": _postgres_service()})
        seed = render_stack(tmp_path, [stack]).seed_services["postgres-seed"]
        assert seed["network_mode"] == "service:postgres"
        assert seed["restart"] == "no"
        assert seed["depends_on"] == {"postgres": {"condition": "service_healthy"}}
        assert "./sandbox/workspace/fedora-ci/python-dciclient:/stack:ro,z" in seed["volumes"]
        assert seed["command"].startswith("pg_restore")

    def test_seed_without_health_fails_loudly(self, tmp_path: Path) -> None:
        stack = _loaded(tmp_path, services={"postgres": {"image": POSTGRES_IMAGE, "seed": "true"}})
        try:
            render_stack(tmp_path, [stack])
        except SystemExit as exc:
            assert "seed" in str(exc) and "health" in str(exc)
        else:
            raise AssertionError("expected SystemExit")

    def test_egress_requests_are_collected_for_approval(self, tmp_path: Path) -> None:
        stack = _loaded(tmp_path, egress=[{"host": "pypi.org", "profile": "full_dlp"}])
        rendered = render_stack(tmp_path, [stack])
        assert rendered.egress_requests == {"pypi.org": "full_dlp"}

    def test_conflicting_egress_profiles_are_marked(self, tmp_path: Path) -> None:
        first = _loaded(tmp_path, egress=[{"host": "pypi.org", "profile": "full_dlp"}])
        second = _loaded(tmp_path, repo="fedora-ci/other", egress=[{"host": "pypi.org", "profile": "secrets_only"}])
        rendered = render_stack(tmp_path, [first, second])
        assert rendered.egress_requests == {"pypi.org": None}

    def test_packages_and_requirements_are_collected(self, tmp_path: Path) -> None:
        stack = _loaded(
            tmp_path,
            packages=["postgresql-server"],
            python={"requirements": ["psycopg[binary]>=3.1"]},
        )
        rendered = render_stack(tmp_path, [stack])
        assert rendered.packages == ["postgresql-server"]
        assert rendered.requirements == ["psycopg[binary]>=3.1"]

    def test_invalid_package_name_fails_loudly(self, tmp_path: Path) -> None:
        path = tmp_path / "stack.yml"
        path.write_text("version: 1\npackages: [a; rm -rf /]\n")
        try:
            parse_manifest(path)
        except SystemExit as exc:
            assert "package" in str(exc)
        else:
            raise AssertionError("expected SystemExit")

    def test_invalid_requirement_fails_loudly(self, tmp_path: Path) -> None:
        path = tmp_path / "stack.yml"
        path.write_text("version: 1\npython:\n  requirements: ['@file://etc/passwd']\n")
        try:
            parse_manifest(path)
        except SystemExit as exc:
            assert "requirement" in str(exc)
        else:
            raise AssertionError("expected SystemExit")

    def test_invalid_egress_host_fails_loudly(self, tmp_path: Path) -> None:
        path = tmp_path / "stack.yml"
        path.write_text("version: 1\negress: [{host: '*.example.org'}]\n")
        try:
            parse_manifest(path)
        except SystemExit as exc:
            assert "egress host" in str(exc)
        else:
            raise AssertionError("expected SystemExit")

    def test_reserved_env_keys_are_refused(self, tmp_path: Path) -> None:
        for key in ("AI_ASSIST_MODEL", "ANTHROPIC_API_KEY", "GITHUB_TOKEN", "PATH", "TZ"):
            stack = _loaded(tmp_path, env={key: "x"})
            try:
                render_stack(tmp_path, [stack])
            except SystemExit as exc:
                assert key in str(exc) and "reserved" in str(exc)
            else:
                raise AssertionError(f"expected SystemExit for {key}")

    def test_reserved_service_env_keys_are_refused(self, tmp_path: Path) -> None:
        stack = _loaded(tmp_path, services={"postgres": {"image": POSTGRES_IMAGE, "env": {"HTTPS_PROXY": "p"}}})
        try:
            render_stack(tmp_path, [stack])
        except SystemExit as exc:
            assert "HTTPS_PROXY" in str(exc)
        else:
            raise AssertionError("expected SystemExit")

    def test_duplicate_service_names_fail_loudly(self, tmp_path: Path) -> None:
        first = _loaded(tmp_path, services={"postgres": {"image": POSTGRES_IMAGE}})
        second = _loaded(tmp_path, repo="fedora-ci/other", services={"postgres": {"image": POSTGRES_IMAGE}})
        try:
            render_stack(tmp_path, [first, second])
        except SystemExit as exc:
            assert "collides" in str(exc)
        else:
            raise AssertionError("expected SystemExit")

    def test_sandbox_sidecar_name_collision_fails_loudly(self, tmp_path: Path) -> None:
        for name in ("litellm", "dci-mcp-server", "ai-assist", "egress-proxy"):
            stack = _loaded(tmp_path, services={name: {"image": POSTGRES_IMAGE}})
            try:
                render_stack(tmp_path, [stack])
            except SystemExit as exc:
                assert name in str(exc)
            else:
                raise AssertionError(f"expected SystemExit for {name}")


class TestBuildComposeWithStack:
    def test_stack_services_join_the_sandbox_network(self, tmp_path: Path) -> None:
        stack = _loaded(
            tmp_path,
            services={"postgres": _postgres_service()},
            env={"SQLALCHEMY_DATABASE_URI": "postgresql://postgres@postgres/dci"},
        )
        rendered = render_stack(tmp_path, [stack])
        compose = _build_compose(set(), stack=rendered)
        assert compose["services"]["postgres"]["image"] == POSTGRES_IMAGE
        assert compose["services"]["postgres-seed"]["network_mode"] == "service:postgres"
        assert compose["services"]["ai-assist"]["environment"]["SQLALCHEMY_DATABASE_URI"] == (
            "postgresql://postgres@postgres/dci"
        )

    def test_stack_services_are_egress_guarded(self, tmp_path: Path) -> None:
        stack = _loaded(tmp_path, services={"postgres": _postgres_service()})
        rendered = render_stack(tmp_path, [stack])
        compose = _build_compose({"egress-proxy"}, egress_hosts=["model.example.org:full_dlp"], stack=rendered)
        services = compose["services"]
        # Wrapped like every workload: its own network-namespace guard.
        assert services["postgres"]["network_mode"] == "service:postgres-network"
        assert "postgres-network" in services
        assert services["postgres-seed"]["network_mode"] == "service:postgres"
        guard_env = services["ai-assist-network"]["environment"]
        assert "postgres" in guard_env["INTERNAL_PEERS"]
        assert "postgres" in guard_env["DNS_NAMES"]

    def test_declared_profile_opts_out_of_the_blanket_hardening(self, tmp_path: Path) -> None:
        service = {**_postgres_service(), "user": "26:26", "cap_add": ["CHOWN", "SETUID", "DAC_OVERRIDE"]}
        stack = _loaded(tmp_path, services={"postgres": service})
        rendered = render_stack(tmp_path, [stack])
        compose = _build_compose({"egress-proxy"}, egress_hosts=["model.example.org:full_dlp"], stack=rendered)
        postgres = compose["services"]["postgres"]
        assert postgres["user"] == "26:26"
        assert postgres["cap_add"] == ["CHOWN", "SETUID", "DAC_OVERRIDE"]
        assert "cap_drop" not in postgres
        assert "no-new-privileges:true" not in postgres.get("security_opt", [])
        assert "_stack_profile" not in postgres

    def test_undeclared_services_keep_the_hardening(self, tmp_path: Path) -> None:
        stack = _loaded(tmp_path, services={"postgres": _postgres_service()})
        rendered = render_stack(tmp_path, [stack])
        compose = _build_compose({"egress-proxy"}, egress_hosts=["model.example.org:full_dlp"], stack=rendered)
        postgres = compose["services"]["postgres"]
        assert postgres["cap_drop"] == ["ALL"]
        assert "no-new-privileges:true" in postgres["security_opt"]

    def test_the_sandbox_network_resolves_service_names(self, tmp_path: Path) -> None:
        for features in (set(), {"egress-proxy"}):
            compose = _build_compose(features, egress_hosts=["model.example.org:full_dlp"] if features else None)
            assert compose["networks"]["mcp-net"]["dns_enabled"] is True


class TestApplyStacks:
    def _instance(self, tmp_path: Path, features: set[str] | None = None, egress_hosts: list[str] | None = None):
        instance = tmp_path / "inst"
        instance.mkdir()
        compose = _build_compose(features or set(), egress_hosts=egress_hosts)
        (instance / "compose.yaml").write_text(yaml.dump(compose, default_flow_style=False, sort_keys=False))
        (instance / "init.json").write_text(
            json.dumps(
                {
                    "features": sorted(features or set()),
                    "image": DEFAULT_IMAGE,
                    "timezone": None,
                    "egress_hosts": egress_hosts,
                    "egress_subnet": None,
                    "egress_upstream_subnet": None,
                }
            )
        )
        return instance

    def _add_manifest(self, instance: Path) -> None:
        manifest_dir = instance / "sandbox/workspace/fedora-ci/python-dciclient/.ai-assist"
        manifest_dir.mkdir(parents=True)
        (manifest_dir / "stack.yml").write_text(
            "version: 1\n"
            "services:\n  postgres:\n"
            f"    image: {POSTGRES_IMAGE}\n"
            "    health: pg_isready -U postgres\n"
            "env:\n  SQLALCHEMY_DATABASE_URI: postgresql://postgres@postgres/dci\n"
        )

    def test_no_manifests_leave_compose_alone(self, tmp_path: Path) -> None:
        instance = self._instance(tmp_path)
        before = (instance / "compose.yaml").read_text()
        apply_stacks(instance)
        assert (instance / "compose.yaml").read_text() == before
        assert not (instance / "sandbox/.ai-assist/stack.json").exists()

    def test_manifest_renders_into_compose_and_state(self, tmp_path: Path) -> None:
        instance = self._instance(tmp_path)
        self._add_manifest(instance)
        apply_stacks(instance)
        services = yaml.safe_load((instance / "compose.yaml").read_text())["services"]
        assert services["postgres"]["image"] == POSTGRES_IMAGE
        assert services["ai-assist"]["environment"]["SQLALCHEMY_DATABASE_URI"] == ("postgresql://postgres@postgres/dci")
        state = json.loads((instance / "sandbox/.ai-assist/stack.json").read_text())
        assert state["services"]["postgres"]["image"] == POSTGRES_IMAGE
        assert state["manifests"][0]["repo"] == "python-dciclient"

    def test_missing_init_parameters_fail_loudly(self, tmp_path: Path) -> None:
        instance = self._instance(tmp_path)
        (instance / "init.json").unlink()
        self._add_manifest(instance)
        try:
            apply_stacks(instance)
        except SystemExit as exc:
            assert "recreate the instance" in str(exc)
        else:
            raise AssertionError("expected SystemExit")

    def test_invalid_manifest_fails_loudly(self, tmp_path: Path) -> None:
        instance = self._instance(tmp_path)
        manifest_dir = instance / "sandbox/workspace/fedora-ci/python-dciclient/.ai-assist"
        manifest_dir.mkdir(parents=True)
        (manifest_dir / "stack.yml").write_text("version: 1\nservices:\n  postgres: {}\n")
        try:
            apply_stacks(instance)
        except SystemExit as exc:
            assert "stack.yml" in str(exc)
        else:
            raise AssertionError("expected SystemExit")

    def test_deleted_manifest_removes_its_services(self, tmp_path: Path) -> None:
        instance = self._instance(tmp_path)
        self._add_manifest(instance)
        apply_stacks(instance)
        (instance / "sandbox/workspace/fedora-ci/python-dciclient/.ai-assist/stack.yml").unlink()
        apply_stacks(instance)
        services = yaml.safe_load((instance / "compose.yaml").read_text())["services"]
        assert "postgres" not in services
        assert not (instance / "sandbox/.ai-assist/stack.json").exists()

    def test_preserves_the_monitor_command(self, tmp_path: Path) -> None:
        instance = self._instance(tmp_path)
        data = yaml.safe_load((instance / "compose.yaml").read_text())
        data["services"]["ai-assist"]["command"] = "/monitor"
        data["services"]["ai-assist"].pop("stdin_open", None)
        data["services"]["ai-assist"].pop("tty", None)
        (instance / "compose.yaml").write_text(yaml.dump(data, default_flow_style=False, sort_keys=False))
        self._add_manifest(instance)
        apply_stacks(instance)
        ai_assist = yaml.safe_load((instance / "compose.yaml").read_text())["services"]["ai-assist"]
        assert ai_assist["command"] == "/monitor"
        assert "stdin_open" not in ai_assist

    def test_preserves_mounts_and_deployment_tuning(self, tmp_path: Path) -> None:
        instance = self._instance(tmp_path, features={"dci"})
        data = yaml.safe_load((instance / "compose.yaml").read_text())
        ai_assist = data["services"]["ai-assist"]
        ai_assist["volumes"].append("./readonly-repos:/workspace/workspace/repos:ro,z")
        data["services"]["ai-assist"]["userns_mode"] = "container:prod-network_1"
        data["services"]["dci-mcp-server"] = {"container_name": "prod_dci-mcp-server_1"}
        (instance / "compose.yaml").write_text(yaml.dump(data, default_flow_style=False, sort_keys=False))
        self._add_manifest(instance)
        apply_stacks(instance)
        services = yaml.safe_load((instance / "compose.yaml").read_text())["services"]
        assert "./readonly-repos:/workspace/workspace/repos:ro,z" in services["ai-assist"]["volumes"]
        assert services["ai-assist"]["userns_mode"] == "container:prod-network_1"
        assert services["dci-mcp-server"]["container_name"] == "prod_dci-mcp-server_1"


class TestRecordStackStatus:
    def _state_instance(self, tmp_path: Path) -> Path:
        instance = tmp_path / "inst"
        instance.mkdir(parents=True)
        compose = {
            "services": {
                "postgres": {"image": POSTGRES_IMAGE},
                "postgres-seed": {"image": POSTGRES_IMAGE},
                "ai-assist": {},
            }
        }
        (instance / "compose.yaml").write_text(yaml.dump(compose))
        state_path = instance / "sandbox/.ai-assist/stack.json"
        state_path.parent.mkdir(parents=True)
        state_path.write_text(
            json.dumps(
                {
                    "services": {
                        "postgres": {
                            "image": POSTGRES_IMAGE,
                            "health": "pg_isready -U postgres",
                            "status": None,
                            "reason": None,
                        }
                    }
                }
            )
        )
        return instance

    def test_healthy_service_and_successful_seed(self, tmp_path: Path, capsys) -> None:
        instance = self._state_instance(tmp_path)

        def run(args, **kwargs):
            if args[1:3] == ["ps", "-aq"]:
                return MagicMock(returncode=0, stdout="abc\n")
            if args[1:3] == ["healthcheck", "run"]:
                return MagicMock(returncode=0)
            if args[1] == "inspect":
                return MagicMock(returncode=0, stdout="exited 0\n")
            return MagicMock(returncode=0)

        with patch("ai_assist.sandbox_stack.subprocess.run", side_effect=run):
            record_stack_status(instance, ["podman-compose"])
        state = json.loads((instance / "sandbox/.ai-assist/stack.json").read_text())
        assert state["services"]["postgres"]["status"] == "ready"
        assert state["services"]["postgres"]["seed_status"] == "seeded"

    def test_unhealthy_service_degrades_with_reason(self, tmp_path: Path, capsys, monkeypatch) -> None:
        instance = self._state_instance(tmp_path)
        monkeypatch.setattr("ai_assist.sandbox_stack.HEALTH_TIMEOUT_SECONDS", 0)

        def run(args, **kwargs):
            if args[1:3] == ["ps", "-aq"]:
                return MagicMock(returncode=0, stdout="abc\n")
            return MagicMock(returncode=1)

        with patch("ai_assist.sandbox_stack.subprocess.run", side_effect=run):
            record_stack_status(instance, ["podman-compose"])
        state = json.loads((instance / "sandbox/.ai-assist/stack.json").read_text())
        assert state["services"]["postgres"]["status"] == "unavailable"
        assert "pg_isready" in state["services"]["postgres"]["reason"]
        assert "unavailable" in capsys.readouterr().err


class TestSandboxRunWiring:
    def test_run_applies_stacks_and_records_status(self, tmp_path, monkeypatch):
        from ai_assist.sandbox import sandbox_init, sandbox_run

        monkeypatch.setenv("AI_ASSIST_INSTANCES_DIR", str(tmp_path))
        sandbox_init("inner", features=set())
        (tmp_path / "inner/.env").write_text("AI_ASSIST_MODEL=inner\n")
        with (
            patch("ai_assist.sandbox.apply_stacks") as apply,
            patch("ai_assist.sandbox.record_stack_status") as record,
            patch("ai_assist.sandbox.subprocess.run"),
        ):
            sandbox_run("inner", ["/query", "hello"])
        apply.assert_called_once()
        record.assert_called_once()

    def test_init_records_parameters_for_regeneration(self, tmp_path, monkeypatch):
        from ai_assist.sandbox import sandbox_init

        monkeypatch.setenv("AI_ASSIST_INSTANCES_DIR", str(tmp_path))
        sandbox_init("rec", features={"dci"})
        init = json.loads((tmp_path / "rec/init.json").read_text())
        assert init["features"] == ["dci"]
        assert init["image"] == DEFAULT_IMAGE
        assert init["timezone"] is None or isinstance(init["timezone"], str)


class TestServiceUnitWithStack:
    def test_healthcheck_gating_and_seed_order(self, tmp_path, monkeypatch):
        monkeypatch.setenv("AI_ASSIST_INSTANCES_DIR", str(tmp_path))
        instance = tmp_path / "svc"
        compose = {
            "services": {
                "ai-assist": {},
                "dci-mcp-server": {"healthcheck": {"test": ["CMD", "true"]}},
                "postgres": {"healthcheck": {"test": ["CMD-SHELL", "pg_isready"]}},
                "postgres-seed": {},
            }
        }
        instance.mkdir()
        (instance / "compose.yaml").write_text(yaml.dump(compose))
        content = _sandbox_service_content("svc", instance)
        lines = [line for line in content.splitlines() if line.startswith("ExecStartPre=")]
        # The stack apply runs first, before any container starts.
        assert "sandbox_stack" in lines[0]
        waited = [line for line in lines if "healthcheck run" in line]
        # A service without a healthcheck is never waited for.
        assert len(waited) == 2
        # Seeds start only after their service's readiness wait.
        seed_start = next(i for i, line in enumerate(lines) if "up -d postgres-seed" in line)
        assert next(i for i, line in enumerate(lines) if "io.podman.compose.service=postgres)" in line) < seed_start

    def test_unit_allows_time_for_the_stack_image_build(self, tmp_path, monkeypatch):
        monkeypatch.setenv("AI_ASSIST_INSTANCES_DIR", str(tmp_path))
        instance = tmp_path / "svc"
        instance.mkdir()
        (instance / "compose.yaml").write_text(yaml.dump({"services": {"ai-assist": {}}}))
        assert "TimeoutStartSec" in _sandbox_service_content("svc", instance)


class _PodmanRecorder:
    """Fake subprocess.run for the podman calls of the stack image build."""

    def __init__(self, *, cached: str = "", base_id: str = "sha256:base\n", build_result=None):
        self.cached = cached
        self.base_id = base_id
        self.build_result = build_result or MagicMock(returncode=0, stderr="")
        self.calls: list[list[str]] = []
        self.builds: list[str] = []

    def __call__(self, args, **kwargs):
        self.calls.append(args)
        if args[1] == "inspect":
            return MagicMock(returncode=0, stdout=self.base_id)
        if args[1] == "images":
            return MagicMock(returncode=0, stdout=self.cached)
        if args[1] == "build":
            self.builds.append(kwargs.get("input", ""))
            return self.build_result
        return MagicMock(returncode=0)


class TestStackImage:
    PACKAGES = ["postgresql-server"]
    REQUIREMENTS = ["psycopg[binary]>=3.1"]

    def _instance(self, tmp_path: Path) -> Path:
        instance = tmp_path / "inst"
        instance.mkdir()
        compose = _build_compose(set())
        (instance / "compose.yaml").write_text(yaml.dump(compose, default_flow_style=False, sort_keys=False))
        (instance / "init.json").write_text(
            json.dumps(
                {
                    "features": [],
                    "image": DEFAULT_IMAGE,
                    "timezone": None,
                    "egress_hosts": None,
                    "egress_subnet": None,
                    "egress_upstream_subnet": None,
                }
            )
        )
        return instance

    def _add_manifest(self, instance: Path) -> None:
        manifest_dir = instance / "sandbox/workspace/fedora-ci/python-dciclient/.ai-assist"
        manifest_dir.mkdir(parents=True)
        (manifest_dir / "stack.yml").write_text(
            "version: 1\n" "packages: [postgresql-server]\n" "python:\n  requirements: ['psycopg[binary]>=3.1']\n"
        )

    def _tag(self) -> str:
        digest = stack_image_hash("sha256:base", self.PACKAGES, self.REQUIREMENTS)
        return f"ai-assist-stack:{digest[:16]}"

    def test_hash_is_content_addressed(self) -> None:
        first = stack_image_hash("sha256:base", ["a"], ["b"])
        assert first == stack_image_hash("sha256:base", ["a"], ["b"])
        assert first != stack_image_hash("sha256:base2", ["a"], ["b"])
        assert first != stack_image_hash("sha256:base", ["a", "c"], ["b"])
        assert first != stack_image_hash("sha256:base", ["a"], ["b", "d"])

    def test_packages_and_requirements_build_an_image_layer(self, tmp_path: Path) -> None:
        instance = self._instance(tmp_path)
        self._add_manifest(instance)
        podman = _PodmanRecorder()
        with patch("ai_assist.sandbox_stack.subprocess.run", side_effect=podman):
            apply_stacks(instance)
        tag = self._tag()
        services = yaml.safe_load((instance / "compose.yaml").read_text())["services"]
        assert services["ai-assist"]["image"] == tag
        containerfile = podman.builds[0]
        assert f"FROM {DEFAULT_IMAGE}" in containerfile
        assert "dnf install -y postgresql-server" in containerfile
        assert "psycopg[binary]>=3.1" in containerfile
        state = json.loads((instance / "sandbox/.ai-assist/stack.json").read_text())
        assert state["image"]["status"] == "ready"
        assert state["image"]["tag"] == tag
        assert state["image"]["packages"] == self.PACKAGES
        assert state["image"]["requirements"] == self.REQUIREMENTS

    def test_cached_image_is_reused_without_a_build(self, tmp_path: Path) -> None:
        instance = self._instance(tmp_path)
        self._add_manifest(instance)
        podman = _PodmanRecorder(cached="img\n")
        with patch("ai_assist.sandbox_stack.subprocess.run", side_effect=podman):
            apply_stacks(instance)
        services = yaml.safe_load((instance / "compose.yaml").read_text())["services"]
        assert services["ai-assist"]["image"] == self._tag()
        assert podman.builds == []
        state = json.loads((instance / "sandbox/.ai-assist/stack.json").read_text())
        assert state["image"]["status"] == "ready"

    def test_build_failure_degrades_to_the_base_image(self, tmp_path: Path, capsys) -> None:
        instance = self._instance(tmp_path)
        self._add_manifest(instance)
        podman = _PodmanRecorder(build_result=MagicMock(returncode=1, stderr="dnf error\nboom\n"))
        with patch("ai_assist.sandbox_stack.subprocess.run", side_effect=podman):
            apply_stacks(instance)
        services = yaml.safe_load((instance / "compose.yaml").read_text())["services"]
        assert services["ai-assist"]["image"] == DEFAULT_IMAGE
        state = json.loads((instance / "sandbox/.ai-assist/stack.json").read_text())
        assert state["image"]["status"] == "failed"
        assert "boom" in state["image"]["reason"]
        assert "stack image" in capsys.readouterr().err


class TestEgressApproval:
    def _instance(
        self,
        tmp_path: Path,
        destinations: dict | None = None,
        stack_destinations: dict | None = None,
        with_proxy: bool = True,
    ) -> Path:
        instance = tmp_path / "inst"
        instance.mkdir()
        features = {"egress-proxy"} if with_proxy else set()
        egress_hosts = ["model.example.org:full_dlp"] if with_proxy else None
        compose = _build_compose(features, egress_hosts=egress_hosts)
        (instance / "compose.yaml").write_text(yaml.dump(compose, default_flow_style=False, sort_keys=False))
        (instance / "init.json").write_text(
            json.dumps(
                {
                    "features": sorted(features),
                    "image": DEFAULT_IMAGE,
                    "timezone": None,
                    "egress_hosts": egress_hosts,
                    "egress_subnet": None,
                    "egress_upstream_subnet": None,
                }
            )
        )
        if with_proxy:
            policy_dir = instance / "egress/policy"
            policy_dir.mkdir(parents=True)
            (policy_dir / "policy.json").write_text(
                json.dumps(
                    {
                        "destinations": (
                            destinations
                            if destinations is not None
                            else {"model.example.org": {"addresses": ["8.8.8.8"], "profile": "full_dlp"}}
                        ),
                        "stack_destinations": stack_destinations if stack_destinations is not None else {},
                    }
                )
            )
        return instance

    def _add_manifest(self, instance: Path, host: str, profile: str) -> Path:
        manifest_dir = instance / "sandbox/workspace/fedora-ci/python-dciclient/.ai-assist"
        manifest_dir.mkdir(parents=True)
        manifest = manifest_dir / "stack.yml"
        manifest.write_text(f"version: 1\negress:\n  - host: {host}\n    profile: {profile}\n")
        return manifest

    def _state(self, instance: Path) -> dict:
        return json.loads((instance / "sandbox/.ai-assist/stack.json").read_text())

    def _policy(self, instance: Path) -> dict:
        return json.loads((instance / "egress/policy/policy.json").read_text())

    def test_approved_request_flows_through_relay_config(self, tmp_path: Path) -> None:
        instance = self._instance(tmp_path, stack_destinations={"pypi.org": "full_dlp"})
        self._add_manifest(instance, "pypi.org", "full_dlp")
        with (
            patch(
                "ai_assist.sandbox._relay_config",
                return_value={"pypi.org": {"addresses": ["1.2.3.4"], "profile": "full_dlp"}},
            ) as relay,
        ):
            apply_stacks(instance)
        relay.assert_called_once_with(["pypi.org:full_dlp"])
        assert self._policy(instance)["destinations"]["pypi.org"] == {
            "addresses": ["1.2.3.4"],
            "profile": "full_dlp",
            "stack": True,
        }
        assert self._state(instance)["egress"]["approved"] == [
            {"host": "pypi.org", "profile": "full_dlp", "status": "ready", "reason": None}
        ]

    def test_unapproved_request_never_touches_the_policy(self, tmp_path: Path, capsys) -> None:
        instance = self._instance(tmp_path, stack_destinations={})
        self._add_manifest(instance, "pypi.org", "full_dlp")
        before = (instance / "egress/policy/policy.json").read_text()
        apply_stacks(instance)
        assert (instance / "egress/policy/policy.json").read_text() == before
        refused = self._state(instance)["egress"]["refused"]
        assert refused[0]["host"] == "pypi.org"
        assert "allowlist" in refused[0]["reason"]
        assert "refused" in capsys.readouterr().err

    def test_profile_mismatch_is_refused(self, tmp_path: Path) -> None:
        instance = self._instance(tmp_path, stack_destinations={"pypi.org": "secrets_only"})
        self._add_manifest(instance, "pypi.org", "full_dlp")
        apply_stacks(instance)
        refused = self._state(instance)["egress"]["refused"]
        assert refused[0]["host"] == "pypi.org"
        assert "allowlist" in refused[0]["reason"]

    def test_conflicting_profiles_are_refused(self, tmp_path: Path) -> None:
        instance = self._instance(tmp_path, stack_destinations={"pypi.org": "full_dlp"})
        self._add_manifest(instance, "pypi.org", "full_dlp")
        other = instance / "sandbox/workspace/fedora-ci/other/.ai-assist"
        other.mkdir(parents=True)
        (other / "stack.yml").write_text("version: 1\negress:\n  - host: pypi.org\n    profile: secrets_only\n")
        apply_stacks(instance)
        refused = self._state(instance)["egress"]["refused"]
        assert refused[0]["host"] == "pypi.org"
        assert "conflicting" in refused[0]["reason"]
        assert "pypi.org" not in self._policy(instance)["destinations"]

    def test_requests_without_egress_proxy_are_refused(self, tmp_path: Path) -> None:
        instance = self._instance(tmp_path, with_proxy=False)
        self._add_manifest(instance, "pypi.org", "full_dlp")
        apply_stacks(instance)
        refused = self._state(instance)["egress"]["refused"]
        assert refused[0]["host"] == "pypi.org"
        assert "no egress proxy" in refused[0]["reason"]

    def test_unresolvable_approved_request_degrades(self, tmp_path: Path, capsys) -> None:
        instance = self._instance(tmp_path, stack_destinations={"pypi.org": "full_dlp"})
        self._add_manifest(instance, "pypi.org", "full_dlp")
        with patch("ai_assist.sandbox._relay_config", side_effect=OSError("name resolution failed")):
            apply_stacks(instance)
        approved = self._state(instance)["egress"]["approved"]
        assert approved[0]["status"] == "unavailable"
        assert "name resolution failed" in approved[0]["reason"]
        assert "pypi.org" not in self._policy(instance)["destinations"]
        assert "unavailable" in capsys.readouterr().err

    def test_deleted_manifest_removes_its_approved_destinations(self, tmp_path: Path) -> None:
        instance = self._instance(tmp_path, stack_destinations={"pypi.org": "full_dlp"})
        manifest = self._add_manifest(instance, "pypi.org", "full_dlp")
        with patch(
            "ai_assist.sandbox._relay_config",
            return_value={"pypi.org": {"addresses": ["1.2.3.4"], "profile": "full_dlp"}},
        ):
            apply_stacks(instance)
        manifest.unlink()
        apply_stacks(instance)
        assert "pypi.org" not in self._policy(instance)["destinations"]
        assert not (instance / "sandbox/.ai-assist/stack.json").exists()

    def test_operator_destinations_are_never_removed(self, tmp_path: Path) -> None:
        instance = self._instance(
            tmp_path,
            destinations={
                "model.example.org": {"addresses": ["8.8.8.8"], "profile": "full_dlp"},
                "pypi.org": {"addresses": ["1.2.3.4"], "profile": "full_dlp"},
            },
            stack_destinations={"pypi.org": "full_dlp"},
        )
        manifest = self._add_manifest(instance, "pypi.org", "full_dlp")
        apply_stacks(instance)
        manifest.unlink()
        apply_stacks(instance)
        # pypi.org was pinned by the operator at init: it stays.
        assert self._policy(instance)["destinations"]["pypi.org"]["addresses"] == ["1.2.3.4"]


class TestStackDestinationsValidation:
    def test_allowlist_entries_are_validated(self) -> None:
        from ai_assist.sandbox import _validate_stack_destinations

        _validate_stack_destinations({"pypi.org": "full_dlp"})
        with pytest.raises(ValueError, match="hostname"):
            _validate_stack_destinations({"*.example.org": "full_dlp"})
        with pytest.raises(ValueError, match="profile"):
            _validate_stack_destinations({"pypi.org": "nope"})
        with pytest.raises(ValueError, match="mapping"):
            _validate_stack_destinations(["pypi.org"])


class TestExtraServices:
    """Operator-owned sidecars from extra-services.yaml."""

    def _instance(self, tmp_path: Path) -> Path:
        instance = tmp_path / "inst"
        instance.mkdir()
        compose = _build_compose(set())
        (instance / "compose.yaml").write_text(yaml.dump(compose, default_flow_style=False, sort_keys=False))
        (instance / "init.json").write_text(
            json.dumps(
                {
                    "features": [],
                    "image": DEFAULT_IMAGE,
                    "timezone": None,
                    "egress_hosts": None,
                    "egress_subnet": None,
                    "egress_upstream_subnet": None,
                }
            )
        )
        return instance

    def test_absent_file_loads_none(self, tmp_path: Path) -> None:
        from ai_assist.sandbox_stack import load_extra_services

        assert load_extra_services(self._instance(tmp_path)) is None

    def test_loads_with_defaults(self, tmp_path: Path) -> None:
        from ai_assist.sandbox_stack import load_extra_services

        instance = self._instance(tmp_path)
        (instance / "extra-services.yaml").write_text(
            "services:\n"
            "  github-stream:\n"
            "    image: sidecar:latest\n"
            "    environment:\n"
            "      DCI_CS_URL: https://api.distributed-ci.io\n"
        )
        services = load_extra_services(instance)
        assert services is not None
        service = services["github-stream"]
        assert service["image"] == "sidecar:latest"
        assert service["restart"] == "unless-stopped"
        assert service["networks"] == ["mcp-net"]
        assert service["environment"]["DCI_CS_URL"] == "https://api.distributed-ci.io"

    def test_rejects_missing_image(self, tmp_path: Path) -> None:
        from ai_assist.sandbox_stack import load_extra_services

        instance = self._instance(tmp_path)
        (instance / "extra-services.yaml").write_text("services:\n  sidecar: {}\n")
        with pytest.raises(SystemExit, match="image"):
            load_extra_services(instance)

    def test_rejects_reserved_name_and_env(self, tmp_path: Path) -> None:
        from ai_assist.sandbox_stack import load_extra_services

        instance = self._instance(tmp_path)
        (instance / "extra-services.yaml").write_text("services:\n  egress-proxy:\n    image: sidecar:latest\n")
        with pytest.raises(SystemExit, match="reserved"):
            load_extra_services(instance)
        (instance / "extra-services.yaml").write_text(
            "services:\n  sidecar:\n    image: sidecar:latest\n    environment:\n      HTTPS_PROXY: http://x\n"
        )
        with pytest.raises(SystemExit, match="HTTPS_PROXY"):
            load_extra_services(instance)

    def test_apply_stacks_renders_and_keeps_extra_services(self, tmp_path: Path) -> None:
        instance = self._instance(tmp_path)
        (instance / "extra-services.yaml").write_text(
            "services:\n"
            "  github-stream:\n"
            "    image: sidecar:latest\n"
            "    environment:\n"
            "      DCI_CS_URL: https://api.distributed-ci.io\n"
        )
        apply_stacks(instance)
        services = yaml.safe_load((instance / "compose.yaml").read_text())["services"]
        assert services["github-stream"]["image"] == "sidecar:latest"
        # a second render (a restart) keeps them
        apply_stacks(instance)
        services = yaml.safe_load((instance / "compose.yaml").read_text())["services"]
        assert "github-stream" in services

    def test_extra_services_are_egress_wrapped(self) -> None:
        compose = _build_compose(
            {"egress-proxy"},
            egress_hosts=["api.distributed-ci.io:base"],
            extra_services={"github-stream": {"image": "sidecar:latest", "environment": {"DCI_CS_URL": "https://x"}}},
        )
        service = compose["services"]["github-stream"]
        assert service["network_mode"] == "service:github-stream-network"
        assert service["environment"]["HTTPS_PROXY"] == "http://egress-proxy:8080"
        guard = compose["services"]["github-stream-network"]
        assert guard["environment"]["WORKLOAD"] == "github-stream"

    def test_colliding_extra_service_fails_loudly(self) -> None:
        with pytest.raises(ValueError, match="collides"):
            _build_compose(set(), extra_services={"ai-assist": {"image": "sidecar:latest"}})
