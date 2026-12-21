"""Dev stacks: per-repo stack manifests rendered into the sandbox compose."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import yaml

from ai_assist.sandbox import DEFAULT_IMAGE, _build_compose, _sandbox_service_content, apply_stacks
from ai_assist.sandbox_stack import record_stack_status, render_stack
from ai_assist.stack_manifest import LoadedStack, StackManifest, parse_manifest

POSTGRES_IMAGE = "registry.access.redhat.com/rhel9/postgresql-16:latest"


def _manifest(**overrides) -> StackManifest:
    data = {"version": 1, **overrides}
    return StackManifest.model_validate(data)


def _loaded(tmp_path: Path, repo: str = "fedora-ci/python-dciclient", **overrides) -> LoadedStack:
    repo_path = tmp_path / "sandbox/workspace/workspace" / repo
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
    def test_finds_manifests_of_workspace_clones_only(self, tmp_path: Path) -> None:
        workspace = tmp_path / "sandbox/workspace"
        inside = workspace / "workspace/fedora-ci/python-dciclient/.ai-assist"
        inside.mkdir(parents=True)
        (inside / "stack.yml").write_text("version: 1\nservices:\n  postgres:\n    image: img\n")
        outside = workspace / "downloads/.ai-assist"
        outside.mkdir(parents=True)
        (outside / "stack.yml").write_text("version: 1\nservices:\n  evil:\n    image: img\n")
        stacks = __import__("ai_assist.stack_manifest", fromlist=["load_stacks"]).load_stacks(workspace)
        assert [stack.repo for stack in stacks] == ["python-dciclient"]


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
        assert "./sandbox/workspace/workspace/fedora-ci/python-dciclient:/stack:ro,z" in seed["volumes"]
        assert seed["command"].startswith("pg_restore")

    def test_seed_without_health_fails_loudly(self, tmp_path: Path) -> None:
        stack = _loaded(tmp_path, services={"postgres": {"image": POSTGRES_IMAGE, "seed": "true"}})
        try:
            render_stack(tmp_path, [stack])
        except SystemExit as exc:
            assert "seed" in str(exc) and "health" in str(exc)
        else:
            raise AssertionError("expected SystemExit")

    def test_egress_requests_are_refused(self, tmp_path: Path) -> None:
        stack = _loaded(tmp_path, egress=[{"host": "pypi.org"}])
        try:
            render_stack(tmp_path, [stack])
        except SystemExit as exc:
            assert "pypi.org" in str(exc) and "operator approval" in str(exc)
        else:
            raise AssertionError("expected SystemExit")

    def test_packages_and_requirements_are_refused(self, tmp_path: Path) -> None:
        stack = _loaded(tmp_path, packages=["postgresql-server"])
        try:
            render_stack(tmp_path, [stack])
        except SystemExit as exc:
            assert "not supported yet" in str(exc)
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
        manifest_dir = instance / "sandbox/workspace/workspace/fedora-ci/python-dciclient/.ai-assist"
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
        manifest_dir = instance / "sandbox/workspace/workspace/fedora-ci/python-dciclient/.ai-assist"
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
        (instance / "sandbox/workspace/workspace/fedora-ci/python-dciclient/.ai-assist/stack.yml").unlink()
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
