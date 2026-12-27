# Sandbox Container Images

Container images for running ai-assist instances in isolated podman-compose stacks.

For a complete walkthrough that combines the DCI MCP sidecar, inspected egress,
and host-owned read-only directories, see
[docs/SANDBOX_GUIDE.md](../docs/SANDBOX_GUIDE.md).

## Build

```bash
# Or use make targets:
make sandbox-build          # base image + dci-mcp-server
make sandbox-build-dev      # dev profile (Go, Ansible, uv, shellcheck, yamllint)

# Manual build:
podman build -t ai-assist-sandbox -f sandbox/ai-assist/Dockerfile .
podman build -t dci-mcp-server -f /path/to/dci-mcp-server/Containerfile.sse /path/to/dci-mcp-server/
podman build -t ai-assist-dev -f sandbox/profiles/dev/Dockerfile .
```

## Usage

```bash
# Create an instance
ai-assist /sandbox init my-instance                        # default features (git,dci,vertex), base image
ai-assist /sandbox init my-instance --features=ssh,git     # only ssh and git
ai-assist /sandbox init my-instance --image=ai-assist-dev  # use dev image
ai-assist /sandbox init my-instance --timezone=America/New_York  # default: the host's zone

# Configure credentials
cp ~/.ai-assist-instances/my-instance/.env.example ~/.ai-assist-instances/my-instance/.env
# Edit .env with your credentials

# Edit identity
$EDITOR ~/.ai-assist-instances/my-instance/sandbox/.ai-assist/identity.yaml

# Run
ai-assist /sandbox run my-instance /query "hello"
ai-assist /sandbox run my-instance /monitor
ai-assist /sandbox run my-instance /run workflow.awl

# Manage
ai-assist /sandbox list
ai-assist /sandbox stop my-instance
ai-assist /sandbox delete my-instance

# Install as a persistent systemd service (runs /monitor)
ai-assist /sandbox service my-instance install
ai-assist /sandbox service my-instance status
ai-assist /sandbox service my-instance logs -f
ai-assist /sandbox service my-instance remove
```

### Features

| Feature | Default | What it gives the sandbox |
|---------|---------|---------------------------|
| `git` | yes | `~/.gitconfig` (read-only) |
| `dci` | yes | the DCI MCP server sidecar (holds the DCI credentials) |
| `vertex` | yes | `~/.config/gcloud/application_default_credentials.json` for Vertex AI |
| Native model provider | yes | Configure the model API in the instance `.env`. See [migration](../docs/SANDBOX_GUIDE.md#migrating-a-litellm-instance). |
| `ssh` | no | `~/.ssh` and your SSH agent: it can log in wherever your keys can |
| `gpg` | no | your GnuPG keyring |
| `gh` | no | your GitHub CLI config and `GITHUB_TOKEN` |
| `dbus` | no | your desktop session bus: it can start programs on the host |
| `web` | no | `internal__web_search` / `internal__web_fetch`: the agent can send what it is working on to third-party providers |

`/sandbox init` warns when `ssh`, `gpg`, `gh`, `dbus` or `web` is enabled. The sandbox
is the boundary for `autonomous` mode, so keep these off unless needed.

**Note:** Systemd user services only run while you're logged in. To start at boot:
```bash
sudo loginctl enable-linger $USER
```

## Architecture

Each instance is a podman-compose stack with per-service secret isolation:

```
instance-dir/
  compose.yaml    <- host-only (orchestration + credential mapping)
  .env            <- host-only (all secrets, never mounted)
  sandbox/        <- bind-mounted as /workspace in ai-assist container
    .ai-assist/   <- config dir (no credentials)
    reports/      <- output reports
    workspace/    <- agent working area
    dci-files/    <- /tmp/dci in the ai-assist and dci-mcp-server containers (dci feature)
```

Credentials reach each container exclusively via compose environment injection.
The ai-assist container never sees MCP server credentials.

### Read-only directory mounts

Inject an existing host directory containing reference code, workflows, skills,
documentation, configuration, or data:

```bash
ai-assist /sandbox mount add my-agent /srv/reference-data /data/reference
ai-assist /sandbox mount list my-agent
ai-assist /sandbox mount remove my-agent /data/reference
```

The CLI registers a read-only bind mount in `compose.yaml` and updates the agent's
allowed paths. Adding or removing a mount does not change a running container;
recreate the containers when your orchestration layer decides it is appropriate.
Mount removal leaves the host directory and all its contents untouched.

The sandbox does not copy or update content, manage Git repositories, pass
credentials for updates, or take workflow locks. The orchestration/update layer
owns the directory lifecycle and coordinates updates with running agents.
Changes to files within the host directory are visible through the mount;
replacing the host directory itself requires container recreation.

Source paths must be existing directories (symlinks are resolved), outside any
directory already mounted writable into the agent. Targets must be normalized
absolute paths outside `/proc`, `/sys`, and `/dev`, and cannot replace or shadow
existing mounts. A read-only child mount inside the writable `/workspace` is
supported when its source has no writable alias. For example, authoritative
workflows can live outside `sandbox/` on the host and be mounted at
`/workspace/workflows`; a formatter cannot modify that directory inside the agent.

Directory mounting is host-driven and is not exposed as an agent write tool.
The kernel enforces read-only access for shell commands and file tools alike.

## Image Profiles

The base image (`ai-assist-sandbox`) contains only runtime essentials. Custom profiles
in `sandbox/profiles/` extend it with workload-specific tools:

| Profile | Image | Tools |
|---------|-------|-------|
| base | `ai-assist-sandbox` | jq, git, ssh, gpg, gh, gitleaks |
| dev | `ai-assist-dev` | + Go, Ansible, uv, shellcheck, yamllint, gcc, make, cmake |

Create your own profile: add a `sandbox/profiles/<name>/Dockerfile` starting with
`FROM ai-assist-sandbox:latest`. Do not set `USER` — the sandbox uses `userns_mode: keep-id`.

## Testing

```bash
make test-integration    # builds images and runs integration tests
```
