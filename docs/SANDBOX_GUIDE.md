# Sandbox Guide: DCI, Inspected Egress, and Read-Only Reference Data

This guide builds a complete, isolated ai-assist instance for work that needs
DCI data, controlled outbound HTTPS, and read-only reference material the agent
must never change. It is a step-by-step companion to the reference material in
[sandbox/README.md](https://github.com/ai-assist-org/ai-assist/blob/main/sandbox/README.md) and the
[egress-proxy section of the README](https://github.com/ai-assist-org/ai-assist/blob/main/README.md#sandbox-instances-container-isolation).

The example instance is called `coding-agent` and uses:

| Layer | What it provides |
|---|---|
| `ai-assist` container | Runs queries, workflows, and `/monitor`; sees only model and optional GitHub CLI credentials |
| `dci-mcp-server` sidecar | DCI and Jira tools; holds the DCI, Jira, GitLab, and Red Hat API credentials |
| `egress-proxy` sidecar | mitmproxy that terminates TLS and inspects outbound HTTPS against a policy |
| network guards | Per-workload network namespaces that reject direct traffic and audit refusals |
| read-only mounts | Host-owned source directories bound into the agent as `/data/...` and `/workspace/sources/...` |

The result is a stack where the agent can read authoritative inputs, call DCI
through its sidecar, and publish only to destinations admitted by the egress
policy. The kernel, not the agent's good behaviour, enforces the read-only
mounts.

## 1. Prepare the host

Requirements:

- Linux with rootless Podman and `podman-compose`.
- The `nfnetlink_queue` kernel module for the egress network guards.
- `openssl` on the host: instance creation generates a private CA.
- A checkout of ai-assist and a checkout of
  [dci-mcp-server](https://github.com/redhat-community-ai-tools/dci-mcp-server).
- Network access during `init`: configured egress hosts are resolved to public
  IPv4 addresses, and the embedding model is downloaded into the instance.

Check the kernel module and the container tooling:

```bash
lsmod | grep nfnetlink_queue
podman --version
podman-compose --version
```

If the module is not loaded:

```bash
sudo modprobe nfnetlink_queue
```

Decide which host directories the agent may read. Each source must already
exist and must be a directory, and it must live outside the instance's writable
`sandbox/` directory. Use a dedicated host source root so the read-only inputs
and the writable agent area never overlap:

```text
/srv/sandbox-sources/
  workflows/        # AWL workflows and skills the agent runs but must not edit
  ai-assist/        # source checkout used by self-improvement workflows
  reference-data/   # code, documentation, or data the agent reads
  datasets/         # non-Git data, mounted read-only as well
```

A source directory may be a Git checkout or a plain directory. The sandbox does
not clone, pull, or manage it; a host-side orchestration step does that (see
step 7). Keep secrets out of these directories. A read-only mount prevents
writes; it does not hide content from the agent.

The instance itself is laid out as follows:

```text
~/.ai-assist-instances/coding-agent/
  .env                     # host-only credentials (keep mode 0600)
  compose.yaml             # generated stack definition
  audit/                   # egress decisions, outside the agent workspace
  sandbox/                 # writable, mounted at /workspace
    .ai-assist/            # agent config: identity, MCP, allowed paths
    reports/               # generated reports
    workspace/             # agent working area
    dci-files/             # /tmp/dci in the ai-assist and DCI containers
```

Use `/workspace/workspace` for work the agent may change, and
`/workspace/sources/<name>` or `/data/<name>` for inputs it may only read.

## 2. Build the images

From the ai-assist checkout, with `DCI_MCP_SERVER_DIR` pointing at the
dci-mcp-server checkout:

```bash
make sandbox-build DCI_MCP_SERVER_DIR=/path/to/dci-mcp-server
podman pull docker.io/mitmproxy/mitmproxy:12.2.1
```

`make sandbox-build` builds `ai-assist-sandbox:latest` and
`dci-mcp-server:latest`. The base image contains `nftables` and
`libnetfilter_queue`, which the network guards need. Pulling the pinned
mitmproxy image ahead of time makes the first `up` deterministic.

If the workflow needs extra tooling (Go, Ansible, `uv`, linters, compilers), use
the dev profile or create a profile under `sandbox/profiles/<name>/Dockerfile`:

```bash
make sandbox-build-dev
# then pass --image=ai-assist-dev to /sandbox init
```

Do not set `USER` in a profile Dockerfile: the stack uses `userns_mode: keep-id`
so files created in the sandbox keep the host UID mapping.

## 3. Choose the egress policy

An `egress-proxy` instance has no outbound route except through the inspector.
The destinations you give at creation are the entire allowlist. There is no
default-allow fallback.

The repository ships an example deployment policy,
[`examples/coding-agent-egress.json`](https://github.com/ai-assist-org/ai-assist/blob/main/examples/coding-agent-egress.json),
that matches this guide:

- `github.com` and `api.github.com` with `full_dlp` (credentials and internal
  identifiers are scanned).
- The configured model gateway with `secrets_only`.
- `api.distributed-ci.io` with `full_dlp`.
- The Zuul log gateway used by DCI triage, with `full_dlp`.
- `redhat.atlassian.net` with no body inspection, restricted by
  `required_sources` to the `dci-mcp-server` container.
- `dci_github_tools: false`: the DCI sidecar does not register GitHub tools.
- `github_git_only: true`: GitHub repository changes must go through inspected
  HTTPS Git pushes; other GitHub API mutations such as merges and workflow
  dispatches are refused.
- `agent_guidance`: extra identity text added at init, telling the agent to omit
  internal ticket keys and links from published content.

Read the policy before using it and adjust the destination list to your
environment:

```bash
cat examples/coding-agent-egress.json
```

Use an absolute path for `--egress-policy` if you are not running from the
ai-assist checkout. Every host in `destinations` must resolve to public IPv4
addresses; otherwise `init` stops before creating the instance.

> **Policy changes are an instance-creation step.** Destinations, profiles,
> `required_sources`, `github_git_only`, and `agent_guidance` are written into
> the instance when it is created. Upstream address changes or policy edits
> require a new instance (see step 10).

If you do not want the example policy, list destinations explicitly instead.
These are mutually exclusive with `--egress-policy`:

```bash
--egress-host="${MODEL_HOST:?Set MODEL_HOST to your model gateway hostname}:secrets_only" \
--egress-host=api.distributed-ci.io:full_dlp \
--egress-host=github.com:full_dlp \
--egress-host=api.github.com:full_dlp
```

## 4. Create the instance

Passing `--features` replaces the default feature set, so list everything the
instance needs. This example uses the base image, Git configuration, DCI
sidecar, and inspected egress:

```bash
ai-assist /sandbox init coding-agent \
  --features=git,dci,egress-proxy \
  --egress-policy=/path/to/ai-assist/examples/coding-agent-egress.json
```

Add `vertex` to the feature list if the agent authenticates to Vertex AI. Do not
add `ssh` or `dbus`: the inspected sandbox refuses to mount host SSH and D-Bus
sockets.

### Optional: GitHub CLI and GPG

The `gh` and `gpg` features are compatible with `egress-proxy`. Include them
only when the workflow needs them:

```bash
ai-assist /sandbox init coding-agent \
  --features=git,dci,gh,gpg,egress-proxy \
  --egress-policy=/path/to/ai-assist/examples/coding-agent-egress.json
```

`gh` mounts `~/.config/gh` read-only, sets `GH_CONFIG_DIR`, and injects
`GITHUB_TOKEN` into the `ai-assist` container. It makes the `gh` command
available to the agent. With the example policy:

- `api.github.com` reads and the supported pull-request, review, and comment
  operations are allowed.
- `github_git_only: true` keeps repository writes on inspected HTTPS Git
  pushes. Other API mutations, including merges and workflow dispatches, are
  refused.
- `dci_github_tools: false` clears the DCI sidecar's GitHub token, so the
  sidecar does not register GitHub tools.

Make sure `~/.config/gh` exists on the host and that `GITHUB_TOKEN` in the
instance `.env` is valid for the account the workflow should use. Enabling `gh`
exposes your GitHub CLI configuration and token inside the sandbox; it is a
host-access warning at `init`.

`gpg` mounts `~/.gnupg` **read-only** and sets `GNUPGHOME`. The agent can list
keys, inspect signatures, and verify signed content. Signing does not work with
this read-only home: GnuPG needs to create lock files and start its agent in
`GNUPGHOME`, so it fails with permission errors even for an unlocked key.

If the workflow must produce signed commits, choose one of these patterns:

- **Sign on the host (recommended).** Let the agent produce the commit or patch,
  then sign it in a host-side orchestration step. The private key never enters
  the sandbox.
- **Use a dedicated writable GPG home.** Create `sandbox/.gnupg` with mode
  `0700`, import only the signing key there, and replace the built-in read-only
  `~/.gnupg` mount in `compose.yaml` with a writable bind to that directory.
  Set `GNUPGHOME` to the container path. This requires a compose customization,
  and the agent can read the private key: treat the instance as a signing
  environment, not a general-purpose sandbox.

The built-in `gpg` feature is therefore best for verification, while `gh` plus
HTTPS Git is the normal publishing path.

On hosts whose Podman bridges have no internal DNS (for example RHEL 8 with
CNI), pin the internal address range and, if needed, the proxy's upstream
range:

```bash
ai-assist /sandbox init coding-agent \
  --features=git,dci,egress-proxy \
  --egress-policy=/path/to/ai-assist/examples/coding-agent-egress.json \
  --egress-subnet=10.89.1.0/24 \
  --egress-upstream-subnet=10.89.2.0/24
```

Use private IPv4 ranges that do not overlap host routes or other container
networks. Include `gh,gpg` in the feature list as well if you selected the
optional features above. Inspect existing rootless routes with:

```bash
podman unshare --rootless-netns ip -4 route
```

`init` creates the instance under `~/.ai-assist-instances/coding-agent`. Change
that root with `AI_ASSIST_INSTANCES_DIR` if needed.

## 5. Configure credentials

Create the instance environment file:

```bash
cd ~/.ai-assist-instances/coding-agent
cp .env.example .env
chmod 600 .env
$EDITOR .env
```

Fill in the sections that match your setup:

| Variable | Reaches | Purpose |
|---|---|---|
| `ANTHROPIC_API_KEY`, `ANTHROPIC_VERTEX_PROJECT_ID`, `ANTHROPIC_VERTEX_REGION` | `ai-assist` only | Model authentication |
| `AI_ASSIST_PROVIDER`, `OPENAI_BASE_URL`, `OPENAI_API_KEY` | `ai-assist` only | Choose `openai` for Chat Completions or `responses` for the Responses API. Set `AI_ASSIST_MODEL` to the upstream model ID. |
| `ANTHROPIC_BASE_URL`, `AI_ASSIST_API_KEY`, `AI_ASSIST_MODEL` | `ai-assist` only | Anthropic-compatible endpoint |
| `AI_ASSIST_VISION_MODEL`, `AI_ASSIST_VISION_PROVIDER`, `AI_ASSIST_VISION_DIR` | `ai-assist` only | Optional [image analysis](getting-started.md#vision-and-screenshots). Use a container path such as `/workspace/reports/screenshots`. Browser and desktop capture require a separate host setup. |
| `DCI_CLIENT_ID`, `DCI_API_SECRET`, `DCI_CS_URL` | `dci-mcp-server` only | DCI API |
| `JIRA_EMAIL`, `JIRA_API_TOKEN`, `JIRA_URL` | `dci-mcp-server` only | Jira reads through the DCI sidecar |
| `JIRA_WRITE_ENABLED` | `dci-mcp-server` only | Leave `false` unless Jira writes are intended |
| `GITHUB_TOKEN` | `dci-mcp-server`, plus `ai-assist` when `gh` is enabled | GitHub API/tool authentication; the example policy clears it from the DCI sidecar |
| `GITLAB_TOKEN`, `GITLAB_URL` | `dci-mcp-server` only | GitLab tools |
| `OFFLINE_TOKEN` | `dci-mcp-server` only | Red Hat API |

`compose.yaml` injects each variable only into the service that declares it.
`ai-assist` never sees the DCI, Jira, or GitLab credentials. Do not copy secrets
into `sandbox/.ai-assist/`: that directory is visible to the agent.

For OpenAI API access, set the key in the instance’s `.env`. Set
`OPENAI_BASE_URL` only for a trusted gateway. Allow the selected API host
in the operator’s egress policy. The agent container can read the model key.

The [ChatGPT plan sign-in](getting-started.md#chatgpt-plan) uses a browser
callback on the local loopback interface. The sandbox has its own loopback
interface and configuration directory. A host login does not sign in the
container. Keep the host’s `chatgpt/session.json` outside the workspace
and container mounts. Use API-key authentication for the standard sandbox.

The example policy uses `required_sources` to allow only `dci-mcp-server` to
reach `redhat.atlassian.net`. Jira tool calls therefore go through the sidecar,
which is why the Jira credentials belong in the DCI section.

If you use `ANTHROPIC_BASE_URL` for a gateway, also allow that exact host in the
policy and set `AI_ASSIST_MODEL` to the model the endpoint expects. Inspected
destinations must use HTTPS.

## 6. Mount the read-only directories

Register each host directory with the container path where the agent should see
it:

```bash
ai-assist /sandbox mount add coding-agent /srv/sandbox-sources/workflows /workspace/sources/workflows
ai-assist /sandbox mount add coding-agent /srv/sandbox-sources/ai-assist /workspace/sources/ai-assist
ai-assist /sandbox mount add coding-agent /srv/sandbox-sources/reference-data /data/reference
ai-assist /sandbox mount add coding-agent /srv/sandbox-sources/datasets /data/datasets
ai-assist /sandbox mount list coding-agent
```

The CLI adds a read-only bind mount to `compose.yaml` and appends the container
path to `sandbox/.ai-assist/allowed_paths.json`. It does not copy, update, or
manage the host content.

Mount rules and limits:

- The source must be an existing **directory**. Mounting a single file is not
  supported by `/sandbox mount add`. To expose one file, place it in a directory
  that contains only what the agent may read and mount that directory.
- Source symlinks are resolved. The resulting directory cannot be inside, or
  contain, a writable mount such as `sandbox/` (mounted at `/workspace`).
- The target must be a normalized absolute path outside `/proc`, `/sys`, and
  `/dev`. It cannot replace or shadow an existing mount.
- Read-only children of `/workspace` are allowed when the source has no
  writable alias, which is why `/workspace/sources/workflows` works in the
  example. The agent can still write elsewhere under `/workspace`.
- Mounts are host-driven. The agent has no tool that adds or removes them.

Authoritative workflows and source checkouts can therefore live outside the
instance on the host and appear under `/workspace/sources`. A formatter or an
agent edit cannot change them. Host-side updates to files inside a mounted
directory are visible immediately. Replacing the source directory itself,
adding a mount, or removing a mount requires recreating the containers.

Mount changes apply on the next start. If a service is already installed, restart
it after changing mounts:

```bash
ai-assist /sandbox service restart coding-agent
```

## 7. Refresh read-only sources from the host

The sandbox deliberately does not pull Git repositories, copy datasets, take
workflow locks, or coordinate updates with a running agent. That belongs to a
host-side orchestration step.

A safe refresh has three stages:

1. **Preflight every source before changing any of them.** Each Git checkout
   must be a standalone clone with a clean working tree, a checked-out branch
   (not a detached HEAD), and a configured upstream. Refuse linked worktrees and
   repositories reached through external Git directories. Skip plain
   directories and symlinks.
2. **Coordinate with the agent.** Check whether a workflow is running, or stop
   the service. Refresh only during an idle window. Do not switch branches,
   reset, or discard local changes; follow each checked-out branch's upstream
   with a fast-forward-only pull.
3. **Restart and verify.** Restart the agent containers only after the refresh
   succeeds, then confirm the mounted paths still expose the expected revision.

Example host-side commands for one source:

```bash
git -C /srv/sandbox-sources/workflows diff --quiet
git -C /srv/sandbox-sources/workflows diff --cached --quiet
git -C /srv/sandbox-sources/workflows symbolic-ref -q HEAD
git -C /srv/sandbox-sources/workflows rev-parse --abbrev-ref --symbolic-full-name '@{u}'
git -C /srv/sandbox-sources/workflows pull --ff-only
```

The refresh script must not forward model credentials or DCI, Jira, GitLab, or
Red Hat tokens. If a source needs authenticated Git access, give the refresh
step only the credential for that remote, or update the source from a separate
writable development clone and push reviewed changes for the updater to pull.

Run the refresh from a systemd user timer or cron, for example a oneshot unit
that calls a site-specific script:

```ini
# ~/.config/systemd/user/sandbox-sources-refresh.service
[Unit]
Description=Refresh read-only sandbox sources

[Service]
Type=oneshot
ExecStart=/usr/local/bin/sandbox-sources-refresh coding-agent
```

Pair it with a `.timer` unit and enable both with `systemctl --user enable
--now`. Keep a lock in the refresh script so two refreshes cannot overlap.
Rebuild images when their source checkout changes, then restart the service in
the same idle window.

## 8. Set identity and permission mode

Edit the instance identity:

```bash
$EDITOR ~/.ai-assist-instances/coding-agent/sandbox/.ai-assist/identity.yaml
```

If the selected policy contains `agent_guidance`, `init` appended it to the
identity. Keep it: it tells the agent how to describe work without leaking
restricted identifiers, and what to do after an egress refusal.

The default permission mode is `manual`: the agent asks before running commands
and touching paths. `AI_ASSIST_PERMISSION_MODE=autonomous` removes those inner
prompts, which is reasonable only because this stack has other boundaries:
read-only mounts, no host SSH or D-Bus, no direct egress, and an inspected,
explicit allowlist. It does not stop the agent from reading anything mounted or
from using its model or GitHub credentials.

Set the mode in `.env` before running:

```bash
# AI_ASSIST_PERMISSION_MODE=autonomous
```

See [PERMISSION_MODES.md](PERMISSION_MODES.md) for the difference between the
configured mode and the effective mode.

## 9. Verify before using it for real work

### 9.1 Check the effective policy

```bash
ai-assist /sandbox status coding-agent
```

This prints the policy file and the number of allowed destinations. The policy
and private CA key live under the instance, outside the agent's workspace:

```text
~/.ai-assist-instances/coding-agent/egress/policy/policy.json
~/.ai-assist-instances/coding-agent/egress/ca/mitmproxy-ca.pem
```

### 9.2 Check the MCP sidecar

The generated `sandbox/.ai-assist/mcp_servers.yaml` points at
`http://dci-mcp-server:8000/sse`. Confirm the sidecar starts and answers:

```bash
cd ~/.ai-assist-instances/coding-agent
podman-compose --in-pod=false -f compose.yaml up -d dci-mcp-server
podman-compose --in-pod=false -f compose.yaml ps
podman logs "$(podman ps -q --filter name=dci-mcp-server | head -1)"
```

Then run a small query that needs DCI:

```bash
ai-assist /sandbox run coding-agent /query \
  "List the three most recent daily DCI jobs and their status."
```

If that works, tool calls are reaching the sidecar through the internal network
and the sidecar is reaching DCI through the inspector.

If `gh` is enabled, confirm the agent container has a usable GitHub identity:

```bash
cd ~/.ai-assist-instances/coding-agent
podman-compose --in-pod=false -f compose.yaml run --rm -T --no-deps \
  --entrypoint gh ai-assist auth status
```

If `gpg` is enabled, confirm key listing and signature verification. Remember
that the built-in keyring is read-only, so signing is expected to fail:

```bash
podman-compose --in-pod=false -f compose.yaml run --rm -T --no-deps \
  --entrypoint gpg ai-assist --list-secret-keys --keyid-format=long
```

### 9.3 Prove the mount is read-only

Run a probe that tries every way an agent could mutate the directory: write,
create a sibling, and rename the directory itself. All of them must fail:

```bash
cd ~/.ai-assist-instances/coding-agent
podman-compose --in-pod=false -f compose.yaml run --rm -T --no-deps \
  --entrypoint python3.14 ai-assist -c '
from pathlib import Path
p = Path("/data/reference")
assert p.is_dir()
probes = [
    lambda: (p / "probe").write_text("bad"),
    lambda: (p / "probe").touch(),
    lambda: p.rename(p.with_name("renamed")),
]
for probe in probes:
    try:
        probe()
    except OSError:
        pass
    else:
        raise SystemExit("write succeeded: mount is not read-only")
print("READ_ONLY_OK")
'
```

Expect `READ_ONLY_OK`. The host directory is unchanged.

### 9.4 Watch egress decisions

The inspector writes one JSON record per request decision to
`~/.ai-assist-instances/coding-agent/audit/egress.jsonl`, which is mounted into
the proxy and network guards but not into the agent:

```bash
tail -f ~/.ai-assist-instances/coding-agent/audit/egress.jsonl
```

A refused publication shows up in the agent's tool result as an egress policy
error. `full_dlp` refuses credentials and configured internal identifiers;
`secrets_only` refuses credentials only; `none` forwards the body without
inspection. Multipart uploads, unsupported encodings, HTTP trailers, and
uninspectable thin Git packs are refused rather than passed uninspected. For a
thin pack, retry with `git push --no-thin`.

### 9.5 Review the security posture from inside

Start an interactive session and ask for the security inventory:

```bash
ai-assist /sandbox run coding-agent /interactive
```

Then run `/security` in the session. The report shows the configured and
effective permission modes, whether egress is mediated, and how the agent's MCP
tools are classified. Do this before handing the instance to an autonomous
workflow.

### 9.6 Verification checklist

Before starting real work, confirm each item:

- [ ] `ai-assist /sandbox mount list coding-agent` shows every source at the
      intended container path, all read-only.
- [ ] The write probe prints `READ_ONLY_OK` for every mounted directory.
- [ ] `ai-assist /sandbox status coding-agent` lists the expected destinations
      and profiles.
- [ ] A DCI query returns results, and a Jira query succeeds through the DCI
      sidecar if Jira is part of the workflow.
- [ ] If `gh` is enabled, `gh auth status` succeeds inside the container.
- [ ] If `gpg` is enabled, key listing and signature verification work, and
      signing is either done on the host or through the dedicated writable
      keyring described in step 4.
- [ ] An unlisted hostname is refused and appears in `audit/egress.jsonl`.
- [ ] `/security` shows the intended effective permission mode and mediated
      egress.
- [ ] The service is enabled at boot if it should run continuously, and `loginctl
      show-user "$USER" --property=Linger` reports `yes`.
- [ ] The source refresh script passes its preflight, completes a
      fast-forward-only pull, and restarts the service only after success.
- [ ] After an image rebuild, compare the running image with its source-revision
      label. Do not treat a checkout SHA as proof of what an already-built image
      contains.

## 10. Run, restart, and change the setup

Normal use:

```bash
ai-assist /sandbox run coding-agent /query "..."
ai-assist /sandbox run coding-agent /monitor
ai-assist /sandbox run coding-agent /run /workspace/sources/workflows/workflow.awl
```

`sandbox run` tears the stack down when the command exits, so ephemeral state
outside the mounted instance directory is lost. Reports, workspace files, DCI
downloads, and audit records persist under the instance:

```text
~/.ai-assist-instances/coding-agent/sandbox/reports/
~/.ai-assist-instances/coding-agent/sandbox/workspace/
~/.ai-assist-instances/coding-agent/sandbox/dci-files/   # /tmp/dci in both containers
~/.ai-assist-instances/coding-agent/audit/
```

To run continuously, install it as a systemd user service:

```bash
ai-assist /sandbox service install coding-agent
ai-assist /sandbox service status coding-agent
ai-assist /sandbox service logs coding-agent -f
```

Keep the user logged in, or enable lingering with
`sudo loginctl enable-linger "$USER"`.

Useful operations commands:

```bash
systemctl --user status ai-assist-sandbox-coding-agent
podman ps
podman logs --tail 50 "$(podman ps -q --filter label=io.podman.compose.service=ai-assist | head -1)"
podman logs --tail 50 "$(podman ps -q --filter label=io.podman.compose.service=dci-mcp-server | head -1)"
tail -f ~/.ai-assist-instances/coding-agent/sandbox/.ai-assist/logs/ai-assist.log
tail -f ~/.ai-assist-instances/coding-agent/audit/egress.jsonl
```

To pause scheduled work without stopping the containers, disable or remove the
corresponding entry in `sandbox/.ai-assist/event-schedules.json`; the monitor
hot-reloads it. To stop everything, use `ai-assist /sandbox service stop
coding-agent` or `systemctl --user stop ai-assist-sandbox-coding-agent`.

Rebuild images when the ai-assist or dci-mcp-server checkout changes, or when a
profile Dockerfile changes. Tag builds with source-revision labels so you can
compare a running container with the code it claims to run:

```bash
make sandbox-build DCI_MCP_SERVER_DIR=/path/to/dci-mcp-server
ai-assist /sandbox service restart coding-agent
```

Restart only while the workflow is idle, and preserve in-flight state before
replacing a running instance.

When to recreate:

| Change | Action |
|---|---|
| Add or remove a read-only mount | Next `run`, or restart the service |
| Update files inside a mounted directory | Nothing; changes are visible immediately |
| Replace a mounted source directory (new inode) | Recreate the containers |
| Change egress destinations, profiles, or policy | Create a new instance |
| Allowed host's public IPv4 addresses change | Create a new instance |
| Change credentials in `.env` | Next `run`, or restart the service |
| Rebuild an image after a source change | Restart the service while idle |

Egress policy is fixed in `egress/policy/policy.json` at creation. To keep
reports and workspace data while making a new instance, copy them out first:

```bash
ai-assist /sandbox stop coding-agent
cp -a ~/.ai-assist-instances/coding-agent/sandbox/reports /tmp/coding-agent-reports
cp -a ~/.ai-assist-instances/coding-agent/sandbox/workspace /tmp/coding-agent-workspace
ai-assist /sandbox delete coding-agent
# Re-run the init commands from steps 4-6 with the new policy.
```

### Extra services

Operator-owned sidecar containers — an event-stream feeder, a mirror, anything
that must share the instance's lifecycle without being part of the agent's
workspace — are declared in `extra-services.yaml` next to `compose.yaml`:

```yaml
services:
  github-stream:
    image: coding-agent-github-stream:latest
    environment:
      DCI_CS_URL: ${DCI_CS_URL}
      DCI_CLIENT_ID: ${DCI_CLIENT_ID}
      DCI_API_SECRET: ${DCI_API_SECRET}
    volumes:
      - ./sandbox/.ai-assist/events:/events-config/events:rw,z
```

The file is re-read at **every** compose render, so the services survive the
regeneration that dev stacks apply at each start — never edit them into
`compose.yaml` directly. Like stack services they join `mcp-net` and are
egress-wrapped when the egress proxy feature is on: each gets a per-service
network guard, the proxy environment (mirrored `HTTPS_PROXY`, the instance CA)
and a static address on the internal subnet. `environment` entries referencing
`.env` keys (`${DCI_CS_URL}` above) are substituted by the launcher like any
other service's.

Names must not collide with the sandbox's own services or end in `-network`;
environment keys the egress wrapping owns (`HTTPS_PROXY`, `TZ`, ...) are
rejected loudly. `restart` defaults to `unless-stopped`. Invalid files stop
the sandbox start with `Sandbox cannot start: ...`.

```bash
# apply a change without waiting for the next start
ai-assist /sandbox service restart coding-agent
```

## 11. Troubleshooting

| Symptom | Likely cause and fix |
|---|---|
| `init` fails resolving a host | The destination must resolve to public IPv4. Check DNS and the policy's hostname. |
| `--egress-subnet` needed | The Podman bridge has no internal DNS. Pass a private unused subnet, and a separate upstream subnet if old CNI bridges remain. |
| Jira tools fail but DCI works | Check `JIRA_*` in `.env`, the `redhat.atlassian.net` destination, and `required_sources` naming `dci-mcp-server`. |
| Egress refused for an allowed host | The proxy matches SNI, CONNECT authority, and HTTP authority; use the exact hostname. Confirm the host is in `policy.json` and was resolved at init. |
| A request is refused as `not-inspected` | The body cannot be inspected (multipart, unsupported encoding, trailers, thin Git pack). Change the request; for Git use `--no-thin`. |
| `mount add` says the source overlaps a writable mount | The source is inside `sandbox/` or another writable bind. Move it outside the instance and mount it from there. |
| `mount add` says the target overlaps | The target duplicates, contains, or shadows an existing mount. Pick a new path. |
| Mount is writable | You edited `compose.yaml` by hand or the target replaced the read-only mount. Check `mount list` and the `read_only: true` binding. |
| Guard fails to start | The host kernel lacks `nfnetlink_queue`, or the base image is stale. Load the module and rebuild with `make sandbox-build`. |
| `gh auth status` fails | Check that `gh` was enabled at init, `~/.config/gh` exists, and `GITHUB_TOKEN` in `.env` is valid. Confirm the policy allows `api.github.com`. |
| GPG signing fails with permission errors | The built-in `gpg` feature mounts `~/.gnupg` read-only and cannot start its agent. Use host-side signing or the dedicated writable GPG home from step 4. |
| SSH or D-Bus feature rejected | `ssh` and `dbus` are incompatible with `egress-proxy`. Use a separate, non-inspected instance if you need them. |

## 12. Security notes and limits

- The egress allowlist is the entire outbound policy. There is no direct route
  from the agent or sidecars; only the proxy has an upstream network.
- The proxy inspects credentials and configured identifiers in paths, queries,
  headers, and bodies. It cannot detect reversed, encoded, or otherwise
  transformed secrets, and it does not inspect content that it refuses to
  forward.
- Read-only mounts protect integrity, not confidentiality. Anything mounted is
  readable by the agent and can be included in a prompt to the model provider.
  Do not mount secret material.
- The agent container holds model credentials and, when `gh` is enabled, GitHub
  CLI credentials and `GITHUB_TOKEN`. The DCI sidecar holds DCI, Jira, GitLab,
  and Red Hat credentials. The `ai-assist` container never receives the
  sidecar's credentials.
- `gh` exposes your GitHub CLI configuration and token to the agent. Enable it
  only for workflows that must read or publish to GitHub, and rely on the
  policy's `github_git_only` and mutation rules to constrain writes.
- The built-in `gpg` feature exposes your keyring read-only for verification.
  Signing requires a writable keyring, which also exposes the private key to the
  agent; prefer signing on the host after the agent produces the commit or
  patch.
- `github_git_only` narrows GitHub writes to inspected HTTPS Git pushes. It does
  not grant the agent Git credentials; configure only the Git authentication the
  workflow needs.
- Run `/security` before an autonomous workflow and review
  `audit/egress.jsonl` afterwards.

## Migrating a LiteLLM instance

The bundled LiteLLM sidecar and standalone proxy have been removed.
Existing sandbox instances that declare the sidecar refuse startup before
stack rendering. Their files and credentials remain unchanged.

1. Stop the old instance and disable its scheduled service. Keep its workspace
   and configuration until the replacement is verified.
2. Create a new instance under a new name with the same required features
   except `litellm`. Reapply mounts, stack settings and egress policy.
3. Set `AI_ASSIST_PROVIDER=openai`, `AI_ASSIST_MODEL` to an upstream model ID,
   and `OPENAI_BASE_URL` to the gateway API root including `/v1` when required.
   For the Responses API, select `AI_ASSIST_PROVIDER=responses` instead.
   For Anthropic Messages, use `AI_ASSIST_PROVIDER=anthropic` and the existing
   Anthropic settings. Replace proxy aliases for every configured role and tier.
4. Direct access makes the selected model key available to the agent container.
   Use a scoped key in the new instance's `.env` only if that is acceptable.
   If upstream keys must remain isolated, configure an operator-managed gateway
   and provide only its client credential. Do not reuse `LITELLM_MASTER_KEY`.
   Update the operator's egress policy for the selected gateway and review
   source restrictions that previously required the sidecar.
5. Run `/doctor` inside the replacement instance, test a workflow, then
   migrate the needed workspace data and reinstall any scheduled service.
