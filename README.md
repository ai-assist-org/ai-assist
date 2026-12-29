<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-wordmark-dark.svg">
    <img alt="ai-assist" src="docs/assets/logo-wordmark.svg" width="320">
  </picture>
</p>

# ai-assist - AI Assistant for Knowledge Workers

ai-assist combines Skills and MCP (Model Context Protocol) tools for interactive queries and automated monitoring. Choose Anthropic Messages, OpenAI Chat Completions, or OpenAI Responses with an API key or an eligible ChatGPT plan.

Works with MCP servers like:
- [DCI MCP Server](https://github.com/redhat-community-ai-tools/dci-mcp-server) for DCI and Jira
- [Second Brain](https://github.com/flepied/second-brain-agent) for personal notes
- Any other MCP-compatible server

Works with skills like:

- [pdf](https://github.com/anthropics/skills/blob/main/skills/pdf/SKILL.md)
- [markdown-converter](https://github.com/intellectronica/agent-skills/blob/main/skills/markdown-converter/SKILL.md)
- Any other [skills](https://skills.sh/)

## Features

- 🤖 **AI-Powered**: Claude Sonnet 4.5 for intelligent analysis
- 🔌 **MCP Integration**: Connect to any MCP server for tools and data
- 📊 **Monitoring**: Automated scheduled checks with smart notifications
- ⏰ **Scheduled Actions**: One-shot future actions with notifications
- ⚡ **Event Reactions**: Run actions for MQTT, D-Bus, filesystem, and MCP server events
- 💬 **Interactive Mode**: Rich TUI with streaming responses and history
- **Consistent execution**: Interactive queries, background tasks, and workflows share one streaming engine
- 🧠 **Knowledge Graph**: Temporal database tracking entities and changes
- 📝 **Report Generation**: Create and manage markdown reports
- ⚡ **Hot Reload**: Schedule changes take effect immediately
- 🚀 **Agent Skills**: Install specialized skills following [agentskills.io](https://agentskills.io/) specification
- 🔄 **AWL Workflows**: Script multi-step agent workflows with conditionals, loops, and variable propagation

## Quick Start

### Prerequisites

Choose a sign-in method for your main model. Configure additional providers if you use them for specific tasks.

- **[ChatGPT plan](#chatgpt-plan)** — sign in with your browser on a local installation.
- **[OpenAI API or compatible endpoint](#openai-compatible-models)** — use an API key for Chat Completions or Responses.
- **Vertex AI** (Google Cloud): Enterprise/company Claude access
- **Direct API** (Anthropic): Personal use with free tier
- **Custom endpoint**: OpenRouter or self-hosted models via any Anthropic-Messages-compatible endpoint

### Installation

First, install [uv](https://docs.astral.sh/uv/getting-started/installation/) if you don't have it:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Pillow currently builds from a pinned upstream commit. Install a C compiler,
Python development headers, and the JPEG and zlib development libraries first.
On Fedora, install `gcc python3.14-devel libjpeg-turbo-devel zlib-devel`. On
Ubuntu, use `build-essential libjpeg-dev zlib1g-dev` with uv-managed Python.
On macOS, install the Xcode command line tools and `brew install jpeg-turbo`.

Then install ai-assist:

```bash
git clone https://github.com/ai-assist-org/ai-assist
cd ai-assist
uv sync
```

### Configuration

```bash
cp .env.example .env
# Edit .env with your credentials
```

**Vertex AI** (Google Cloud):
```bash
export ANTHROPIC_VERTEX_PROJECT_ID='your-gcp-project-id'
gcloud auth application-default login
```

**Direct API** (Anthropic - free tier available):
```bash
export ANTHROPIC_API_KEY='sk-ant-...'  # Get from console.anthropic.com
```

**Custom endpoint** (OpenRouter / self-hosted — takes precedence over the above):

The endpoint must speak the Anthropic Messages API. OpenRouter (Claude models) and
self-hosted vLLM/Ollama/llama.cpp expose it natively. For Chat Completions, use
[the OpenAI provider](#openai-compatible-models).
```bash
# OpenRouter
export ANTHROPIC_BASE_URL='https://openrouter.ai/api'
export AI_ASSIST_API_KEY='sk-or-...'
export AI_ASSIST_MODEL='anthropic/claude-sonnet-4.6'

# Self-hosted Ollama (disable Anthropic ephemeral caching)
export ANTHROPIC_BASE_URL='http://localhost:11434'
export AI_ASSIST_API_KEY='ollama'
export AI_ASSIST_MODEL='<local-model>'
export AI_ASSIST_ENABLE_CACHE='false'
```
Optional per-role overrides (`AI_ASSIST_SYNTHESIS_MODEL`, `AI_ASSIST_COMPACTION_MODEL`) and
capability overrides for unknown models (`AI_ASSIST_MODEL_MAX_TOKENS`,
`AI_ASSIST_MODEL_CONTEXT_WINDOW`) are documented in `.env.example`.
Set `AI_ASSIST_EFFORT` to `low`, `medium`, `high`, `xhigh`, or `max` to control
request effort on supported models. You can override it for one invocation with
`--effort`; support depends on the selected model and endpoint. When unset,
ai-assist leaves the provider's default unchanged. Setting effort does not change
the model's thinking mode. You can also attach an effort to any model variable
with a `:effort` suffix — including the AWL tiers and the per-role overrides —
e.g. `AI_ASSIST_MODEL=claude-opus-4-8:medium`, `AI_ASSIST_MODEL_LOW=claude-haiku-4-5:no`,
`AI_ASSIST_COMPACTION_MODEL=claude-haiku-4-5:no`. Use `:no` for a model that
rejects the effort parameter. A model var without its own suffix inherits the
session effort; `:no` opts it out. An explicit `AI_ASSIST_EFFORT` or `--effort`
takes precedence.
Run `ai-assist /doctor` to send a cheap live query to every configured model and
effort — and to the jev service when it is configured — and report which work.

### ChatGPT plan

For a local installation with an eligible ChatGPT account, sign in through
your browser and list the model IDs available to that account.

```bash
ai-assist /chatgpt-login
ai-assist /chatgpt-models
```

Set `AI_ASSIST_PROVIDER=chatgpt` and `AI_ASSIST_MODEL` to a listed ID in
the instance’s `.env`. Replace any proxy aliases in tier and role settings.
Run `ai-assist /doctor` to test the configured models. Requests count
toward your plan. This provider uses OpenAI’s public Responses endpoint
and ignores API key and gateway settings.

Tokens are saved locally under the instance’s `chatgpt/` directory with
owner-only file permissions. Keep that directory private and out of version
control. Access tokens refresh on demand. Repeat sign-in if access is revoked.
Use `ai-assist /chatgpt-logout` to revoke the session.
See [Getting Started](docs/getting-started.md#chatgpt-plan) for setup and
[Multiple Instances](docs/MULTI_INSTANCE.md#chatgpt-sign-in-for-a-monitor) for scheduled work.

### OpenAI-compatible models

Anthropic remains the default, including Vertex and custom Messages endpoints.
To use OpenAI Chat Completions, select `openai` and set the model explicitly.
Set `OPENAI_API_KEY` in your environment. For a compatible gateway, also set
`OPENAI_BASE_URL` to its API root, including `/v1` when required.

```bash
export AI_ASSIST_PROVIDER=openai
export AI_ASSIST_MODEL=gpt-4o-mini
ai-assist /doctor
```

Use `--provider openai --model MODEL` for one invocation. In interactive mode,
`/provider` displays the active provider and model. `/provider openai MODEL`
asks before clearing conversation history and switching. Finish background tasks first.

Each provider has its own endpoint and credentials. The OpenAI client uses
`OPENAI_API_KEY`, never the Anthropic key. Use only trusted endpoints. For agent workflows, the gateway
must support streaming and function calls on the selected API.
Use `AI_ASSIST_PROVIDER=responses` for the Responses API with the same key and API root. Explicit prompt cache
breakpoints are specific to Anthropic. Chat Completions maps `:max` to `xhigh`.
Use `:no` when a model rejects reasoning effort.

To keep the main agent on Anthropic and run other work through OpenAI, configure
both sets of credentials and add matching model and provider settings.

```dotenv
AI_ASSIST_PROVIDER=anthropic
AI_ASSIST_PROVIDER_LOW=openai
AI_ASSIST_MODEL_LOW=gpt-4o-mini:no
AI_ASSIST_COMPACTION_PROVIDER=openai
AI_ASSIST_COMPACTION_MODEL=gpt-4o-mini:no
AI_ASSIST_SYNTHESIS_PROVIDER=openai
AI_ASSIST_SYNTHESIS_MODEL=gpt-4o-mini:no
```

The same pattern applies to `MEDIUM` and `HIGH`. Roles and tiers inherit the
active provider unless overridden. If only the high-tier model supplies the
session default, its provider follows unless explicitly overridden.
Compaction sends conversation history to its selected provider. Synthesis sends
knowledge graph data. Choose endpoints authorized to process that information.
Run `/doctor` to check each configured provider, model and effort combination.

**Migrating from LiteLLM** — Both bundled deployments have been removed.
Replace proxy aliases with upstream model IDs and configure a native endpoint.
Existing sandbox instances require [explicit migration](docs/SANDBOX_GUIDE.md#migrating-a-litellm-instance).

📖 **Vertex AI setup:** See [VERTEX_AI_SETUP.md](VERTEX_AI_SETUP.md)

**Personalization** (Optional):

Customize the assistant's personality and communication style:

```bash
uv run ai-assist /identity-init  # Create template
uv run ai-assist /identity-show  # View current settings
```

Edit `~/.ai-assist/identity.yaml` to configure:
- Your name, role, and organization
- Assistant nickname and personality
- Communication preferences (formality, verbosity, emoji usage)
- Work context for better assistance

📖 **Full identity guide:** See [docs/IDENTITY.md](docs/IDENTITY.md)

**Logging** (Optional):

Control logging verbosity for debugging and monitoring:

```bash
# File logging level (default: INFO)
export AI_ASSIST_LOG_LEVEL=DEBUG

# Console logging level (default: WARNING)
export AI_ASSIST_CONSOLE_LOG_LEVEL=INFO
```

Logs are written to: `~/.ai-assist/logs/ai-assist-YYYY-MM-DD.log`

📖 **Logging guide:** See [docs/LOGGING.md](docs/LOGGING.md)

## Usage

### Interactive Mode

Chat with the assistant using a rich terminal interface:

```bash
uv run ai-assist /interactive
# or simply
uv run ai-assist
```

**Features:**
- 🎨 Rich markdown formatting with syntax highlighting
- 📝 Multi-line editing (Esc-Enter for newlines)
- 📚 Command history with search (Ctrl-R)
- ⌨️ Tab completion for commands
- ⚡ Streaming responses in real-time
- 🛑 Cancel streaming with Escape key
- 🧠 Conversation memory with persistent storage in knowledge graph
- 💾 Nightly self-reflection extracts knowledge from conversations

**Built-in Commands:**
- `/status` - Show statistics
- `/model [model[:effort]]` - Show or change the session model
- `/effort [low|medium|high|xhigh|max|no|auto]` - Show or change request effort (`no` sends none)
- `/history` - Recent monitoring history
- `/clear` - Clear conversation memory
- `/clear-cache` - Clear response cache
- `/kg-save [on|off]` - Toggle knowledge graph auto-save
- `@no-kg <query>` - Suppress KG context injection for a single query
- `/kg-viz` - Visualize knowledge graph in browser
- `/awl-viz [script.awl]` - Visualize AWL workflow as interactive flowchart in browser
- `/prompts` - List available MCP prompts with arguments
- `/prompt-info <server/prompt>` - Show detailed prompt info
- `/skill/install <source>@<branch>` - Install an Agent Skill
- `/skill/uninstall <name>` - Uninstall an Agent Skill
- `/skill/update [name]` - Reinstall skill(s) from source (all if name omitted)
- `/skill/list` - List installed Agent Skills
- `/skill/stats` - Show skill usage stats (invocation counts)
- `/skill/search <query>` - Search ClawHub and skills.sh registries
- `/skill/add_env <skill> <VAR>` - Allow an environment variable for a skill's scripts
- `/skill/remove_env <skill> <VAR>` - Remove an allowed env var from a skill
- `/skill/list_env [skill]` - Show allowed env vars for skills
- `/<skill-name> [args]` - Run an installed skill directly (e.g. `/pdf report.pdf`)
- `/plugin/install <source|name>@<branch>` - Install a Claude Code plugin
- `/plugin/uninstall <name>` - Uninstall a plugin
- `/plugin/update [name]` - Reinstall plugin(s) from source (all if name omitted)
- `/plugin/list` - List installed plugins
- `/plugin/search <query>` - Search registered marketplaces for plugins
- `/plugin/marketplace <add <repo> [nickname]|update [name]|list>` - Manage plugin marketplaces
- `/eval-stats` - Show evaluation metrics from query traces
- `/cost [period]` - Show token cost summary (e.g. `/cost 7d`, `/cost 30d`)
- `/plan <task>` - Plan a task before executing (explore → approve → execute)
- `/mcp/restart <server>` - Restart an MCP server (picks up binary updates)
- `/help` - Show help
- `/exit` or `/quit` - Exit

**Security:**

When a command is not on the allowlist, the assistant prompts for confirmation:

```
Allow? [y/N/a(lways)]
```

- **y** - Allow once
- **N** - Deny (default)
- **a(lways)** - Allow and permanently add to the allowlist

**Example queries:**
```
What are the latest failing DCI jobs?
Show me critical Jira tickets in the CILAB project
Find OpenShift 4.19 jobs that failed in the last week
```

### MCP Prompts

Execute MCP server prompts directly with slash commands:

```bash
# In interactive mode
/dci/rca         # Run RCA prompt from dci server
/prompts         # List all available prompts
```

MCP prompts can request arguments interactively and automatically execute with streaming results.

### Agent Skills

Install specialized skills following the [agentskills.io](https://agentskills.io) specification:

```bash
# In interactive mode
/skill/install anthropics/skills/skills/pdf@main     # Install PDF skill from GitHub
/skill/install /path/to/my-skill@main                # Install local skill (absolute, ~, or ./relative path)
/skill/list                                          # List installed skills
/skill/uninstall pdf                                 # Uninstall skill
/skill/search pdf                                    # Search ClawHub and skills.sh
```

**What are Agent Skills?**
- Specialized instructions for Claude following agentskills.io standard
- Automatically loaded into system prompt (no activation needed)
- Can include scripts, references, and assets

**Running a skill as a command:**

Any installed skill can be invoked directly by typing `/<skill-name> [args]`:

```bash
/pdf report.pdf                 # Run the "pdf" skill with an argument
/deploy "us east" v2           # Quoted segments stay grouped
```

Arguments fill `$ARGUMENTS` (full string) and `$1`, `$2`, ... in the skill body.
Built-in commands take precedence over a skill of the same name. A skill can opt
out with `user-invocable: false` in its frontmatter. Type `/` and press Tab to
see installed skill commands.

📖 **Creating personal skills:** See [docs/PERSONAL_SKILLS.md](docs/PERSONAL_SKILLS.md)
- Persistent across sessions

### Claude Code Plugins

ai-assist can install [Claude Code plugins](https://docs.claude.com/en/docs/claude-code/plugins)
to add their bundled Agent Skills and MCP servers, optionally discovered through a
marketplace:

```bash
/plugin/marketplace add owner/marketplace-repo   # Register a marketplace
/plugin/search review                             # Find plugins by name/description
/plugin/install owner/repo@main                   # Install directly from git
/plugin/install my-plugin                          # ...or by name from a marketplace
/plugin/list                                       # List installed plugins
/plugin/uninstall my-plugin                        # Remove a plugin
```

A plugin's skills are namespaced and run as `/<plugin>:<skill>` (or `/<skill>`
when the short name is unique). Bundled MCP servers are merged into ai-assist's
MCP configuration; you are asked to confirm before their processes are launched.

**Not supported:** plugin `agents/` (subagents) and `hooks/` have no equivalent in
ai-assist and are skipped with a notice. See [docs/PLUGINS.md](docs/PLUGINS.md) for
details.

**Example skills:**
- PDF processing (extract text, fill forms, merge)
- DOCX manipulation
- Custom workflow automation
- Domain-specific expertise

**Creating your own skills:**
```bash
mkdir -p my-skill
cat > my-skill/SKILL.md << 'EOF'
---
name: my-skill
description: My custom skill
---

# My Skill Instructions

When the user asks for X, do Y...
EOF

uv run ai-assist
You> /skill/install /path/to/my-skill@main
```

📖 **Skill specification:** See [agentskills.io/specification](https://agentskills.io/specification)

#### Script Execution (Advanced)

Skills can include executable scripts in a `scripts/` directory. **Script execution is disabled by default for security.**

**Enable script execution:**
```bash
export AI_ASSIST_ALLOW_SCRIPT_EXECUTION=true
uv run ai-assist
```

**Security requirements:**
- Skills must declare permission in SKILL.md:
  ```yaml
  allowed-tools: "internal__execute_skill_script"
  ```
- Scripts run in a sandboxed environment:
  - No access to API keys or secrets (environment filtered)
  - Per-skill env var allowlist via `/skill/add_env` (persisted in `~/.ai-assist/skill_env.json`)
  - 30-second timeout limit
  - Output limited to 20KB
  - Directory traversal blocked
  - No shell injection possible

**Example skill with script:**
```markdown
---
name: pdf-tools
description: PDF processing utilities
compatibility: Requires python3, python3-pypdf
allowed-tools: "internal__execute_skill_script"
---

# PDF Tools

Run `scripts/check_fillable_fields.py` to detect form fields.
```

📋 **Security details:** See [SECURITY.md](SECURITY.md) for the complete security model

#### Context Window

Claude 4.6+ models (Opus 4.6, Opus 4.7, Sonnet 4.6) have native 1M token context windows — no opt-in or extra configuration needed.

#### Adaptive Context Limits

Truncation limits scale automatically with the context window. By default, each message is limited to 5% of the context window and total messages to 60%.

You can tune these percentages via environment variables:

```bash
export AI_ASSIST_MESSAGE_LIMIT_PCT=5      # Max % of context per message (1-20, default: 5)
export AI_ASSIST_TOTAL_MESSAGES_PCT=60    # Max % of context for all messages (20-80, default: 60)
export AI_ASSIST_RESERVE_PCT=25           # Reserve % for system prompt + output (10-40, default: 25)
```

### Monitoring Mode

Run periodic monitoring with automated checks:

```bash
uv run ai-assist /monitor
```

- Runs actions from `~/.ai-assist/event-schedules.json`
- Auto-saves findings to knowledge graph
- Hot-reloads when schedules or actions change (FileWatchdog)
- Sends notifications on important updates
- Handles laptop suspension gracefully (catches up missed runs)
- **Executes scheduled one-shot actions** (event-driven, no polling)

**Create monitors via interactive mode:**
```bash
uv run ai-assist
You: Create a monitor to check for failed DCI jobs every 5 minutes
```

**Enable notifications for periodic tasks:**

Add `notify` and `notification_channels` to any action in `event-event-schedules.json`:

```json
{
  "version": "2.0",
  "actions": [
    {
      "name": "critical-failures",
      "prompt": "Check for critical DCI failures",
      "trigger": {"type": "interval", "every": "1h"},
      "notify": true,
      "notification_channels": ["desktop", "file"]
    },
    {
      "name": "daily-summary",
      "prompt": "Summarize yesterday's DCI jobs",
      "trigger": {"type": "schedule", "at": "9:00", "days": "weekdays"},
      "notify": true,
      "notification_channels": ["console"]
    }
  ]
}
```

Recurring `schedule` triggers use local time by default. Add `"timezone": "UTC"`
or an IANA name such as `"Europe/Paris"` inside `trigger` to interpret both
the time and the weekdays in that zone. See [recurring schedules](docs/SCHEDULED_ACTIONS.md#recurring-schedules).

Scheduling tools reject unknown fields, unsupported time zones and invalid
times before writing. A one-time trigger needs a future local date and time.

When `notify` is true, you'll receive notifications on task completion via:
- **desktop**: System notifications (notify-send on Linux)
- **file**: Append to `~/.ai-assist/notifications.log`
- **console**: Display in /monitor output
- Interactive mode automatically shows notifications from any channel in the TUI
- Recent notifications (last 15 min) are injected into the interactive agent's context, so you can ask follow-up questions

### Event-Driven Actions

React to external events via MQTT, D-Bus, filesystem changes, or a local MCP event bridge. Actions in `~/.ai-assist/event-event-schedules.json` use a unified **trigger + prompt** model. D-Bus triggers support per-trigger bus selection (`system` or `session`).

**Example: USB device monitoring**

```json
{
  "event_sources": { "dbus": {} },
  "actions": [
    {
      "name": "USB Filesystem Mounted",
      "trigger": {
        "type": "dbus",
        "interface": "org.freedesktop.DBus.Properties",
        "signal": "PropertiesChanged",
        "bus": "system",
        "payload_contains": "MountPoints"
      },
      "prompt": "A USB filesystem was just mounted. Describe the device.",
      "notify": true,
      "notification_channels": ["desktop", "console", "file"]
    }
  ]
}
```

**Example: "Welcome back" briefing on screen unlock**

```json
{
  "actions": [
    {
      "name": "Screen Locked",
      "trigger": {
        "type": "dbus",
        "interface": "org.gnome.ScreenSaver",
        "signal": "ActiveChanged",
        "bus": "session",
        "payload_contains": "True"
      },
      "prompt": "Save the current timestamp to the report screen-lock-time."
    },
    {
      "name": "Welcome Back Briefing",
      "trigger": {
        "type": "dbus",
        "interface": "org.gnome.ScreenSaver",
        "signal": "ActiveChanged",
        "bus": "session",
        "payload_contains": "False"
      },
      "prompt": "The user just unlocked their screen. Read the screen-lock-time report, check recent notifications, and give a brief summary of how long they were away and what happened.",
      "notify": true,
      "notification_channels": ["desktop", "console", "file"]
    }
  ]
}
```

**Example: React to new files in a directory**

```json
{
  "event_sources": { "file": {} },
  "actions": [
    {
      "name": "New PDF downloaded",
      "trigger": { "type": "file", "path": "~/Downloads/*.pdf" },
      "prompt": "A PDF was just downloaded. Summarize it.",
      "notify": true,
      "notification_channels": ["desktop", "console"]
    }
  ]
}
```

File triggers support exact paths (`/etc/app/config.json`), directories (`~/Downloads` — any file change), and glob patterns (`~/Downloads/*.pdf`).

**Example: react to an event from a local MCP server**

This is useful when a provider exposes its own event stream, but ai-assist is
behind a firewall. Run an MCP server locally that keeps an outbound connection
to the provider and translates provider events into MCP event notifications.
No inbound webhook or public ai-assist endpoint is needed.

The trigger is generic: `server` is the configured MCP server name and `event`
is the event name it exposes. `arguments` is optional and can be used by a
bridge that supports server-side filtering.

```json
{
  "event_sources": { "mcp": {} },
  "actions": [
    {
      "name": "New provider event",
      "trigger": {
        "type": "mcp",
        "server": "provider",
        "event": "resource.changed",
        "arguments": {}
      },
      "prompt": "Fetch the referenced email, summarize it, and identify any action needed.",
      "notify": true,
      "notification_channels": ["desktop", "console", "file"]
    }
  ]
}
```

Include `file` when the result should appear in an interactive ai-assist
session: it is the shared notification channel used by `/monitor` and the TUI.

The bridge should send only identifiers and event metadata; the action fetches
contents through ordinary MCP tools. See the Recipes section of the website for
provider-specific setup guides.

**Trigger types**: `interval`, `schedule`, `interval_range`, `once`, `mqtt`, `dbus`, `file`, `mcp`

**Event filtering**: `payload_contains` and `payload_regex` filter events before execution. Burst signals are debounced (3s window).

**Optional dependencies**: `pip install ai-assist[mqtt]` for MQTT, `pip install ai-assist[dbus]` for D-Bus. File watching uses the `watchdog` library (included by default).

The agent can also create/update/delete actions at runtime via built-in tools (`internal__create_action`, `internal__list_actions`, etc.).

### Scheduled Actions

Schedule one-time future actions that execute automatically with notifications:

```bash
uv run ai-assist /interactive
You: Remind me in 2 hours to check the DCI job status for job-456
```

The agent will:
- Schedule the action for execution in 2 hours
- Execute it automatically when due (via `/monitor` process)
- Send desktop notification + file log when complete

**Supported Time Formats:**
- `in X hours/minutes/days` - Relative time
- `tomorrow at 9am` - Next day specific time
- `next monday 10:00` - Specific day and time

**Notification Channels:**
- **desktop**: System notifications (notify-send on Linux)
- **file**: Append to `~/.ai-assist/notifications.log`
- **console**: Display in /monitor output
- **TUI**: Automatically displayed in interactive mode (watches notification log)

**Agent Decision Making:**
The agent intelligently decides how to execute scheduled actions:
- "Remind me to watch TV" → Simple notification (no agent query)
- "Tell me what's in my Gmail inbox" → Query via agent, notify with results
- "Check failed jobs and save report" → Query via agent, save to report

**View scheduled actions** (one-time actions live in `event-schedules.json` with the other actions):
```bash
jq '.actions[] | select(.trigger.type == "once")' ~/.ai-assist/event-schedules.json
```

Once a one-time action has run (or its time passed more than 24 hours ago without running), it is moved to `~/.ai-assist/event-schedules-archive.jsonl`.

**View notification history:**
```bash
tail -f ~/.ai-assist/notifications.log
```

**⚠️ Important:** The `/monitor` process must be running for scheduled actions to execute:
```bash
uv run ai-assist /monitor  # Keep running in background

# Or install as a persistent systemd user service:
ai-assist /service install          # default instance (~/.ai-assist)
ai-assist /service install ~/.iris  # additional instance
```

**Note:** Systemd user services only run while you're logged in. To start services at boot:
```bash
sudo loginctl enable-linger $USER
```

See [docs/MULTI_INSTANCE.md](docs/MULTI_INSTANCE.md#systemd-services) for details.

#### Sandbox Instances (Container Isolation)

For an instance with an internal network, use
`ai-assist /sandbox init offline --features=git,dci,vertex,egress-proxy`.
This experimental feature also drops the agent's Linux capabilities and
prevents privilege escalation. For a coding sandbox with a model gateway, DCI, and
GitHub, include all four destinations at creation:

```sh
ai-assist /sandbox init coding --features=git,dci,egress-proxy \
  --egress-host="${MODEL_HOST:?Set MODEL_HOST to your model gateway hostname}:secrets_only" \
  --egress-host=api.distributed-ci.io:full_dlp \
  --egress-host=github.com:full_dlp \
  --egress-host=api.github.com:full_dlp
```

Git over HTTPS uses `github.com`; GitHub API requests use `api.github.com`.
Both receive outbound content inspection. Add the `gh` feature if the agent
also needs GitHub CLI credentials. Explicit host options define the entire
allowlist. You can instead select the shipped policy with `--egress-policy=default`.
The [coding-agent deployment policy](examples/coding-agent-egress.json) is an
opt-in example. Select it with `--egress-policy=examples/coding-agent-egress.json`
from the checkout and enable `dci,egress-proxy`. It gives the DCI sidecar
exclusive access to Red Hat Jira, disables that sidecar's GitHub tools, and
refuses Jira links and configured internal ticket keys in GitHub publications.
The example also inspects requests to the Zuul log gateway used by the coding workflow.
Its `github_git_only` setting reserves repository-content and ref writes for
inspected HTTPS Git pushes. GitHub API reads and PR, review and comment operations
remain available. The proxy accepts listed editorial REST routes and parses
GraphQL operations before forwarding them. Other API mutations, including
merges and workflow dispatches, are refused in this deployment.
Set `JIRA_EMAIL` and `JIRA_API_TOKEN` in the instance's `.env` for Jira reads.
An operator-provided JSON file in the same format is also accepted. With
neither option the allowlist is empty. Init resolves configured hosts to public IPv4 addresses and prepares
the embedding cache before starting the isolated stack. Every start re-resolves
those addresses and keeps the pinned ones when DNS is unavailable or no longer
returns public IPv4 addresses, so a transient resolver outage cannot block
startup. Rootless network
guards own the workload network namespaces and record refused direct packets
before the kernel rejects them. Containers in the same sandbox instance can
communicate directly on any port; external traffic still follows the egress
policy. SSH-agent and host D-Bus mounts are incompatible
with this mode. The host kernel must provide `nfnetlink_queue`. On an internal
network without DNS (such as RHEL 8 Podman CNI), pass
`--egress-subnet=10.89.1.0/24` at init. Choose a private IPv4 subnet unused
by host routes or other container networks. On hosts that retain old CNI bridges,
inspect routes with `podman unshare --rootless-netns ip -4 route` and select a
separate unused upstream range with `--egress-upstream-subnet=CIDR`. The sandbox assigns service addresses
and maps each allowed hostname to the inspector. Rebuild the base image with `make sandbox-build` to install
the firewall tools. The generated
mitmproxy sidecar terminates client TLS using a private per-instance CA and
verifies the upstream certificate. Only this sidecar has an upstream network.
Append a profile to an allowed host, for example
`--egress-host=api.github.com:full_dlp`. `full_dlp` scans credentials and
internal identifiers, `secrets_only` scans credentials, and `none` permits
the body without inspection. For inspected destinations the proxy checks the
request path, query, regular HTTP headers, and body. It passes the values of
`Authorization` and `X-API-Key` to the approved destination for authentication.
File-backed GitHub comments and API requests are checked as they leave the
sandbox. Outside an inspected sandbox, this feature provides no content check.
Unsupported inspected encodings, HTTP trailers, and multipart uploads are
refused. For GitHub pushes with thin packs, the proxy can retrieve existing blob
bases from the pinned GitHub API, verify their Git object IDs, reconstruct the
outgoing objects, and inspect them. Ordinary `git push` commands work without
special Git settings. A push is refused if a base cannot be retrieved or inspected.
The policy and CA key stay outside the
workspace. Run `ai-assist /sandbox status <name>` for the policy location;
request decisions are in the instance's `audit/egress.jsonl`. Starting an
instance re-resolves its pinned upstream addresses, so a moved destination
needs no operator action. Recreate the instance to change the allowed hosts;
existing relay instances retain
their generated configuration until recreated.

Inject any existing host directory read-only with
`ai-assist /sandbox mount add <instance> <host-directory> <container-path>`.
`/sandbox mount list <instance>` shows bindings, and
`/sandbox mount remove <instance> <container-path>` removes one without touching its contents. Git,
content updates, and workflow coordination belong to the orchestration layer.
See [read-only directory mounts](sandbox/README.md#read-only-directory-mounts).
For a complete walkthrough that combines the DCI sidecar, inspected egress, and
host-owned read-only sources, see [docs/SANDBOX_GUIDE.md](docs/SANDBOX_GUIDE.md).

Run ai-assist in isolated podman-compose stacks with per-service credential isolation.
Each MCP server runs in its own container and only sees its own secrets:

```bash
# Build container images
make sandbox-build                                         # base + dci-mcp-server
make sandbox-build-dev                                     # dev profile (adds Go, Ansible, uv, shellcheck, yamllint)

# Create and configure an instance
ai-assist /sandbox init my-agent                          # all features, base image
ai-assist /sandbox init my-agent --features=ssh,git       # only ssh and git
ai-assist /sandbox init my-agent --image=ai-assist-dev    # use dev image with extra tools
ai-assist /sandbox init my-agent --timezone=America/New_York  # schedules fire in this zone (default: the host's)
cp ~/.ai-assist-instances/my-agent/.env.example ~/.ai-assist-instances/my-agent/.env
# Edit .env with credentials, edit sandbox/.ai-assist/identity.yaml

# Run queries, AWL scripts, or monitoring in the sandbox
ai-assist /sandbox run my-agent /query "What failed today?"
ai-assist /sandbox run my-agent /run workflow.awl
ai-assist /sandbox run my-agent /monitor

# Manage instances
ai-assist /sandbox list
ai-assist /sandbox stop my-agent
ai-assist /sandbox delete my-agent

# Install as a persistent systemd service (runs /monitor)
ai-assist /sandbox service my-agent install
ai-assist /sandbox service my-agent status
ai-assist /sandbox service my-agent logs -f
ai-assist /sandbox service my-agent stop
ai-assist /sandbox service my-agent remove
```

Available features: `ssh` (agent forwarding), `gpg` (commit signing), `git` (gitconfig), `gh` (GitHub CLI), `dci` (DCI MCP server), `dbus` (session bus), `web` (web search and fetch).

Set `AI_ASSIST_PERMISSION_MODE` to `manual` (default), `auto`, or `autonomous`.
Auto mode skips approval for conservative local development operations and asks
for unknown or external side effects. In interactive mode, `/mode` displays or
temporarily changes the mode. `autonomous` is accepted only in an ai-assist
sandbox and removes ai-assist command/path approval checks; it can use every
credential, mount, MCP server, and network capability enabled for that sandbox.
Vertex AI (gcloud) is always included. Default: `git,dci,vertex`. Without `web`, the web
search and fetch tools are disabled in the sandbox, so an autonomous agent cannot send
what it is working on to third-party search providers.

Image profiles allow different toolchains per workload. The base image (`ai-assist-sandbox`) has only runtime essentials.
Custom profiles in `sandbox/profiles/` extend it — e.g. `ai-assist-dev` adds Go, Ansible, Python dev tools, shellcheck, and yamllint.

Instance directory layout:
```
~/.ai-assist-instances/my-agent/
  compose.yaml          # host-only: stack definition
  .env                  # host-only: credentials (never mounted)
  sandbox/              # bind-mounted into the ai-assist container
    .ai-assist/         # config, state, logs, KG
    reports/            # output reports
    workspace/          # agent working area
```

MCP servers connect via SSE transport instead of stdio. Configure with `url` in `mcp_servers.yaml`:
```yaml
servers:
  dci:
    url: "http://dci-mcp-server:8001/sse"
```

The instances root directory is configurable via `AI_ASSIST_INSTANCES_DIR` (default: `~/.ai-assist-instances`).

#### Dev Stacks (per-repo services and environment)

A repository can declare the development stack its tests need in
`.ai-assist/stack.yml`; the sandbox picks it up from the clones under the
instance workspace (host `sandbox/workspace/<org>/<repo>`,
`/workspace/workspace/<org>/<repo>` in the container) on every start, so an
agent that clones the repo gets its services without a new sandbox. Instance
creation records its parameters in `init.json`; starting an instance
re-renders `compose.yaml` from them plus the workspace manifests — keeping
`/sandbox mount add` bindings and any deployment tuning such as a pinned
`userns_mode` — so editing or deleting a manifest takes effect on the next
start. Instances created
before this feature have no `init.json` and must be recreated before a stack
manifest can be applied.

```yaml
version: 1

packages: [postgresql-server]           # dnf, baked into an image layer

python:
  requirements: [psycopg[binary]>=3.1]  # pip, baked into the same layer
  extra_path: [/workspace/workspace/dci-control-server]  # importable sibling

services:
  postgres:
    image: docker.io/library/postgres:16
    cap_add: [CHOWN, SETUID, DAC_OVERRIDE]  # entrypoint-managed images need their own profile
    env: {POSTGRES_DB: dci}
    health: pg_isready -U postgres
    seed: pg_restore -h postgres -U postgres -d dci /stack/tests/data/restore.dump

env:
  SQLALCHEMY_DATABASE_URI: postgresql://postgres@postgres/dci

egress:                                 # requests — need operator approval
  - host: api.distributed-ci.io
    profile: full_dlp

check:
  - pg_isready -h postgres
  - pytest tests/shell_commands/test_resolver.py -q
```

- `services` are compose sidecars next to the sandbox's own: same network
  (with DNS, so `postgresql://...@postgres/...` resolves), same egress
  guarding when the instance has the egress-proxy feature, and health-gated
  startup. `health` is the command the container must satisfy before the
  sandbox reports the service ready.
- Images whose entrypoint manages privileges themselves (postgres, most
  databases) cannot run under the sandbox's blanket `cap_drop: ALL` +
  `no-new-privileges` hardening; declare `user` and/or `cap_add` on the
  service to run it with its own profile — for the official postgres image
  the verified pairing is `cap_add` only (the entrypoint runs as
  container-root and switches to its own account), while `user: "26:26"`
  pairs with the RHEL image and its registry.redhat.io credentials. The
  service's network namespace stays egress-guarded either way.
- `seed` runs once the service is healthy, in a one-shot container of the
  same image sharing the service's network namespace (reach it as
  `localhost`), with the repo mounted read-only at `/stack`. It reruns on
  every start, so it must be idempotent.
- `env` is exported to the ai-assist container (and to every command it
  runs). Keys reserved for the sandbox runtime — credentials, proxies,
  `PATH`/`HOME`/`TZ` — are refused.
- `packages` and `python.requirements` are installed at **build time**: on
  every start the sandbox builds an image layer on top of the instance image
  (`dnf install` + `pip install`) and runs the agent container from it. The
  layer is cached by manifest hash + base image id, so the first start of a
  stack is slower and every later start — including on another instance with
  the same stack — reuses it without rebuilding. Building happens on the
  host, so no PyPI or distro egress is opened inside the sandbox. A build
  failure degrades to the base image: the reason is recorded in `stack.json`
  and warned about instead of blocking the agent.
- `python.extra_path` entries become `PYTHONPATH`.
- `egress` entries are destination *requests* (`host` + `profile`): they take
  effect only when the operator pre-approves the exact host and profile in
  the `stack_destinations` mapping of the egress policy (the file passed to
  `--egress-policy`, or `ai_assist/sandbox_templates/egress_rules.json` by
  default). Approved destinations are pinned into the instance's
  `egress/policy/policy.json` like any other and stay current through the
  start-time refresh; a request that no longer has a matching manifest — or
  approval — is removed again on the next start. The operator's own
  destinations are never touched. Refused requests never block the start:
  they are recorded in `stack.json` and warned about, so the manifest alone
  can never open an egress hole.
- `check` is the machine-readable contract that the stack works: gate AWL
  tasks on them instead of probing by trial and error.

A deployment-tested reference manifest lives at
[examples/python-dciclient-stack.yml](examples/python-dciclient-stack.yml):
it runs python-dciclient's integration suite (32/33 in ~28s on the pilot
sandbox) against a stack-provisioned PostgreSQL 16, with dci-control-server
imported in-process via `extra_path`. Its header records the live-run notes —
the required gevent dependency, the environment variable
dci-control-server reads, and the one test that needs an operator-approved
egress destination (`dci-files.s3.amazonaws.com`), the natural acceptance
test for that flow.

The applied state lives in `sandbox/.ai-assist/stack.json`: per-service
`status` (`ready`/`unavailable`) with a `reason`, the seed result, the applied
image layer, the egress approvals and refusals, and each manifest's check
commands. A service that cannot start is recorded there and warned about
instead of blocking the agent, so it can state the limitation. With the
instance installed as a systemd service, a service with a `health` command
blocks startup until it is healthy (the unit waits for it); a service without
one is never waited for, and the unit allows 15 minutes of start time so a
first-time image build is not cut short.

Trust model: manifests come from the repositories the agent works on, which
are not trusted to open egress holes or to pick arbitrary image content.
Egress requests flow only through the operator-curated `stack_destinations`
allowlist; `packages` and `python.requirements` are restricted to plain
package names and requirement specifiers. A manifest that cannot be parsed
fails the start with `Sandbox cannot start:` and a named reason; provisioning
failures (image build, DNS) degrade with a recorded reason instead.

#### MCP Prompts in Tasks

Execute MCP prompts directly from periodic tasks for consistent, automated workflows:

**Natural Language (Traditional):**
```json
{
  "tasks": [
    {
      "name": "System Check",
      "prompt": "Find failures in the last 24 hours",
      "interval": "1h"
    }
  ]
}
```

**MCP Prompts (New):**
```json
{
  "tasks": [
    {
      "name": "Daily RCA Report",
      "prompt": "mcp://dci/rca",
      "prompt_arguments": {
        "days": "1",
        "status": "failure"
      },
      "interval": "8:00 on weekdays"
    }
  ]
}
```

**Format:** `mcp://server_name/prompt_name`

**Benefits:**
- Direct execution - no interpretation needed
- Consistent results - same prompt, same output
- Argument support - pass structured data
- Less token usage - no translation layer

**Creating via Interactive Mode:**
```bash
uv run ai-assist /interactive

# Natural language task
You: Create a task to check for failures every hour

# MCP prompt task (be specific about format)
You: Create a task named "Weekly Report" that runs mcp://tpci/weekly_report
     with argument "for" set to "Semih" at 10:45 on monday
```

**Discovery:**
```bash
uv run ai-assist /interactive

# List all prompts with their arguments
/prompts

# See detailed info about a specific prompt (arguments, descriptions, examples)
/prompt-info tpci/weekly_report
```

See `.ai-assist/event-schedules.json.example` for complete examples.

### One-off Queries

```bash
uv run ai-assist /query "What are the top 5 failing DCI jobs today?"
```

### AWL Workflows

Run multi-step agent workflows using AWL (Agent Workflow Language) scripts:

```bash
uv run ai-assist /run workflow.awl
uv run ai-assist /run workflow.awl project=CILAB days=7
```

A script already running in another session is reported as a non-execution error.
Scheduled actions report failed AWL workflows as failures, including failed goal cycles.
A successful goal cycle can leave the goal active for a later cycle.

Initial variables can be passed as `key=value` arguments and are available as `${key}` in the script.

AWL scripts define intent-driven workflows where the agent autonomously selects tools:

```
@start

@task find_handlers @no-kg model=low
Goal: Find HTTP handlers defined in the repository.
Expose: handlers
@end

@if len(handlers) > 0

@loop handlers as handler limit=5 collect=summaries(handler_summary)

@task inspect_handler @no-history model=medium
Goal: Understand what ${handler} does.
Expose: handler_summary
@end

@end

@end

@end
```

Task parameters:
- `@no-kg`, `@no-history`, `@continue-on-failure` — context and error handling hints
- `max_tool_calls=N` — override tool call budget (default: 100)
- `max_time=N` — task time budget in seconds (unlimited when omitted)
- `command_timeout=N` — starting timeout in seconds for commands in this task; the agent can request longer on a later call if task time remains
- `model=<level>` — capability level for this task: `low`, `medium`, `high`, or `default` (omitting `model=` uses `default`, the session model); each maps to a concrete model via `AI_ASSIST_MODEL_LOW`/`_MEDIUM`/`_HIGH`, falling back to `AI_ASSIST_MODEL`; `default` and `high` fall back to each other; validated at load time
- `effort=<level>` — request effort for this task: `low`, `medium`, `high`, `xhigh`, `max`, or `no` (send none); inherits the configured effort when omitted

Loops support `collect=<var>` to accumulate results across iterations (map-reduce pattern). Use `collect=<var>(<fields>)` to capture only specific fields.

See [docs/AWL_SPECIFICATIONS.md](docs/AWL_SPECIFICATIONS.md) for the full language reference.

Visualize any AWL workflow as an interactive flowchart diagram in the browser:

```bash
uv run ai-assist /awl-viz workflow.awl    # Visualize a specific script
uv run ai-assist /awl-viz                 # Discover and select from available scripts
```

The visualization shows task blocks connected by arrows with variable names on edges, if/else decision diamonds, loop clusters with back-arrows, and mouse-over tooltips with full task details.

### Self-Improvement Workflow

ai-assist ships a workflow that reads its own logs and configuration and proposes fixes for your workflows, skills, scheduled actions, allowlists and ai-assist itself:

```bash
uv run ai-assist /run workflows/self-improvement/self-improvement.awl days=14
```

It changes nothing: the report in `~/ai-assist/reports/self-improvement-report-<date>.md` ranks the findings and ends with the proposals (short diffs, allowlist and scheduled-actions copies, ai-assist issue drafts), each checked by a deterministic gate before you review it. It also reports shell commands an internal tool could run, output piped into `head`/`cut`/`tail` and pipelines that may hide a failure, inline scripts a tool could replace, and the security questions you had to answer (including website screenshot approvals by origin). Record what a finding really was (real, fixed, won't fix, false positive) with the `self-improvement-review` skill, or by telling the agent: dismissed findings stay quiet, fixed ones that come back are reported as regressions. See [docs/SELF_IMPROVEMENT.md](docs/SELF_IMPROVEMENT.md).

### Knowledge Graph

Query temporal data and track changes:

```bash
uv run ai-assist /kg-stats              # View statistics
uv run ai-assist /kg-changes 24         # Changes in last 24 hours
uv run ai-assist /kg-asof '2026-02-04'  # Historical state
uv run ai-assist /kg-show <id>          # Entity details
uv run ai-assist /kg-viz                # Visualize graph in browser
uv run ai-assist /kg-late 60            # Late discoveries (>60 min lag)
```

The knowledge graph automatically stores:
- DCI jobs and components
- Jira tickets and status history
- Entity relationships
- Temporal changes (when created vs. when discovered)
- Conversation exchanges (user/assistant pairs)

**KG Synthesis**: A built-in scheduled task (`kg-synthesis`) runs at 22:00 on weekdays to snapshot new or changed reports and discover connections between knowledge-graph entities. Extracting structured knowledge (preferences, lessons, context, rationale) from conversations is handled separately, at compaction/`/clear`/exit (see below). The schedule is configurable in `event-schedules.json`.

**Compaction-time learning**: In interactive sessions, when the conversation is compacted, when you run `/clear`, or when you exit the session, durable facts you've stated — such as where a piece of code lives — are extracted into the knowledge graph in the background, so the assistant doesn't "forget" them as the context grows and short sessions still contribute knowledge. Re-stating a fact supersedes the previous entry as a new version — including its temporal history — instead of piling up duplicates. On exit, ai-assist sends only new exchanges for extraction and waits up to five seconds for the model. It saves returned facts before closing the graph. Explicit validity dates let a future change coexist with the current fact. If the model times out, your saved conversation remains available.

**Learning Reinforcement**: Synthesized knowledge from the KG is automatically injected into the system prompt:
- **User preferences** are always present so the assistant remembers your communication style and choices
- **Lessons learned, project context, and decision rationale** are injected when semantically relevant to the current query (matched by meaning, not just keywords)
- **Related entities** are pulled in with each match, following the connections discovered by `kg-synthesis` (e.g. a matching lesson now brings along the context it was caused by)

**Auto Context Injection**: When you ask a question, relevant KG entities are automatically surfaced in the system prompt using semantic similarity, giving the assistant immediate context without needing to search.

**Suppressing KG Context**: Prefix any query with `@no-kg` to suppress all KG injection (preferences, learnings, auto-context) for that single query. The model will answer without any prior KG knowledge. KG saving and synthesis remain active.

## Available Tools

### Vision and screenshots

A text-only agent can ask a separate model to inspect images. Each feature
is off by default. Set only the options you need in the instance’s `.env`.

```dotenv
AI_ASSIST_VISION_PROVIDER=openai
AI_ASSIST_VISION_MODEL=gpt-4o-mini:no
AI_ASSIST_VISION_DIR=~/ai-assist/reports/screenshots
AI_ASSIST_SCREENSHOT_WEB=true
AI_ASSIST_SCREENSHOT_WINDOW=true
```

| Tool | What it does |
|---|---|
| `internal__analyze_image` | Answer a question about one image |
| `internal__extract_image_text` | Transcribe visible text using the vision model |
| `internal__compare_images` | Describe changes between two images |
| `internal__screenshot_web` | Save a viewport, full page, CSS element or rectangular region |
| `internal__screenshot_window` | Ask you to select a Linux or macOS window for one screenshot |

For macOS window capture, use the built-in picker with no extra dependencies.
For Linux window or web capture, install `uv sync --extra screenshots`. For web pages, also run
`uv run --extra screenshots playwright install chromium --only-shell`.
Start with `uv run --extra screenshots ai-assist /interactive`. For example,
ask “Capture the heading on https://example.org using the CSS selector h1
and save the PNG for review.”

For a new website, approve once with `y`, remember the origin with `a`, or
deny with Enter. Optionally pre-approve sites with `AI_ASSIST_SCREENSHOT_ORIGINS`.

Captures stay on disk until you remove them. Analysis sends image data to
the configured vision provider and returns text to the agent. Use a dedicated
directory and review [setup, permissions and limits](docs/getting-started.md#vision-and-screenshots)
before enabling these tools.

### Built-in Tools

**Report Management:**
- `write_report` - Create/overwrite markdown report
- `append_to_report` - Add content to report
- `read_report` - Read report content
- `list_reports` - List all reports
- `delete_report` - Delete report

Reports are stored in `~/ai-reports/` (configurable via `AI_ASSIST_REPORTS_DIR`).

**Action Management:**
- `create_action` - Create periodic or event-driven action
- `list_actions` - List all actions
- `update_action` - Update action properties
- `delete_action` - Remove action
- `enable_action` - Enable/disable action
- `get_action_status` - Get action execution status

Actions stored in `~/.ai-assist/event-event-schedules.json` with hot-reload support.

**Planning:**
- `think` - Planning and reasoning scratchpad for complex multi-step tasks

**JSON Processing** (requires `jq` installed):
- `json_query` - Query or transform JSON files using jq filter expressions
- `transform` - Run a short Python payload over one file (parse, count, reshape) instead of `python3 -c` or awk: preloaded modules only, no file, write, process or network access, no permission prompt (see [SECURITY.md](SECURITY.md#10-transform-tool-confinement))
- `__jq_filter` parameter - Apply a jq filter inline on any tool call (no file needed)

**Web Tools:**
- `web_fetch` - Fetch an http(s) URL and return the readable article as markdown/text. Keyless; pass `__save_to_file` to keep large pages in full
- `web_search` - Search the web for ranked results (and a synthesized answer when the provider supports it). Works keyless via DuckDuckGo

Both tools use a **pluggable provider** system, auto-selected by which keys are configured (or forced via `AI_ASSIST_WEB_SEARCH_PROVIDER` / `AI_ASSIST_WEB_FETCH_PROVIDER`):

| | Keyless | Keyed (set the env var to enable) |
|---|---|---|
| **Search** (priority order) | SearXNG (`AI_ASSIST_SEARXNG_URL`), DuckDuckGo | Tavily (`TAVILY_API_KEY`), Brave (`BRAVE_API_KEY`), Exa (`EXA_API_KEY`), Perplexity (`PERPLEXITY_API_KEY`) |
| **Fetch** (auto: HTTP → Firecrawl → Tavily) | HTTP (trafilatura extraction, markdownify fallback) | Firecrawl (`FIRECRAWL_API_KEY`, for JS/anti-bot pages), Tavily extract |

Search priority: Tavily > Brave > Exa > Perplexity > SearXNG > DuckDuckGo. Fetch is cost-aware — free HTTP is tried first, and keyed providers escalate only for pages HTTP can't retrieve (e.g. 403 from anti-bot protection). See `.env.example` for all variables.

**Web research skill:** the repo ships a `web-research` Agent Skill that turns a question into a cited, multi-source report. It runs the search → read → synthesize loop in a **background task** (so fetched pages stay out of your conversation) and saves the result as a report. Install and use it with:

```bash
/skill/install ./skills/web-research@main    # from the repo root
/web-research "compare Postgres vs MySQL for time-series workloads"
```

**Filesystem Tools:**
- `read_file` - Read files with line-range support
- `write_file` - Write content to files (creates parent directories)
- `edit_file` - Surgical string replacement in files (exact match, must be unique)
- `search_in_file` - Regex search in a file or a directory tree (ignore case, invert, count, only matching, matching files, context lines)
- `create_directory` - Create directories
- `list_directory` - List directory contents or recursively find names (long format, sorting, depth and result limits)
- `path_stat` - Check exact paths or globs for existence, type and size
- `execute_command` - Execute bash commands with an optional `timeout` in seconds; omitted timeout is 30 seconds for unattended commands, unlimited for interactive commands, or the AWL task's `command_timeout`. Explicit timeouts work in both modes. The maximum is `AI_ASSIST_COMMAND_TIMEOUT_MAX` (900 seconds by default). A command that cannot fit in its AWL task's remaining `max_time` is rejected before starting. Output limits (`max_output_lines`, `from_end`, `max_line_chars`) replace `| head`, `| tail` and `| cut` without hiding the exit code, one-time hints steer output reduction and inline data transforms to native tools, and a pipeline whose last command succeeds while an earlier one failed is reported

### MCP Server Tools

All tools from configured MCP servers are automatically available. Configure servers in `~/.ai-assist/mcp_servers.yaml`:

```yaml
servers:
  dci:
    command: "uvx"
    args: ["--from", "dci-mcp-server", "dci-mcp-server"]
    env:
      DCI_CLIENT_ID: "${DCI_CLIENT_ID}"
      DCI_API_SECRET: "${DCI_API_SECRET}"
```

See `.ai-assist/mcp_servers.yaml.example` for templates.

#### Remote HTTP MCP servers with OAuth

For a Streamable HTTP server that requires OAuth, set both `transport` and
`oauth`. On first connection ai-assist opens a browser for authorization and
stores the resulting tokens privately in the active configuration directory.

```yaml
servers:
  tradingview:
    url: "https://mcp.tradingview.com/mcp"
    transport: streamablehttp
    oauth: true
    # TradingView's OAuth metadata can intermittently omit this endpoint.
    oauth_registration_endpoint: "https://www.tradingview.com/mcp/oauth/register"
    oauth_callback_port: 8765
    oauth_authorization_endpoint: "https://www.tradingview.com/mcp/oauth/authorize"
    oauth_token_endpoint: "https://www.tradingview.com/mcp/oauth/token"
```

For a separate instance configuration, for example `~/.iris`, launch with:

```bash
AI_ASSIST_CONFIG_DIR="$HOME/.iris" ai-assist /interactive
```

Some providers, including Google Workspace, require an OAuth client that you
create yourself rather than dynamic client registration. Keep its credentials
in the environment and reference them from the server configuration:

```yaml
servers:
  google-drive:
    url: "https://drivemcp.googleapis.com/mcp/v1"
    transport: streamablehttp
    oauth: true
    oauth_callback_port: 8765
    oauth_authorization_endpoint: "https://accounts.google.com/o/oauth2/v2/auth"
    oauth_token_endpoint: "https://oauth2.googleapis.com/token"
    oauth_normalize_root_issuer: true
    oauth_assume_authorization_response_issuer: true
    oauth_client_id: "${GOOGLE_MCP_CLIENT_ID}"
    oauth_client_secret: "${GOOGLE_MCP_CLIENT_SECRET}"
    oauth_scopes:
      - "https://www.googleapis.com/auth/drive.readonly"
      - "https://www.googleapis.com/auth/drive.file"
```

`oauth_client_secret` supports environment-variable expansion. When connecting
several OAuth servers at once, give each a distinct `oauth_callback_port` and
register every corresponding `http://127.0.0.1:PORT/callback` URI with the
provider. `oauth_scopes` is optional but required by providers, such as Google,
that do not advertise their requested scopes through MCP OAuth metadata.

##### Pre-registered OAuth clients

Use the following fields when a provider requires you to create an OAuth client
yourself instead of supporting dynamic client registration:

| Field | Purpose |
| --- | --- |
| `oauth_client_id` / `oauth_client_secret` | A matching client-credential pair. Put these in the instance `.env` file and reference them as `${VARIABLE}` rather than committing a secret to YAML. |
| `oauth_callback_port` | The loopback port used by ai-assist. Register the exact `http://127.0.0.1:PORT/callback` address at the provider. |
| `oauth_scopes` | Scopes to request when the MCP server does not supply them through OAuth metadata. |
| `oauth_authorization_endpoint` / `oauth_token_endpoint` | Provider overrides for incomplete or non-standard discovery metadata. Normally omit them. |
| `oauth_normalize_root_issuer` | Opt-in compatibility setting for a provider that inconsistently publishes its root issuer with and without a trailing slash. |
| `oauth_assume_authorization_response_issuer` | Opt-in compatibility setting for a provider that advertises an issuer but omits the OAuth `iss` callback parameter. State and PKCE validation remain enabled. |

Credentials and tokens are stored with private permissions under
`<config-dir>/mcp-oauth/`. When interactive and monitor sessions share a
configuration directory, their authorization flows for the same server are
serialized: the first session opens the browser and the others reuse its saved
token. Restart ai-assist after changing an OAuth client ID or secret so it
reconnects and starts the appropriate authorization flow.

##### GitHub remote MCP

GitHub's remote server does not support dynamic client registration, so create a
personal GitHub OAuth App and store its matching credentials in the instance
`.env` file:

```dotenv
GITHUB_MCP_CLIENT_ID="..."
GITHUB_MCP_CLIENT_SECRET="..."
```

Register `http://127.0.0.1:8770/callback` as the OAuth App callback URL, then
configure the server as follows:

```yaml
servers:
  github:
    url: "https://api.githubcopilot.com/mcp/"
    transport: streamablehttp
    oauth: true
    oauth_callback_port: 8770
    oauth_assume_authorization_response_issuer: true
    oauth_client_id: "${GITHUB_MCP_CLIENT_ID}"
    oauth_client_secret: "${GITHUB_MCP_CLIENT_SECRET}"
```

Do not set GitHub authorization or token endpoints: the server advertises them
through OAuth metadata. See GitHub's [remote MCP host guide](https://github.com/github/github-mcp-server/blob/main/docs/host-integration.md)
and [OAuth App callback documentation](https://docs.github.com/en/apps/oauth-apps/building-oauth-apps/authorizing-oauth-apps).

##### Google Workspace MCP

Google Workspace MCP servers require a Google Workspace account and a Google
Cloud project enrolled in the Google Workspace Developer Preview Program.
Consumer `@gmail.com` accounts cannot use these MCP servers. The APIs, MCP
services, OAuth client, and Developer Preview enrollment must all belong to the
same Cloud project; an OAuth client name does not change its owning project.
See the [Google Workspace MCP guide](https://developers.google.com/workspace/guides/configure-mcp-servers)
and the [Developer Preview enrollment instructions](https://developers.google.com/workspace/preview).

##### OAuth troubleshooting

| Symptom | Resolution |
| --- | --- |
| `redirect_uri_mismatch` | Register the exact `127.0.0.1`, port, and `/callback` path used by `oauth_callback_port`. |
| `invalid_client` during token exchange | Replace both client ID and secret from the same OAuth App registration; quote secrets in `.env`. |
| `Invalid token response` containing `access_token=...` | Update ai-assist. GitHub can default to a form-encoded token response; ai-assist requests JSON for token exchange and refresh. |
| `State parameter mismatch` | Close old authorization browser tabs, restart ai-assist, and complete only the newly printed authorization URL. |
| `Authorization response missing iss parameter` | For providers known to omit it, enable `oauth_assume_authorization_response_issuer: true`. |
| Service says its MCP API is disabled | Enable the API in the project that owns the OAuth client, not merely the project selected in a `gcloud` configuration. |
| Google reports that the project is not enrolled | Enroll that Cloud project in Google Workspace Developer Preview; this cannot be bypassed through ai-assist configuration. |

## State Management

Persistent state stored in `~/.ai-assist/`:

```
~/.ai-assist/
├── state/                   # Monitor states and cache
├── knowledge_graph.db       # Temporal database (SQLite)
├── event-schedules.json          # Monitor/task definitions
├── mcp_servers.yaml        # MCP server configuration
├── allowed_commands.json   # Permanently allowed commands
├── skill_env.json          # Per-skill env var allowlists
└── interactive_history.txt # Command history
```

## Project Structure

```
ai-assist/
├── ai_assist/              # Main package
│   ├── main.py            # CLI entry point
│   ├── agent.py           # MCP agent with tool execution
│   ├── think_tool.py      # Planning/reasoning scratchpad tool
│   ├── monitors.py        # Monitoring tasks
│   ├── state.py           # State management and caching
│   ├── knowledge_graph.py # Temporal knowledge graph
│   ├── awl_ast.py         # AWL AST node definitions
│   ├── awl_parser.py      # AWL workflow language parser
│   ├── awl_expressions.py # AWL expression evaluator
│   ├── awl_runtime.py     # AWL workflow execution engine
│   ├── awl_visualization.py # AWL workflow flowchart visualization
│   └── filesystem_tools.py # Filesystem operations
├── emacs/                  # Emacs major mode for AWL files
├── workflows/              # AWL workflows shipped with ai-assist (self-improvement)
├── tests/                  # Test suite
├── .env.example           # Example environment variables
├── VERTEX_AI_SETUP.md     # Vertex AI troubleshooting
├── SECURITY.md            # Security model
├── CONTRIBUTING.md        # Development setup
└── AGENTS.md              # Agent instructions (invariants, where to look)
```

## Documentation

- **[docs/AWL_SPECIFICATIONS.md](docs/AWL_SPECIFICATIONS.md)** - AWL (Agent Workflow Language) specification
- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** - Architecture: query loop, subsystem internals, code map
- **[docs/PERSONAL_SKILLS.md](docs/PERSONAL_SKILLS.md)** - Creating and managing personal Agent Skills
- **[docs/PLUGINS.md](docs/PLUGINS.md)** - Installing Claude Code plugins (skills + MCP + marketplace)
- **[docs/PERMISSION_MODES.md](docs/PERMISSION_MODES.md)** - Command approval and autonomous sandbox modes
- **[docs/SANDBOX_GUIDE.md](docs/SANDBOX_GUIDE.md)** - Step-by-step isolated sandbox with DCI, inspected egress, and read-only sources
- **[docs/QUERY_DIAGNOSTICS.md](docs/QUERY_DIAGNOSTICS.md)** - Debugging stalled model streams and tool calls
- **[docs/SELF_IMPROVEMENT.md](docs/SELF_IMPROVEMENT.md)** - Self-improvement workflow: proposals from ai-assist's own logs
- **[docs/IDENTITY.md](docs/IDENTITY.md)** - Complete guide to identity.yaml configuration
- **[docs/LOGGING.md](docs/LOGGING.md)** - Logging configuration and troubleshooting
- **[docs/MULTI_INSTANCE.md](docs/MULTI_INSTANCE.md)** - Running multiple ai-assist instances
- **[VERTEX_AI_SETUP.md](VERTEX_AI_SETUP.md)** - Vertex AI configuration and troubleshooting
- **[SECURITY.md](SECURITY.md)** - Security model for skill script execution
- **[CONTRIBUTING.md](CONTRIBUTING.md)** - Development setup with pre-commit hooks
- **[AGENTS.md](AGENTS.md)** - Agent instructions: invariants and where to look
- **[presentation/](presentation/)** - Project presentation slides (LaTeX/Beamer)

## Documentation Site

The documentation is built with [Zensical](https://zensical.org/) from `mkdocs.yml`.

### Preview locally

```bash
uv sync --locked --extra docs   # install once
uv run zensical serve           # run from the repo root
```

Then open **http://127.0.0.1:8000** in your browser. Pages auto-reload on save.

### Build static site

```bash
uv run zensical build --strict  # outputs to site/
```

## Development

The [personal assistant benchmark](benchmarks/personal-assistant/README.md)
compares tool use, task completion and cost across fictional workflows.
Run `uv run python benchmarks/personal-assistant/run_comparison.py` to
validate the cases offline. Live trials require explicit opt-in.

### Auto-Reload

Configuration files are automatically watched and reloaded in both monitor and interactive modes:

- **`mcp_servers.yaml`** - Reconnects to changed MCP servers
- **`identity.yaml`** - Updates identity and system prompt
- **`installed-skills.json`** - Reloads Agent Skills
- **`event-schedules.json`** - Restarts monitors and tasks (monitor mode only)

Changes take effect immediately without manual restart.

### Code Auto-Reload (Dev Mode)

Use the `--dev` flag to enable automatic process restart when Python code changes:

```bash
# Monitor mode with code watching
uv run ai-assist --dev /monitor

# Interactive mode with code watching
uv run ai-assist --dev /interactive
```

This is useful during development to see code changes immediately.

### Overriding the Model per Run

Use the `--model` flag to override `AI_ASSIST_MODEL` for a single invocation:

```bash
uv run ai-assist --model anthropic/claude-sonnet-4.6 /query "say hi"
```

Use `--effort` to override `AI_ASSIST_EFFORT` for a single invocation:

```bash
uv run ai-assist --effort medium /query "say hi"
```

In interactive mode, `/model` and `/effort` show or change the session values:
`/model claude-opus-4-6:high`, `/effort low`, and `/effort auto` to restore the
model-associated default.

### Progressive Disclosure of Tools

Tool definitions are most of what is sent to the model on every turn: an instance with a
few MCP servers has about 200 tools, roughly 120k tokens. So only the core tools (shell,
files, reports, knowledge, web, ...) are sent in full; every other tool is listed by name
and one-line summary, and the model reads its parameters (`introspection__get_tool_help`)
and calls it (`introspection__call_tool`) when it needs it. Skills work the same way: only
their front matter is in the system prompt.

This is on by default and needs no configuration. Set `AI_ASSIST_DEFER_TOOLS=false` to
send every tool in full.

### Capturing Model Requests (debugging)

When the model answers something odd (ignores the question, loses the thread), set
`AI_ASSIST_CAPTURE_MODEL_REQUESTS=true` and reproduce. Each model turn is saved to
`~/.ai-assist/traces/requests/<timestamp>-<query_id>-turn<N>.json` with the exact request
(model, system prompt, tools, messages as sent) and the full response, including any extra
fields the provider returns. The `query_id` matches `traces/query_events.jsonl`.

The files hold whole conversations (written with mode 0600) and are never pruned: turn the
option off and delete them once done.

### MLflow Tracing (optional)

In addition to the built-in query traces (`/eval-stats`, `/cost`), ai-assist can
emit [MLflow Traces](https://mlflow.org/docs/latest/llms/tracing/index.html) for
GenAI observability — a `query → tool-call` span tree with LLM spans, inputs/
outputs, token usage, and cost, viewable in the MLflow UI.

```bash
# Install the optional dependency (lightweight client + tracing, plus SQLAlchemy
# for the local SQLite backend)
uv sync --extra mlflow            # or: pip install 'ai-assist[mlflow]'

# Enable it (env-driven backend; unset MLFLOW_TRACKING_URI => local SQLite store)
export AI_ASSIST_ENABLE_MLFLOW=true
# export MLFLOW_TRACKING_URI=http://localhost:5000   # optional remote server
uv run ai-assist /query "list files in /tmp"

# View locally (the UI needs the full mlflow package):
pip install mlflow
mlflow ui --backend-store-uri sqlite:///~/.ai-assist/mlflow.db   # "Traces" tab
```

The local default is a SQLite store at `~/.ai-assist/mlflow.db`. A SQL backend
(rather than a file store) is used because the Traces UI's metrics endpoint
requires one; point `mlflow ui` at the **same** URI. For a shared/remote setup,
run an MLflow tracking server and set `MLFLOW_TRACKING_URI` to it.

Tracing captures **all** models (Claude or non-Claude endpoints), since every
call goes through a supported Anthropic or OpenAI client. It is a no-op when disabled or
when the extra isn't installed; the JSONL traces behind `/eval-stats` and `/cost`
are unaffected.

## Requirements

- Python 3.12+
- Anthropic Messages or OpenAI Chat Completions access
- MCP servers (optional but recommended)
- `jq` (optional, enables `internal__json_query` tool for efficient JSON processing)

## License

See LICENSE file for details.

## Durable event inbox

Use `internal__events_publish` with a channel such as `ci` and a JSON object
such as `{"dedupe_key":"pr-42-comment-7","pr":42}`. The channel is created
automatically in the active configuration directory. Use
`internal__events_consume` on the same channel to wait for one event.
Omit `timeout_seconds` to wait indefinitely or pass zero to check once.
A timeout returns `no events`.

Pass the returned `event_id` to `internal__events_ack` after success or
`internal__events_nack` with `retry=true` to retry and `false` to reject.
The receipt changes on redelivery. Make handlers idempotent and keep them
shorter than the lease. Completed dedupe keys suppress later delivery.

Use `internal__events_list` to check counts and waiting consumers and
`internal__events_peek` to inspect a channel. Preview cleanup with
`internal__events_purge` using a channel and state (`inbox`, `done` or
`dead`). Deletion requires `confirm=true` and approval under the active permission mode. Removing completed
events also removes their deduplication records.

Set `AI_ASSIST_EVENTS_LEASE_TTL` (600 seconds), `AI_ASSIST_EVENTS_MAX_RETRIES`
(5 failed attempts) and `AI_ASSIST_EVENTS_RESCAN_INTERVAL` (30 seconds)
to tune recovery. See [AWL event loops](docs/AWL_SPECIFICATIONS.md#event-loops).
