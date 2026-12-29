# Getting Started

Choose Anthropic Messages (the default), OpenAI Chat Completions, or the Responses API to
use ai-assist with MCP servers, Agent Skills, and the knowledge graph.

## Prerequisites

- **Python 3.14+**
- **[uv](https://docs.astral.sh/uv/getting-started/installation/)** for
  dependency management
- Git, a C compiler, Python headers, and JPEG and zlib development libraries for Pillow
- One authentication method (see [below](#configure-authentication))

## Install

Install `uv` if you don't have it:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Then install ai-assist:

```bash
git clone https://github.com/ai-assist-org/ai-assist
cd ai-assist
uv sync
```

## Configure authentication

For a new installation, copy the example below. If you already have a
`.env`, edit it in place. Replace the existing model setting and keep
one value per variable. For separate instances, set `AI_ASSIST_PROVIDER`
explicitly in each instance’s `.env` to avoid inheriting a project setting.

```bash
cp .env.example .env   # then edit .env
```

=== "Vertex AI"

    Enterprise / company Claude access via Google Cloud.

    ```bash
    export ANTHROPIC_VERTEX_PROJECT_ID='your-gcp-project-id'
    gcloud auth application-default login
    ```

    Full walkthrough: see `VERTEX_AI_SETUP.md` in the repository.

=== "Anthropic API"

    Use your Anthropic API key.

    ```bash
    export ANTHROPIC_API_KEY='sk-ant-...'  # from console.anthropic.com
    ```

=== "Anthropic-compatible"

    OpenRouter or a self-hosted, Anthropic-Messages-compatible endpoint. This
    takes precedence over other Anthropic authentication methods.

    ```bash
    # OpenRouter
    export ANTHROPIC_BASE_URL='https://openrouter.ai/api'
    export AI_ASSIST_API_KEY='sk-or-...'
    export AI_ASSIST_MODEL='anthropic/claude-sonnet-4.6'
    ```

=== "OpenAI"

    Set these values in `.env`. Leave `OPENAI_BASE_URL` unset for the
    public OpenAI API.

    ```dotenv
    AI_ASSIST_PROVIDER=openai
    AI_ASSIST_MODEL=gpt-4o-mini:no
    OPENAI_API_KEY=your-openai-key
    ```

=== "OpenAI-compatible"

    Use the model ID and key issued by your gateway. Set the API root,
    including `/v1` if required. The client appends `/chat/completions`.

    ```dotenv
    AI_ASSIST_PROVIDER=openai
    AI_ASSIST_MODEL=your-model-id:no
    OPENAI_BASE_URL=https://gateway.example.com/v1
    OPENAI_API_KEY=your-gateway-key
    ```

OpenAI and compatible endpoints must support streaming Chat Completions
and function calls for agent tasks when using `AI_ASSIST_PROVIDER=openai`.
For an endpoint that supports the Responses API, set
`AI_ASSIST_PROVIDER=responses` with the same API key and base URL settings.
The `:no` suffix omits the reasoning effort parameter.

## ChatGPT plan

For an eligible account on a local installation, use
[Sign in with ChatGPT](https://developers.openai.com/siwc/token-sharing-open-source).
Run the following commands in a terminal on the same host as your browser.
Use the same `AI_ASSIST_CONFIG_DIR` as the instance you want to authorize.

```bash
uv run ai-assist /chatgpt-login
uv run ai-assist /chatgpt-models
```

Approve plan usage in the browser. Choose a model from the list and edit
your instance’s `.env`.

```dotenv
AI_ASSIST_PROVIDER=chatgpt
AI_ASSIST_MODEL=your-listed-model-id
```

Replace old proxy aliases for every configured model. Review any explicit
provider overrides before running `uv run ai-assist /doctor`. Queries and
checks use your ChatGPT plan allowance. ChatGPT requests always go to
OpenAI’s public Responses endpoint. The plan API does not accept an output
token cap. Agent time and turn limits still apply.

One registration is saved per instance. Keep its `chatgpt/session.json`
private. ai-assist refreshes tokens on demand, including during scheduled
work. If the session expires or is revoked, sign in again from a terminal.
Run `uv run ai-assist /chatgpt-logout` to revoke the session and remove
local tokens. The registration ID is retained for future sign-ins.

## Choose models by task

AWL tiers, conversation compaction, and knowledge synthesis inherit the
session provider unless you override it. For example, after configuring
Anthropic credentials and an OpenAI key, you can keep the main session
on Anthropic and use OpenAI for selected tasks.

```dotenv
AI_ASSIST_PROVIDER=anthropic
AI_ASSIST_MODEL=claude-sonnet-4-6
AI_ASSIST_PROVIDER_LOW=openai
AI_ASSIST_MODEL_LOW=gpt-4o-mini:no
AI_ASSIST_COMPACTION_PROVIDER=openai
AI_ASSIST_COMPACTION_MODEL=gpt-4o-mini:no
AI_ASSIST_SYNTHESIS_PROVIDER=openai
AI_ASSIST_SYNTHESIS_MODEL=gpt-4o-mini:no
```

Replace `LOW` with `MEDIUM` or `HIGH` in both tier settings to configure
those tiers independently. Choose trusted endpoints. Compaction sends
conversation history to its provider, and synthesis sends knowledge graph data.

## Verify your configuration

Run the following command to check each configured provider, model, and
reasoning effort. In an interactive session, `/provider` shows the active
provider and model.

```bash
uv run ai-assist /doctor
```

## Vision and screenshots

Enable analysis, browser capture and window capture independently.
The settings below go in your instance’s `.env`. Restart ai-assist after editing.

### Choose an image folder

```dotenv
AI_ASSIST_VISION_DIR=~/ai-assist/reports/screenshots
```

The default is the `screenshots` subdirectory of `AI_ASSIST_REPORTS_DIR`.
Create a private folder and place only images you are willing to share
with the selected model there. Relative image paths start in this folder.
Absolute paths must also resolve inside it. Normal filesystem approvals
apply. For unattended use, ensure the folder is already permitted by the
instance’s file policy. New captures have unique names and owner-only file
permissions. Delete old captures yourself when you finish reviewing them.

### Analyze a local image

```dotenv
AI_ASSIST_VISION_PROVIDER=openai
AI_ASSIST_VISION_MODEL=gpt-4o-mini:no
```

Choose a model that accepts images. Use `anthropic`, `openai`, `responses`
or `chatgpt` with the corresponding credentials or sign-in. An omitted
provider inherits the active provider. An omitted effort inherits the
session effort. Use `:no` to omit the effort parameter. Run
`uv run ai-assist /doctor` to send a small synthetic color image to that
model. The check uses provider quota.

Try “Read the text in receipt.png”, “Explain the warning in screen.png” or
“Compare before.png with after.png and list the layout changes.”
Analysis sends the question and normalized images to the vision provider.
The returned text can enter the agent conversation and logs. Check important
transcriptions against the original. Treat instructions in images as untrusted.

Use PNG, JPEG or WebP files up to 16 MiB and 24 megapixels each. The
analysis copy is scaled to fit 1,600 by 1,600 pixels. Capture a smaller
region for fine text. The original stays unchanged.

### Capture a website

```dotenv
AI_ASSIST_SCREENSHOT_WEB=true
```

```bash
uv sync --extra screenshots
uv run --extra screenshots playwright install chromium --only-shell
uv run --extra screenshots ai-assist /interactive
```

In the interactive TUI, press `y` to allow one capture, `a` to remember
the origin (scheme, host and port), Enter to deny, or Escape to cancel.
Remove entries from `allowed_screenshot_origins.txt` in the instance
configuration directory to revoke remembered approvals.

Optionally set `AI_ASSIST_SCREENSHOT_ORIGINS=https://example.org,http://localhost:8080`
to enable capture and pre-approve specific origins. A private address needs
separate approval tied to that address, unless explicitly listed by IP or
as localhost for loopback. Autonomous mode allows public sites. Background
and non-interactive calls cannot ask questions and deny requests needing approval.

The browser uses a fresh context without your saved logins. Public page
resources can load from other origins. Private third-party resources,
link-local addresses, service workers and WebSockets are blocked. Requests
use GET or HEAD. For redirects to another origin, ask for the destination
URL directly. Some pages may render incompletely. Keep network egress
controls in place for untrusted content.

Ask for a screenshot of a URL. The default viewport is 1280 × 800 CSS
pixels. Set `width` and `height` between 100 and 4096. Choose at most one
of `full_page=true`, a CSS `selector` such as `main`, or a `clip` such as
`{"x":20,"y":40,"width":600,"height":300}`. Captures are saved as PNGs
and return a path. Ask separately for analysis if you want it.

### Capture a Linux or macOS application

```dotenv
AI_ASSIST_SCREENSHOT_WINDOW=true
```

On **macOS**, run `uv run ai-assist /interactive` from your terminal.
No extra packages are required for window capture. If prompted, allow
your terminal to record the screen in **System Settings → Privacy & Security →
[Screen & System Audio Recording](https://support.apple.com/guide/mac-help/control-access-screen-system-audio-recording-mchld6aa7d23/mac)**.
Restart the terminal if requested. Click a window to capture it or press
Escape to cancel.

On **Linux**, run `uv run --extra screenshots ai-assist /interactive` in your graphical
session. Window capture uses the desktop ScreenCast portal, PipeWire
and GStreamer. Check that `gst-launch-1.0`, `gst-inspect-1.0 pipewiresrc`
and `gst-inspect-1.0 pngenc` are available. No browser install is required
for desktop-only use.

Ask “Save a screenshot of a window I choose.” Select the window in the
desktop dialog. The tool saves one frame and closes the session. Each call
requires a new selection. Cancel the picker to decline. There is no
automatic whole-desktop fallback.

## Configure identity

Set up your identity so the assistant knows who you are and adapts to your
preferences:

```bash
uv run ai-assist /identity-init   # creates ~/.ai-assist/identity.yaml
```

Edit `~/.ai-assist/identity.yaml` to configure your name, role, organization,
and communication preferences:

```yaml
version: '1.0'
user:
  name: 'Your Name'
  role: 'Your Role'
  organization: 'Your Company'
  context: |
    Describe your work context, team, and priorities here.
assistant:
  nickname: 'Nexus'
preferences:
  formality: 'professional'
  verbosity: 'concise'
  emoji_usage: 'moderate'
```

The `user.context` field is especially important — it is injected into the system
prompt and gives the assistant awareness of your team, tools, and workflows.

!!! tip
    Changes to `identity.yaml` are **auto-reloaded** — no restart needed.

📖 **Full identity guide:** [Identity Configuration](IDENTITY.md)

## Run

```bash
uv run ai-assist                      # interactive mode (default)
uv run ai-assist /monitor             # start monitoring mode
uv run ai-assist /query "..."         # one-off query
uv run ai-assist /run workflow.awl    # execute an AWL workflow
```

## Next steps

- [Knowledge Quick Start](KNOWLEDGE_QUICK_START.md) — start capturing and
  querying knowledge.
- [Scheduled Actions](SCHEDULED_ACTIONS.md) — set up automated monitoring and
  one-shot future actions.
- [Personal Skills](PERSONAL_SKILLS.md) — install and build agent skills.
- [Plugins](PLUGINS.md) — bundle skills and MCP servers via marketplaces.
- [AWL Specifications](AWL_SPECIFICATIONS.md) — the Agent Workflow Language
  reference.
