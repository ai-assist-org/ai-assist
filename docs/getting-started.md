# Getting Started

Choose Anthropic Messages (the default) or OpenAI Chat Completions to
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
and function calls for agent tasks. Models that require the Responses API
are unsupported. The `:no` suffix omits the reasoning effort parameter.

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
