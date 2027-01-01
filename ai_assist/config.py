"""Configuration management for ai-assist"""

import logging
import logging.handlers
import os
import stat
import subprocess  # nosec B404
from pathlib import Path
from typing import Literal, cast, get_args
from urllib.parse import urlsplit

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator, model_validator

_project_env = Path(__file__).parent.parent / ".env"
if _project_env.exists():
    load_dotenv(_project_env)

logger = logging.getLogger(__name__)
DEFAULT_COMMAND_TIMEOUT_MAX_SECONDS = 900

# Effort levels actually sent to the API.
EffortLevel = Literal["low", "medium", "high", "xhigh", "max"]
EFFORT_LEVELS: tuple[EffortLevel, ...] = ("low", "medium", "high", "xhigh", "max")

# "no" is an explicit "send no effort" setting, distinct from an unset effort
# (which means "provider default"). It is never sent to the API; it exists so a
# model/tier that rejects the effort parameter can opt out even when a session
# effort is configured. See ``effort.effort_output_config``.
EFFORT_NONE: Literal["no"] = "no"
EffortSetting = Literal["low", "medium", "high", "xhigh", "max", "no"]
EFFORT_SETTINGS: tuple[EffortSetting, ...] = (*EFFORT_LEVELS, EFFORT_NONE)

# Pass as max_time_seconds to run a query with no wall-clock limit (AWL tasks
# without max_time=, scheduled actions); None means the default limit.
NO_TIME_LIMIT = 0


def _split_model_effort(value: str | None) -> tuple[str | None, EffortSetting | None]:
    """Split a model's optional ``model:effort`` suffix (effort may be ``no``)."""
    if not value:
        return value, None
    model, separator, suffix = value.rpartition(":")
    if separator and suffix in EFFORT_SETTINGS and model:
        return model, suffix
    return value, None


def _env_effort() -> EffortSetting | None:
    """Return the configured effort, leaving validation to Pydantic."""
    return cast(EffortSetting | None, os.getenv("AI_ASSIST_EFFORT"))


class _WatchedTimedRotatingFileHandler(logging.handlers.TimedRotatingFileHandler):
    """TimedRotatingFileHandler that reopens the file if it was renamed externally.

    After doRollover() renames the log file, the stream's fd still points at the
    renamed inode.  The base class opens a new file, but on some OS/Python
    combinations the reopen silently fails or is skipped, leaving the handler
    writing to the rotated file.  We store the dev/ino at open time and re-check
    on every emit(); if they no longer match the base filename we reopen.
    """

    def __init__(self, *args, **kwargs):
        self._dev = -1
        self._ino = -1
        super().__init__(*args, **kwargs)

    def _stat_stream(self) -> None:
        if self.stream and hasattr(self.stream, "fileno"):
            sres = os.fstat(self.stream.fileno())
            self._dev, self._ino = sres[stat.ST_DEV], sres[stat.ST_INO]

    def _open(self):
        stream = super()._open()
        self.stream = stream
        self._stat_stream()
        return stream

    def _reopen(self) -> None:
        if self.stream is not None:
            self.stream.flush()
            self.stream.close()
            self.stream = self._open()

    def emit(self, record: logging.LogRecord) -> None:
        try:
            sres = os.stat(self.baseFilename)
            if sres[stat.ST_DEV] != self._dev or sres[stat.ST_INO] != self._ino:
                self._reopen()
        except FileNotFoundError:
            self._reopen()
        super().emit(record)


def get_config_dir(override: str | None = None) -> Path:
    """Get the ai-assist configuration directory

    Priority (highest to lowest):
    1. override parameter
    2. AI_ASSIST_CONFIG_DIR environment variable
    3. Default: ~/.ai-assist

    Args:
        override: Optional path to override config directory

    Returns:
        Path to configuration directory (created if it doesn't exist)
    """
    if override:
        config_dir = Path(os.path.expanduser(override))
    else:
        config_dir_str = os.getenv("AI_ASSIST_CONFIG_DIR")
        if config_dir_str:
            config_dir = Path(os.path.expanduser(config_dir_str))
        else:
            config_dir = Path.home() / ".ai-assist"

    # Create directory if it doesn't exist
    config_dir.mkdir(parents=True, exist_ok=True)

    return config_dir


def get_reports_dir() -> Path:
    """Get the ai-assist reports directory.

    Priority: AI_ASSIST_REPORTS_DIR env var, then ~/ai-assist/reports
    """
    env_dir = os.getenv("AI_ASSIST_REPORTS_DIR")
    if env_dir:
        reports_dir = Path(os.path.expanduser(env_dir))
    else:
        reports_dir = Path.home() / "ai-assist" / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    return reports_dir


def _git(source_dir: Path, *args: str) -> str | None:
    """Run a git command in source_dir; return its stdout, or None on any failure."""
    try:
        result = subprocess.run(  # nosec B603 B607
            ["git", *args],
            cwd=source_dir,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except OSError, subprocess.SubprocessError:
        return None
    return result.stdout if result.returncode == 0 else None


def get_source_commit() -> str | None:
    """Describe the ai-assist source checkout's HEAD, e.g. "<sha1> (uncommitted changes)".

    Returns None when git is missing or ai-assist does not run from its own
    checkout (e.g. a package installed inside some other repository).
    """
    source_dir = Path(__file__).resolve().parent.parent
    out = _git(source_dir, "rev-parse", "--show-toplevel", "HEAD")
    lines = out.splitlines() if out else []
    if len(lines) != 2 or Path(lines[0]).resolve() != source_dir:
        return None
    sha = lines[1]
    status = _git(source_dir, "status", "--porcelain", "--untracked-files=no")
    return f"{sha} (uncommitted changes)" if status else sha


def setup_logging(config_dir: Path | None = None) -> None:
    """Configure logging to write to both console and file.

    Logging levels can be controlled via environment variables:
    - AI_ASSIST_LOG_LEVEL: File logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
    - AI_ASSIST_CONSOLE_LOG_LEVEL: Console logging level (default: WARNING)

    Args:
        config_dir: Optional config directory path. If None, uses get_config_dir()
    """
    if config_dir is None:
        config_dir = get_config_dir()

    # Create logs directory
    logs_dir = config_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    # Log file path — stable base name; TimedRotatingFileHandler handles daily rotation
    log_file = logs_dir / "ai-assist.log"

    # Get logging levels from environment
    file_level_name = os.getenv("AI_ASSIST_LOG_LEVEL", "INFO").upper()
    console_level_name = os.getenv("AI_ASSIST_CONSOLE_LOG_LEVEL", "WARNING").upper()

    # Map level names to logging constants
    level_map = {
        "DEBUG": logging.DEBUG,
        "INFO": logging.INFO,
        "WARNING": logging.WARNING,
        "ERROR": logging.ERROR,
        "CRITICAL": logging.CRITICAL,
    }

    file_level = level_map.get(file_level_name, logging.INFO)
    console_level = level_map.get(console_level_name, logging.WARNING)

    log_format = "%(asctime)s - %(process)d - %(name)s - %(levelname)s - %(message)s"
    formatter = logging.Formatter(log_format)

    file_handler = _WatchedTimedRotatingFileHandler(
        log_file,
        when="midnight",
        backupCount=30,
        utc=False,
    )
    file_handler.setFormatter(formatter)
    file_handler.setLevel(file_level)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    console_handler.setLevel(console_level)

    # Configure logging (force=True to replace any pre-existing handlers)
    logging.basicConfig(
        level=file_level,
        handlers=[file_handler, console_handler],
        force=True,
    )

    logger.info(
        "Logging initialized - file: %s (level=%s), console (level=%s)", log_file, file_level_name, console_level_name
    )
    commit = get_source_commit()
    if commit:
        logger.info("ai-assist source commit %s", commit)


class PaginationConfig(BaseModel):
    """Pagination configuration for an MCP server's tools"""

    offset_param: str = "offset"
    limit_param: str = "limit"
    default_page_size: int = 200
    total_field: str  # dot-path: "_meta.count", "total", "total_count"
    data_field: str = "auto"  # "hits", "items", or "auto" (find first list key)
    tool_overrides: dict[str, dict[str, str]] = Field(default_factory=dict)


class MCPChannelConfig(BaseModel):
    """Opt-in mapping for an MCP server that delivers inbound channel messages."""

    notification_method: str = "notifications/claude/channel"
    reply_tool: str = "reply"
    reply_metadata_field: str = "chat_id"


MCPRuntimeMode = Literal["interactive", "monitor", "query", "run"]


def _all_mcp_runtime_modes() -> set[MCPRuntimeMode]:
    return {"interactive", "monitor", "query", "run"}


class MCPScopeConfig(BaseModel):
    """Restrict which ai-assist processes may connect to an MCP server."""

    modes: set[MCPRuntimeMode] = Field(default_factory=_all_mcp_runtime_modes)
    interactive_sessions: set[str] = Field(default_factory=set)
    exclusive: bool = False

    @field_validator("interactive_sessions")
    @classmethod
    def validate_interactive_sessions(cls, sessions: set[str]) -> set[str]:
        for session in sessions:
            if not session or not all(char.isalnum() or char in "_-" for char in session):
                raise ValueError("interactive session names may contain only letters, digits, '_' and '-'")
        return sessions

    def skip_reason(self, mode: str, session_name: str | None) -> str | None:
        """Return why this scope excludes a runtime, or ``None`` when it permits it."""
        if mode not in self.modes:
            return f"mode '{mode}' is not allowed"
        if mode == "interactive" and self.interactive_sessions and session_name not in self.interactive_sessions:
            expected = ", ".join(sorted(self.interactive_sessions))
            actual = session_name or "unnamed"
            return f"interactive session '{actual}' is not allowed (allowed: {expected})"
        return None


class MCPServerConfig(BaseModel):
    """MCP Server configuration"""

    command: str = ""
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    url: str | None = None
    transport: str | None = Field(
        default=None, description="Transport: sse, streamablehttp, or stdio (auto-detected if None)"
    )
    oauth: bool = False
    oauth_registration_endpoint: str | None = None
    oauth_callback_port: int = 8765
    oauth_authorization_endpoint: str | None = None
    oauth_token_endpoint: str | None = None
    oauth_normalize_root_issuer: bool = False
    oauth_assume_authorization_response_issuer: bool = False
    oauth_client_id: str | None = None
    oauth_client_secret: str | None = None
    oauth_token_endpoint_auth_method: str = "client_secret_post"
    oauth_scopes: list[str] = Field(default_factory=list)
    enabled: bool = True
    pagination: PaginationConfig | None = None
    readonly_tools: list[str] = Field(default_factory=list)
    channel: MCPChannelConfig | None = None
    scope: MCPScopeConfig = Field(default_factory=MCPScopeConfig)


def _env_model_tiers() -> dict[str, str]:
    """AWL model-tier overrides from env (level -> model id); unset levels omitted."""
    env = {"low": "AI_ASSIST_MODEL_LOW", "medium": "AI_ASSIST_MODEL_MEDIUM", "high": "AI_ASSIST_MODEL_HIGH"}
    tiers: dict[str, str] = {}
    for level, var in env.items():
        model, _ = _split_model_effort(os.getenv(var))
        if model:
            tiers[level] = model
    return tiers


def _env_model_tier_efforts() -> dict[str, EffortSetting]:
    env = {"low": "AI_ASSIST_MODEL_LOW", "medium": "AI_ASSIST_MODEL_MEDIUM", "high": "AI_ASSIST_MODEL_HIGH"}
    return {
        level: effort
        for level, var in env.items()
        if os.getenv(var) and (effort := _split_model_effort(os.environ[var])[1])
    }


def _env_session_model() -> str:
    """Resolve the session model (the `default` tier).

    Falls back to `AI_ASSIST_MODEL_HIGH` when `AI_ASSIST_MODEL` is unset, so a
    config that only sets the AWL levels still runs on a sensible model instead
    of the built-in Anthropic default.
    """
    value = os.getenv("AI_ASSIST_MODEL") or os.getenv("AI_ASSIST_MODEL_HIGH") or "claude-sonnet-4-6"
    return _split_model_effort(value)[0] or "claude-sonnet-4-6"


def _env_session_model_effort() -> EffortSetting | None:
    """Return the default effort from an explicit ``AI_ASSIST_MODEL`` suffix only.

    Deliberately does not fall back to ``AI_ASSIST_MODEL_HIGH``: a tier model's
    ``:effort`` suffix belongs to that tier, not to the default. When the effort
    is not specified (no ``AI_ASSIST_EFFORT`` and no ``AI_ASSIST_MODEL`` suffix),
    it is ``None`` and no effort is sent.
    """
    return _split_model_effort(os.getenv("AI_ASSIST_MODEL"))[1]


def _env_repeatable_tools() -> list[str]:
    """Tool-name patterns (fnmatch) exempt from the result cache and loop detection.

    For poll-safe tools whose repeated identical calls are expected (async status
    checks like ``apify__get-actor-run``). ``AI_ASSIST_REPEATABLE_TOOLS`` is
    whitespace- and/or comma-separated (tool names never contain either), matching
    the whitespace convention of skills' ``allowed-tools``.
    """
    return os.getenv("AI_ASSIST_REPEATABLE_TOOLS", "").replace(",", " ").split()


def _env_role_model(var: str) -> str | None:
    """Model id for a per-role override (synthesis/compaction), suffix stripped."""
    return _split_model_effort(os.getenv(var))[0]


def _env_role_effort(var: str) -> EffortSetting | None:
    """Effort from a per-role override's ``:effort`` suffix, if any."""
    return _split_model_effort(os.getenv(var))[1]


ProviderName = Literal["anthropic", "openai", "responses", "chatgpt"]
PROVIDERS: dict[str, ProviderName] = {name: name for name in get_args(ProviderName)}


def _default_provider() -> ProviderName:
    return cast(
        ProviderName,
        os.getenv("AI_ASSIST_PROVIDER")
        or (
            not os.getenv("AI_ASSIST_MODEL")
            and os.getenv("AI_ASSIST_MODEL_HIGH")
            and os.getenv("AI_ASSIST_PROVIDER_HIGH")
        )
        or "anthropic",
    )


SCREENSHOT_APPROVALS = "allowed_screenshot_origins.txt"


DEFAULT_EXIT_EXTRACTION_TIMEOUT = 15.0


class AiAssistConfig(BaseModel):
    """Main ai-assist configuration"""

    chatgpt_dir: Path = Field(default_factory=lambda: get_config_dir() / "chatgpt")
    openai_base_url: str | None = Field(default_factory=lambda: os.getenv("OPENAI_BASE_URL") or None)
    openai_api_key: str | None = Field(default_factory=lambda: os.getenv("OPENAI_API_KEY") or None, repr=False)
    provider: ProviderName = Field(default_factory=_default_provider, validate_default=True)
    tier_providers: dict[str, ProviderName] = Field(
        default_factory=lambda: {
            level: cast(ProviderName, value)
            for level in ("low", "medium", "high")
            if (value := os.getenv(f"AI_ASSIST_PROVIDER_{level.upper()}"))
        },
        validate_default=True,
    )
    screenshot_web: bool = Field(
        default_factory=lambda: os.getenv("AI_ASSIST_SCREENSHOT_WEB", "false").lower() == "true"
    )
    screenshot_origins: list[str] = Field(
        default_factory=lambda: [
            origin.strip() for origin in os.getenv("AI_ASSIST_SCREENSHOT_ORIGINS", "").split(",") if origin.strip()
        ]
    )
    screenshot_window: bool = Field(
        default_factory=lambda: os.getenv("AI_ASSIST_SCREENSHOT_WINDOW", "false").lower() == "true"
    )
    vision_provider: ProviderName | None = Field(
        default_factory=lambda: cast(ProviderName | None, os.getenv("AI_ASSIST_VISION_PROVIDER") or None),
        validate_default=True,
    )
    vision_model: str | None = Field(default_factory=lambda: _env_role_model("AI_ASSIST_VISION_MODEL"))
    vision_effort: EffortSetting | None = Field(default_factory=lambda: _env_role_effort("AI_ASSIST_VISION_MODEL"))
    vision_dir: Path | None = Field(
        default_factory=lambda: Path(p).expanduser() if (p := os.getenv("AI_ASSIST_VISION_DIR")) else None
    )

    synthesis_provider: ProviderName | None = Field(
        default_factory=lambda: cast(ProviderName | None, os.getenv("AI_ASSIST_SYNTHESIS_PROVIDER") or None),
        validate_default=True,
    )
    compaction_provider: ProviderName | None = Field(
        default_factory=lambda: cast(ProviderName | None, os.getenv("AI_ASSIST_COMPACTION_PROVIDER") or None),
        validate_default=True,
    )

    @model_validator(mode="after")
    def validate_providers(self) -> AiAssistConfig:
        for item in self.screenshot_origins:
            parsed = urlsplit(item)
            if (
                parsed.scheme not in ("http", "https")
                or not parsed.hostname
                or parsed.username is not None
                or parsed.path not in ("", "/")
                or parsed.query
                or parsed.fragment
                or "\\" in item
                or any(ord(c) <= 32 for c in item)
                or parsed.port == 0
            ):
                raise ValueError("Set AI_ASSIST_SCREENSHOT_ORIGINS to comma-separated HTTP(S) origins without paths")
        for role in ("compaction", "synthesis", "vision"):
            if getattr(self, f"{role}_provider") and not getattr(self, f"{role}_model"):
                raise ValueError(f"Set AI_ASSIST_{role.upper()}_MODEL with the provider")
        for level in self.tier_providers:
            if level not in self.model_tiers:
                raise ValueError(f"Set AI_ASSIST_MODEL_{level.upper()} with the provider")
        return self

    anthropic_api_key: str = Field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY", ""))

    # Vertex AI configuration (alternative to direct API key)
    vertex_project_id: str | None = Field(default_factory=lambda: os.getenv("ANTHROPIC_VERTEX_PROJECT_ID"))
    vertex_region: str | None = Field(default_factory=lambda: os.getenv("ANTHROPIC_VERTEX_REGION"))

    # Custom Anthropic-Messages-compatible endpoint (OpenRouter, self-hosted vLLM/Ollama/llama.cpp,
    # or an operator-managed gateway). Takes precedence over Vertex and direct API key.
    anthropic_base_url: str | None = Field(default_factory=lambda: os.getenv("ANTHROPIC_BASE_URL"))
    # Generic API key for custom endpoints (falls back to anthropic_api_key).
    llm_api_key: str | None = Field(default_factory=lambda: os.getenv("AI_ASSIST_API_KEY"))
    # Attribution headers sent to a custom endpoint (e.g. OpenRouter app rankings).
    http_referer: str | None = Field(
        default_factory=lambda: os.getenv("AI_ASSIST_HTTP_REFERER", "https://github.com/ai-assist-org/ai-assist"),
    )
    x_title: str | None = Field(default_factory=lambda: os.getenv("AI_ASSIST_X_TITLE", "ai-assist"))

    # Session model, aka the AWL `default` tier. Falls back to AI_ASSIST_MODEL_HIGH
    # when AI_ASSIST_MODEL is unset (bidirectional default<->high fallback).
    model: str = Field(default_factory=_env_session_model)

    # Optional per-role model overrides (fall back to `model` when unset). Each
    # accepts a `:effort` suffix (like the tier vars); the effort falls back to the
    # session effort when the suffix is absent.
    synthesis_model: str | None = Field(default_factory=lambda: _env_role_model("AI_ASSIST_SYNTHESIS_MODEL"))
    synthesis_effort: EffortSetting | None = Field(
        default_factory=lambda: _env_role_effort("AI_ASSIST_SYNTHESIS_MODEL")
    )
    exit_extraction_timeout: float = Field(
        default_factory=lambda: float(
            os.getenv("AI_ASSIST_EXIT_EXTRACTION_TIMEOUT", str(DEFAULT_EXIT_EXTRACTION_TIMEOUT))
        ),
        gt=0,
        allow_inf_nan=False,
        validate_default=True,
    )
    compaction_model: str | None = Field(default_factory=lambda: _env_role_model("AI_ASSIST_COMPACTION_MODEL"))
    compaction_effort: EffortSetting | None = Field(
        default_factory=lambda: _env_role_effort("AI_ASSIST_COMPACTION_MODEL")
    )

    # Optional Anthropic Messages API effort level. Unset preserves the provider default.
    effort: EffortSetting | None = Field(default_factory=_env_effort)
    model_default_effort: EffortSetting | None = Field(default_factory=_env_session_model_effort)
    model_tier_efforts: dict[str, EffortSetting] = Field(default_factory=_env_model_tier_efforts)

    # AWL model-level overrides: level name -> concrete model id. Levels not set
    # here fall back to `model` (the `default` tier) at resolution time. Valid
    # levels: low, medium, high, default.
    model_tiers: dict[str, str] = Field(default_factory=_env_model_tiers)

    # Prompt caching (Anthropic ephemeral cache). Disable for endpoints that don't support it.
    enable_prompt_caching: bool = Field(
        default_factory=lambda: os.getenv("AI_ASSIST_ENABLE_CACHE", "true").lower() == "true",
    )

    # Progressive disclosure of tools: send the core tools, list the others (see tool_disclosure).
    defer_tools: bool = Field(
        default_factory=lambda: os.getenv("AI_ASSIST_DEFER_TOOLS", "true").lower() == "true",
    )

    # Save each model request and its response under traces/requests/ (debugging; holds whole conversations).
    capture_model_requests: bool = Field(
        default_factory=lambda: os.getenv("AI_ASSIST_CAPTURE_MODEL_REQUESTS", "false").lower() == "true",
    )

    # MLflow tracing (optional GenAI observability). Requires ai-assist[mlflow].
    enable_mlflow: bool = Field(
        default_factory=lambda: os.getenv("AI_ASSIST_ENABLE_MLFLOW", "false").lower() == "true",
    )
    # Standard MLflow tracking URI; unset falls back to a local file store under the config dir.
    mlflow_tracking_uri: str | None = Field(default_factory=lambda: os.getenv("MLFLOW_TRACKING_URI"))
    mlflow_experiment: str = Field(default_factory=lambda: os.getenv("AI_ASSIST_MLFLOW_EXPERIMENT", "ai-assist"))

    # Bounds on an individual model stream.  They make cancellation and the
    # outer query deadline effective when a provider stops yielding events.
    model_stream_first_event_timeout_seconds: int = Field(
        default_factory=lambda: int(os.getenv("AI_ASSIST_MODEL_FIRST_EVENT_TIMEOUT", "120")),
        ge=1,
    )
    model_stream_idle_timeout_seconds: int = Field(
        default_factory=lambda: int(os.getenv("AI_ASSIST_MODEL_IDLE_TIMEOUT", "120")),
        ge=1,
    )

    # Capability overrides for models not in the built-in tables (custom/self-hosted endpoints)
    model_max_output_tokens: int | None = Field(
        default_factory=lambda: (
            int(os.environ["AI_ASSIST_MODEL_MAX_TOKENS"]) if os.getenv("AI_ASSIST_MODEL_MAX_TOKENS") else None
        ),
    )
    model_context_window: int | None = Field(
        default_factory=lambda: (
            int(os.environ["AI_ASSIST_MODEL_CONTEXT_WINDOW"]) if os.getenv("AI_ASSIST_MODEL_CONTEXT_WINDOW") else None
        ),
    )

    # Wall-clock budget for an interactive query with no explicit max_time_seconds
    # (e.g. AWL @task timeouts still override this per-task). 600s is enough for
    # quick questions but not for deep multi-step investigations (RCA-style
    # sessions with dozens of tool calls); raise this for that kind of workload.
    default_query_timeout: int = Field(
        default_factory=lambda: int(os.getenv("AI_ASSIST_QUERY_TIMEOUT", "600")),
    )
    command_timeout_max_seconds: int = Field(
        default_factory=lambda: int(
            os.getenv("AI_ASSIST_COMMAND_TIMEOUT_MAX", str(DEFAULT_COMMAND_TIMEOUT_MAX_SECONDS))
        ),
        gt=0,
    )

    # jev (TypeSafe System One decision model) — optional, off unless a key is set.
    # Reachable via OpenRouter (default) or TypeSafe directly; both expose an
    # identical System One endpoint, so only URL / model / key differ.
    jev_api_key: str | None = Field(default_factory=lambda: os.getenv("AI_ASSIST_JEV_API_KEY"))
    jev_api_url: str = Field(
        default_factory=lambda: os.getenv("AI_ASSIST_JEV_URL", "https://openrouter.ai/api/v1/systemone"),
    )
    jev_model: str = Field(default_factory=lambda: os.getenv("AI_ASSIST_JEV_MODEL", "~typesafe/jev-latest"))
    jev_enabled: bool = Field(
        default_factory=lambda: os.getenv("AI_ASSIST_JEV_ENABLED", "true").lower() == "true",
    )
    # Opt-in: after each @task with a Success: criterion, ask jev whether that
    # criterion was met and surface low-confidence tasks. Observability only —
    # never changes workflow control flow. Off by default; needs jev configured.
    jev_verify_tasks: bool = Field(
        default_factory=lambda: os.getenv("AI_ASSIST_JEV_VERIFY_TASKS", "false").lower() == "true",
    )
    # Opt-in: rerank knowledge-graph semantic_search results with a jev Score
    # relevance judgment. Off by default; needs jev configured. Degrades to the
    # cosine order on any jev error.
    jev_rerank: bool = Field(
        default_factory=lambda: os.getenv("AI_ASSIST_JEV_RERANK", "false").lower() == "true",
    )
    # Opt-in: before finalizing a response with no further tool calls, check
    # whether it describes tools/filters/commands that don't appear in this
    # query's tool calls (e.g. claiming to have used a jq filter that was never
    # invoked) and nudge the agent to correct it once. Off by default. Uses jev
    # when configured; otherwise falls back to a narrower keyword-based check.
    jev_verify_narration: bool = Field(
        default_factory=lambda: os.getenv("AI_ASSIST_JEV_VERIFY_NARRATION", "false").lower() == "true",
    )

    # Web tools (search + fetch). web_fetch works keyless via a built-in HTTP
    # provider; web_search needs a configured search provider (Tavily). The
    # TAVILY_API_KEY env name matches the Tavily CLI so a single key serves both.
    tavily_api_key: str | None = Field(default_factory=lambda: os.getenv("TAVILY_API_KEY"))
    # Additional keyed search providers (all optional). Set any to enable it.
    brave_api_key: str | None = Field(default_factory=lambda: os.getenv("BRAVE_API_KEY"))
    exa_api_key: str | None = Field(default_factory=lambda: os.getenv("EXA_API_KEY"))
    perplexity_api_key: str | None = Field(default_factory=lambda: os.getenv("PERPLEXITY_API_KEY"))
    # Keyed fetch provider for JS-rendered / anti-bot pages (403 on plain HTTP).
    firecrawl_api_key: str | None = Field(default_factory=lambda: os.getenv("FIRECRAWL_API_KEY"))
    # Optional self-hosted/public SearXNG instance for keyless search (e.g.
    # https://searx.example.org). Preferred over DuckDuckGo when set.
    web_searxng_url: str | None = Field(default_factory=lambda: os.getenv("AI_ASSIST_SEARXNG_URL"))
    # Provider selection. "auto" picks the first configured provider in priority
    # order; set to a provider id (tavily, brave, exa, perplexity, searxng,
    # duckduckgo / firecrawl, tavily, http) to force that one.
    web_search_provider: str = Field(
        default_factory=lambda: os.getenv("AI_ASSIST_WEB_SEARCH_PROVIDER", "auto"),
    )
    web_fetch_provider: str = Field(
        default_factory=lambda: os.getenv("AI_ASSIST_WEB_FETCH_PROVIDER", "auto"),
    )
    web_search_enabled: bool = Field(
        default_factory=lambda: os.getenv("AI_ASSIST_WEB_SEARCH_ENABLED", "true").lower() == "true",
    )
    web_fetch_enabled: bool = Field(
        default_factory=lambda: os.getenv("AI_ASSIST_WEB_FETCH_ENABLED", "true").lower() == "true",
    )
    web_fetch_max_chars: int = Field(
        default_factory=lambda: int(os.getenv("AI_ASSIST_WEB_FETCH_MAX_CHARS", "20000")),
    )
    web_timeout_seconds: int = Field(
        default_factory=lambda: int(os.getenv("AI_ASSIST_WEB_TIMEOUT_SECONDS", "30")),
    )

    @property
    def use_custom_endpoint(self) -> bool:
        """Check if a custom Anthropic-compatible endpoint is configured"""
        return bool(self.anthropic_base_url)

    @property
    def custom_endpoint_headers(self) -> dict[str, str]:
        """Attribution headers to send to a custom endpoint (empty when none set)"""
        headers: dict[str, str] = {}
        if self.http_referer:
            headers["HTTP-Referer"] = self.http_referer
        if self.x_title:
            # OpenRouter's newer name for the app title; X-Title is kept for other endpoints.
            headers["X-Title"] = self.x_title
            headers["X-OpenRouter-Title"] = self.x_title
        return headers

    @property
    def effective_api_key(self) -> str:
        """API key to use for the LLM client (generic key wins, else Anthropic key)"""
        return self.llm_api_key or self.anthropic_api_key

    @property
    def use_vertex(self) -> bool:
        """Check if using Vertex AI instead of direct API"""
        # A custom endpoint always takes precedence over Vertex.
        return bool(self.vertex_project_id and not self.anthropic_api_key and not self.use_custom_endpoint)

    # MCP servers configuration
    mcp_servers: dict[str, MCPServerConfig] = Field(default_factory=dict)

    # Notification settings
    enable_notifications: bool = Field(default=True)
    notification_channel: str = Field(default="console", description="console, email, slack, etc.")

    # Script execution security (disabled by default)
    allow_skill_script_execution: bool = Field(
        default_factory=lambda: os.getenv("AI_ASSIST_ALLOW_SCRIPT_EXECUTION", "false").lower() == "true",
        description="Enable script execution from Agent Skills (security risk if enabled)",
    )

    # Permission policy for filesystem and shell tools.  Autonomous execution is
    # accepted only in compose-generated sandboxes (AI_ASSIST_SANDBOX=true).
    permission_mode: str = Field(
        default_factory=lambda: os.getenv("AI_ASSIST_PERMISSION_MODE", "manual").lower(),
        description="manual, auto, or autonomous",
    )

    # Command execution allowlist (Phase 1 security)
    allowed_commands: list[str] = Field(
        default_factory=lambda: [
            "grep",
            "find",
            "wc",
            "sort",
            "head",
            "tail",
            "ls",
            "cat",
            "diff",
            "file",
            "stat",
            "realpath",
            "jq",
            "yq",
            "cut",
            "tr",
            "uniq",
            "column",
            "rg",
            "basename",
            "dirname",
            "paste",
            "fmt",
            "fold",
            "expand",
            "unexpand",
            "nl",
            "sha256sum",
        ],
    )

    # Filesystem path restrictions (Phase 2 security)
    allowed_paths: list[str] = Field(
        default_factory=lambda: ["/tmp/ai-assist"],  # nosec B108
    )

    # Tools requiring user confirmation (Phase 4 security)
    # Note: create_directory no longer needs confirmation here because
    # path validation + path_confirmation_callback already handles security
    confirm_tools: list[str] = Field(
        default_factory=list,
    )
    # Tools exempt from the per-query result cache and loop detection (poll-safe,
    # e.g. async status checks). fnmatch patterns from AI_ASSIST_REPEATABLE_TOOLS.
    events_lease_ttl: float = Field(default_factory=lambda: float(os.getenv("AI_ASSIST_EVENTS_LEASE_TTL", "600")), gt=0)
    events_max_retries: int = Field(default_factory=lambda: int(os.getenv("AI_ASSIST_EVENTS_MAX_RETRIES", "5")), gt=0)
    events_rescan_interval: float = Field(
        default_factory=lambda: float(os.getenv("AI_ASSIST_EVENTS_RESCAN_INTERVAL", "30")), gt=0
    )
    repeatable_tools: list[str] = Field(
        default_factory=lambda: [
            "internal__events_*",
            "internal__screenshot_*",
            "internal__analyze_image",
            "internal__extract_image_text",
            "internal__compare_images",
            *_env_repeatable_tools(),
        ]
    )

    # Adaptive truncation limits (percentage of context window)
    message_limit_pct: float = Field(
        default_factory=lambda: float(os.getenv("AI_ASSIST_MESSAGE_LIMIT_PCT", "5.0")),
        description="Maximum percentage of context window per message (default: 5%, range: 1-20%)",
    )
    total_messages_pct: float = Field(
        default_factory=lambda: float(os.getenv("AI_ASSIST_TOTAL_MESSAGES_PCT", "60.0")),
        description="Maximum percentage of context window for all messages (default: 60%, range: 20-80%)",
    )
    reserve_pct: float = Field(
        default_factory=lambda: float(os.getenv("AI_ASSIST_RESERVE_PCT", "25.0")),
        description="Reserve percentage for system prompt and output buffer (default: 25%, range: 10-40%)",
    )

    @model_validator(mode="after")
    def validate_percentages(self) -> AiAssistConfig:
        """Validate that percentage allocations are within acceptable ranges"""
        self.permission_mode = self.permission_mode.lower()
        if self.permission_mode not in {"manual", "auto", "autonomous"}:
            logger.warning("Unknown AI_ASSIST_PERMISSION_MODE %r; using manual", self.permission_mode)
            self.permission_mode = "manual"
        if self.permission_mode == "autonomous" and os.getenv("AI_ASSIST_SANDBOX", "").lower() != "true":
            logger.warning("Autonomous permission mode requires an ai-assist sandbox; using manual")
            self.permission_mode = "manual"
        # Validate individual ranges
        if not 1.0 <= self.message_limit_pct <= 20.0:
            raise ValueError(f"message_limit_pct must be between 1 and 20, got {self.message_limit_pct}")
        if not 20.0 <= self.total_messages_pct <= 80.0:
            raise ValueError(f"total_messages_pct must be between 20 and 80, got {self.total_messages_pct}")
        if not 10.0 <= self.reserve_pct <= 40.0:
            raise ValueError(f"reserve_pct must be between 10 and 40, got {self.reserve_pct}")

        # Validate combinations don't exceed 100%
        if self.message_limit_pct + self.reserve_pct >= 100.0:
            raise ValueError(
                f"message_limit_pct ({self.message_limit_pct}) + reserve_pct ({self.reserve_pct}) must be < 100"
            )
        if self.total_messages_pct + self.reserve_pct >= 100.0:
            raise ValueError(
                f"total_messages_pct ({self.total_messages_pct}) + reserve_pct ({self.reserve_pct}) must be < 100"
            )

        return self

    @classmethod
    def from_env(cls, mcp_servers_file: Path | None = None, config_dir: Path | None = None) -> AiAssistConfig:
        """Load configuration from environment variables and YAML files

        Args:
            mcp_servers_file: Optional path to MCP servers config file
            config_dir: Optional config directory (defaults to get_config_dir())
        """
        if config_dir is None:
            config_dir = get_config_dir()

        env_file = config_dir / ".env"
        if env_file.exists():
            load_dotenv(env_file, override=True)

        if mcp_servers_file is None:
            mcp_servers_file = config_dir / "mcp_servers.yaml"

        mcp_servers = load_mcp_servers_from_yaml(mcp_servers_file)

        return cls(
            chatgpt_dir=config_dir.expanduser() / "chatgpt",
            anthropic_api_key=os.getenv("ANTHROPIC_API_KEY", ""),
            vertex_project_id=os.getenv("ANTHROPIC_VERTEX_PROJECT_ID"),
            vertex_region=os.getenv("ANTHROPIC_VERTEX_REGION"),
            anthropic_base_url=os.getenv("ANTHROPIC_BASE_URL"),
            llm_api_key=os.getenv("AI_ASSIST_API_KEY"),
            http_referer=os.getenv("AI_ASSIST_HTTP_REFERER", "https://github.com/ai-assist-org/ai-assist"),
            x_title=os.getenv("AI_ASSIST_X_TITLE", "ai-assist"),
            model=_env_session_model(),
            synthesis_model=_env_role_model("AI_ASSIST_SYNTHESIS_MODEL"),
            synthesis_effort=_env_role_effort("AI_ASSIST_SYNTHESIS_MODEL"),
            compaction_model=_env_role_model("AI_ASSIST_COMPACTION_MODEL"),
            compaction_effort=_env_role_effort("AI_ASSIST_COMPACTION_MODEL"),
            effort=_env_effort() or _env_session_model_effort(),
            model_default_effort=_env_session_model_effort(),
            model_tier_efforts=_env_model_tier_efforts(),
            model_tiers=_env_model_tiers(),
            enable_prompt_caching=os.getenv("AI_ASSIST_ENABLE_CACHE", "true").lower() == "true",
            defer_tools=os.getenv("AI_ASSIST_DEFER_TOOLS", "true").lower() == "true",
            capture_model_requests=os.getenv("AI_ASSIST_CAPTURE_MODEL_REQUESTS", "false").lower() == "true",
            enable_mlflow=os.getenv("AI_ASSIST_ENABLE_MLFLOW", "false").lower() == "true",
            mlflow_tracking_uri=os.getenv("MLFLOW_TRACKING_URI"),
            mlflow_experiment=os.getenv("AI_ASSIST_MLFLOW_EXPERIMENT", "ai-assist"),
            model_stream_first_event_timeout_seconds=int(os.getenv("AI_ASSIST_MODEL_FIRST_EVENT_TIMEOUT", "120")),
            model_stream_idle_timeout_seconds=int(os.getenv("AI_ASSIST_MODEL_IDLE_TIMEOUT", "120")),
            model_max_output_tokens=(
                int(os.environ["AI_ASSIST_MODEL_MAX_TOKENS"]) if os.getenv("AI_ASSIST_MODEL_MAX_TOKENS") else None
            ),
            model_context_window=(
                int(os.environ["AI_ASSIST_MODEL_CONTEXT_WINDOW"])
                if os.getenv("AI_ASSIST_MODEL_CONTEXT_WINDOW")
                else None
            ),
            default_query_timeout=int(os.getenv("AI_ASSIST_QUERY_TIMEOUT", "600")),
            command_timeout_max_seconds=int(
                os.getenv("AI_ASSIST_COMMAND_TIMEOUT_MAX", str(DEFAULT_COMMAND_TIMEOUT_MAX_SECONDS))
            ),
            jev_api_key=os.getenv("AI_ASSIST_JEV_API_KEY"),
            jev_api_url=os.getenv("AI_ASSIST_JEV_URL", "https://openrouter.ai/api/v1/systemone"),
            jev_model=os.getenv("AI_ASSIST_JEV_MODEL", "~typesafe/jev-latest"),
            jev_enabled=os.getenv("AI_ASSIST_JEV_ENABLED", "true").lower() == "true",
            jev_verify_tasks=os.getenv("AI_ASSIST_JEV_VERIFY_TASKS", "false").lower() == "true",
            jev_rerank=os.getenv("AI_ASSIST_JEV_RERANK", "false").lower() == "true",
            jev_verify_narration=os.getenv("AI_ASSIST_JEV_VERIFY_NARRATION", "false").lower() == "true",
            tavily_api_key=os.getenv("TAVILY_API_KEY"),
            brave_api_key=os.getenv("BRAVE_API_KEY"),
            exa_api_key=os.getenv("EXA_API_KEY"),
            perplexity_api_key=os.getenv("PERPLEXITY_API_KEY"),
            firecrawl_api_key=os.getenv("FIRECRAWL_API_KEY"),
            web_searxng_url=os.getenv("AI_ASSIST_SEARXNG_URL"),
            web_search_provider=os.getenv("AI_ASSIST_WEB_SEARCH_PROVIDER", "auto"),
            web_fetch_provider=os.getenv("AI_ASSIST_WEB_FETCH_PROVIDER", "auto"),
            web_search_enabled=os.getenv("AI_ASSIST_WEB_SEARCH_ENABLED", "true").lower() == "true",
            web_fetch_enabled=os.getenv("AI_ASSIST_WEB_FETCH_ENABLED", "true").lower() == "true",
            web_fetch_max_chars=int(os.getenv("AI_ASSIST_WEB_FETCH_MAX_CHARS", "20000")),
            web_timeout_seconds=int(os.getenv("AI_ASSIST_WEB_TIMEOUT_SECONDS", "30")),
            mcp_servers=mcp_servers,
        )


def load_mcp_servers_from_yaml(path: Path) -> dict[str, MCPServerConfig]:
    """Load MCP server configurations from YAML file

    Args:
        path: Path to mcp_servers.yaml file

    Returns:
        Dictionary of server name -> MCPServerConfig
    """
    if not path.exists():
        return {}

    try:
        with open(path) as f:
            data = yaml.safe_load(f)

        if not data or "servers" not in data:
            return {}

        servers = {}
        for name, config in data.get("servers", {}).items():
            if not config.get("enabled", True):
                continue

            env = {}
            for key, value in config.get("env", {}).items():
                env[key] = os.path.expandvars(value)

            pagination = None
            if "pagination" in config:
                pagination = PaginationConfig(**config["pagination"])

            channel = MCPChannelConfig(**config["channel"]) if "channel" in config else None
            scope = MCPScopeConfig(**config["scope"]) if "scope" in config else MCPScopeConfig()

            servers[name] = MCPServerConfig(
                command=config.get("command", ""),
                args=config.get("args", []),
                env=env,
                url=config.get("url"),
                transport=config.get("transport"),
                oauth=config.get("oauth", False),
                oauth_registration_endpoint=config.get("oauth_registration_endpoint"),
                oauth_callback_port=config.get("oauth_callback_port", 8765),
                oauth_authorization_endpoint=config.get("oauth_authorization_endpoint"),
                oauth_token_endpoint=config.get("oauth_token_endpoint"),
                oauth_normalize_root_issuer=config.get("oauth_normalize_root_issuer", False),
                oauth_assume_authorization_response_issuer=config.get(
                    "oauth_assume_authorization_response_issuer", False
                ),
                oauth_client_id=(
                    os.path.expandvars(config["oauth_client_id"]) if config.get("oauth_client_id") else None
                ),
                oauth_client_secret=(
                    os.path.expandvars(config["oauth_client_secret"]) if config.get("oauth_client_secret") else None
                ),
                oauth_token_endpoint_auth_method=config.get("oauth_token_endpoint_auth_method", "client_secret_post"),
                oauth_scopes=config.get("oauth_scopes", []),
                enabled=config.get("enabled", True),
                pagination=pagination,
                readonly_tools=config.get("readonly_tools", []),
                channel=channel,
                scope=scope,
            )

        return servers

    except yaml.YAMLError:
        logger.exception("Error parsing MCP servers YAML")
        return {}
    except KeyError:
        logger.exception("Missing required field in MCP server config")
        return {}
    except Exception:
        logger.exception("Error loading MCP servers")
        return {}


def load_local_variables(config_dir: Path | None = None) -> dict[str, str]:
    """Load user-defined AWL local variables from variables.yaml.

    Returns an empty dict if the file does not exist or is malformed.
    Values undergo ~ and $ENV_VAR expansion.
    """
    if config_dir is None:
        config_dir = get_config_dir()

    path = config_dir / "variables.yaml"
    if not path.exists():
        return {}

    try:
        with open(path) as f:
            data = yaml.safe_load(f)

        if not isinstance(data, dict):
            return {}

        result = {}
        for key, value in data.items():
            if not isinstance(key, str):
                continue
            str_val = str(value) if value is not None else ""
            str_val = os.path.expanduser(str_val)
            str_val = os.path.expandvars(str_val)
            result[key] = str_val

        return result

    except yaml.YAMLError:
        logger.exception("Error parsing variables.yaml")
        return {}
    except Exception:
        logger.exception("Error loading local variables")
        return {}


def get_config() -> AiAssistConfig:
    """Get the current configuration"""
    return AiAssistConfig.from_env()
