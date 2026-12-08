"""Claude model pricing and token cost computation."""

import logging
import re

logger = logging.getLogger(__name__)

# Per-million-token pricing: (input, output, cache_write, cache_read)
# Cache write = 1.25× input, cache read = 0.1× input (0.05× on Opus 5.5 / Sonnet 5.5)
# Source: https://platform.claude.com/docs/en/about-claude/pricing (2026-10-27)
MODEL_PRICING: dict[str, tuple[float, float, float, float]] = {
    "claude-fable-5": (10.00, 50.00, 12.50, 1.00),
    "claude-mythos-5": (10.00, 50.00, 12.50, 1.00),
    "claude-opus-5-5": (4.00, 20.00, 5.00, 0.20),  # 5% cache read (not the usual 10%)
    "claude-sonnet-5-5": (2.00, 10.00, 2.50, 0.10),  # 5% cache read (not the usual 10%)
    "claude-opus-4-8": (5.00, 25.00, 6.25, 0.50),
    "claude-opus-4-7": (5.00, 25.00, 6.25, 0.50),
    "claude-opus-4-6": (5.00, 25.00, 6.25, 0.50),
    "claude-opus-4-5": (5.00, 25.00, 6.25, 0.50),
    "claude-sonnet-5": (2.00, 10.00, 2.50, 0.20),  # introductory $2/$10 made permanent, Sep 2026
    "claude-sonnet-4-6": (3.00, 15.00, 3.75, 0.30),
    "claude-sonnet-4-5": (3.00, 15.00, 3.75, 0.30),
    # Haiku 5.5: rates for prompts up to 100K tokens; longer prompts bill 5x (not modeled)
    "claude-haiku-5-5": (0.10, 0.50, 0.125, 0.01),
    "claude-haiku-4-5": (1.00, 5.00, 1.25, 0.10),
    "claude-3-5-haiku": (0.80, 4.00, 1.00, 0.08),
    "claude-3-5-sonnet": (3.00, 15.00, 3.75, 0.30),
    "claude-3-opus": (15.00, 75.00, 18.75, 1.50),
    "claude-3-haiku": (0.25, 1.25, 0.3125, 0.025),
    # Open-weight models hosted via the EnMaaS gateway — approved, no usage cost
    "rits/zai-org/glm-5-3": (0.0, 0.0, 0.0, 0.0),
    "rits/deepseek-ai/DeepSeek-V4.1-Flash-1017": (0.0, 0.0, 0.0, 0.0),
    "rits/meta-models/Muse-Spark-Open-816B-A42B-NVFP4": (0.0, 0.0, 0.0, 0.0),
    "rits/thinkingmachines/Inkling-2-Small": (0.0, 0.0, 0.0, 0.0),
}

_SUFFIX_RE = re.compile(r"[-@](20\d{6}|default|latest)$")
_DEFAULT_FAMILY = "claude-sonnet-4-6"


def is_known_model(model: str) -> bool:
    """Return True if the model has a known pricing entry (directly or after suffix stripping)."""
    return model in MODEL_PRICING or _SUFFIX_RE.sub("", model) in MODEL_PRICING


def get_pricing(model: str) -> tuple[float, float, float, float]:
    """Get per-million-token pricing for a model.

    Strips date suffixes (-YYYYMMDD, @YYYYMMDD, @default) to find the family.
    Falls back to Sonnet 4.6 pricing with a warning.
    """
    if model in MODEL_PRICING:
        return MODEL_PRICING[model]

    family = _SUFFIX_RE.sub("", model)
    if family in MODEL_PRICING:
        return MODEL_PRICING[family]

    logger.warning("Unknown model %r for pricing, using %s rates", model, _DEFAULT_FAMILY)
    return MODEL_PRICING[_DEFAULT_FAMILY]


def safe_int(val) -> int:
    try:
        return int(val) if val else 0
    except TypeError, ValueError:
        return 0


def prompt_tokens(token_entry: dict) -> int:
    """Total prompt size of a turn: uncached input plus cache writes and reads.

    The API's input_tokens excludes cached tokens, so on its own it understates
    how full the context is once prompt caching is in use.
    """
    return (
        safe_int(token_entry.get("input_tokens", 0))
        + safe_int(token_entry.get("cache_creation_input_tokens", 0))
        + safe_int(token_entry.get("cache_read_input_tokens", 0))
    )


def compute_turn_cost(model: str, token_entry: dict, zero_if_unknown: bool = False) -> float:
    """Compute USD cost for a single turn's token usage.

    Args:
        model: Model identifier (e.g. "claude-opus-4-6-20260205")
        token_entry: Dict with input_tokens, output_tokens, and optional cache fields
        zero_if_unknown: If True, report $0 for models with no known pricing entry
            (e.g. self-hosted models behind a custom endpoint) instead of guessing.

    Returns:
        Cost in USD
    """
    if zero_if_unknown and not is_known_model(model):
        return 0.0

    input_rate, output_rate, cache_write_rate, cache_read_rate = get_pricing(model)

    # The API reports input_tokens excluding cache reads and writes, so the
    # three input fields are billed independently.
    input_tokens = safe_int(token_entry.get("input_tokens", 0))
    output_tokens = safe_int(token_entry.get("output_tokens", 0))
    cache_write_tokens = safe_int(token_entry.get("cache_creation_input_tokens", 0))
    cache_read_tokens = safe_int(token_entry.get("cache_read_input_tokens", 0))

    cost = (
        input_tokens * input_rate
        + output_tokens * output_rate
        + cache_write_tokens * cache_write_rate
        + cache_read_tokens * cache_read_rate
    ) / 1_000_000

    return cost
