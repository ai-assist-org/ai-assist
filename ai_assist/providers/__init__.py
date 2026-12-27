from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import Any, Protocol

from anthropic import Anthropic, AnthropicVertex

from ..config import AiAssistConfig
from ..output import console_print


class IncompleteStream(ValueError):
    """A provider closed a stream without a terminal event."""


class Messages(Protocol):
    def stream(self, **request: Any) -> AbstractContextManager[Any]: ...
    def create(self, **request: Any) -> Any: ...


class ModelProvider(Protocol):
    @property
    def messages(self) -> Messages: ...


def anthropic_client(
    config: AiAssistConfig,
    direct: Callable[..., Anthropic],
    vertex: Callable[..., AnthropicVertex],
) -> Anthropic | AnthropicVertex:
    if config.use_custom_endpoint:
        console_print(f"Using custom endpoint: {config.anthropic_base_url}")
        custom_kwargs: dict[str, Any] = {}
        if config.custom_endpoint_headers:
            custom_kwargs["default_headers"] = config.custom_endpoint_headers
        return direct(
            api_key=config.effective_api_key or "not-needed",
            base_url=config.anthropic_base_url,
            max_retries=5,
            **custom_kwargs,
        )
    elif config.use_vertex:
        vertex_kwargs: dict[str, Any] = {"project_id": config.vertex_project_id}
        if config.vertex_region:
            vertex_kwargs["region"] = config.vertex_region
            console_print(f"Using Vertex AI: project={config.vertex_project_id}, region={config.vertex_region}")
        else:
            console_print(f"Using Vertex AI: project={config.vertex_project_id} (default region)")

        return vertex(**vertex_kwargs, max_retries=5)
    else:
        return direct(api_key=config.anthropic_api_key, max_retries=5)


def provider_for(config: Any, role: str) -> str:
    default = getattr(config, "provider", "anthropic")
    if role.startswith("tier:"):
        return getattr(config, "tier_providers", {}).get(role[5:], default)
    return getattr(config, f"{role}_provider", None) or default


def client_for(agent: Any, role: str = "session") -> ModelProvider:
    config = agent.config
    provider = provider_for(config, role)
    if provider in ("chatgpt", "responses"):
        from .responses import ResponsesProvider

        attr = "_" + provider + "_provider"
        if getattr(agent, attr, None) is None:
            setattr(agent, attr, ResponsesProvider(config, provider == "chatgpt"))
        return getattr(agent, attr)
    if provider != "openai":
        if agent.anthropic is None:
            agent.anthropic = anthropic_client(config, Anthropic, AnthropicVertex)
        return agent.anthropic
    from .chat import ChatProvider

    if getattr(agent, "_chat_provider", None) is None:
        agent._chat_provider = ChatProvider(config)
    return agent._chat_provider
