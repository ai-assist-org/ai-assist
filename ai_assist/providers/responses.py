import json
from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

from openai import OpenAI

from ..config import AiAssistConfig
from . import IncompleteStream, chat, subscription
from .chat import Block, OutputDetails, Response, Usage


def translate(plan: bool, **request: Any) -> dict[str, Any]:
    source = chat.translate(**request)
    items: list[dict[str, Any]] = []
    params: dict[str, Any] = {
        "model": source["model"],
        "input": items,
        "store": False,
        "stream": True,
        "include": ["reasoning.encrypted_content"],
    }
    if not plan:
        params["max_output_tokens"] = source["max_completion_tokens"]
    for message in source["messages"]:
        role = message["role"]
        if role == "system":
            params["instructions"] = message["content"]
            continue
        if role == "tool":
            items.append(
                {"type": "function_call_output", "call_id": message["tool_call_id"], "output": message["content"]}
            )
            continue
        content = message["content"]
        if isinstance(content, list):
            content = [
                (
                    {"type": "input_text", "text": p["text"]}
                    if p["type"] == "text"
                    else {"type": "input_image", "image_url": p["image_url"]["url"], "detail": "auto"}
                )
                for p in content
            ]
        if content:
            items.append({"role": role, "content": content})
        for call in message.get("tool_calls", []):
            for encrypted in call.get("extra_content", {}).get("responses_reasoning", []):
                items.append(
                    {
                        "type": "reasoning",
                        "id": encrypted["id"],
                        "encrypted_content": encrypted["content"],
                        "summary": [],
                    }
                )
            items.append(
                dict(
                    type="function_call",
                    call_id=call["id"],
                    **call["function"],
                    **({"namespace": "ai_assist"} if plan else {}),
                )
            )
    if "tools" in source:
        params["tools"] = [dict(type="function", strict=False, **t["function"]) for t in source["tools"]]
        if plan:
            params["tools"] = [
                {
                    "type": "namespace",
                    "name": "ai_assist",
                    "description": "Tools available to ai-assist",
                    "tools": params["tools"],
                }
            ]
    if "reasoning_effort" in source:
        params["reasoning"] = {"effort": source["reasoning_effort"]}
    return params


def final(response: Any, incomplete: bool) -> Response:
    usage = None
    if u := response.usage:
        cached = getattr(u.input_tokens_details, "cached_tokens", 0) or 0
        usage = Usage(
            input_tokens=u.input_tokens - cached,
            cache_read_input_tokens=cached,
            output_tokens=u.output_tokens,
            output_tokens_details=OutputDetails(
                thinking_tokens=getattr(u.output_tokens_details, "reasoning_tokens", 0) or 0
            ),
        )
    blocks: list[Block] = []
    reasoning: list[dict[str, str]] = []
    ids: set[str] = set()
    if incomplete and getattr(response.incomplete_details, "reason", None) != "max_output_tokens":
        return Response(content=[], stop_reason="refusal", usage=usage)
    for item in response.output:
        if item.type == "reasoning" and item.encrypted_content:
            reasoning.append({"id": item.id, "content": item.encrypted_content})
        elif item.type == "message":
            for part in item.content:
                if part.type == "refusal":
                    return Response(content=[], stop_reason="refusal", usage=usage)
                if part.type == "output_text":
                    blocks.append(Block(type="text", text=part.text))
        elif item.type == "function_call" and not incomplete:
            if (
                not item.call_id
                or item.call_id in ids
                or not item.name
                or getattr(item, "status", None) not in (None, "completed")
            ):
                raise ValueError("Invalid Responses tool call")
            ids.add(item.call_id)
            blocks.append(
                Block(
                    type="tool_use",
                    id=item.call_id,
                    name=item.name,
                    input=json.loads(item.arguments),
                    extra_content={"responses_reasoning": reasoning} if reasoning else None,
                )
            )
            reasoning = []
    return Response(
        content=blocks, stop_reason="max_tokens" if incomplete else "tool_use" if ids else "end_turn", usage=usage
    )


class ResponseStream:
    def __init__(self, events: Iterator[Any]) -> None:
        self.events = events
        self.result: Response | None = None

    def __iter__(self) -> Iterator[Any]:
        for event in self.events:
            if event.type in ("response.completed", "response.incomplete"):
                self.result = final(event.response, event.type == "response.incomplete")
                return
            if event.type in ("response.failed", "error"):
                error = getattr(getattr(event, "response", None), "error", event)
                raise ValueError(f"Responses API failed: {getattr(error,'code',None)}")
            if event.type == "response.output_text.delta":
                yield SimpleNamespace(type="content_block_delta", delta=SimpleNamespace(text=event.delta))
            else:
                yield SimpleNamespace(type="progress")

    def get_final_message(self) -> Response:
        if self.result is None:
            for _ in self:
                pass
        if self.result is None:
            raise IncompleteStream("Responses stream ended before completion")
        return self.result


class ResponsesProvider:
    def __init__(self, config: AiAssistConfig, plan: bool) -> None:
        self.plan = plan
        if plan:
            self.client = OpenAI(
                api_key=lambda: subscription.access_token(config.chatgpt_dir),
                base_url=subscription.RESOURCE,
                max_retries=5,
            )
        else:
            self.client = chat.ChatProvider(config).client

    @property
    def messages(self) -> ResponsesProvider:
        return self

    @contextmanager
    def stream(self, **request: Any) -> Iterator[ResponseStream]:
        with self.client.responses.create(**translate(self.plan, **request)) as events:
            yield ResponseStream(iter(events))

    def create(self, **request: Any) -> Response:
        with self.stream(**request) as stream:
            return stream.get_final_message()
