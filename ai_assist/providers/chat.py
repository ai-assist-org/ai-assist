import json
from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

from openai import OpenAI
from pydantic import BaseModel

from ..config import AiAssistConfig
from . import IncompleteStream


def translate(**request: Any) -> dict[str, Any]:
    messages: list[dict[str, Any]] = []
    system = request.get("system")
    if system:
        messages.append(
            {"role": "system", "content": system if isinstance(system, str) else "\n".join(b["text"] for b in system)}
        )
    for message in request["messages"]:
        role, blocks = message["role"], message["content"]
        if isinstance(blocks, str):
            messages.append({"role": role, "content": blocks})
            continue
        if any(b["type"] == "image" for b in blocks):
            parts: list[dict[str, Any]] = []
            for block in blocks:
                if block["type"] == "text":
                    parts.append({"type": "text", "text": block["text"]})
                elif block["type"] == "image":
                    source = block["source"]
                    url = f"data:{source['media_type']};base64,{source['data']}"
                    parts.append({"type": "image_url", "image_url": {"url": url}})
                else:
                    raise ValueError("Unsupported multimodal content")
            messages.append({"role": role, "content": parts})
            continue
        texts, calls = [], []
        for block in blocks:
            match block["type"]:
                case "text":
                    texts.append(block["text"])
                case "tool_use":
                    calls.append(
                        {
                            "type": "function",
                            "id": block["id"],
                            "function": {"name": block["name"], "arguments": json.dumps(block["input"])},
                        }
                    )
                    if block.get("extra_content"):
                        calls[-1]["extra_content"] = block["extra_content"]
                case "tool_result":
                    content = block["content"]
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": block["tool_use_id"],
                            "content": content if isinstance(content, str) else json.dumps(content),
                        }
                    )
                case "thinking" | "redacted_thinking":
                    continue
                case _:
                    raise ValueError(f"Unsupported block: {block['type']}")
        if texts or calls:
            item: dict[str, Any] = {"role": role, "content": "\n".join(texts) if texts else None}
            if calls:
                item["tool_calls"] = calls
            messages.append(item)
    params: dict[str, Any] = {
        "model": request["model"],
        "messages": messages,
        "max_completion_tokens": request["max_tokens"],
    }
    if tools := request.get("tools"):
        params["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t.get("description", ""),
                    "parameters": t["input_schema"],
                },
            }
            for t in tools
        ]
    if effort := request.get("output_config", {}).get("effort"):
        params["reasoning_effort"] = "xhigh" if effort == "max" else effort
    params.update(stream=True, stream_options={"include_usage": True})
    return params


class Block(BaseModel):
    type: str
    text: str | None = None
    id: str | None = None
    name: str | None = None
    input: dict[str, Any] | None = None
    extra_content: dict[str, Any] | None = None


class OutputDetails(BaseModel):
    thinking_tokens: int


class Usage(BaseModel):
    input_tokens: int
    output_tokens: int
    cache_read_input_tokens: int
    output_tokens_details: OutputDetails


class Response(BaseModel):
    content: list[Block]
    stop_reason: str
    usage: Usage | None


class ChatStream:
    def __init__(self, chunks: Iterator[Any]) -> None:
        self.chunks = chunks
        self.text: list[str] = []
        self.calls: dict[int, dict[str, str]] = {}
        self.finish: str | None = None
        self.usage: Usage | None = None
        self.refused = False
        self.extra: dict[int, dict[str, Any]] = {}

    def __iter__(self) -> Iterator[Any]:
        for chunk in self.chunks:
            if usage := chunk.usage:
                cached = getattr(usage.prompt_tokens_details, "cached_tokens", 0) or 0
                thinking = getattr(usage.completion_tokens_details, "reasoning_tokens", 0) or 0
                self.usage = Usage(
                    input_tokens=usage.prompt_tokens - cached,
                    output_tokens=usage.completion_tokens,
                    cache_read_input_tokens=cached,
                    output_tokens_details=OutputDetails(thinking_tokens=thinking),
                )
            if not chunk.choices:
                continue
            choice = chunk.choices[0]
            self.finish = choice.finish_reason or self.finish
            delta = choice.delta
            self.refused |= bool(delta.refusal)
            for part in delta.tool_calls or []:
                call = self.calls.setdefault(part.index, {"id": "", "name": "", "arguments": ""})
                if extra := getattr(part, "extra_content", None):
                    self.extra.setdefault(part.index, {}).update(extra)
                if part.id:
                    call["id"] = part.id
                if part.function:
                    call["name"] = part.function.name or call["name"]
                    call["arguments"] += part.function.arguments or ""
            if delta.content:
                self.text.append(delta.content)
                yield SimpleNamespace(type="content_block_delta", delta=SimpleNamespace(text=delta.content))
            else:
                yield SimpleNamespace(type="progress")

    def get_final_message(self) -> Response:
        for _ in self:
            pass
        if self.refused or self.finish == "content_filter":
            return Response(content=[], stop_reason="refusal", usage=self.usage)
        if self.finish is None:
            raise IncompleteStream("Chat Completions stream ended before finish_reason")
        if self.finish not in ("stop", "tool_calls", "length") or bool(self.calls) != (self.finish == "tool_calls"):
            raise ValueError("Incomplete Chat Completions response")
        blocks = [Block(type="text", text="".join(self.text))] if self.text else []
        ids: set[str] = set()
        for index in sorted(self.calls):
            call = self.calls[index]
            if not call["id"] or not call["name"] or call["id"] in ids:
                raise ValueError("Invalid tool call")
            ids.add(call["id"])
            blocks.append(
                Block(
                    type="tool_use",
                    id=call["id"],
                    name=call["name"],
                    input=json.loads(call["arguments"]),
                    extra_content=self.extra.get(index),
                )
            )
        return Response(
            content=blocks,
            stop_reason={"stop": "end_turn", "length": "max_tokens", "tool_calls": "tool_use"}[self.finish],
            usage=self.usage,
        )


class ChatProvider:
    def __init__(self, config: AiAssistConfig) -> None:
        if not config.openai_api_key and not config.openai_base_url:
            raise ValueError("Set OPENAI_API_KEY or OPENAI_BASE_URL")
        self.client = OpenAI(
            api_key=config.openai_api_key or "not-needed",
            base_url=config.openai_base_url or "https://api.openai.com/v1",
            max_retries=5,
        )

    @property
    def messages(self) -> ChatProvider:
        return self

    @contextmanager
    def stream(self, **request: Any) -> Iterator[ChatStream]:
        chunks = self.client.chat.completions.create(**translate(**request))
        try:
            yield ChatStream(iter(chunks))
        finally:
            chunks.close()

    def create(self, **request: Any) -> Response:
        with self.stream(**request) as stream:
            return stream.get_final_message()
