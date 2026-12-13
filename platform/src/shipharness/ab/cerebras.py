"""Adapt Cerebras Chat Completions to Harness's Responses-style call/return shape.

Cerebras supports OpenAI's Chat Completions, not the Responses endpoints
the original harness uses. This adapter preserves function call IDs, 
tool result ordering, reviewer JSON validation, and actual token accounting.
It wraps the (optionally LangSmith-instrumented) OpenAI SDK instance.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from pydantic import ValidationError

from shipharness.reviewer.models import Review


class _OutputItem:
    def __init__(self, data: dict[str, Any]) -> None:
        self.data = data
        self.type = data.get("type")
        self.content = []

    def model_dump(self, *, exclude_none: bool = False) -> dict[str, Any]:
        return dict(self.data)


def _as_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    return "\n".join(
        part.get("text", "")
        for part in content
        if isinstance(part, dict) and part.get("type") in {"input_text", "output_text", "text"}
    )


def _chat_messages(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Preserve chronological messages and each tool call's matching result."""
    messages: list[dict[str, Any]] = []
    for item in items:
        kind = item.get("type")
        if kind == "function_call":
            call_id = item.get("call_id") or item.get("id")
            if not call_id:
                raise ValueError("tool call without call_id")
            call = {
                "id": str(call_id),
                "type": "function",
                "function": {
                    "name": str(item.get("name", "")),
                    "arguments": str(item.get("arguments", "{}")),
                },
            }
            if (messages and messages[-1].get("role") == "assistant"
                    and "tool_calls" in messages[-1]):
                messages[-1]["tool_calls"].append(call)
            else:
                messages.append({"role": "assistant", "content": None, "tool_calls": [call]})
        elif kind == "function_call_output":
            messages.append({
                "role": "tool",
                "tool_call_id": str(item.get("call_id", "")),
                "content": str(item.get("output", "")),
            })
        elif kind == "message":
            role = item.get("role", "assistant")
            messages.append({"role": "system" if role == "developer" else role,
                             "content": _as_text(item.get("content"))})
        elif kind is None and item.get("role"):
            role = item["role"]
            messages.append({"role": "system" if role == "developer" else role,
                             "content": _as_text(item.get("content"))})
        # Reasoning-only Responses objects do not have a Chat counterpart.
    return messages


def _tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{
        "type": "function",
        "function": {
            "name": tool["name"],
            "description": tool["description"],
            "parameters": tool["parameters"],
            # non-strict schemas support omitted optional tool arguments
            "strict": bool(tool.get("strict", False)),
        },
    } for tool in tools]


def _usage(chat_usage: Any) -> Any:
    if chat_usage is None:
        raise ValueError("Cerebras response missing usage; cannot settle cost safely")
    details = getattr(chat_usage, "completion_tokens_details", None)
    prompt_details = getattr(chat_usage, "prompt_tokens_details", None)
    return SimpleNamespace(
        input_tokens=int(getattr(chat_usage, "prompt_tokens", 0) or 0),
        output_tokens=int(getattr(chat_usage, "completion_tokens", 0) or 0),
        input_tokens_details=SimpleNamespace(
            cached_tokens=int(getattr(prompt_details, "cached_tokens", 0) or 0),
            cache_write_tokens=0,
        ),
        output_tokens_details=SimpleNamespace(
            reasoning_tokens=int(getattr(details, "reasoning_tokens", 0) or 0),
        ),
    )


def _base_response(completion: Any) -> Any:
    choice = completion.choices[0]
    message = choice.message
    content = message.content or ""
    output = []
    if content:
        output.append(_OutputItem({
            "type": "message", "role": "assistant",
            "content": [{"type": "output_text", "text": content}],
        }))
    for call in message.tool_calls or []:
        output.append(_OutputItem({
            "type": "function_call",
            "call_id": call.id,
            "name": call.function.name,
            "arguments": call.function.arguments,
        }))
    status = "incomplete" if choice.finish_reason == "length" else "completed"
    return SimpleNamespace(
        output=output,
        usage=_usage(completion.usage),
        status=status,
        incomplete_details=(
            SimpleNamespace(reason="max_output_tokens") if status == "incomplete" else None
        ),
        service_tier=None,
        output_text=content,
    )


class CerebrasResponsesAdapter:
    """Expose just the two Responses calls used by Harness via Cerebras Chat."""

    def __init__(self, raw_client: Any) -> None:
        self.raw_client = raw_client
        self.responses = self

    def create(
        self, *, model: str, input: list[dict[str, Any]], tools: list[dict[str, Any]],
        tool_choice: str = "auto", parallel_tool_calls: bool = False,
        reasoning: dict[str, str] | None = None, max_output_tokens: int,
    ) -> Any:
        kwargs: dict[str, Any] = {
            "model": model, "messages": _chat_messages(input),
            "max_completion_tokens": max_output_tokens,
        }
        # Cerebras Chat Completions expects tool fields only when tools exist.
        # The Explore handoff deliberately uses a tool-free planning call.
        if tools:
            kwargs["tools"] = _tools(tools)
            kwargs["tool_choice"] = tool_choice
        if reasoning and reasoning.get("effort"):
            kwargs["reasoning_effort"] = reasoning["effort"]
        completion = self.raw_client.chat.completions.create(**kwargs)
        return _base_response(completion)

    def parse(
        self, *, model: str, input: list[dict[str, Any]],
        text_format: type[Review], reasoning: dict[str, str] | None = None,
        max_output_tokens: int,
    ) -> Any:
        # Reviewer has no tools and must be validated locally; never fabricate
        # a successful review if JSON parsing/validation fails.
        kwargs: dict[str, Any] = {
            "model": model, "messages": _chat_messages(input),
            "max_completion_tokens": max_output_tokens,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "review",
                    "schema": text_format.model_json_schema(),
                    "strict": False,
                },
            },
        }
        if reasoning and reasoning.get("effort"):
            kwargs["reasoning_effort"] = reasoning["effort"]
        completion = self.raw_client.chat.completions.create(**kwargs)
        result = _base_response(completion)
        try:
            result.output_parsed = text_format.model_validate_json(result.output_text)
        except (ValueError, ValidationError):
            result.output_parsed = None
        return result
