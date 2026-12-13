"""Offline contract tests for the Cerebras Chat Completions compatibility adapter."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

from shipharness.ab.cerebras import CerebrasResponsesAdapter, _chat_messages
from shipharness.reviewer.models import Review


def _completion(*, content: str | None = None, tool_calls: list[Any] | None = None,
                input_tokens: int = 120, output_tokens: int = 30,
                finish_reason: str = "stop") -> Any:
    return SimpleNamespace(
        choices=[SimpleNamespace(
            finish_reason=finish_reason,
            message=SimpleNamespace(content=content, tool_calls=tool_calls),
        )],
        usage=SimpleNamespace(prompt_tokens=input_tokens, completion_tokens=output_tokens),
    )


class FakeChatCompletions:
    def __init__(self, response: Any) -> None:
        self.response = response
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self.response


def _client(response: Any) -> tuple[CerebrasResponsesAdapter, FakeChatCompletions]:
    chat = FakeChatCompletions(response)
    return CerebrasResponsesAdapter(
        SimpleNamespace(chat=SimpleNamespace(completions=chat))
    ), chat


def test_chat_tools_and_call_result_replay_preserve_ids() -> None:
    tool_call = SimpleNamespace(
        id="call_123",
        function=SimpleNamespace(name="read_file", arguments='{"path":"app.py"}'),
    )
    adapter, chat = _client(_completion(tool_calls=[tool_call]))
    items = [
        {"role": "developer", "content": [{"type": "input_text", "text": "Policy"}]},
        {"role": "user", "content": [{"type": "input_text", "text": "Fix bug"}]},
    ]
    schema = [{"type": "function", "name": "read_file", "description": "Read file",
               "strict": False, "parameters": {"type": "object", "properties": {
                   "path": {"type": "string"},
               }, "required": ["path"], "additionalProperties": False}}]
    response = adapter.responses.create(
        model="qwen-3.8-27b", input=items, tools=schema,
        max_output_tokens=1024, reasoning={"effort": "low"},
    )
    call = response.output[0].model_dump()
    assert call == {"type": "function_call", "call_id": "call_123",
                    "name": "read_file", "arguments": '{"path":"app.py"}'}
    assert response.usage.input_tokens == 120
    assert response.usage.output_tokens == 30
    assert chat.calls[0]["messages"][0]["role"] == "system"
    assert chat.calls[0]["tools"][0]["function"]["name"] == "read_file"
    assert "max_output_tokens" not in chat.calls[0]
    assert chat.calls[0]["max_completion_tokens"] == 1024

    items.extend([call, {
        "type": "function_call_output", "call_id": "call_123", "output": "file contents",
    }])
    replay = _chat_messages(items)
    assert replay[-2]["tool_calls"][0]["id"] == "call_123"
    assert replay[-1] == {"role": "tool", "tool_call_id": "call_123",
                          "content": "file contents"}


def test_multiple_calls_keep_all_matching_tool_ids() -> None:
    items = [
        {"role": "developer", "content": "instructions"},
        {"role": "user", "content": "task"},
        {"type": "function_call", "call_id": "one", "name": "search", "arguments": "{}"},
        {"type": "function_call", "call_id": "two", "name": "read_file", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "one", "output": "found"},
        {"type": "function_call_output", "call_id": "two", "output": "text"},
    ]
    translated = _chat_messages(items)
    assert [x["id"] for x in translated[2]["tool_calls"]] == ["one", "two"]
    assert [x["tool_call_id"] for x in translated[3:]] == ["one", "two"]


def test_review_requires_valid_structured_result() -> None:
    valid = {"findings": [], "tenant_isolation_risk": "none",
             "verdict": "reject", "summary": "Ticket not implemented"}
    adapter, chat = _client(_completion(content=json.dumps(valid)))
    result = adapter.responses.parse(
        model="qwen-3.8-27b",
        input=[{"role": "developer", "content": [{"type": "input_text", "text": "Review"}]}],
        text_format=Review, reasoning={"effort": "medium"},
        max_output_tokens=2000,
    )
    assert isinstance(result.output_parsed, Review)
    assert result.output_parsed.verdict == "reject"
    assert chat.calls[0]["response_format"]["type"] == "json_schema"
    assert "tools" not in chat.calls[0]


def test_invalid_review_never_gets_a_fabricated_verdict() -> None:
    adapter, _ = _client(_completion(content='{"verdict": "accept"}'))
    result = adapter.responses.parse(
        model="qwen-3.8-27b", input=[], text_format=Review, max_output_tokens=2000,
    )
    assert result.output_parsed is None


def test_missing_token_usage_fails_closed() -> None:
    adapter, chat = _client(_completion(content="ok"))
    chat.response.usage = None
    with pytest.raises(ValueError, match="missing usage"):
        adapter.responses.create(
            model="qwen-3.8-27b", input=[], tools=[], max_output_tokens=512,
        )


def test_tool_free_explore_call_omits_tool_fields() -> None:
    adapter, chat = _client(_completion(content="Implementation plan"))
    response = adapter.responses.create(
        model="qwen-3.8-27b",
        input=[{"role": "user", "content": "Plan the changes"}],
        tools=[],
        max_output_tokens=3000,
        reasoning={"effort": "low"},
    )
    assert response.output_text == "Implementation plan"
    assert "tools" not in chat.calls[0]
    assert "tool_choice" not in chat.calls[0]
    assert chat.calls[0]["reasoning_effort"] == "low"
