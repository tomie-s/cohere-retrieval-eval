"""Claude behind the agent loop, through the official SDK with its own retries turned off (see
http.py). The request matches the engine's createMessage call in src/lib/agent.ts (v1.0): cached
system prompt, automatic tool choice, one tool call at a time, and no temperature."""

import os
from typing import Any

import anthropic

from retrieval_eval.agent import MAX_TOKENS_PER_CALL, ModelReply, ToolCall
from retrieval_eval.http import (
    RETRY_STATUSES,
    ProviderError,
    RequestCount,
    TransientError,
    parse_retry_after,
    with_retries,
)

OVERLOADED = 529  # Anthropic's own "overloaded" status, not in the shared list


def make_client() -> anthropic.Anthropic:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is not set in .env")
    return anthropic.Anthropic(api_key=api_key, timeout=60, max_retries=0)


class ClaudeModel:
    provider = "anthropic"

    def __init__(self, model: str, client: Any = None):
        """client: an anthropic.Anthropic, or a stand-in with the same messages.create() in tests.
        Created from ANTHROPIC_API_KEY on first use when not given."""
        self.model = model
        self._client = client

    def start(self, turns: list[dict], system: str, tools: list[dict]) -> "ClaudeSession":
        if self._client is None:
            self._client = make_client()
        return ClaudeSession(self._client, self.model, turns, system, tools)


class ClaudeSession:
    def __init__(self, client: Any, model: str, turns: list[dict], system: str, tools: list[dict]):
        self.client = client
        self.messages: list[dict] = [{"role": t["role"], "content": t["content"]} for t in turns]
        self.params = {
            "model": model,
            "max_tokens": MAX_TOKENS_PER_CALL,
            "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            "tools": tools,
            "tool_choice": {"type": "auto", "disable_parallel_tool_use": True},
        }

    def _create(self) -> Any:
        try:
            return self.client.messages.create(**self.params, messages=list(self.messages))
        except anthropic.APIStatusError as error:
            # Status and body only: SDK errors also carry the request, with its headers.
            detail = f"returned HTTP {error.status_code}: {str(error.body)[:300]}"
            if error.status_code in RETRY_STATUSES | {OVERLOADED}:
                raise TransientError(detail, parse_retry_after(error.response.headers.get("retry-after"))) from None
            raise ProviderError(f"Anthropic {detail}") from None
        except anthropic.APIConnectionError as error:  # timeouts included
            raise TransientError(type(error).__name__) from None

    def send(self) -> ModelReply:
        count = RequestCount()
        response = with_retries(self._create, "Anthropic", count=count)
        # Passed back unchanged: thinking blocks must be preserved.
        self.messages.append({"role": "assistant", "content": response.content})
        tool_use = next((block for block in response.content if block.type == "tool_use"), None)
        usage = response.usage
        return ModelReply(
            tool_call=ToolCall(tool_use.id, tool_use.name, tool_use.input) if tool_use else None,
            refused=response.stop_reason == "refusal",
            stop_reason=response.stop_reason,
            text="" if tool_use else "".join(block.text for block in response.content if block.type == "text"),
            billed_units={
                "input_tokens": usage.input_tokens,
                "output_tokens": usage.output_tokens,
                "cache_read_tokens": usage.cache_read_input_tokens or 0,
                "cache_write_tokens": usage.cache_creation_input_tokens or 0,
            },
            requests=count.n,
            retries=count.retries,
            seconds=count.seconds,
        )

    def add_tool_result(self, call: ToolCall, content: str, is_error: bool) -> None:
        self.messages.append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": call.id, "content": content, "is_error": is_error}]})

    def add_user_message(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})
