"""Cohere Command behind the agent loop, through the official SDK's v2 chat, paced to the trial
key's limit and with the SDK's own retries turned off (see http.py and cohere_client.py).

The prompt, tool descriptions and limits are the engine's. What the API makes different:
- Tool definitions are wrapped as functions; their JSON schemas are sent unchanged.
- There is no setting for one tool call at a time, as Claude has. When the model asks for several,
  only the first is used and kept in the history, and the number dropped is recorded.
- A tool result cannot be marked as an error, so a rejection is sent as its text alone.
- A tool call the API cannot read comes back as HTTP 422 instead of a reply. That is the model's
  mistake, so it uses up a model call and gets the engine's reminder, like a reply without a tool
  call. It is not resent, which would give Command attempts that Claude does not get. The error
  carries no usage, so the tokens of such a call are missing from the totals.
- There is no refusal signal, so a refusal looks like a reply without a tool call.
- tool_choice can force a tool call in every reply. It is off unless the config asks for it, since
  the engine leaves Claude free to answer in text.
- Citations are on by default, and their markup can end up inside tool calls, even in place of a
  product ID. A config can turn them off.
Temperature is left at the provider's default for both models, as the engine sets none."""

import json
from typing import Any

from retrieval_eval import cohere_client
from retrieval_eval.agent import MAX_TOKENS_PER_CALL, ModelReply, ToolCall
from retrieval_eval.http import RateLimiter, RequestCount, TransientError, with_retries

TRIAL_CHATS_PER_MINUTE = 20  # Cohere trial key limit, from the key-and-limits task (Task 1, CBO-1)


def as_function(tool: dict) -> dict:
    """The engine's tool definition in Cohere's format."""
    return {"type": "function", "function": {
        "name": tool["name"], "description": tool["description"], "parameters": tool["input_schema"]}}


def _arguments(text: str | None) -> Any:
    """Arguments arrive as JSON text. Anything unreadable is passed on as it is, and the agent's
    validation rejects it with a message the model can act on."""
    try:
        return json.loads(text or "")
    except ValueError:
        return text


class CommandModel:
    provider = "cohere"

    def __init__(self, model: str, client: Any = None, limiter: RateLimiter | None = None,
                 tool_choice: str | None = None, citations: str | None = None):
        """client: a cohere.ClientV2, or a stand-in with the same chat() in tests. Created from
        COHERE_API_KEY on first use when not given."""
        self.model = model
        self.options: dict[str, Any] = {}
        if tool_choice:
            self.options["tool_choice"] = tool_choice
        if citations:
            self.options["citation_options"] = {"mode": citations}
        self._client = client
        self.limiter = limiter or RateLimiter(TRIAL_CHATS_PER_MINUTE)

    def start(self, turns: list[dict], system: str, tools: list[dict]) -> "CommandSession":
        if self._client is None:
            self._client = cohere_client.make_client()
        return CommandSession(self._client, self.model, self.limiter, turns, system, tools, self.options)


class CommandSession:
    def __init__(self, client: Any, model: str, limiter: RateLimiter, turns: list[dict], system: str,
                 tools: list[dict], options: dict[str, Any]):
        self.client, self.limiter = client, limiter
        self.messages: list[dict] = [{"role": "system", "content": system}]
        self.messages += [{"role": t["role"], "content": t["content"]} for t in turns]
        self.params = {
            "model": model,
            "max_tokens": MAX_TOKENS_PER_CALL,
            "tools": [as_function(tool) for tool in tools],
            "request_options": cohere_client.NO_SDK_RETRIES,
            **options,
        }

    def _chat(self) -> Any:
        """The response, or None when the API rejected the model's own tool call."""
        try:
            response = cohere_client.send(lambda: self.client.chat(**self.params, messages=list(self.messages)))
        except cohere_client.InvalidToolGeneration:
            return None
        if response.finish_reason in ("ERROR", "TIMEOUT"):  # the provider failed, not the model
            raise TransientError(f"finished with {response.finish_reason}")
        return response

    def send(self) -> ModelReply:
        count = RequestCount()
        response = with_retries(self._chat, "Cohere", count=count, limiter=self.limiter)
        if response is None:
            return ModelReply(tool_call=None, stop_reason=cohere_client.INVALID_TOOL_GENERATION,
                              requests=count.n, retries=count.retries, seconds=count.seconds)
        message = response.message
        tool_calls = message.tool_calls or []
        call, text = None, ""
        if tool_calls:
            first = tool_calls[0]
            function = {"name": first.function.name, "arguments": first.function.arguments}
            call = ToolCall(first.id, first.function.name or "", _arguments(first.function.arguments))
            reply = {"role": "assistant", "tool_calls": [{"id": first.id, "type": "function", "function": function}]}
            if message.tool_plan:
                reply["tool_plan"] = message.tool_plan
            self.messages.append(reply)
        elif text := "".join(block.text for block in message.content or [] if block.type == "text"):
            self.messages.append({"role": "assistant", "content": text})
        billed = response.usage.billed_units if response.usage else None
        return ModelReply(
            tool_call=call,
            stop_reason=response.finish_reason,
            text=text,
            dropped_calls=max(len(tool_calls) - 1, 0),
            billed_units={"input_tokens": int(billed.input_tokens or 0), "output_tokens": int(billed.output_tokens or 0)}
            if billed else {},
            requests=count.n,
            retries=count.retries,
            seconds=count.seconds,
        )

    def add_tool_result(self, call: ToolCall, content: str, is_error: bool) -> None:
        self.messages.append({"role": "tool", "tool_call_id": call.id, "content": content})

    def add_user_message(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})
