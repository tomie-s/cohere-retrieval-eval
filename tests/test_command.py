"""The Command adapter with a fake SDK client: the requests it sends, and what the API makes
different from Claude."""

import copy
import json
from types import SimpleNamespace

import pytest
from cohere.core.api_error import ApiError
from cohere.v2.types import V2ChatResponse

from retrieval_eval.agent import AgentGenerator
from retrieval_eval.command import CommandModel
from retrieval_eval.config import CONFIGS_DIR, GenerationConfig, load_config
from retrieval_eval.http import ProviderError, RateLimiter

SEARCH = ("search_tools", '{"query": "investing"}')
ASK = ("ask_clarifying_question", '{"question": "What goal?"}')


def reply(*calls: tuple[str, str], text: str | None = None, finish: str = "TOOL_CALL") -> V2ChatResponse:
    message: dict = {"role": "assistant"}
    if calls:
        message["tool_plan"] = "I will search."
        message["tool_calls"] = [{"id": f"call_{i}", "type": "function", "function": {"name": n, "arguments": a}}
                                 for i, (n, a) in enumerate(calls)]
    if text is not None:
        message["content"] = [{"type": "text", "text": text}]
    return V2ChatResponse.model_validate({
        "id": "r", "finish_reason": finish, "message": message,
        "usage": {"billed_units": {"input_tokens": 100.0, "output_tokens": 20.0},
                  "tokens": {"input_tokens": 900.0, "output_tokens": 30.0}}})


class FakeCohere:
    def __init__(self, *script):
        self.script, self.requests = list(script), []

    def chat(self, **params):
        self.requests.append(copy.deepcopy(params))
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


@pytest.fixture
def prompts() -> tuple[str, list[dict]]:
    config = load_config(CONFIGS_DIR / "e_generation.yaml")
    assert isinstance(config, GenerationConfig)
    return config.system_prompt.read_text(), json.loads(config.tool_definitions.read_text())


@pytest.fixture(autouse=True)
def sleeps(monkeypatch) -> list[float]:
    waits: list[float] = []
    monkeypatch.setattr("retrieval_eval.http.time.sleep", waits.append)
    return waits


def generate(client, prompts, **options):
    model = CommandModel("command-a-03-2025", client, RateLimiter(1e9), **options)
    return AgentGenerator(model, lambda query: [], *prompts).generate([{"role": "user", "content": "hi"}])


def test_requests_carry_the_engines_prompt_and_tools(prompts):
    client = FakeCohere(reply(SEARCH), reply(ASK))
    g = generate(client, prompts)
    system, tools = prompts
    first, second = client.requests
    for request in (first, second):
        assert set(request) == {"model", "max_tokens", "tools", "request_options", "messages"}  # defaults otherwise
        assert (request["model"], request["max_tokens"]) == ("command-a-03-2025", 4096)
        assert request["request_options"] == {"max_retries": 0}
        assert [t["function"] for t in request["tools"]] == [
            {"name": t["name"], "description": t["description"], "parameters": t["input_schema"]} for t in tools]
    assert first["messages"] == [{"role": "system", "content": system}, {"role": "user", "content": "hi"}]
    assert second["messages"][2:] == [
        {"role": "assistant", "tool_plan": "I will search.", "tool_calls": [
            {"id": "call_0", "type": "function", "function": {"name": SEARCH[0], "arguments": SEARCH[1]}}]},
        {"role": "tool", "tool_call_id": "call_0", "content": "No matching products were found."},
    ]
    assert g.response == {"type": "clarification", "question": "What goal?"}
    assert g.billed_units == {"input_tokens": 200, "output_tokens": 40}


def test_only_the_first_of_several_calls_is_used_and_the_rest_are_counted(prompts):
    client = FakeCohere(reply(SEARCH, SEARCH, ASK), reply(ASK))
    g = generate(client, prompts)
    assert g.searches == 1
    assert g.steps[0]["dropped_calls"] == 2 and "dropped_calls" not in g.steps[1]
    assert len(client.requests[1]["messages"][2]["tool_calls"]) == 1  # every call kept has a result


def test_a_rejected_call_gets_the_error_text(prompts):
    client = FakeCohere(reply(("search_tools", '{"query": "a"}')), reply(("search_tools", "{oops")), reply(ASK))
    g = generate(client, prompts)
    assert client.requests[1]["messages"][-1]["content"] == (
        "Invalid input for search_tools: query: String must contain at least 3 character(s)")
    assert g.steps[1]["error"] == "Invalid input for search_tools: input: Expected object, received string"


@pytest.mark.parametrize("text, kept", [("I can't help with that.", 1), (None, 0)])
def test_a_reply_without_a_call_gets_the_reminder(prompts, text, kept):
    client = FakeCohere(reply(text=text, finish="COMPLETE"), reply(ASK))
    g = generate(client, prompts)
    added = client.requests[1]["messages"][2:]
    assert added[-1] == {"role": "user", "content": "Respond by calling one of the tools."}
    assert len(added) == kept + 1  # an empty assistant message is not sent back
    assert g.steps[0] == {"no_tool_call": "COMPLETE"} | ({"text": text} if text else {})


def test_cohere_options_are_sent_with_every_request_when_asked(prompts):
    client = FakeCohere(reply(SEARCH), reply(ASK))
    generate(client, prompts, tool_choice="REQUIRED", citations="OFF")
    assert [(r["tool_choice"], r["citation_options"]) for r in client.requests] == [("REQUIRED", {"mode": "OFF"})] * 2


def test_rate_limits_and_provider_errors_are_retried(prompts, sleeps):
    limited = ApiError(status_code=429, body={"message": "slow down"}, headers={"retry-after": "7"})
    g = generate(FakeCohere(limited, reply(finish="ERROR"), reply(ASK)), prompts)
    assert (g.model_calls, g.requests, g.retries) == (1, 3, 2)
    assert sleeps[0] == 7.0


def unreadable() -> ApiError:
    return ApiError(status_code=422, headers={}, body={
        "error_type": "INVALID_TOOL_GENERATION", "message": "your request resulted in an invalid tool generation"})


def test_an_unreadable_tool_call_uses_up_a_model_call_and_gets_the_reminder(prompts, sleeps):
    client = FakeCohere(unreadable(), reply(ASK))
    g = generate(client, prompts)
    assert client.requests[1]["messages"][2:] == [
        {"role": "user", "content": "Respond by calling one of the tools."}]
    assert g.steps[0] == {"no_tool_call": "INVALID_TOOL_GENERATION"}
    assert (g.model_calls, g.requests, g.retries, sleeps) == (2, 2, 0, [])
    assert g.outcome == "clarification"


def test_unreadable_tool_calls_run_out_of_model_calls(prompts):
    client = FakeCohere(*(unreadable() for _ in range(4)))
    assert generate(client, prompts).outcome == "fallback"
    assert len(client.requests) == 4


@pytest.mark.parametrize("status", [400, 401, 422])
def test_bad_requests_and_bad_keys_are_not_retried(prompts, status):
    client = FakeCohere(ApiError(status_code=status, body={"message": "no"}, headers={}))
    with pytest.raises(ProviderError, match=f"HTTP {status}"):
        generate(client, prompts)
    assert len(client.requests) == 1


def test_calls_are_paced_to_the_trial_limit(prompts):
    model = CommandModel("command-a-03-2025", SimpleNamespace())
    assert model.limiter.interval == 3.0
