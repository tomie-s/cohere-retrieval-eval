"""The Claude adapter with a fake SDK client: the request it sends and how it handles failures."""

import copy
import json
from types import SimpleNamespace

import anthropic
import pytest
from anthropic.types import Message

from retrieval_eval.agent import AgentGenerator
from retrieval_eval.claude import ClaudeModel
from retrieval_eval.config import CONFIGS_DIR, GenerationConfig, load_config
from retrieval_eval.http import ProviderError

THINKING = {"type": "thinking", "thinking": "", "signature": "sig"}
SEARCH = {"type": "tool_use", "id": "toolu_1", "name": "search_tools", "input": {"query": "investing"}}
ASK = {"type": "tool_use", "id": "toolu_2", "name": "ask_clarifying_question", "input": {"question": "What goal?"}}


def reply(*content: dict, stop: str = "tool_use") -> Message:
    return Message.model_validate({
        "id": "msg", "type": "message", "role": "assistant", "model": "claude-haiku-5-5", "content": list(content),
        "stop_reason": stop, "stop_sequence": None,
        "usage": {"input_tokens": 100, "output_tokens": 20, "cache_read_input_tokens": 50,
                  "cache_creation_input_tokens": None},
    })


def status_error(status: int, headers: dict | None = None) -> anthropic.APIStatusError:
    response = SimpleNamespace(status_code=status, headers=headers or {}, request=None)
    return anthropic.APIStatusError("secret-in-message", response=response, body={"error": "details"})  # type: ignore[arg-type]


class FakeClient:
    def __init__(self, *script):
        self.script, self.requests = list(script), []
        self.messages = self

    def create(self, **params):
        self.requests.append(copy.deepcopy(params))
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


@pytest.fixture
def prompts() -> tuple[str, list[dict]]:
    config = load_config(CONFIGS_DIR / "e_engine_parity.yaml")
    assert isinstance(config, GenerationConfig)
    return config.system_prompt.read_text(), json.loads(config.tool_definitions.read_text())


@pytest.fixture
def sleeps(monkeypatch) -> list[float]:
    waits: list[float] = []
    monkeypatch.setattr("retrieval_eval.http.time.sleep", waits.append)
    return waits


def generate(client, prompts):
    return AgentGenerator(ClaudeModel("claude-haiku-5-5", client), lambda query: [], *prompts).generate(
        [{"role": "user", "content": "hi"}])


def test_every_request_matches_the_engine(prompts):
    client = FakeClient(reply(THINKING, SEARCH), reply(ASK))
    g = generate(client, prompts)
    system, tools = prompts
    conversations = [request.pop("messages") for request in client.requests]
    for request in client.requests:
        assert request == {
            "model": "claude-haiku-5-5",
            "max_tokens": 4096,
            "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            "tools": tools,
            "tool_choice": {"type": "auto", "disable_parallel_tool_use": True},
        }
    _, assistant, result = conversations[1]
    assert [b.to_dict() for b in assistant["content"]] == [THINKING, SEARCH]  # thinking is passed back
    assert result == {"role": "user", "content": [{
        "type": "tool_result", "tool_use_id": "toolu_1", "content": "No matching products were found.",
        "is_error": False}]}
    assert g.billed_units == {"input_tokens": 200, "output_tokens": 40, "cache_read_tokens": 100,
                              "cache_write_tokens": 0}


def test_text_without_a_tool_call_gets_the_reminder(prompts):
    client = FakeClient(reply({"type": "text", "text": "Hello."}, stop="end_turn"), reply(ASK))
    g = generate(client, prompts)
    assert client.requests[1]["messages"][-1] == {"role": "user", "content": "Respond by calling one of the tools."}
    assert g.steps[0] == {"no_tool_call": "end_turn", "text": "Hello."}


def test_a_refusal_is_reported(prompts):
    assert generate(FakeClient(reply(stop="refusal")), prompts).outcome == "refusal"


def test_rate_limits_and_overload_are_retried(prompts, sleeps):
    client = FakeClient(status_error(429, {"retry-after": "7"}), status_error(529), reply(ASK))
    g = generate(client, prompts)
    assert (g.model_calls, g.requests, g.retries) == (1, 3, 2)
    assert sleeps == [7.0, 4.0]


@pytest.mark.parametrize("status", [400, 401])
def test_bad_requests_and_bad_keys_are_not_retried(prompts, sleeps, status):
    client = FakeClient(status_error(status))
    with pytest.raises(ProviderError, match=f"Anthropic returned HTTP {status}") as error:
        generate(client, prompts)
    assert len(client.requests) == 1 and sleeps == []
    assert "secret-in-message" not in str(error.value)
