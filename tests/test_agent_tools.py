"""Tool-call validation against outputs recorded from the engine's own code at v1.0
(tests/fixtures/engine_agent.json, written by scripts/export_engine_prompts.py)."""

import json
from pathlib import Path

import pytest

from retrieval_eval.agent_tools import ToolCallError, parse_tool_call, serialize_prompt_data

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "engine_agent.json").read_text())


@pytest.mark.parametrize("call", FIXTURE["parse_tool_call"], ids=lambda c: f"{c['name']}-{json.dumps(c['input'])[:40]}")
def test_tool_calls_parse_exactly_as_in_the_engine(call):
    if "error" in call:
        with pytest.raises(ToolCallError) as error:
            parse_tool_call(call["name"], call["input"])
        assert str(error.value) == call["error"]
    else:
        assert parse_tool_call(call["name"], call["input"]) == call["parsed"]


@pytest.mark.parametrize("sample", FIXTURE["serialize_prompt_data"])
def test_search_results_are_serialized_exactly_as_in_the_engine(sample):
    assert serialize_prompt_data(sample["value"]) == sample["text"]
