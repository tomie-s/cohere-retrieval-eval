"""Replays recorded Python agent runs through the engine's own agent loop at v1.0 and checks that
both loops send the model exactly the same requests and give the same final response. Free: the
model's replies and the search results come from the saved runs.

Usage (from the repo root; needs the engine repo with its node_modules installed):
    python scripts/replay_engine_loop.py RUN_ID [...] [--engine PATH]

Exits with 1 if any conversation differs. The engine repo is only read. Recorded runs keep each tool
call but not the model's thinking blocks or text, so those are not part of the replayed replies.
"""

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

from anthropic.types import Message
from export_engine_prompts import DEFAULT_ENGINE, SOURCES, run_engine_code

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from retrieval_eval.agent import AgentExhausted, AgentGenerator  # noqa: E402
from retrieval_eval.cases import load_cases  # noqa: E402
from retrieval_eval.claude import ClaudeModel  # noqa: E402
from retrieval_eval.config import CONFIGS_DIR, GenerationConfig, load_config  # noqa: E402
from retrieval_eval.generation_runner import PROMPT_FIELDS, load_all_tools  # noqa: E402
from retrieval_eval.manifest import RUNS_DIR  # noqa: E402

RUN = """
import { readFileSync } from "node:fs";
import { AgentError, runAgent } from "./src/lib/agent.ts";
const out = [];
for (const { turns, model, replies, results } of JSON.parse(readFileSync("input.json", "utf8"))) {
  const requests = [];
  const deps = {
    createMessage: async (params) => { requests.push(structuredClone(params)); return replies.shift(); },
    searchTools: async () => results.shift(),
  };
  let response = null;
  try {
    response = await runAgent(turns, deps, { model });
  } catch (error) {
    if (!(error instanceof AgentError)) throw error;
  }
  out.push({ requests, response });
}
console.log(JSON.stringify(out));
"""


def reply(step: dict, n: int, model: str) -> dict:
    """The model reply behind one recorded step, in the API's format."""
    content, stop = [], "refusal" if step.get("refused") else step.get("no_tool_call")
    if "tool" in step:
        content = [{"type": "tool_use", "id": f"toolu_{n}", "name": step["tool"], "input": step["input"]}]
        stop = "tool_use"
    return {"id": "msg", "type": "message", "role": "assistant", "model": model, "content": content,
            "stop_reason": stop, "stop_sequence": None, "usage": {"input_tokens": 0, "output_tokens": 0}}


class RecordingClient:
    """Stands in for the Anthropic SDK client: gives the scripted replies and keeps each request."""

    def __init__(self, replies: list[dict]):
        self.replies = [Message.model_validate(r) for r in replies]
        self.requests: list[dict] = []
        self.messages = self

    def create(self, **params: Any) -> Message:
        # Through JSON, as on the wire: SDK content blocks become the dicts they are sent as.
        self.requests.append(json.loads(json.dumps(params, default=lambda block: block.to_dict())))
        return self.replies.pop(0)


def python_loop(conversation: dict, config: GenerationConfig) -> dict:
    client, results = RecordingClient(conversation["replies"]), copy.deepcopy(conversation["results"])
    agent = AgentGenerator(
        ClaudeModel(conversation["model"], client),
        lambda query: results.pop(0),
        config.system_prompt.read_text(),
        json.loads(config.tool_definitions.read_text()),
    )
    try:
        response = agent.generate(conversation["turns"]).response
    except AgentExhausted:
        response = None
    return {"requests": client.requests, "response": response}


def load_conversations(run_id: str, config: GenerationConfig) -> list[dict]:
    manifest = json.loads((RUNS_DIR / run_id / "manifest.json").read_text())
    [model] = manifest["models"]
    if model["provider"] != "anthropic":
        raise SystemExit(f"{run_id} did not run a Claude model, so the engine cannot replay it")
    cases = {c["id"]: c for c in load_cases(config.dataset.cases)}
    by_name = {row["name"]: row for row in load_all_tools(config.dataset.catalogue).values()}
    rows = map(json.loads, (RUNS_DIR / run_id / "results.jsonl").read_text().splitlines())
    return [{
        "id": f"{run_id} {row['id']}",
        "model": model["model"],
        "turns": cases[row["id"]]["turns"],
        "replies": [reply(step, n, model["model"]) for n, step in enumerate(row["steps"])],
        "results": [[{f: by_name[name][f] for f in PROMPT_FIELDS} for name in step["returned"]]
                    for step in row["steps"] if "returned" in step],
        "recorded": row["response"],
    } for row in rows]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_ids", nargs="+", metavar="RUN_ID")
    parser.add_argument("--engine", type=Path, default=DEFAULT_ENGINE)
    args = parser.parse_args()

    config = load_config(CONFIGS_DIR / "e_engine_parity.yaml")
    assert isinstance(config, GenerationConfig)
    conversations = [c for run_id in args.run_ids for c in load_conversations(run_id, config)]
    engine = json.loads(run_engine_code(args.engine, (*SOURCES, "src/lib/agent.ts"), RUN, conversations))
    python = [python_loop(c, config) for c in conversations]

    different = [
        c["id"] for c, ours, theirs in zip(conversations, python, engine, strict=True)
        if ours != theirs or ours["response"] != c["recorded"]
    ]
    print(f"{len(conversations) - len(different)} of {len(conversations)} conversations identical "
          f"({sum(len(e['requests']) for e in engine)} requests compared)")
    for conversation in different:
        print(f"  differs: {conversation}")
    return 1 if different else 0


if __name__ == "__main__":
    sys.exit(main())
