"""Exports the engine's agent system prompt and tool definitions from its v1.0 tag, exactly as its
own code builds them, plus a test fixture recording how that code validates tool calls.

Usage (from the repo root; needs the engine repo with its node_modules installed):
    python scripts/export_engine_prompts.py [--engine PATH]

The engine repo is only read: its source at v1.0 is copied to a temporary folder and run there.
Writes:
    prompts/engine_v1.0/system_prompt.txt   AGENT_SYSTEM_PROMPT in src/lib/prompt.ts
    prompts/engine_v1.0/tools.json          AGENT_TOOLS in src/lib/tools.ts
    tests/fixtures/engine_agent.json        parseToolCall and serializePromptData outputs
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PROMPTS_DIR = REPO_ROOT / "prompts" / "engine_v1.0"
FIXTURE_PATH = REPO_ROOT / "tests" / "fixtures" / "engine_agent.json"
TAG = "v1.0"
DEFAULT_ENGINE = Path.home() / "Desktop" / "dascet-ai-engine"
SOURCES = ("package.json", "src/lib/prompt.ts", "src/lib/tools.ts", "src/lib/recommendation-response.ts")

LONG = "x" * 61
TOOL = {"id": "a", "name": "A", "why": "w"}
# Inputs for the engine's parseToolCall. The first 21 are the cases in its tests/tool-errors.test.ts.
CALLS: list[tuple[str, object]] = [
    ("search_tools", {}),
    ("search_tools", {"query": 5}),
    ("search_tools", {"query": "ab"}),
    ("search_tools", {"query": "x" * 301}),
    ("search_tools", None),
    ("ask_clarifying_question", {}),
    ("ask_clarifying_question", {"question": "No mark"}),
    ("ask_clarifying_question", {"question": ""}),
    ("ask_clarifying_question", {"question": "x" * 200 + "?"}),
    ("ask_clarifying_question", {"question": "Q?", "choices": ["a"]}),
    ("ask_clarifying_question", {"question": "Q?", "choices": ["a", "b", "c", "d", "e", "f"]}),
    ("ask_clarifying_question", {"question": "Q?", "choices": ["a", 2]}),
    ("ask_clarifying_question", {"question": "Q?", "choices": ["a", ""]}),
    ("ask_clarifying_question", {"question": "Q?", "choices": ["a", LONG]}),
    ("ask_clarifying_question", {"question": "Q?", "choices": "a"}),
    ("submit_recommendation", {}),
    ("submit_recommendation", {"tools": [], "explanation": "e"}),
    ("submit_recommendation", {"tools": [{"id": "a"}], "explanation": "e"}),
    ("submit_recommendation", {"tools": [{**TOOL, "why": "  "}], "explanation": "e"}),
    ("submit_recommendation", {"tools": [TOOL], "explanation": ""}),
    ("submit_recommendation", {"tools": "a", "explanation": 1}),
    # Several problems at once, trimming, extra fields, and the other JSON types.
    ("search_tools", {"query": "  save money  ", "extra": 1}),
    ("search_tools", {"query": "  a  "}),
    ("search_tools", {"query": None}),
    ("search_tools", {"query": True}),
    ("search_tools", {"query": {"a": 1}}),
    ("search_tools", []),
    ("search_tools", "save"),
    ("search_tools", {"query": "\U0001f600"}),
    ("ask_clarifying_question", {"question": " What is your goal? "}),
    ("ask_clarifying_question", {"question": "x" * 201}),
    ("ask_clarifying_question", {"question": "Q?", "choices": None}),
    ("ask_clarifying_question", {"question": "Q?", "choices": [""]}),
    ("ask_clarifying_question", {"question": "Q?", "choices": [1]}),
    ("ask_clarifying_question", {"question": 1, "choices": [" a ", LONG, None, "", "b", "c"]}),
    ("ask_clarifying_question", {"question": "Q", "choices": [" a ", " b "]}),
    ("submit_recommendation", {"tools": [TOOL, "x", None], "explanation": "e"}),
    ("submit_recommendation", {"tools": [{"id": "", "name": 1, "why": ""}], "explanation": " e "}),
    ("submit_recommendation", {"tools": [{"id": " a ", "name": " A ", "why": " w ", "z": 1}], "explanation": " e "}),
    ("submit_recommendation", {"tools": [TOOL]}),
    ("delete_records", {"all": True}),
    ("toString", {}),
]
SERIALIZED: list[object] = [
    [{"name": "A & B <c>", "description": None, "key_features": ["é\u2028", "\u2029"], "n": [], "ok": True, "o": {}}],
    [],
]

RUN = """
import { readFileSync } from "node:fs";
import { AGENT_SYSTEM_PROMPT, serializePromptData } from "./src/lib/prompt.ts";
import { AGENT_TOOLS, parseToolCall, ToolCallError } from "./src/lib/tools.ts";
const { calls, serialized } = JSON.parse(readFileSync("input.json", "utf8"));
const parsed = calls.map(([name, input]) => {
  try {
    return { name, input, parsed: parseToolCall(name, input).input };
  } catch (error) {
    if (!(error instanceof ToolCallError)) throw error;
    return { name, input, error: error.message };
  }
});
console.log(JSON.stringify({
  system: AGENT_SYSTEM_PROMPT,
  tools: AGENT_TOOLS,
  parsed,
  serialized: serialized.map((value) => ({ value, text: serializePromptData(value) })),
}));
"""


def run_engine_code(engine: Path, sources: tuple[str, ...], script: str, data: object) -> str:
    """Runs a TypeScript script beside a copy of the engine's v1.0 sources, in a temporary folder.
    The script reads data from input.json; its standard output is returned."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name in sources:
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(subprocess.run(
                ["git", "show", f"{TAG}:{name}"], cwd=engine, check=True, capture_output=True).stdout)
        (root / "node_modules").symlink_to(engine / "node_modules")
        (root / "input.json").write_text(json.dumps(data))
        (root / "run.ts").write_text(script)
        result = subprocess.run(["node_modules/.bin/tsx", "run.ts"], cwd=root, capture_output=True, text=True)
        if result.returncode:
            raise SystemExit(result.stderr)
        return result.stdout


def export(engine: Path) -> dict:
    return json.loads(run_engine_code(engine, SOURCES, RUN, {"calls": CALLS, "serialized": SERIALIZED}))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--engine", type=Path, default=DEFAULT_ENGINE)
    out = export(parser.parse_args().engine)
    for folder in (PROMPTS_DIR, FIXTURE_PATH.parent):
        folder.mkdir(parents=True, exist_ok=True)
    (PROMPTS_DIR / "system_prompt.txt").write_text(out["system"])  # no newline added: exact bytes
    (PROMPTS_DIR / "tools.json").write_text(json.dumps(out["tools"], indent=2, ensure_ascii=False) + "\n")
    fixture = {"source": f"dascet-ai-engine {TAG}, by scripts/export_engine_prompts.py",
               "parse_tool_call": out["parsed"], "serialize_prompt_data": out["serialized"]}
    FIXTURE_PATH.write_text(json.dumps(fixture, indent=1) + "\n")
    print(f"Wrote {PROMPTS_DIR.relative_to(REPO_ROOT)}/ and {FIXTURE_PATH.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
