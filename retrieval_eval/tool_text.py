"""The text each tool is embedded as. Configs name a template by key; the manifest hashes the
template function's source code, so editing a template changes the run's prompt hash."""

import hashlib
import inspect
from collections.abc import Callable


def engine_v1_build_tool_text(tool: dict) -> str:
    """buildToolText in the engine's scripts/embed-refresh.ts at v1.0, by way of the engine's
    own Python copy (build_tool_text in evals/harness/whatif.py). The stored voyage-3-lite
    tool vectors in data/voyage_tool_vectors.json were embedded from this text."""
    lines = [f"Name: {tool['name']}", f"Tagline: {tool['tagline']}"]
    if tool.get("description"):
        lines.append(f"Description: {tool['description']}")
    if tool.get("category"):
        lines.append(f"Category: {', '.join(tool['category'])}")
    if tool.get("target_situations"):
        lines.append(f"Best for: {', '.join(tool['target_situations'])}")
    if tool.get("key_features"):
        lines.append(f"Key features: {', '.join(tool['key_features'])}")
    if tool.get("experience_level"):
        lines.append(f"Experience level: {tool['experience_level']}")
    if tool.get("pricing_plain"):
        lines.append(f"Pricing: {tool['pricing_plain']}")
    elif tool.get("pricing_model"):
        lines.append(f"Pricing model: {tool['pricing_model']}")
    lines.append(f"Available in Canada: {'Yes' if tool['canadian_available'] else 'No'}")
    return "\n".join(lines)


TEMPLATES: dict[str, Callable[[dict], str]] = {
    "engine-v1.0-buildToolText": engine_v1_build_tool_text,
}


def template_sha256(name: str) -> str:
    return hashlib.sha256(inspect.getsource(TEMPLATES[name]).encode()).hexdigest()
