"""One-time, read-only snapshot of the engine's tool catalogue from Supabase.

The catalogue lives only in the engine's `financial_tools` table (the engine repo has the
schema in its migrations but no seed data), so it is read once over the REST API and saved
to data/. After that, every experiment runs from local files.

Usage (from the repo root, with the venv active and SUPABASE_URL and
SUPABASE_SERVICE_ROLE_KEY set in .env):
    python scripts/snapshot_catalogue.py

This script only sends GET requests. It never writes to the database and never prints the key.

Writes:
    data/catalogue.jsonl          one tool per line, content fields only, sorted by id
    data/voyage_tool_vectors.json the engine's stored voyage-3-lite document vectors, by id
"""

import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

import httpx
from dotenv import load_dotenv

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
CATALOGUE_PATH = DATA_DIR / "catalogue.jsonl"
VECTORS_PATH = DATA_DIR / "voyage_tool_vectors.json"

# Content fields the eval needs: the fields the engine embeds (buildToolText), plus the
# fields its checks read. Ratings, save counts and logo fields are left out.
CONTENT_FIELDS = [
    "id", "name", "slug", "status", "tagline", "description", "category",
    "target_situations", "key_features", "experience_level", "pricing_model",
    "pricing_plain", "canadian_available", "canadian_available_notes", "updated_at",
]
VECTOR_DIMENSION = 512


def main() -> int:
    load_dotenv()
    url = os.getenv("SUPABASE_URL", "").rstrip("/")
    key = os.getenv("SUPABASE_SERVICE_ROLE_KEY")
    if not url or not key:
        print("SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY must be set in .env.")
        return 1

    with httpx.Client(timeout=60) as client:
        response = client.get(
            f"{url}/rest/v1/financial_tools",
            params={"select": ",".join([*CONTENT_FIELDS, "embedding"]), "order": "id"},
            headers={"apikey": key, "Authorization": f"Bearer {key}"},
        )
    if not response.is_success:
        # Body only, never the request headers, so the key cannot reach the output.
        print(f"Supabase returned HTTP {response.status_code}: {response.text[:300]}")
        return 1

    rows = response.json()
    vectors = {}
    for row in rows:
        embedding = row.pop("embedding")
        if embedding is None:
            continue
        vector = json.loads(embedding) if isinstance(embedding, str) else embedding
        if len(vector) != VECTOR_DIMENSION:
            print(f"{row['id']}: expected a {VECTOR_DIMENSION}-dim vector, got {len(vector)}")
            return 1
        vectors[row["id"]] = vector

    DATA_DIR.mkdir(exist_ok=True)
    CATALOGUE_PATH.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    )
    VECTORS_PATH.write_text(
        "{\n" + ",\n".join(f"  {json.dumps(k)}: {json.dumps(v)}" for k, v in sorted(vectors.items())) + "\n}\n"
    )

    approved = [r for r in rows if r["status"] == "approved"]
    searchable = [r for r in approved if r["id"] in vectors]
    print(f"Snapshot taken {datetime.now(UTC).isoformat(timespec='seconds')}")
    print(f"  rows: {len(rows)}, approved: {len(approved)}, approved with a vector: {len(searchable)}")
    print(f"  latest updated_at: {max(r['updated_at'] for r in rows)}")
    print(f"  wrote {CATALOGUE_PATH.name} and {VECTORS_PATH.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
