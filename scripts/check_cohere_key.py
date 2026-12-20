"""Smoke test: one Cohere embed call to confirm the key in .env works.

Usage (from the repo root, with the venv active):
    python scripts/check_cohere_key.py

Prints the model and vector length only. It never prints the key.
"""

import os
import sys

import cohere
from dotenv import load_dotenv

MODEL = "embed-v4.0"


def main() -> int:
    load_dotenv()
    api_key = os.getenv("COHERE_API_KEY")
    if not api_key:
        print("COHERE_API_KEY is not set. Copy .env.example to .env and add the key.")
        return 1

    client = cohere.ClientV2(api_key=api_key)
    response = client.embed(
        texts=["Canadian financial product discovery request: low-fee TFSA"],
        model=MODEL,
        input_type="search_query",
        embedding_types=["float"],
    )
    embeddings = response.embeddings
    vectors = getattr(embeddings, "float_", None) or getattr(embeddings, "float", None)
    if not vectors:
        print(f"Cohere returned no float embeddings for {MODEL}. The SDK response shape may have changed.")
        return 1
    print(f"OK: {MODEL} returned a vector of length {len(vectors[0])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
