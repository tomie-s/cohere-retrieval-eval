"""Data integrity. Files in data/ are never edited in place: each must match the SHA-256
recorded in data/README.md, and every case must be valid and point at real products."""

import hashlib
import json
import re
from pathlib import Path

import pytest

from retrieval_eval.cases import load_cases

DATA = Path(__file__).resolve().parents[1] / "data"
# A row of the files table: | `name` | ... | `first 12 hex of sha256` | date |
ROW = re.compile(r"^\| `([^`]+)` \|.*\| `([0-9a-f]{12})` \|", re.MULTILINE)
RECORDED = dict(ROW.findall((DATA / "README.md").read_text()))
CASE_FILES = ["cases.jsonl", "cases_v1.jsonl"]


def test_readme_lists_every_data_file():
    on_disk = {str(p.relative_to(DATA)) for p in DATA.rglob("*") if p.is_file() and p.name != "README.md"}
    assert on_disk == set(RECORDED)


@pytest.mark.parametrize("name", sorted(RECORDED))
def test_file_matches_recorded_hash(name):
    digest = hashlib.sha256((DATA / name).read_bytes()).hexdigest()
    assert digest[:12] == RECORDED[name], f"{name} changed; data files are never edited in place"


@pytest.mark.parametrize("name", CASE_FILES)
def test_cases_are_valid_and_products_exist(name):
    catalogue = {row["id"]: row["name"] for row in map(json.loads, (DATA / "catalogue.jsonl").read_text().splitlines())}
    for case in load_cases(DATA / name):
        for product in case["ideal"] + case["forbidden"]:
            assert catalogue.get(product["id"]) == product["name"], f"{case['id']}: {product}"


def test_v1_keeps_every_engine_case_unchanged():
    engine = {c["id"]: c for c in load_cases(DATA / "cases.jsonl")}
    v1 = {c["id"]: c for c in load_cases(DATA / "cases_v1.jsonl")}
    assert engine.keys() <= v1.keys()
    for cid, case in engine.items():
        assert {k: v for k, v in v1[cid].items() if k not in ("scenario", "language")} == case
    assert all("scenario" in c for c in v1.values())


def test_french_copies_share_labels_with_their_source():
    v1 = {c["id"]: c for c in load_cases(DATA / "cases_v1.jsonl")}
    pairs = {"fr-01": "inv-01", "fr-02": "sav-01", "fr-03": "bud-01",
             "fr-04": "debt-02", "fr-05": "cred-01", "fr-06": "edge-05"}
    label_keys = ("ideal", "forbidden", "categories", "required_categories", "forbidden_categories",
                  "flags", "expect", "retrieval")
    for fr, en in pairs.items():
        assert v1[fr]["language"] == "fr"
        assert all(v1[fr][k] == v1[en][k] for k in label_keys), fr
