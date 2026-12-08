import json
from pathlib import Path

import pytest

from docchat_eval.dataset import load_dataset

EVAL_DIR = Path(__file__).resolve().parents[1]


def write(tmp_path: Path, rows: list[dict]) -> Path:
    path = tmp_path / "d.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows))
    return path


GOOD = {
    "id": "a",
    "question": "Q?",
    "reference_answer": "A.",
    "source_doc": "a.pdf",
    "source_pages": [1],
    "answerable": True,
}


def test_dataset_validation_rejects_dup_ids(tmp_path):
    with pytest.raises(ValueError, match="duplicate id"):
        load_dataset(write(tmp_path, [GOOD, GOOD]))


@pytest.mark.parametrize(
    "bad",
    [
        GOOD | {"source_pages": []},  # answerable but no source page
        GOOD | {"reference_answer": None},  # answerable but no reference
        GOOD | {"answerable": False},  # unanswerable but has sources
    ],
)
def test_dataset_validation_rejects_inconsistent_sources(tmp_path, bad):
    with pytest.raises(ValueError):
        load_dataset(write(tmp_path, [bad]))


def test_shipped_dataset_valid():
    items = load_dataset(EVAL_DIR / "dataset.jsonl")
    assert len(items) >= 40 and sum(not i.answerable for i in items) == 8


def test_shipped_dataset_cites_only_corpus_papers():
    import tomllib

    corpus = tomllib.loads((EVAL_DIR / "corpus.toml").read_text())
    files = {p["file"] for p in corpus["papers"]}
    items = load_dataset(EVAL_DIR / "dataset.jsonl")
    assert {i.source_doc for i in items if i.source_doc} <= files
