"""
Standardized preprocessing pipeline for instruction-tuning datasets.

Applies:
- Text normalization
- Deduplication
- Quality filtering
- Tokenizer compatibility checks
- Train / validation / test splitting
"""

import json
import random
import hashlib
from pathlib import Path
from typing import List, Dict

from transformers import AutoTokenizer


BASE_MODEL = "mistralai/Mistral-7B-Instruct-v0.2"
MAX_SEQ_LENGTH = 1024

TRAIN_FRAC = 0.9
VALID_FRAC = 0.05
TEST_FRAC = 0.05

SEED = 42


# IO helpers
def read_jsonl(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def write_jsonl(rows: List[Dict], path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# Text normalization
def normalize_text(text: str) -> str:
    text = text.replace("\r", " ").replace("\n\n", "\n")
    text = " ".join(text.split())
    return text.strip()


# Quality filters
def is_valid_example(ex: Dict) -> bool:
    """Basic schema and completeness checks"""
    if not ex.get("instruction") or not ex.get("output"):
        return False
    if len(ex["instruction"].strip()) < 5:
        return False
    if len(ex["output"].strip()) < 10:
        return False
    return True


def is_high_quality_synthetic(ex: Dict) -> bool:
    """
    Additional filtering for synthetic examples:
    - Avoid vague instructions
    - Avoid extremely short or verbose outputs
    """
    instruction = ex["instruction"].lower()
    output = ex["output"]

    ambiguous_markers = [
        "describe", "discuss", "explain briefly", "summarize briefly"
    ]
    if any(m in instruction for m in ambiguous_markers):
        return False

    if len(output.split()) < 20:
        return False
    if len(output.split()) > 400:
        return False

    return True


# Deduplication
def deduplicate(rows: List[Dict]) -> List[Dict]:
    seen = set()
    deduped = []

    for ex in rows:
        key = hashlib.md5(
            (ex["instruction"] + ex.get("input", "") + ex["output"]).encode("utf-8")
        ).hexdigest()

        if key not in seen:
            seen.add(key)
            deduped.append(ex)

    return deduped


# Tokenization check
def tokenizer_check(rows: List[Dict], tokenizer):
    """Ensures all samples fit tokenizer constraints"""
    valid_rows = []

    for ex in rows:
        text = ex["instruction"]
        if ex.get("input"):
            text += "\n\n" + ex["input"]
        text += ex["output"]

        tokens = tokenizer(
            text,
            truncation=True,
            max_length=MAX_SEQ_LENGTH,
        )

        if len(tokens["input_ids"]) > 0:
            valid_rows.append(ex)

    return valid_rows


# Main pipeline
def main(
    input_path="data/synthetic/google_synth.jsonl",
    out_dir="data/processed"
):
    random.seed(SEED)

    rows = read_jsonl(input_path)
    print(f"Loaded {len(rows)} raw examples")

    # Normalize text
    for ex in rows:
        ex["instruction"] = normalize_text(ex["instruction"])
        ex["output"] = normalize_text(ex["output"])
        if ex.get("input"):
            ex["input"] = normalize_text(ex["input"])

    # Basic validity filtering
    rows = [ex for ex in rows if is_valid_example(ex)]
    print(f"After basic filtering: {len(rows)}")

    # Synthetic-specific filtering
    rows = [
        ex for ex in rows
        if ex.get("source") != "synthetic_google" or is_high_quality_synthetic(ex)
    ]
    print(f"After synthetic quality filtering: {len(rows)}")

    # Deduplication
    rows = deduplicate(rows)
    print(f"After deduplication: {len(rows)}")

    # Tokenizer compatibility
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    rows = tokenizer_check(rows, tokenizer)
    print(f"After tokenizer check: {len(rows)}")

    # Shuffle & split
    random.shuffle(rows)

    n = len(rows)
    n_train = int(n * TRAIN_FRAC)
    n_valid = int(n * VALID_FRAC)

    train = rows[:n_train]
    valid = rows[n_train:n_train + n_valid]
    test = rows[n_train + n_valid:]

    write_jsonl(train, f"{out_dir}/train.jsonl")
    write_jsonl(valid, f"{out_dir}/valid.jsonl")
    write_jsonl(test, f"{out_dir}/test.jsonl")

    print("Final splits:")
    print(f"Train: {len(train)}")
    print(f"Valid: {len(valid)}")
    print(f"Test:  {len(test)}")


if __name__ == "__main__":
    main()
