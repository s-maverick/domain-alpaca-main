"""
Train/validation split for synthetic-only data.
Colab + GitHub safe.
"""

import json
import random
from pathlib import Path

def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]

def write_jsonl(rows, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def main(
    synth_path="fun/data/synthetic/google_synth.jsonl",
    out_train="fun/data/processed/train.jsonl",
    out_valid="fun/data/processed/valid.jsonl",
    valid_frac=0.05,
    seed=42
):
    random.seed(seed)

    data = read_jsonl(synth_path)
    random.shuffle(data)

    n_valid = max(1, int(len(data) * valid_frac))
    valid = data[:n_valid]
    train = data[n_valid:]

    write_jsonl(train, out_train)
    write_jsonl(valid, out_valid)

    print(f"Total: {len(data)}")
    print(f"Train: {len(train)} → {out_train}")
    print(f"Valid: {len(valid)} → {out_valid}")

if __name__ == "__main__":
    main()
