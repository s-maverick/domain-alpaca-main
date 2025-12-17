import json
import random
from pathlib import Path

def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows

def write_jsonl(rows, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def main(
    alpaca_path="data/raw/alpaca.jsonl",
    domain_path="data/raw/pubmedqa.jsonl",
    synthetic_path="data/synthetic/bio_synth.jsonl",
    out_train="data/processed/train.jsonl",
    out_valid="data/processed/valid.jsonl",
    seed=42,
    ratios=(0.2, 0.2, 0.6),
    valid_frac=0.05
):
    random.seed(seed)

    alpaca = read_jsonl(alpaca_path)
    domain = read_jsonl(domain_path)
    synth = read_jsonl(synthetic_path) if synthetic_path else []
    import math
    candidates = []
    candidates.append(len(alpaca) / ratios[0])
    candidates.append(len(domain) / ratios[1])
    if synth and ratios[2] > 0:
        candidates.append(len(synth) / ratios[2])
    total = int(min(candidates))

    n_alp = int(total * ratios[0])
    n_dom = int(total * ratios[1])
    n_syn = int(total * ratios[2]) if synth else 0

    random.shuffle(alpaca); random.shuffle(domain); random.shuffle(synth)

    merged = alpaca[:n_alp] + domain[:n_dom] + (synth[:n_syn] if synth else [])
    random.shuffle(merged)

    n_valid = max(1, int(len(merged) * valid_frac))
    valid = merged[:n_valid]
    train = merged[n_valid:]

    write_jsonl(train, out_train)
    write_jsonl(valid, out_valid)

    print(f"Total merged: {len(merged)}")
    print(f"Train: {len(train)} -> {out_train}")
    print(f"Valid: {len(valid)} -> {out_valid}")

if __name__ == "__main__":
    main()
