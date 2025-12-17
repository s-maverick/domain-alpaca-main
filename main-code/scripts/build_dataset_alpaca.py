import json
from datasets import load_dataset
from pathlib import Path

def format_alpaca(instruction: str, input_text: str, output_text: str) -> str:
    if input_text and input_text.strip():
        user = f"{instruction}\n\nInput:\n{input_text}"
    else:
        user = instruction
    return (
        "<s>[INST] " + user.strip() + " [/INST] " + output_text.strip() + "</s>"
    )

def main(out_path: str = "data/raw/alpaca.jsonl", max_rows: int = None):
    ds = load_dataset("tatsu-lab/alpaca", split="train")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    n = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for ex in ds:
            text = format_alpaca(ex["instruction"], ex.get("input", ""), ex["output"])
            row = {"source": "alpaca", "text": text}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
            if max_rows and n >= max_rows:
                break
    print(f"Wrote {n} Alpaca rows -> {out_path}")

if __name__ == "__main__":
    main()
