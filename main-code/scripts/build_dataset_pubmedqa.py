import json
from pathlib import Path
from datasets import load_dataset

def format_bioqa(question: str, context: str, answer: str) -> str:
    instruction = "Answer the biomedical question using the provided abstract. Be concise and factual."
    user = f"{instruction}\n\nQuestion:\n{question}\n\nAbstract:\n{context}"
    return "<s>[INST] " + user.strip() + " [/INST] " + answer.strip() + "</s>"

def main(out_path: str = "data/raw/pubmedqa.jsonl", split: str = "train", max_rows: int = None):
    ds = load_dataset("pubmed_qa", "pqa_labeled", split=split)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    n = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for ex in ds:
            question = ex["question"]
            ctx = ex.get("context", {})
            if isinstance(ctx, dict):
                abstract = " ".join(ctx.get("contexts", []) or [])
            else:
                abstract = str(ctx)

            answer = ex.get("long_answer") or ex.get("answer") or ex.get("final_decision") or ""
            if not answer.strip():
                continue

            text = format_bioqa(question, abstract, answer)
            row = {"source": "pubmedqa", "text": text}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
            if max_rows and n >= max_rows:
                break

    print(f"Wrote {n} PubMedQA rows -> {out_path}")

if __name__ == "__main__":
    main()
