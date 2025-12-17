"""
Synthetic data generation using a teacher LLM (Mistral-Instruct).
"""

import json
import random
from pathlib import Path
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
from tqdm import tqdm

def format_synth(instruction: str, abstract: str, answer: str) -> str:
    user = f"{instruction}\n\nAbstract:\n{abstract}"
    return "<s>[INST] " + user.strip() + " [/INST] " + answer.strip() + "</s>"

def main(out_path="data/synthetic/bio_synth.jsonl", n=6000, seed=42):
    random.seed(seed)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    ds = load_dataset("pubmed_qa", "pqa_labeled", split="train")

    # Load teacher ONCE
    tokenizer = AutoTokenizer.from_pretrained(
        "mistralai/Mistral-7B-Instruct-v0.2"
    )
    model = AutoModelForCausalLM.from_pretrained(
        "mistralai/Mistral-7B-Instruct-v0.2",
        device_map="auto",
        torch_dtype=torch.bfloat16
    )
    model.eval()

    instruction_pool = [
        "Explain the main biological mechanism described in the abstract.",
        "Summarize the key biomedical insight from the abstract.",
        "Describe the primary finding of this biomedical study."
    ]

    with open(out_path, "w", encoding="utf-8") as f:
        for _ in tqdm(range(n), desc="Generating synthetic data"):
            ex = ds[random.randrange(len(ds))]
            ctx = ex.get("context", {})
            abstract = (
                " ".join(ctx.get("contexts", []) or [])
                if isinstance(ctx, dict)
                else str(ctx)
            )

            instruction = random.choice(instruction_pool)

            prompt = f"<s>[INST] {instruction}\n\nAbstract:\n{abstract} [/INST]"
            inputs = tokenizer(
                prompt, return_tensors="pt", truncation=True, max_length=2048
            ).to(model.device)

            with torch.no_grad():
                out = model.generate(
                    **inputs,
                    max_new_tokens=256,
                    temperature=0.7,
                    top_p=0.9
                )

            decoded = tokenizer.decode(out[0], skip_special_tokens=False)
            answer = decoded.split("[/INST]")[-1].replace("</s>", "").strip()

            row = {"source": "synthetic", "text": format_synth(instruction, abstract, answer)}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Wrote {n} synthetic rows -> {out_path}")

if __name__ == "__main__":
    main()
