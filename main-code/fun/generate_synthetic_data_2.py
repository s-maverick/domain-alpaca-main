"""
Synthetic response generation using Google Gemini API.

Safe for:
- Google Colab Pro
- Public GitHub repositories (no secrets)
"""

import os
import json
import random
from pathlib import Path
from tqdm import tqdm
from datasets import load_dataset
import google.generativeai as genai

def setup_google_api():
    api_key = os.environ.get("GOOGLE_API_KEY")
    if api_key is None:
        raise RuntimeError(
            "GOOGLE_API_KEY not found. "
            "Set it via environment variable or Colab secrets."
        )
    genai.configure(api_key=api_key)

MODEL_NAME = "gemini-2.0-flash"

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

#def extract_alpaca(ex):
#    return ex["instruction"], ex.get("input", "")

def extract_alpaca(ex):
    # Case 1: Standard Alpaca
    if "instruction" in ex:
        return ex["instruction"], ex.get("input", "")

    # Case 2: Prompt/response style
    if "prompt" in ex:
        return ex["prompt"], ""

    # Case 3: Chat-style conversations
    if "conversations" in ex:
        turns = ex["conversations"]
        user_turns = [t["value"] for t in turns if t.get("from") == "human"]
        instruction = user_turns[0] if user_turns else ""
        return instruction, ""

    # Case 4: Already formatted text
    if "text" in ex:
        return ex["text"], ""

    raise ValueError(f"Unknown Alpaca format: {ex.keys()}")


def extract_pubmed(ex):
    abstract = " ".join(ex["context"]["contexts"])
    return ex["question"], f"Abstract:\n{abstract}"

def google_generate(prompt, temperature):
    model = genai.GenerativeModel(MODEL_NAME)
    response = model.generate_content(
        prompt,
        generation_config={
            "temperature": temperature,
            "top_p": 0.9,
            "max_output_tokens": 512
        }
    )
    return response.text.strip()

# Main
def main(
    alpaca_path="fun/data/raw/alpaca.jsonl",
    out_path="fun/data/synthetic/google_synth.jsonl",
    seed=42,
    max_examples=2000
):
    random.seed(seed)
    setup_google_api()

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    alpaca = read_jsonl(alpaca_path)
    pubmed = load_dataset("pubmed_qa", "pqa_labeled", split="train")

    instructions = []

    for ex in alpaca:
        inst, inp = extract_alpaca(ex)
        instructions.append(("alpaca", inst, inp))

    for ex in pubmed:
        inst, inp = extract_pubmed(ex)
        instructions.append(("pubmedqa", inst, inp))

    if max_examples:
        instructions = random.sample(instructions, min(max_examples, len(instructions)))

    rows = []

    for origin, instruction, input_text in tqdm(
        instructions, desc="Generating synthetic responses"
    ):
        prompt = instruction
        if input_text:
            prompt += "\n\n" + input_text

        for variant, temp in [(1, 0.7), (2, 0.9)]:
            try:
                output = google_generate(prompt, temperature=temp)
            except Exception as e:
                print(f"Skipping due to error: {e}")
                continue

            rows.append({
                "source": "synthetic_google",
                "origin": origin,
                "instruction": instruction,
                "input": input_text,
                "output": output,
                "teacher": MODEL_NAME,
                "variant": variant
            })

    write_jsonl(rows, out_path)
    print(f"Saved {len(rows)} rows → {out_path}")

if __name__ == "__main__":
    main()
