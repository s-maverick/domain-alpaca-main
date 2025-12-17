"""
Stub for instruction-adherence grading with an LLM judge.
You can plug in your allowed judge model/API.
Input: results/sample_outputs.json
Output: results/llm_grades.json
"""

import json
from pathlib import Path

JUDGE_PROMPT_TEMPLATE = """You are an expert evaluator.

Score the model response from 1 to 5 on:
1) Instruction adherence (does it follow the user's request?)
2) Domain correctness (biomedical factuality)
3) Clarity & reasoning

Return JSON:
{{"adherence": int, "correctness": int, "clarity": int, "notes": str}}

PROMPT:
{prompt}

REFERENCE (optional):
{ref}

MODEL RESPONSE:
{pred}
"""

def main(in_path="results/sample_outputs.json", out_path="results/llm_grades.json"):
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    items = json.load(open(in_path, "r", encoding="utf-8"))

    grades = []
    for ex in items:
        prompt = JUDGE_PROMPT_TEMPLATE.format(prompt=ex["prompt"], ref=ex["ref"], pred=ex["pred"])
        # TODO
        grade = {"adherence": 0, "correctness": 0, "clarity": 0, "notes": "STUB - integrate judge call"}
        grades.append({"example": ex, "grade": grade})

    json.dump(grades, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"Wrote grading stub output -> {out_path}")

if __name__ == "__main__":
    main()
