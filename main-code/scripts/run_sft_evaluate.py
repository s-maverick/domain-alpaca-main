import json
import re
import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from statistics import mean
import torch
from tqdm import tqdm
import evaluate
import os


def extract_reference_from_text(sample_text: str) -> str:
    """
    Format:
    <s>[INST] ... [/INST] ANSWER</s>
    Reference = everything after [/INST]
    """
    parts = re.split(r"\[/INST\]", sample_text, maxsplit=1)
    if len(parts) < 2:
        return ""
    return parts[1].replace("</s>", "").strip()


def extract_prompt_from_text(sample_text: str) -> str:
    """
    Prompt = everything up to [/INST]
    """
    parts = re.split(r"\[/INST\]", sample_text, maxsplit=1)
    if len(parts) < 2:
        return sample_text
    return (parts[0] + "[/INST]").strip()

def exact_match(pred: str, ref: str) -> float:
    def normalize(s):
        return " ".join(s.lower().split())
    return float(normalize(pred) == normalize(ref))

def avg_length(texts):
    return mean(len(t.split()) for t in texts) if texts else 0.0


def generate(model, tokenizer, prompt, max_new_tokens=256):
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=1024,
    ).to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=1.0,
            top_p=1.0,
            pad_token_id=tokenizer.eos_token_id,
        )

    decoded = tokenizer.decode(outputs[0], skip_special_tokens=False)
    return decoded


def postprocess(full_text: str, prompt: str) -> str:
    if full_text.startswith(prompt):
        gen = full_text[len(prompt):]
    else:
        gen = full_text.split("[/INST]")[-1]
    return gen.replace("</s>", "").strip()


def token_f1(pred: str, ref: str) -> float:
    p = pred.lower().split()
    r = ref.lower().split()

    if not p and not r:
        return 1.0
    if not p or not r:
        return 0.0

    common = {}
    for t in p:
        common[t] = common.get(t, 0) + 1

    overlap = 0
    for t in r:
        if common.get(t, 0) > 0:
            overlap += 1
            common[t] -= 1

    precision = overlap / len(p)
    recall = overlap / len(r)

    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)



# Main
def main(
    model_dir="outputs/domain-alpaca-mistral-colab",
    valid_file="data/processed/valid.jsonl",
    max_examples=200,
):
    BASE_MODEL = "mistralai/Mistral-7B-Instruct-v0.2"

    # Load validation data
    ds = load_dataset("json", data_files={"validation": valid_file})["validation"]
    if max_examples:
        ds = ds.select(range(min(max_examples, len(ds))))

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token


    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        device_map="auto",
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else None,
    )

    model = PeftModel.from_pretrained(base_model, model_dir)
    model.eval()

    print("Loaded base model + LoRA adapters")
    print("Model type:", type(model))


    bleu = evaluate.load("sacrebleu")
    rouge = evaluate.load("rouge")
    use_bertscore = True
    try:
        bertscore = evaluate.load("bertscore")
    except Exception:
        print("BERTScore not available, skipping.")
        use_bertscore = False


    preds, refs, f1s, ems = [], [], [], []
    stats = []

    for ex in tqdm(ds, desc="Evaluating"):
        text = ex["text"]
        ref = extract_reference_from_text(text)
        prompt = extract_prompt_from_text(text)

        full = generate(model, tokenizer, prompt)
        pred = postprocess(full, prompt)

        preds.append(pred)
        refs.append(ref)
        f1s.append(token_f1(pred, ref))

        ems.append(exact_match(pred, ref))

        stats.append({
        "f1": f1s[-1],
        "em": ems[-1],
        "pred_len": len(pred.split()),
        "ref_len": len(ref.split()),
        })


    bleu_score = bleu.compute(
        predictions=preds,
        references=[[r] for r in refs]
    )["score"]

    rouge_score = rouge.compute(predictions=preds, references=refs)
    f1_mean = float(np.mean(f1s))

    if use_bertscore:
        bert = bertscore.compute(
            predictions=preds,
            references=refs,
            lang="en",
        )
        bert_f1 = float(np.mean(bert["f1"]))
    else:
        bert_f1 = None

    if bert_f1 is not None:
        print(f"BERTScore F1: {bert_f1:.4f}")

    avg_pred_len = avg_length(preds)
    avg_ref_len = avg_length(refs)



    print("\n=== Evaluation Metrics ===")
    print(f"BLEU:        {bleu_score:.2f}")
    print(f"ROUGE-1:     {rouge_score['rouge1']:.4f}")
    print(f"ROUGE-2:     {rouge_score['rouge2']:.4f}")
    print(f"ROUGE-L:     {rouge_score['rougeL']:.4f}")
    print(f"Token F1:    {f1_mean:.4f}")
    print(f"Exact Match: {np.mean(ems):.4f}")
    print(f"Avg pred len: {avg_pred_len:.2f} tokens")
    print(f"Avg ref len:  {avg_ref_len:.2f} tokens")

    os.makedirs("results", exist_ok=True)
    samples = []
    for i in range(min(30, len(preds))):
        samples.append({
            "prompt": extract_prompt_from_text(ds[i]["text"]),
            "reference": refs[i],
            "prediction": preds[i],
        })

    with open("results/sample_outputs.json", "w", encoding="utf-8") as f:
        json.dump(samples, f, indent=2, ensure_ascii=False)

    with open("results/finetuned_metrics.json", "w") as f:
        json.dump(stats, f, indent=2)

    print("Saved qualitative samples to results/sample_outputs.json")


if __name__ == "__main__":
    main()
