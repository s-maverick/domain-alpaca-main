import torch
import gradio as gr
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

BASE_MODEL = "mistralai/Mistral-7B-Instruct-v0.2"
LORA_REPO = "maverick29/domain-alpaca-mistral-lora"
MAX_NEW_TOKENS = 512

# Tokenizer
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Load BASE MODEL (fully materialized)
# IMPORTANT: no device_map="auto" here on HF Spaces
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.float16,
    low_cpu_mem_usage=False,
)

# Attach LoRA adapters
model = PeftModel.from_pretrained(
    base_model,
    LORA_REPO,
)

model.eval()

# Chat function
def chat(message, history, temperature):
    prompt = f"<s>[INST] {message.strip()} [/INST]"

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=2048,
    )

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=True,
            temperature=temperature,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
        )

    decoded = tokenizer.decode(outputs[0], skip_special_tokens=False)
    return decoded.split("[/INST]")[-1].replace("</s>", "").strip()

# Gradio UI
demo = gr.ChatInterface(
    fn=chat,
    additional_inputs=[
        gr.Slider(0.1, 1.5, value=0.7, step=0.05, label="Temperature")
    ],
    title="Domain-Alpaca (Instruction-Tuned Mistral)",
    description="Instruction-tuned biomedical assistant (LoRA on Mistral-7B).",
    examples=[
        ["Explain insulin resistance.", 0.7],
        ["What is the role of cytokines in inflammation?", 0.7],
        ["Summarize cancer immunotherapy mechanisms.", 0.7],
    ],
)

demo.launch()