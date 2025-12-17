import torch
import gradio as gr
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

BASE_MODEL = "mistralai/Mistral-7B-Instruct-v0.2"
HF_LORA_REPO = "maverick29/domain-alpaca-mistral-lora"
MAX_NEW_TOKENS = 512

print("🔹 Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

print("🔹 Loading base model...")
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    device_map="auto",
    torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
)

print("🔹 Loading LoRA adapters from Hugging Face...")
model = PeftModel.from_pretrained(base_model, HF_LORA_REPO)
model.eval()

print("Model is ready.")

def chat(user_message, history, temperature):
    """
    history: list of (user, assistant) tuples (not used, but required by Gradio)
    """

    prompt = f"<s>[INST] {user_message.strip()} [/INST]"

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=2048,
    ).to(model.device)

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
    response = decoded.split("[/INST]")[-1].replace("</s>", "").strip()

    return response

# Gradio UI
demo = gr.ChatInterface(
    fn=chat,
    additional_inputs=[
        gr.Slider(
            minimum=0.1,
            maximum=1.5,
            value=0.7,
            step=0.05,
            label="Temperature",
        )
    ],
    title="Domain-Alpaca (Instruction-Tuned Mistral)",
    description=(
        "Instruction-tuned biomedical assistant.\n\n"
        "Trained using Alpaca + PubMedQA + synthetic biomedical instructions."
    ),
    theme="soft",
    examples=[
        ["Explain the biological mechanism of insulin resistance.", 0.7],
        ["Summarize the abstract about cancer immunotherapy.", 0.7],
        ["What is the role of cytokines in inflammation?", 0.7],
    ],
)



if __name__ == "__main__":
    demo.launch(share=True)