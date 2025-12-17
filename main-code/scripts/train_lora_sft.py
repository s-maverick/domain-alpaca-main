import os
import yaml
import torch
from dataclasses import dataclass
from typing import List
from peft import prepare_model_for_kbit_training
from peft import PeftModel


from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    BitsAndBytesConfig,
    set_seed,
)
from peft import LoraConfig
from trl import SFTTrainer


@dataclass
class Config:
    base_model: str
    output_dir: str
    train_file: str
    valid_file: str

    text_field: str = "text"
    max_seq_length: int = 1024

    num_train_epochs: int = 3
    per_device_train_batch_size: int = 1
    per_device_eval_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    learning_rate: float = 2e-4
    warmup_ratio: float = 0.03
    lr_scheduler_type: str = "cosine"
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0

    logging_steps: int = 10
    eval_steps: int = 200
    save_steps: int = 400
    save_total_limit: int = 2
    report_to: str = "wandb"
    run_name: str = "domain-alpaca"

    # QLoRA
    use_4bit: bool = True
    bnb_4bit_compute_dtype: str = "bfloat16"
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True

    # LoRA
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    target_modules: List[str] = None

    seed: int = 42
    bf16: bool = True
    gradient_checkpointing: bool = True


def load_config(path: str) -> Config:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if raw.get("target_modules") is None:
        raw["target_modules"] = [
            "q_proj", "k_proj", "v_proj",
            "o_proj", "gate_proj", "up_proj", "down_proj"
        ]
    return Config(**raw)


# Main
def main(config_path="configs/train_mistral_qlora.yaml"):
    cfg = load_config(config_path)
    set_seed(cfg.seed)

    os.makedirs(cfg.output_dir, exist_ok=True)

    data_files = {
        "train": cfg.train_file,
        "validation": cfg.valid_file,
    }
    ds = load_dataset("json", data_files=data_files)

    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def tokenize_fn(batch):
        return tokenizer(
            batch[cfg.text_field],
            truncation=True,
            max_length=cfg.max_seq_length,
        )

    tokenized_train = ds["train"].map(
        tokenize_fn,
        batched=True,
        remove_columns=ds["train"].column_names,
    )
    tokenized_eval = ds["validation"].map(
        tokenize_fn,
        batched=True,
        remove_columns=ds["validation"].column_names,
    )

    quant_config = None
    if cfg.use_4bit:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=getattr(torch, cfg.bnb_4bit_compute_dtype),
            bnb_4bit_quant_type=cfg.bnb_4bit_quant_type,
            bnb_4bit_use_double_quant=cfg.bnb_4bit_use_double_quant,
        )

    
    model = AutoModelForCausalLM.from_pretrained(
    cfg.base_model,
    quantization_config=quant_config,
    device_map="auto",
    torch_dtype=torch.bfloat16 if cfg.bf16 else None,
    )

    model.config.use_cache = False

    model = prepare_model_for_kbit_training(model)

    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable()





    """ model = AutoModelForCausalLM.from_pretrained(
        cfg.base_model,
        quantization_config=quant_config,
        device_map="auto",
        torch_dtype=torch.bfloat16 if cfg.bf16 else None,
    )

    model.config.use_cache = False
    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable() """


    peft_config = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=cfg.target_modules,
    )

    training_args = TrainingArguments(
        output_dir=cfg.output_dir,
        num_train_epochs=cfg.num_train_epochs,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        per_device_eval_batch_size=cfg.per_device_eval_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate,
        warmup_ratio=cfg.warmup_ratio,
        lr_scheduler_type=cfg.lr_scheduler_type,
        weight_decay=cfg.weight_decay,
        max_grad_norm=cfg.max_grad_norm,
        logging_steps=cfg.logging_steps,
        eval_strategy="steps",
        eval_steps=cfg.eval_steps,
        save_steps=cfg.save_steps,
        save_total_limit=cfg.save_total_limit,
        report_to=cfg.report_to.split(",") if cfg.report_to else [],
        run_name=cfg.run_name,
        bf16=cfg.bf16,
        optim="paged_adamw_8bit" if cfg.use_4bit else "adamw_torch",
    )


    trainer = SFTTrainer(
        model=model,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_eval,
        peft_config=peft_config,
        args=training_args,
    )


    # Train
    trainer.train()
    # Save locally
    trainer.save_model(cfg.output_dir)
    tokenizer.save_pretrained(cfg.output_dir)

    print(f"Training complete. Model saved to {cfg.output_dir}")

    # Push LoRA adapters to HF Hub
    HF_REPO_ID = "maverick29/domain-alpaca-mistral-lora"

    print(f"Pushing LoRA adapters to Hugging Face Hub: {HF_REPO_ID}")

    trainer.model.push_to_hub(
        HF_REPO_ID,
        safe_serialization=True,
    )

    tokenizer.push_to_hub(HF_REPO_ID)

    print("Successfully pushed LoRA adapters to Hugging Face Hub")


if __name__ == "__main__":
    main()
