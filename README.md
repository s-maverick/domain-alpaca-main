# Domain-Alpaca: Instruction-Tuned Mistral with Synthetic Biomedical Data

This project implements **domain-adaptive instruction tuning** of a large language model using a **teacher–student framework**, **synthetic data generation**, and **parameter-efficient fine-tuning (QLoRA)**.
We fine-tune **Mistral-7B-Instruct** on a mixture of general instructions, biomedical QA data, and synthetically generated domain-specific instructions, and evaluate improvements using automatic metrics and statistical testing.


## Project Overview

Large Language Models (LLMs) often underperform on specialized domains when trained only on general-purpose instruction data.
This project addresses that limitation by:

* Generating **synthetic biomedical instructions** using a teacher LLM
* Mixing synthetic and real domain data with general instruction data
* Fine-tuning the model using **QLoRA**
* Evaluating performance improvements using **BLEU, ROUGE, F1, Exact Match, and BERTScore**
* Performing **statistical significance testing** against the base model


## Base Model

* **Base Model:** `mistralai/Mistral-7B-Instruct-v0.2`
* **Fine-tuned Model:** Base model + LoRA adapters trained on mixed data
* **Teacher Model:** Same Mistral-Instruct model used for synthetic data generation


## Repository Structure

```
domain-alpaca-main/main-code
├── configs/
│   └── train_mistral_qlora.yaml
│
├── data/
│   ├── raw/         # Alpaca & PubMedQA (generated)
│   ├── synthetic/   # Synthetic biomedical instructions
│   └── processed/   # Train/validation splits
│
├── scripts/
│   ├── build_dataset_alpaca.py
│   ├── build_dataset_pubmedqa.py
│   ├── generate_synthetic_openai_stub.py
│   ├── merge_and_split.py
│   ├── train_lora_sft.py
│   └── run_evaluate.py
│
├── evaluation/
│   └── statistical_analysis.py
│
├── results/
│   ├── base_metrics.json
│   ├── finetuned_metrics.json
│   └── sample_outputs.json
│
├── requirements.txt
└── README.md
```

> Note: The `data/` and `outputs/` directories are generated at runtime and are typically excluded from version control.


## Installation

Install dependencies using:

```bash
pip install -r requirements.txt
```

For Colab users, restart the runtime once after installation.

---

## Authentication (Required)

```python
from huggingface_hub import login
login()

import wandb
wandb.login()
```


## Data Pipeline

### 1 Build General Instruction Data (Alpaca)

```bash
python scripts/build_dataset_alpaca.py
```

Creates:

```
data/raw/alpaca.jsonl
```

### 2 Build Domain Dataset (PubMedQA)

```bash
python scripts/build_dataset_pubmedqa.py
```

Creates:

```
data/raw/pubmedqa.jsonl
```


### 3 Generate Synthetic Biomedical Instructions

```bash
python scripts/generate_synthetic_openai_stub.py
```

Creates:

```
data/synthetic/bio_synth.jsonl
```

Synthetic instructions are generated using a teacher LLM conditioned on biomedical abstracts.


### 4 Merge and Split Datasets

```bash
python scripts/merge_and_split.py
```

Default mixture ratio:

* 60% Synthetic
* 20% Alpaca
* 20% PubMedQA

Creates:

```
data/processed/train.jsonl
data/processed/valid.jsonl
```


## Model Training (QLoRA)

```bash
python scripts/train_lora_sft.py \
  --config configs/train_mistral_qlora.yaml
```

Key features:

* 4-bit NF4 quantization
* LoRA adapters
* Parameter-efficient fine-tuning
* WandB logging


## Evaluation

### Automatic Metrics

```bash
python scripts/run_evaluate.py \
  --model_dir outputs/domain-alpaca-mistral-colab \
  --valid_file data/processed/valid.jsonl
```

Metrics reported:

* BLEU (sacreBLEU)
* ROUGE-1 / ROUGE-2 / ROUGE-L
* Token-level F1
* Exact Match
* BERTScore
* Answer length statistics

Qualitative samples saved to:

```
results/sample_outputs.json
```


## Statistical Significance Testing

To compare the base model vs the fine-tuned model:

```bash
python evaluation/statistical_analysis.py
```

Statistical methods:

* Paired t-test
* Bootstrap confidence intervals
* Effect size (Cohen’s d)

These tests verify that observed improvements are **statistically significant** and not due to randomness.


## Reproducibility

All datasets are generated via scripts.
To fully reproduce results:

```bash
python scripts/build_dataset_alpaca.py
python scripts/build_dataset_pubmedqa.py
python scripts/generate_synthetic_openai_stub.py
python scripts/merge_and_split.py
python scripts/train_lora_sft.py --config configs/train_mistral_qlora.yaml
python scripts/run_evaluate.py
```


## Key Contributions

* Synthetic instruction generation for domain adaptation
* Controlled data mixing strategy
* QLoRA fine-tuning of a 7B model
* Robust evaluation and statistical validation


## References

* Mistral AI: *Mistral-7B*
* LoRA: Hu et al., 2021
* QLoRA: Dettmers et al., 2023
* PubMedQA Dataset
* Alpaca Instruction Dataset

## Links

### Public Deployment (Hugging Face Spaces)

The model is publicly deployed and accessible at:

https://huggingface.co/spaces/maverick29/domain-alpaca-chat

> **Note:** Due to cost and resource constraints, the Hugging Face Spaces deployment runs on a **CPU-only backend** rather than GPU acceleration. As a result, response latency may be higher than in GPU-backed environments, particularly for longer inputs or generation lengths. This design choice prioritizes persistent public availability while maintaining functional correctness and reproducibility.

---

### Source Code (GitHub Repository)

All source code—including dataset construction scripts, training configurations, evaluation pipelines, and deployment logic—is maintained in a public GitHub repository to ensure full reproducibility and transparency:

https://github.com/s-maverick/domain-alpaca-main