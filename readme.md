# DPOSD (DPO Self-Distillation & Alignment Framework) 🚀

A comprehensive and highly-optimized framework for Large Language Model alignment. This repository unifies multiple advanced training methodologies including Supervised Fine-Tuning (SFT), Group Relative Policy Optimization (GRPO), SDPO/OPSD (On-Policy Self-Distillation), and Context-aware DPO Self-Distillation.

## ✨ Supported Methods

1. **SFT (Supervised Fine-Tuning)**
   - Standard supervised learning for instruction-following capabilities.
   - Script: `sft_train.py`
2. **GRPO (Group Relative Policy Optimization)**
   - Efficient reinforcement learning for alignment without a separate critic model.
   - Script: `grpo_train.py`
3. **SDPO / OPSD (On-Policy Self-Distillation)**
   - Self-distillation mechanism where the model learns iteratively from its own online generations.
   - Script: `opsd_train.py` & `opsd_trainer.py`
4. **Context-DPO Self-Distillation**
   - High-performance Direct Preference Optimization utilizing on-the-fly teacher/student generation.
   - Script: `context_dpo_train.py` & `context_dpo_trainer.py`

## 🚀 Key Features

- **vLLM Integration for Fast Generation**: Utilizes `vLLM` for highly accelerated online generation during training (specifically for DPO-SD and GRPO).
- **Dynamic LoRA Reloading**: Seamlessly syncs and reloads Student LoRA adapters into the vLLM engine at each step without memory leaks.
- **Extreme Memory Efficiency**: Replaces standard `log_softmax` + `gather` operations with fused `F.cross_entropy` to prevent OOM errors, saving GBs of VRAM.
- **DeepSpeed ZeRO & Accelerate**: Fully compatible with DeepSpeed ZeRO-2/3 and Hugging Face Accelerate for multi-GPU distributed training.

## 📂 Repository Structure

```text
.
├── accelerate.yaml             # Accelerate & DeepSpeed configuration
├── data_collator.py            # Custom collator for prompts
├── sft_train.py                # SFT Training script
├── grpo_train.py               # GRPO Training script
├── opsd_train.py               # SDPO/OPSD Training script
├── opsd_trainer.py             # SDPO/OPSD Trainer implementation
├── context_dpo_train.py        # Context-DPO Training script
├── context_dpo_trainer.py      # Custom Context-DPO Trainer with vLLM
├── requirements.txt            # Python dependencies
└── scripts/
    ├── run_sft.sh
    ├── run_grpo.sh
    ├── run_opsd_*.sh
    ├── run_dpo.sh
    └── download_data.py
```

## 🛠️ Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure Environment
Update the corresponding bash script in the `scripts/` directory to point to your specific model path and dataset. For example, to run Context DPO:
```bash
MODEL_NAME_OR_PATH="your-base-model-path"
OUTPUT_DIR="./output/dposd_model/"
```

### 3. Launch Training
Run the training script using Accelerate (which automatically reads from `accelerate.yaml`):
```bash
# Example: Launch DPO Self-Distillation
bash scripts/run_dpo.sh

# Example: Launch SFT
# bash scripts/run_sft.sh

# Example: Launch GRPO
# bash scripts/run_grpo.sh
```

## 🤝 Contributing
Contributions, issues, and feature requests are welcome!
