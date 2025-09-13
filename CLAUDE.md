# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a modern Direct Preference Optimization (DPO) training project for aligning language models using preference data. It supports both LoRA and full fine-tuning approaches with distributed training via Accelerate and DeepSpeed ZeRO-3.

## Development Environment

### Dependencies Management
```bash
# Install dependencies using uv (preferred)
uv sync

# Or using pip
pip install -r requirements.txt
pip install deepspeed>=0.12.0
```

### Python Environment
- Python 3.10+ required
- Virtual environment managed via uv or standard venv
- Dependencies defined in `pyproject.toml` and `requirements.txt`

## Training Commands

### Single GPU LoRA Training
```bash
accelerate launch --config_file configs/accelerate_simple.yaml train_dpo.py \
    --model_id "mistralai/Mistral-7B-Instruct-v0.2" \
    --output_dir "./outputs/dpo-mistral7b-lora" \
    --dataset_name "Anthropic/hh-rlhf" \
    --use_lora \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 2 \
    --learning_rate 5e-5 \
    --beta 0.1 \
    --max_samples 10000
```

### Multi-GPU with DeepSpeed ZeRO-3
```bash
accelerate launch --config_file configs/accelerate_config.yaml train_dpo.py \
    --model_id "mistralai/Mistral-7B-Instruct-v0.2" \
    --output_dir "./outputs/dpo-mistral7b-zero3" \
    --dataset_name "Anthropic/hh-rlhf" \
    --use_lora \
    --per_device_train_batch_size 8 \
    --gradient_accumulation_steps 1 \
    --learning_rate 5e-5 \
    --beta 0.1 \
    --max_samples 50000
```

### Production Training (Recommended)
```bash
uv run accelerate launch --config_file configs/accelerate_config.yaml train_dpo.py \
    --model_id "../LLM-training-sft-alignment/outputs/sft-mistral7b-zero3/" \
    --output_dir "./outputs/dpo-mistral7b-full-zero3" \
    --dataset_name "../datasets/Anthropic/hh-rlhf" \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 4 \
    --learning_rate 1e-6 \
    --beta 0.1 \
    --num_train_epochs 2 \
    --max_prompt_length 2048 \
    --max_length 2048
```

### Training Monitoring
```bash
# Start TensorBoard
tensorboard --logdir ./outputs/[model-name]/runs

# Check GPU usage
nvidia-smi

# Monitor training logs
tail -f training.log
```

## Architecture

### Core Components

1. **train_dpo.py**: Main training script with comprehensive argument parsing
   - Supports both LoRA and full fine-tuning
   - Automatic dataset preprocessing for multiple formats
   - Integrated with TRL's DPOTrainer
   - DeepSpeed and Accelerate integration

2. **Data Processing Pipeline** (train_dpo.py:21-46):
   - `create_triplets()`: Converts conversation data to DPO format (prompt, chosen, rejected)
   - Automatic system message injection
   - Chat template application via tokenizer

3. **Configuration System**:
   - `configs/accelerate_config.yaml`: DeepSpeed ZeRO-3 distributed training
   - `configs/accelerate_simple.yaml`: Simple multi-GPU training
   - `configs/deepspeed_zero3.json`: DeepSpeed ZeRO-3 optimization settings

### Training Configuration

The project uses a hierarchical configuration approach:
- Command-line arguments for model and training parameters
- Accelerate configs for distributed training setup
- DeepSpeed configs for memory optimization

Key parameters:
- `--use_lora`: Enable LoRA fine-tuning (default: False)
- `--beta`: DPO beta parameter controlling alignment strength (default: 0.1)
- `--max_prompt_length`/`--max_length`: Sequence length limits
- Learning rates should be 10-100x smaller than SFT rates

### Supported Datasets

The training script automatically handles:
- Anthropic HH-RLHF format
- UltraFeedback binarized preferences
- Custom datasets with `chosen`/`rejected` conversation format

### Memory Optimization

DeepSpeed ZeRO-3 configuration includes:
- Parameter and optimizer CPU offloading
- Stage 3 parameter sharding
- bf16 mixed precision training
- Gradient checkpointing for memory efficiency

## Project Structure

```
dpo-training-project/
├── configs/                     # Training configurations
│   ├── accelerate_config.yaml   # DeepSpeed ZeRO-3 setup
│   ├── accelerate_simple.yaml   # Simple multi-GPU setup
│   └── deepspeed_zero3.json     # DeepSpeed optimization
├── outputs/                     # Training outputs and checkpoints
├── train_dpo.py                 # Main DPO training script
├── pyproject.toml              # Project dependencies (uv format)
├── requirements.txt            # Pip dependencies
└── README.md                   # Comprehensive documentation
```

## Testing and Validation

No formal test suite is included. Validation approaches:
- Monitor training metrics via TensorBoard
- Check reward margins (chosen vs rejected rewards should increase)
- Validate model outputs on sample prompts
- Use evaluation datasets for preference accuracy

## GPU Configuration

Adjust `num_processes` in accelerate configs based on available GPUs:
- `configs/accelerate_config.yaml`: Line 10 (currently set to 4 GPUs)
- `configs/accelerate_simple.yaml`: Line 7 (currently set to 4 GPUs)

## Common Issues

1. **CUDA OOM**: Reduce `per_device_train_batch_size`, increase `gradient_accumulation_steps`
2. **DeepSpeed init failures**: Ensure DeepSpeed version >=0.12.0 and proper CUDA setup
3. **Dataset loading errors**: Verify dataset format matches expected conversation structure
4. **Slow training**: Enable CPU offloading in DeepSpeed config, check network bandwidth for multi-node