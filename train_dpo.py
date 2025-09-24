#!/usr/bin/env python3
"""
Modern DPO Training Script - Based on Phil Schmid's successful implementation
Support both LoRA and full fine-tuning with proper TRL integration
"""

import argparse
import os
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)
from trl import DPOTrainer, DPOConfig
from peft import LoraConfig
from accelerate import Accelerator
import json

def create_triplets(example, tokenizer, default_system_message="You are a helpful AI assistant."):
    """Create the triplets (prompt, chosen, rejected) for DPO training"""

    def rec_extract_assistant_messages(messages, index=-1):
        """Recursively extract the last assistant messages from the end of the conversation."""
        if messages[index]["role"] == "assistant":
            return [messages[index]]
        else:
            return rec_extract_assistant_messages(messages, index-1)

    # Extract the N-1 turns to form the prompt
    # Prepend a system message if the first message is not a system message
    prompt_messages = example["chosen"][:-1]
    if example["chosen"][0]["role"] != "system":
        prompt_messages.insert(0, {"role": "system", "content": default_system_message})

    # Now we extract the final assistant turn to define chosen/rejected responses
    chosen_messages = rec_extract_assistant_messages(example["chosen"])
    rejected_messages = rec_extract_assistant_messages(example["rejected"])

    # apply template to the messages and return the triplets
    return {
        "prompt": tokenizer.apply_chat_template(prompt_messages, tokenize=False),
        "chosen": tokenizer.apply_chat_template(chosen_messages, tokenize=False),
        "rejected": tokenizer.apply_chat_template(rejected_messages, tokenize=False)
    }

def load_and_prepare_dataset(dataset_name, tokenizer, max_samples=None):
    """Load and prepare DPO dataset"""
    print(f"Loading dataset: {dataset_name}")

    if "hh-rlhf" in dataset_name:
        # Load Anthropic HH-RLHF dataset
        dataset = load_dataset(dataset_name, split="train")
        if max_samples:
            dataset = dataset.shuffle().select(range(min(max_samples, len(dataset))))

        # Convert to conversational format for HH-RLHF
        def format_hh_rlhf(example):
            # HH-RLHF format: {"chosen": "Human: ... Assistant: ...", "rejected": "Human: ... Assistant: ..."}
            chosen_conv = []
            rejected_conv = []

            # Parse chosen conversation
            chosen_parts = example["chosen"].split("\n\nAssistant:")
            if len(chosen_parts) >= 2:
                human_part = chosen_parts[0].replace("Human:", "").strip()
                assistant_part = chosen_parts[1].strip()
                chosen_conv = [
                    {"role": "user", "content": human_part},
                    {"role": "assistant", "content": assistant_part}
                ]

            # Parse rejected conversation
            rejected_parts = example["rejected"].split("\n\nAssistant:")
            if len(rejected_parts) >= 2:
                human_part = rejected_parts[0].replace("Human:", "").strip()
                assistant_part = rejected_parts[1].strip()
                rejected_conv = [
                    {"role": "user", "content": human_part},
                    {"role": "assistant", "content": assistant_part}
                ]

            return {
                "chosen": chosen_conv,
                "rejected": rejected_conv
            }

        dataset = dataset.map(format_hh_rlhf)
        dataset = dataset.map(create_triplets, remove_columns=dataset.features, fn_kwargs={"tokenizer": tokenizer})

    else:
        # For other datasets like ultrafeedback that already have conversational format
        dataset = load_dataset(dataset_name, split="train")
        if max_samples:
            dataset = dataset.shuffle().select(range(min(max_samples, len(dataset))))
        dataset = dataset.map(create_triplets, remove_columns=dataset.features, fn_kwargs={"tokenizer": tokenizer})

    # Split dataset
    split_dataset = dataset.train_test_split(test_size=0.2)

    print(f"Training samples: {len(split_dataset['train'])}")
    print(f"Validation samples: {len(split_dataset['test'])}")

    return split_dataset["train"], split_dataset["test"]

def main():
    # Initialize accelerator first
    accelerator = Accelerator()

    parser = argparse.ArgumentParser(description="Modern DPO Training with Accelerate and DeepSpeed")

    # Model arguments
    parser.add_argument("--model_id", type=str, required=True, help="Model ID or path")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory")
    parser.add_argument("--dataset_name", type=str, default="Anthropic/hh-rlhf", help="Dataset name")

    # LoRA arguments
    parser.add_argument("--use_lora", action="store_true", help="Use LoRA fine-tuning")
    parser.add_argument("--lora_r", type=int, default=256, help="LoRA r parameter")
    parser.add_argument("--lora_alpha", type=int, default=128, help="LoRA alpha parameter")
    parser.add_argument("--lora_dropout", type=float, default=0.05, help="LoRA dropout")

    # Training arguments
    parser.add_argument("--num_train_epochs", type=int, default=1, help="Number of training epochs")
    parser.add_argument("--per_device_train_batch_size", type=int, default=2, help="Train batch size per device")
    parser.add_argument("--per_device_eval_batch_size", type=int, default=4, help="Eval batch size per device")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1, help="Gradient accumulation steps")
    parser.add_argument("--learning_rate", type=float, default=5e-5, help="Learning rate")
    parser.add_argument("--max_prompt_length", type=int, default=1024, help="Max prompt length")
    parser.add_argument("--max_length", type=int, default=1512, help="Max sequence length")
    parser.add_argument("--beta", type=float, default=0.1, help="DPO beta parameter")
    parser.add_argument("--max_samples", type=int, default=None, help="Max samples to use for training")

    # Hardware optimization
    parser.add_argument("--use_4bit", action="store_true", help="Use 4-bit quantization")
    parser.add_argument("--use_flash_attention", action="store_true", help="Use Flash Attention 2")

    # Resume training
    parser.add_argument("--resume_from_checkpoint", type=str, default=None, help="Path to checkpoint to resume training from")

    args = parser.parse_args()

    # Print training info on main process only
    if accelerator.is_main_process:
        print("=== Modern DPO Training with Accelerate ===")
        print(f"Model: {args.model_id}")
        print(f"Dataset: {args.dataset_name}")
        print(f"Output: {args.output_dir}")
        print(f"LoRA: {args.use_lora}")
        print(f"4-bit: {args.use_4bit}")
        print(f"Processes: {accelerator.num_processes}")
        print(f"Mixed precision: {accelerator.mixed_precision}")

    # Create output directory
    if accelerator.is_main_process:
        os.makedirs(args.output_dir, exist_ok=True)

    # Wait for all processes
    accelerator.wait_for_everyone()

    # Load tokenizer
    if accelerator.is_main_process:
        print("Loading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'left'  # Important for Flash Attention
    tokenizer.truncation_side = 'left'  # Keep important assistant response

    # Set chat template if not present (common with fine-tuned models)
    if tokenizer.chat_template is None:
        tokenizer.chat_template = "{% for message in messages %}{% if message['role'] == 'user' %}{{ '<s>[INST] ' + message['content'] + ' [/INST]' }}{% elif message['role'] == 'assistant' %}{{ message['content'] + '</s>' }}{% endif %}{% endfor %}"

    # Setup quantization if requested (Note: quantization is not compatible with DeepSpeed)
    bnb_config = None
    if args.use_4bit and not accelerator.state.deepspeed_plugin:
        if accelerator.is_main_process:
            print("Setting up 4-bit quantization...")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16
        )
    elif args.use_4bit and accelerator.state.deepspeed_plugin:
        if accelerator.is_main_process:
            print("Warning: 4-bit quantization is not compatible with DeepSpeed. Disabling quantization.")

    # Load model
    if accelerator.is_main_process:
        print("Loading model...")

    model_kwargs = {
        "use_cache": False,
        "torch_dtype": torch.bfloat16,
    }

    if bnb_config:
        model_kwargs["quantization_config"] = bnb_config

    if args.use_flash_attention:
        try:
            model_kwargs["attn_implementation"] = "flash_attention_2"
        except:
            if accelerator.is_main_process:
                print("Flash Attention 2 not available, using default attention")

    model = AutoModelForCausalLM.from_pretrained(args.model_id, **model_kwargs)

    # Setup LoRA if requested
    peft_config = None
    if args.use_lora:
        if accelerator.is_main_process:
            print("Setting up LoRA...")
        peft_config = LoraConfig(
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            r=args.lora_r,
            bias="none",
            target_modules="all-linear",
            task_type="CAUSAL_LM",
        )

    # Load and prepare dataset
    if accelerator.is_main_process:
        print("Loading and preparing dataset...")
    train_dataset, eval_dataset = load_and_prepare_dataset(
        args.dataset_name,
        tokenizer,
        args.max_samples
    )

    # Setup reference model for full fine-tuning
    ref_model = None
    if not args.use_lora:
        if accelerator.is_main_process:
            print("Loading reference model for full fine-tuning...")
        # For full fine-tuning with DeepSpeed ZeRO-3, we need to explicitly load the reference model
        # Cannot use create_reference_model() with DeepSpeed
        ref_model = AutoModelForCausalLM.from_pretrained(
            args.model_id,
            torch_dtype=torch.bfloat16,
            use_cache=False,
        )

    # Training arguments - DPOConfig now includes all training args
    if accelerator.is_main_process:
        print("Setting up DPO configuration...")

    training_args = DPOConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        gradient_checkpointing=True,
        optim="adafactor",
        learning_rate=args.learning_rate,
        max_grad_norm=0.3,
        warmup_steps=100,  # 设置具体的 warmup steps，而不依赖 DeepSpeed 配置
        lr_scheduler_type="cosine",
        logging_steps=25,
        save_steps=200,
        save_total_limit=10,
        eval_strategy="steps",
        eval_steps=700,
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        tf32=True,
        push_to_hub=False,
        report_to="tensorboard",
        remove_unused_columns=False,  # Important for DPO
        ddp_find_unused_parameters=False,  # For distributed training
        # DPO specific parameters
        max_length=args.max_length,
        max_prompt_length=args.max_prompt_length,
        beta=args.beta,
        loss_type="sigmoid",
    )

    # Create DPO trainer with new API
    if accelerator.is_main_process:
        print("Setting up DPO trainer...")

    trainer = DPOTrainer(
        model=model,
        ref_model=ref_model,  # Use separate ref model for full fine-tuning, None for LoRA
        args=training_args,  # DPOConfig object
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,  # Use tokenizer, not processing_class
        peft_config=peft_config,
    )

    # Save configuration
    if accelerator.is_main_process:
        config = {
            "model_id": args.model_id,
            "dataset_name": args.dataset_name,
            "use_lora": args.use_lora,
            "training_args": training_args.to_dict(),
            "dpo_config": {
                "beta": args.beta,
                "max_length": args.max_length,
                "max_prompt_length": args.max_prompt_length
            },
            "accelerate_config": {
                "num_processes": accelerator.num_processes,
                "mixed_precision": str(accelerator.mixed_precision),
                "deepspeed": accelerator.state.deepspeed_plugin is not None
            }
        }

        with open(os.path.join(args.output_dir, "training_config.json"), "w") as f:
            json.dump(config, f, indent=2)

    # Start training
    if accelerator.is_main_process:
        print("Starting DPO training...")
        print(f"Monitor with: tensorboard --logdir {args.output_dir}/runs")

    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)

    # Save final model
    trainer.save_model()
    if accelerator.is_main_process:
        tokenizer.save_pretrained(args.output_dir)
        print(f"Training completed! Model saved to {args.output_dir}")

if __name__ == "__main__":
    main()