"""
Fine-tuning Script for BFSI SLM
Trains the base model on Alpaca dataset using LoRA
"""

import json
import os
import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
import yaml
from loguru import logger


def load_alpaca_dataset(dataset_path: str) -> Dataset:
    """Load and format Alpaca dataset for training."""

    logger.info(f"Loading dataset from {dataset_path}")

    with open(dataset_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    formatted_data = []

    for item in data:
        instruction = item['instruction']
        input_text = item.get('input', '')
        output = item['output']

        if input_text:
            prompt = f"""### Instruction:
{instruction}

### Input:
{input_text}

### Response:
{output}"""
        else:
            prompt = f"""### Instruction:
{instruction}

### Response:
{output}"""

        formatted_data.append({'text': prompt})

    logger.info(f"Formatted {len(formatted_data)} training examples")
    return Dataset.from_list(formatted_data)


def tokenize_function(examples, tokenizer, max_length=512):
    """Tokenize examples for training."""
    return tokenizer(
        examples['text'],
        truncation=True,
        max_length=max_length,
        padding='max_length'
    )


def train_model(config_path: str = "config/config.yaml"):

    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    model_config = config['MODEL']
    training_config = config['TRAINING']
    dataset_path = config['DATASET']['PATH']

    logger.info("Starting fine-tuning process...")

    # Load tokenizer
    logger.info(f"Loading base model: {model_config['BASE_MODEL']}")
    tokenizer = AutoTokenizer.from_pretrained(model_config['BASE_MODEL'])

    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # Load model
    model = AutoModelForCausalLM.from_pretrained(
        model_config['BASE_MODEL'],
        torch_dtype=torch.float16 if model_config['DEVICE'] == 'cuda' else torch.float32,
        device_map='auto' if model_config['DEVICE'] == 'cuda' else None
    )

    # Prepare model for training (GPU only)
    if model_config['DEVICE'] == 'cuda':
        model = prepare_model_for_kbit_training(model)

    # Configure LoRA
    logger.info("Configuring LoRA...")

    lora_config = LoraConfig(
        r=training_config['LORA_R'],
        lora_alpha=training_config['LORA_ALPHA'],
        target_modules=["q_proj", "v_proj"],
        lora_dropout=training_config['LORA_DROPOUT'],
        bias="none",
        task_type="CAUSAL_LM"
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Load dataset
    dataset = load_alpaca_dataset(dataset_path)

    tokenized_dataset = dataset.map(
        lambda x: tokenize_function(x, tokenizer, model_config['MAX_LENGTH']),
        batched=True,
        remove_columns=dataset.column_names
    )

    # Train-test split
    split_dataset = tokenized_dataset.train_test_split(test_size=0.1)
    train_dataset = split_dataset['train']
    eval_dataset = split_dataset['test']

    logger.info(f"Training samples: {len(train_dataset)}")
    logger.info(f"Evaluation samples: {len(eval_dataset)}")

    # Create output directories
    os.makedirs("models/training_output", exist_ok=True)
    os.makedirs("models/finetuned_lora", exist_ok=True)

    # Training arguments
    training_args = TrainingArguments(
        output_dir="models/training_output",
        num_train_epochs=training_config['EPOCHS'],
        per_device_train_batch_size=training_config['BATCH_SIZE'],
        per_device_eval_batch_size=training_config['BATCH_SIZE'],
        gradient_accumulation_steps=training_config['GRADIENT_ACCUMULATION_STEPS'],
        learning_rate=float(training_config['LEARNING_RATE']),
        warmup_steps=100,
        logging_steps=10,
        eval_strategy="steps",      # for older transformers
        eval_steps=50,
        save_steps=50,
        save_total_limit=2,
        fp16=model_config['DEVICE'] == 'cuda',
        push_to_hub=False,
        report_to="none"
    )

    # Data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False
    )

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
    )

    # Train
    logger.info("Starting training...")
    trainer.train()

    # Save model
    logger.info("Saving fine-tuned model...")
    model.save_pretrained("models/finetuned_lora")
    tokenizer.save_pretrained("models/finetuned_lora")

    logger.info("Training complete! Model saved to models/finetuned_lora")


if __name__ == "__main__":
    train_model()
