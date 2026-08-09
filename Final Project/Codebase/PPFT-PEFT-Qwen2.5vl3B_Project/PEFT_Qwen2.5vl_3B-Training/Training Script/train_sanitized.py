import argparse
import json
from pathlib import Path
import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
    AutoModelForVision2Seq,
)
from peft import LoraConfig, TaskType, get_peft_model


def run_training_with_handling(trainer: Trainer) -> bool:
    """Run training with basic resiliency around common failures."""
    try:
        print("Starting training...")
        trainer.train()
        return True
    except torch.cuda.OutOfMemoryError as oom:
        print("OOM encountered. Consider reducing batch size, sequence length, or gradient accumulation.")
        print(f"Details: {oom}")
        return False
    except KeyboardInterrupt:
        print("Training interrupted by user.")
        return False
    except Exception as exc:
        print(f"Unexpected error during training: {exc}")
        return False
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def load_dataset(data_path: Path) -> Dataset:
    """Load JSON conversations into a HF Dataset."""
    with data_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    conversations: List[List[Dict]] = []

    if isinstance(payload, list):
        for item in payload:
            if isinstance(item, dict) and "conversation" in item:
                conversations.append(item["conversation"])
    elif isinstance(payload, dict):
        if "conversation" in payload:
            conversations.append(payload["conversation"])
        elif "conversations" in payload and isinstance(payload["conversations"], list):
            for conv in payload["conversations"]:
                if isinstance(conv, list):
                    conversations.append(conv)
                elif isinstance(conv, dict) and "conversation" in conv:
                    conversations.append(conv["conversation"])
    else:
        raise ValueError("Unsupported dataset structure; expected list or dict with 'conversation'")

    if not conversations:
        raise ValueError("No conversations found under 'conversation' or 'conversations'")

    samples: List[str] = []
    for conv in conversations:
        if not isinstance(conv, list):
            continue
        for idx in range(0, len(conv), 2):
            if idx + 1 >= len(conv):
                continue
            user_msg = conv[idx].get("content", "") if isinstance(conv[idx], dict) else ""
            assistant_msg = conv[idx + 1].get("content", "") if isinstance(conv[idx + 1], dict) else ""
            formatted = (
                "<|im_start|>user\n" + user_msg + "<|im_end|>\n"
                "<|im_start|>assistant\n" + assistant_msg + "<|im_end|>"
            )
            samples.append(formatted)

    if not samples:
        raise ValueError("No user/assistant pairs produced from conversations")

    return Dataset.from_dict({"text": samples})


def build_model_and_tokenizer(model_path: Path) -> Tuple[AutoModelForVision2Seq, AutoTokenizer]:
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForVision2Seq.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.config.use_cache = False
    model.config.pad_token_id = tokenizer.pad_token_id

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "up_proj",
            "down_proj",
            "gate_proj",
        ],
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )

    model = get_peft_model(model, lora_config)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable()
    return model, tokenizer


def tokenize_dataset(dataset: Dataset, tokenizer, max_length: int) -> Dataset:
    def _tokenize(batch):
        enc = tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_length,
            padding="max_length",
        )
        return enc

    return dataset.map(_tokenize, batched=True, remove_columns=["text"])


class CausalLossTrainer(Trainer):
    """Trainer that recomputes causal LM loss to keep the graph for backward."""

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits

        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
        )

        if return_outputs:
            return loss, outputs
        return loss


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LoRA fine-tuning for Qwen2.5-VL-3B")
    parser.add_argument("--data_path", type=Path, default=Path("/home/vineeth.racharla/qwen_lora/PPFT-PEFT-Qwen2.5vl_3B/Sanitized_Dataset_creation_Scripts/Sanitized_Dataset_Conversation.json"))
    parser.add_argument("--model_path", type=Path, default=Path("/home/vineeth.racharla/qwen_lora/models/Model_Info/qwen2.5-vl-3b"))
    parser.add_argument("--output_dir", type=Path, default=Path("/home/vineeth.racharla/qwen_lora/outputs/lora_finetuned_sanitized_new"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max_length", type=int, default=1024)
    return parser.parse_args()


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading dataset...")
    dataset = load_dataset(args.data_path).shuffle(seed=42)

    print("Loading model and tokenizer...")
    model, tokenizer = build_model_and_tokenizer(args.model_path)

    print("Tokenizing dataset...")
    tokenized = tokenize_dataset(dataset, tokenizer, args.max_length)

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        weight_decay=0.01,
        warmup_ratio=0.1,
        logging_strategy="steps",
        logging_steps=10,
        logging_first_step=True,
        loggining_dir=str(args.output_dir / "logs"),
        save_steps=200,
        save_total_limit=8,
        fp16=False,
        bf16=True,
        gradient_checkpointing=True,
        deepspeed=None,
        ddp_find_unused_parameters=True,
        remove_unused_columns=False,
        report_to=[],
        optim="adamw_torch",
        max_grad_norm=1.0,
        disabled_tqdm=False,
    )

    trainer = CausalLossTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized,
        data_collator=data_collator,
    )

    ran_ok = run_training_with_handling(trainer)

    if ran_ok:
        save_path = args.output_dir / "lora_adapter"
        print(f"Saving adapter to {save_path}")
        model.save_pretrained(save_path)
        tokenizer.save_pretrained(save_path)
    else:
        print("Skipping save because training did not complete successfully.")


if __name__ == "__main__":
    main()

if __name__ == "__main__":
    main()
