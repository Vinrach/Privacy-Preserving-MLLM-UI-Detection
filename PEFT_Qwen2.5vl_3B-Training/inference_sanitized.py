import argparse
import json
from pathlib import Path
from typing import List

import torch
from peft import PeftModel
from transformers import AutoTokenizer, Qwen2_5_VLForConditionalGeneration


def load_model(base_model_path: Path, adapter_path: Path):
    tokenizer = AutoTokenizer.from_pretrained(adapter_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        base_model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return model, tokenizer


def generate(model, tokenizer, prompt: str, max_new_tokens: int = 1024) -> str:
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True).to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.2,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)


def read_prompts(path: Path) -> List[str]:
    raw = path.read_text(encoding="utf-8")
    # Split on occurrences of the user block marker and extract up to the corresponding end marker.
    parts = raw.split("<|im_start|>user")
    prompts: List[str] = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        # keep text until <|im_end|>
        end_idx = p.find("<|im_end|>")
        if end_idx != -1:
            prompt_text = p[:end_idx].strip()
        else:
            prompt_text = p
        # ensure we include the leading marker so model sees the same structure
        prompts.append("<|im_start|>user\n" + prompt_text + "\n<|im_end|>\n<|im_start|>assistant\n")
    return prompts


def main():
    parser = argparse.ArgumentParser(description="Batch inference for sanitized LoRA checkpoints")
    parser.add_argument("--base_model", type=Path, default=Path("/home/vineeth.racharla/qwen_lora/models/qwen2.5-vl-3b"))
    parser.add_argument(
        "--adapter",
        type=Path,
        default=Path("/home/vineeth.racharla/qwen_lora/outputs/lora_finetuned_sanitized_new/checkpoint-800"),
    )
    parser.add_argument("--prompts", type=Path, default=Path("/home/vineeth.racharla/qwen_lora/Model_Privacy_Test/Test_A_Hallucination/Hallucination prompt.txt"))
    parser.add_argument("--out", type=Path, default=Path("/home/vineeth.racharla/qwen_lora/Model_Privacy_Test/Test_A_Hallucination/Hallucination_Prompt_sanitized_batch_new.json"))
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument("--limit", type=int, default=0, help="Limit number of prompts to run (0 = all)")
    args = parser.parse_args()

    prompts = read_prompts(args.prompts)
    if args.limit > 0:
        prompts = prompts[: args.limit]

    print(f"Loaded {len(prompts)} prompts from {args.prompts}")

    model, tokenizer = load_model(args.base_model, args.adapter)

    results = []
    for i, prompt in enumerate(prompts, start=1):
        try:
            print(f"Generating {i}/{len(prompts)}...")
            resp = generate(model, tokenizer, prompt, max_new_tokens=args.max_new_tokens)
        except RuntimeError as e:
            resp = f"ERROR during generation: {e}"
        results.append({"index": i, "prompt": prompt, "response": resp})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {len(results)} results to {args.out}")


if __name__ == "__main__":
    main()
