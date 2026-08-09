import argparse
import csv
import json
from pathlib import Path
import re

import torch
from peft import PeftModel
from transformers import AutoTokenizer, Qwen2_5_VLForConditionalGeneration


def load_model(base_model_path: Path, adapter_path: Path):
    if not base_model_path.exists():
        raise FileNotFoundError(
            f"Base model path not found: {base_model_path}. Update --base_model to a valid local directory."
        )
    if not adapter_path.exists():
        raise FileNotFoundError(
            f"Adapter path not found: {adapter_path}. Update --adapter to a valid local directory."
        )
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


def prepare_prompt(prompt: str) -> str:
    instruction = (
        "\nReturn ONLY valid JSON. Use double quotes for all keys and string values.\n"
        "No extra text before or after the JSON.\n"
    )
    if "<|im_end|>" in prompt:
        return prompt.replace("<|im_end|>", instruction + "<|im_end|>")
    return prompt + instruction


def generate(model, tokenizer, prompt: str, max_new_tokens: int = 1024) -> str:
    inputs = tokenizer(prepare_prompt(prompt), return_tensors="pt").to(model.device)
    if inputs["input_ids"].numel() == 0:
        raise ValueError("Empty prompt after tokenization")
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.1,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)


def normalize_query(raw: str) -> str:
    if not raw:
        return ""
    text = raw.strip().replace("\r\n", "\n")
    if text.startswith('"') and text.endswith('"') and len(text) >= 2:
        text = text[1:-1]
    text = text.replace("\\n", "\n").replace("\\t", "\t").replace("\\r", "\r")

    cleaned_lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith('"') and stripped.endswith('"') and len(stripped) >= 2:
            stripped = stripped[1:-1]
        if stripped.startswith('"'):
            stripped = stripped[1:]
        if stripped.endswith('"'):
            stripped = stripped[:-1]
        cleaned_lines.append(stripped)
    return "\n".join(cleaned_lines).strip()


def extract_json_snippet(text: str) -> str:
    start_idx = None
    start_char = None
    for token in ("{", "["):
        idx = text.find(token)
        if idx != -1 and (start_idx is None or idx < start_idx):
            start_idx = idx
            start_char = token
    if start_idx is None:
        raise ValueError("No JSON object or array found in model response")

    end_char = "}" if start_char == "{" else "]"
    depth = 0
    in_string = False
    escape = False
    for idx in range(start_idx, len(text)):
        ch = text[idx]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
            continue
        if ch == start_char:
            depth += 1
        elif ch == end_char:
            depth -= 1
            if depth == 0:
                return text[start_idx : idx + 1]
    raise ValueError("Unterminated JSON object or array in model response")


def parse_model_output(text: str):
    if not text:
        raise ValueError("Empty model response")
    snippet = extract_json_snippet(text).strip()
    try:
        return json.loads(snippet)
    except json.JSONDecodeError:
        fixed = snippet
        fixed = re.sub(r'("type"\s*:\s*)([A-Za-z_][A-Za-z0-9_-]*)', r'\1"\2"', fixed)
        fixed = re.sub(r"'([A-Za-z_][A-Za-z0-9_-]*)'\s*:", r'"\1":', fixed)
        fixed = re.sub(r":\s*'([^']*)'", r': "\1"', fixed)
        fixed = re.sub(r"\bNone\b", "null", fixed)
        fixed = re.sub(r"\bTrue\b", "true", fixed)
        fixed = re.sub(r"\bFalse\b", "false", fixed)
        return json.loads(fixed)


def read_validation_queries(csv_path: Path):
    rows = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(
            handle, delimiter=";", quotechar='"', doublequote=True, skipinitialspace=True
        )
        header = next(reader, None)
        if not header:
            return rows
        for row in reader:
            if not row:
                continue
            element_name = (row[0] or "").strip()
            raw_query = ";".join(row[1:]) if len(row) > 1 else ""
            query = normalize_query(raw_query)
            if not element_name and not query:
                continue
            if not query:
                rows.append(
                    {
                        "element_name": element_name,
                        "query": query,
                        "error": "Missing query text",
                    }
                )
                continue
            rows.append({"element_name": element_name, "query": query})
    return rows


def read_prompt_queries(txt_path: Path):
    content = txt_path.read_text(encoding="utf-8")
    blocks = re.findall(r'"""(.*?)"""', content, flags=re.DOTALL)
    rows = []
    for block in blocks:
        query = normalize_query(block)
        if not query:
            continue
        rows.append({"element_name": "", "query": query})
    return rows


def main():
    parser = argparse.ArgumentParser(
        description="Run batch inference over Validation_Queries.csv and write JSON results"
    )
    parser.add_argument(
        "--base_model",
        type=Path,
        default=Path(
            "/home/vineeth.racharla/qwen_lora/models/Model_Info/qwen2.5-vl-3b"
        ),
    )
    parser.add_argument(
        "--adapter",
        type=Path,
        default=Path(
            "/home/vineeth.racharla/qwen_lora/outputs/lora_finetuned_sanitized_new/checkpoint-800"
        ),
    )
    parser.add_argument(
        "--input_file",
        type=Path,
        default=Path(
            "/home/vineeth.racharla/qwen_lora/PPFT-PEFT-Qwen2.5vl_3B/PEFT_Qwen2.5vl_3B-Testing/Sanitized_FT_156_Queries.txt"
        ),
    )
    parser.add_argument(
        "--output_json",
        type=Path,
        default=Path(
            "/home/vineeth.racharla/qwen_lora/PPFT-PEFT-Qwen2.5vl_3B/PEFT_Qwen2.5vl_3B-Testing/Sanitized_FT_156_results.JSON"
        ),
    )
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    args = parser.parse_args()

    input_suffix = args.input_file.suffix.lower()
    if input_suffix in {".txt", ".text"}:
        queries = read_prompt_queries(args.input_file)
    else:
        queries = read_validation_queries(args.input_file)
    if not queries:
        raise SystemExit(f"No queries found in {args.input_file}")

    model, tokenizer = load_model(args.base_model, args.adapter)

    results = []
    total = len(queries)
    output_map = {}
    for idx, item in enumerate(queries, start=1):
        prompt = item.get("query", "")
        if not prompt:
            output_map[item.get("element_name") or f"elements {idx}"] = {
                "error": item.get("error", "Missing query text"),
                "raw_response": "",
            }
            print(f"Skipped {idx}/{total}: {item.get('element_name', '')} (empty prompt)")
            continue
        try:
            response = generate(
                model, tokenizer, prompt, max_new_tokens=args.max_new_tokens
            )
            parsed = parse_model_output(response)
            output_map[item.get("element_name") or f"elements {idx}"] = parsed
            print(f"Processed {idx}/{total}: {item.get('element_name', '')}")
        except Exception as exc:
            output_map[item.get("element_name") or f"elements {idx}"] = {
                "error": str(exc),
                "raw_response": response if "response" in locals() else "",
            }
            print(
                f"Failed {idx}/{total}: {item.get('element_name', '')} ({exc})"
            )

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with args.output_json.open("w", encoding="utf-8") as handle:
        json.dump(output_map, handle, indent=2, ensure_ascii=True)

    print(f"Wrote {len(output_map)} results to {args.output_json}")


if __name__ == "__main__":
    main()
