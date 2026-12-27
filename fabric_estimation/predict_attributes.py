#!/usr/bin/env python3
"""Predict material, structure and fabric family of the main garment in each image (greedy decoding)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from peft import PeftModel
from qwen_vl_utils import process_vision_info
from transformers import AutoModelForImageTextToText, AutoProcessor


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3.5-9B")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--image-folder", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--min-pixels", type=int, default=256 * 32 * 32)
    parser.add_argument("--max-pixels", type=int, default=1024 * 32 * 32)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    args = parser.parse_args()

    if not 0 <= args.shard_index < args.num_shards:
        parser.error("--shard-index must be in [0, --num-shards)")

    rows = json.loads(args.data.read_text())
    rows = [row for index, row in enumerate(rows) if index % args.num_shards == args.shard_index]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    completed = set()
    if args.output.exists():
        completed = {
            str(json.loads(line)["id"])
            for line in args.output.read_text().splitlines()
            if line.strip()
        }

    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation="sdpa",
    )
    if args.adapter is not None:
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    model.config.use_cache = True

    started = time.monotonic()
    with args.output.open("a") as output:
        for position, row in enumerate(rows, start=1):
            sample_id = str(row["id"])
            if sample_id in completed:
                continue

            prompt = row["conversations"][0]["value"].replace("<image>\n", "", 1)
            image_path = (args.image_folder / row["image"]).resolve()
            messages = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "image": str(image_path),
                            "min_pixels": args.min_pixels,
                            "max_pixels": args.max_pixels,
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
            rendered = processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            image_inputs, _ = process_vision_info(messages, image_patch_size=16)
            inputs = processor(
                text=[rendered],
                images=image_inputs,
                padding=True,
                do_resize=False,
                return_tensors="pt",
            ).to(model.device)
            prompt_tokens = inputs["input_ids"].shape[1]
            with torch.inference_mode():
                generated = model.generate(
                    **inputs,
                    do_sample=False,
                    num_beams=1,
                    max_new_tokens=args.max_new_tokens,
                )
            prediction = processor.decode(
                generated[0, prompt_tokens:],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            ).strip()
            record = {
                "id": sample_id,
                "image": row["image"],
                "prediction": prediction,
            }
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
            output.flush()
            elapsed = time.monotonic() - started
            print(
                f"shard={args.shard_index} {position}/{len(rows)} id={sample_id} "
                f"elapsed={elapsed:.1f}s prediction={prediction!r}",
                flush=True,
            )


if __name__ == "__main__":
    main()
