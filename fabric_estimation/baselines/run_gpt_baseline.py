#!/usr/bin/env python3
"""Run and score a resumable OpenAI vision evaluation on full garment photographs.

    python run_gpt_baseline.py run --truth test.csv --images photos/ --output out/gpt
    python run_gpt_baseline.py score --truth test.csv --output out/gpt

--truth is test.csv of I2G-Attributes. Name each photograph after its garment ID; garments without one are skipped.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import mimetypes
import os
import random
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image


DEFAULT_LABELS = Path(__file__).resolve().parents[1] / "labels.json"
DEFAULT_OUTPUT = Path("output/openai_gpt54mini_original_eval")
DEFAULT_MODEL = "gpt-5.4-mini-2026-03-17"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as reader:
        for chunk in iter(lambda: reader.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_test_rows(truth: Path, images: Path | None = None) -> list[dict]:
    with truth.open(newline="", encoding="utf-8") as reader:
        rows = list(csv.DictReader(reader))
    if images is not None:
        files = {p.stem: p.name for p in sorted(images.iterdir()) if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}}
        rows = [{**row, "source_image": files[row["id"]]} for row in rows if row["id"] in files]
    ids = [str(row["id"]) for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate IDs in the test set")
    if not rows:
        raise ValueError("no test garments selected")
    return rows


def build_prompts(labels: dict[str, list[str]]) -> tuple[str, str]:
    system = (
        "You are an image-only textile and garment classifier. Use only visual evidence in the "
        "provided product photograph. Do not infer from filenames, metadata, brands, or external "
        "knowledge. Choose exactly one allowed label for each field."
    )
    user = f"""Classify the garment being presented as the main product in this image.

Definitions:
- dominant_material: the single most visually plausible dominant garment material or fiber.
- structure: the garment fabric construction. Use `others` for leather-like material, mesh, lace, tulle, sequins, or crochet.
- family: the single closest visible fabric-family label.

Allowed dominant_material labels:
{', '.join(labels['dominant_material'])}

Allowed structure labels:
{', '.join(labels['structure'])}

Allowed family labels:
{', '.join(labels['family'])}

Ignore the model, skin, hair, shoes, jewelry, bags, background, and secondary garments. If the image contains layers, classify the garment presented as the main retail product. Return only the schema-conforming classification."""
    return system, user


def response_schema(labels: dict[str, list[str]]) -> dict:
    return {
        "type": "object",
        "properties": {
            "dominant_material": {"type": "string", "enum": labels["dominant_material"]},
            "structure": {"type": "string", "enum": labels["structure"]},
            "family": {"type": "string", "enum": labels["family"]},
        },
        "required": ["dominant_material", "structure", "family"],
        "additionalProperties": False,
    }


def data_url(path: Path) -> str:
    mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def response_usage(response) -> dict:
    usage = getattr(response, "usage", None)
    if usage is None:
        return {}
    if hasattr(usage, "model_dump"):
        return usage.model_dump()
    if isinstance(usage, dict):
        return usage
    return {}


def validate_prediction(prediction: dict, labels: dict[str, list[str]]) -> None:
    expected = {"dominant_material", "structure", "family"}
    if set(prediction) != expected:
        raise ValueError(f"unexpected prediction keys: {sorted(prediction)}")
    for key in expected:
        if prediction[key] not in labels[key]:
            raise ValueError(f"{key} is outside the label vocabulary: {prediction[key]!r}")


def is_retryable(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    if status is None:
        return True
    return status in {408, 409, 429} or status >= 500


def classify_one(client, row: dict, args, labels: dict, system_text: str, user_text: str) -> dict:
    image_path = args.images / row["source_image"]
    if not image_path.is_file():
        raise FileNotFoundError(image_path)
    encoded_image = data_url(image_path)
    last_error = None
    for attempt in range(1, args.max_attempts + 1):
        started = time.monotonic()
        try:
            request = {
                "model": args.model,
                "input": [
                    {"role": "system", "content": [{"type": "input_text", "text": system_text}]},
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_image", "image_url": encoded_image, "detail": args.detail},
                            {"type": "input_text", "text": user_text},
                        ],
                    },
                ],
                "text": {
                    "format": {
                        "type": "json_schema",
                        "name": "garment_classification",
                        "strict": True,
                        "schema": response_schema(labels),
                    }
                },
                "max_output_tokens": args.max_output_tokens,
            }
            if args.reasoning_effort != "default":
                request["reasoning"] = {"effort": args.reasoning_effort}
            response = client.responses.create(**request)
            prediction = json.loads(response.output_text)
            validate_prediction(prediction, labels)
            return {
                "id": str(row["id"]),
                "source_image": row["source_image"],
                "prediction": prediction,
                "model": args.model,
                "response_id": response.id,
                "response_status": getattr(response, "status", None),
                "usage": response_usage(response),
                "detail": args.detail,
                "reasoning_effort": args.reasoning_effort,
                "attempt": attempt,
                "latency_seconds": round(time.monotonic() - started, 3),
                "completed_at": utc_now(),
            }
        except Exception as exc:
            last_error = exc
            if attempt == args.max_attempts or not is_retryable(exc):
                break
            delay = min(args.max_backoff, args.initial_backoff * (2 ** (attempt - 1)))
            delay *= random.uniform(0.8, 1.2)
            time.sleep(delay)
    raise RuntimeError(f"failed after {args.max_attempts} attempts: {last_error}") from last_error


def load_completed(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    completed = {}
    for row in load_jsonl(path):
        row_id = str(row["id"])
        if row_id in completed:
            raise ValueError(f"duplicate completed ID in {path}: {row_id}")
        completed[row_id] = row
    return completed


def build_run_config(args, labels: dict) -> dict:
    system_text, user_text = build_prompts(labels)
    return {
        "format_version": 1,
        "model": args.model,
        "detail": args.detail,
        "reasoning_effort": args.reasoning_effort,
        "max_output_tokens": args.max_output_tokens,
        "truth": str(args.truth),
        "truth_sha256": sha256_file(args.truth),
        "labels": labels,
        "system_prompt": system_text,
        "user_prompt": user_text,
        "image_source": "original uncropped product photographs",
    }


def verify_or_write_config(args, labels: dict) -> None:
    path = args.output / "run_config.json"
    expected = build_run_config(args, labels)
    if path.exists():
        existing = json.loads(path.read_text())
        comparable = {k: v for k, v in existing.items() if k != "created_at"}
        if comparable != expected:
            raise ValueError(
                f"{path} does not match this run; use a new --output directory or restore the original options"
            )
    else:
        path.write_text(json.dumps({**expected, "created_at": utc_now()}, indent=2) + "\n")


def dry_run(args, rows: list[dict], labels: dict) -> None:
    completed = load_completed(args.output / "predictions.jsonl") if args.output.exists() else {}
    pending = [row for row in rows if str(row["id"]) not in completed]
    if args.limit:
        pending = pending[: args.limit]
    sample = pending[0] if pending else rows[0]
    image_path = args.images / sample["source_image"]
    with Image.open(image_path) as image:
        width, height = image.size
        image.verify()
    print(
        json.dumps(
            {
                "dry_run": True,
                "api_calls_made": 0,
                "dataset_rows": len(rows),
                "already_complete": len(completed),
                "selected_pending_rows": len(pending),
                "model": args.model,
                "detail": args.detail,
                "reasoning_effort": args.reasoning_effort,
                "workers": args.workers,
                "sample": {
                    "id": str(sample["id"]),
                    "source_image": sample["source_image"],
                    "bytes": image_path.stat().st_size,
                    "width": width,
                    "height": height,
                },
                "labels": {key: len(value) for key, value in labels.items()},
            },
            indent=2,
        )
    )


def command_run(args) -> None:
    rows = load_test_rows(args.truth, getattr(args, "images", None))
    labels = json.loads(args.labels.read_text())
    if args.dry_run:
        dry_run(args, rows, labels)
        return
    if not os.environ.get("OPENAI_API_KEY"):
        raise EnvironmentError("OPENAI_API_KEY is not set")

    from openai import OpenAI

    args.output.mkdir(parents=True, exist_ok=True)
    verify_or_write_config(args, labels)
    predictions_path = args.output / "predictions.jsonl"
    failures_path = args.output / "failures.jsonl"
    completed = load_completed(predictions_path)
    pending = [row for row in rows if str(row["id"]) not in completed]
    if args.limit:
        pending = pending[: args.limit]
    if not pending:
        print(f"Nothing to do: {len(completed)}/{len(rows)} rows complete")
        return

    client = OpenAI(timeout=args.timeout, max_retries=0)
    system_text, user_text = build_prompts(labels)
    write_lock = threading.Lock()
    succeeded = failed = 0
    with predictions_path.open("a") as prediction_writer, failures_path.open("a") as failure_writer:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(classify_one, client, row, args, labels, system_text, user_text): row
                for row in pending
            }
            for future in as_completed(futures):
                row = futures[future]
                try:
                    result = future.result()
                    with write_lock:
                        prediction_writer.write(json.dumps(result, ensure_ascii=False) + "\n")
                        prediction_writer.flush()
                        os.fsync(prediction_writer.fileno())
                    succeeded += 1
                    prediction = result["prediction"]
                    print(
                        f"[{len(completed) + succeeded}/{len(rows)}] {result['id']} -> "
                        f"{prediction['dominant_material']} / {prediction['structure']} / {prediction['family']}",
                        flush=True,
                    )
                except Exception as exc:
                    failure = {
                        "id": str(row["id"]),
                        "source_image": row["source_image"],
                        "model": args.model,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "failed_at": utc_now(),
                    }
                    with write_lock:
                        failure_writer.write(json.dumps(failure, ensure_ascii=False) + "\n")
                        failure_writer.flush()
                        os.fsync(failure_writer.fileno())
                    failed += 1
                    print(f"FAILED {row['id']}: {exc}", flush=True)
    print(
        json.dumps(
            {
                "selected": len(pending),
                "succeeded": succeeded,
                "failed": failed,
                "complete_total": len(load_completed(predictions_path)),
                "dataset_total": len(rows),
            },
            indent=2,
        )
    )


def classification_metrics(truth: list[str], predictions: list[str], labels: list[str]) -> dict:
    per_class = {}
    for label in labels:
        tp = sum(t == label and p == label for t, p in zip(truth, predictions))
        fp = sum(t != label and p == label for t, p in zip(truth, predictions))
        fn = sum(t == label and p != label for t, p in zip(truth, predictions))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": tp + fn,
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }
    count = len(truth)
    total_support = sum(class_metrics["support"] for class_metrics in per_class.values())
    correct = sum(t == p for t, p in zip(truth, predictions))
    return {
        "accuracy": correct / count if count else 0.0,
        "correct": correct,
        "count": count,
        "macro_f1": sum(class_metrics["f1"] for class_metrics in per_class.values()) / len(labels),
        "weighted_f1": (
            sum(class_metrics["f1"] * class_metrics["support"] for class_metrics in per_class.values()) / total_support
            if total_support
            else 0.0
        ),
        "truth_distribution": dict(Counter(truth).most_common()),
        "prediction_distribution": dict(Counter(predictions).most_common()),
        "per_class": per_class,
    }


def command_score(args) -> None:
    rows = load_test_rows(args.truth, getattr(args, "images", None))
    truth = {str(row["id"]): row for row in rows}
    labels = json.loads(args.labels.read_text())
    predictions = load_completed(args.output / "predictions.jsonl")
    unknown = sorted(set(predictions) - set(truth))
    if unknown:
        raise ValueError(f"prediction file has IDs outside this test set: {unknown[:10]}")
    aligned = []
    for row in rows:
        row_id = str(row["id"])
        if row_id not in predictions:
            continue
        target = {
            "dominant_material": row["dominant_material"],
            "structure": row["structure"],
            "family": row["family"],
        }
        aligned.append({"id": row_id, "ground_truth": target, **predictions[row_id]})
    metrics = {
        "count": len(aligned),
        "dataset_count": len(rows),
        "coverage": len(aligned) / len(rows),
        "image_source": "original uncropped product photographs",
    }
    for key in ("dominant_material", "structure", "family"):
        metrics[key] = classification_metrics(
            [row["ground_truth"][key] for row in aligned],
            [row["prediction"][key] for row in aligned],
            labels[key],
        )
    joint_correct = sum(row["ground_truth"] == row["prediction"] for row in aligned)
    metrics["joint_exact"] = {
        "accuracy": joint_correct / len(aligned) if aligned else 0.0,
        "correct": joint_correct,
        "count": len(aligned),
    }
    usage = Counter()
    for row in aligned:
        for key, value in row.get("usage", {}).items():
            if isinstance(value, int):
                usage[key] += value
    metrics["usage"] = dict(usage)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    with (args.output / "scored_predictions.jsonl").open("w") as writer:
        for row in aligned:
            writer.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(metrics, indent=2))


def command_status(args) -> None:
    rows = load_test_rows(args.truth, getattr(args, "images", None))
    completed = load_completed(args.output / "predictions.jsonl")
    failures_path = args.output / "failures.jsonl"
    failures = load_jsonl(failures_path) if failures_path.exists() else []
    print(
        json.dumps(
            {
                "dataset_total": len(rows),
                "complete": len(completed),
                "remaining": len(rows) - len(completed),
                "recorded_failure_attempts": len(failures),
                "output": str(args.output),
            },
            indent=2,
        )
    )


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = subparsers.add_parser("run", help="Run resumable OpenAI inference")
    add_common_arguments(run)
    run.add_argument("--images", type=Path, required=True)
    run.add_argument("--model", default=DEFAULT_MODEL)
    run.add_argument("--detail", choices=("low", "high", "auto", "original"), default="high")
    run.add_argument(
        "--reasoning-effort",
        choices=("default", "none", "minimal", "low", "medium", "high", "xhigh"),
        default="low",
    )
    run.add_argument("--max-output-tokens", type=int, default=128)
    run.add_argument("--workers", type=int, default=8)
    run.add_argument("--limit", type=int)
    run.add_argument("--max-attempts", type=int, default=5)
    run.add_argument("--initial-backoff", type=float, default=1.0)
    run.add_argument("--max-backoff", type=float, default=30.0)
    run.add_argument("--timeout", type=float, default=180.0)
    run.add_argument("--dry-run", action="store_true")
    run.set_defaults(func=command_run)

    score = subparsers.add_parser("score", help="Score all completed predictions")
    add_common_arguments(score)
    score.set_defaults(func=command_score)

    status = subparsers.add_parser("status", help="Report completion status")
    add_common_arguments(status)
    status.set_defaults(func=command_status)

    args = parser.parse_args()
    for name in ("truth", "labels", "images", "output"):
        if hasattr(args, name):
            setattr(args, name, getattr(args, name).resolve())
    args.func(args)


if __name__ == "__main__":
    main()
