#!/usr/bin/env python3
"""Score dominant material / structure / family predictions (accuracy, macro-F1, joint exact).

    python score_attributes.py --truth test.csv --predictions out/predictions*.jsonl --output out/metrics.json

--truth is test.csv (or another split) of I2G-Attributes. Only garments with a prediction are scored.

A prediction that is not valid JSON counts as wrong on all three fields.
Macro-F1 averages over the full closed vocabulary in labels.json.
"""
import argparse
import csv
import json
import re
from pathlib import Path

FIELDS = ("dominant_material", "structure", "family")
MATERIAL_ALIASES = {
    "elastane": "Spandex", "spandex": "Spandex", "viscose": "Viscose Rayon", "rayon": "Viscose Rayon",
    "viscose rayon": "Viscose Rayon", "polyamide": "Nylon", "recycled polyamide": "Recycled Nylon",
}
FAMILY_ALIASES = {
    "rib_knit": "rib", "rib knit": "rib", "interlock": "double knit interlock",
    "interlock knit": "double knit interlock", "waffle_knit": "waffle", "waffle knit": "waffle",
    "dobby": "dobby jacquard", "jacquard": "dobby jacquard",
}
STRUCTURE_ALIASES = dict.fromkeys(("crochet", "lace", "leather", "mesh", "sequin", "tulle"), "others")


def clean(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().rstrip("."))


def parse_prediction(raw) -> dict:
    """Raw model string (or dict) -> canonical labels. Raises on malformed output."""
    if isinstance(raw, str):
        text = raw.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        raw = json.loads(text)
    material, structure, family = (clean(raw[k]) for k in FIELDS)
    return {
        "dominant_material": MATERIAL_ALIASES.get(material.lower(), material.title()),
        "structure": STRUCTURE_ALIASES.get(structure.lower(), structure.lower()),
        "family": FAMILY_ALIASES.get(family.lower(), family.lower()),
    }


def classification_metrics(truth: list, pred: list, labels: list) -> dict:
    per_class = {}
    for label in labels:
        tp = sum(t == label and p == label for t, p in zip(truth, pred))
        fp = sum(t != label and p == label for t, p in zip(truth, pred))
        fn = sum(t == label and p != label for t, p in zip(truth, pred))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {"precision": precision, "recall": recall, "f1": f1, "support": tp + fn}
    return {
        "accuracy": sum(t == p for t, p in zip(truth, pred)) / len(truth),
        "macro_f1": sum(c["f1"] for c in per_class.values()) / len(labels),
        "per_class": per_class,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--truth", type=Path, required=True)
    ap.add_argument("--predictions", type=Path, nargs="+", required=True)
    ap.add_argument("--labels", type=Path, default=Path(__file__).parent / "labels.json")
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()

    def load_jsonl(path):
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

    with args.truth.open(newline="", encoding="utf-8") as f:
        truth_rows = {r["id"]: r for r in csv.DictReader(f)}
    raw_predictions = {}
    for path in args.predictions:
        for r in load_jsonl(path):
            if str(r["id"]) in raw_predictions:
                raise SystemExit(f"duplicate prediction id {r['id']}")
            raw_predictions[str(r["id"])] = r["prediction"]
    if not raw_predictions or set(raw_predictions) - set(truth_rows):
        raise SystemExit(f"{len(set(raw_predictions) - set(truth_rows))} of {len(raw_predictions)} predictions have an id that is not in {args.truth}")
    if set(truth_rows) - set(raw_predictions):
        print(f"no prediction for {len(set(truth_rows) - set(raw_predictions))} of {len(truth_rows)} garments; scoring the others")
    truth_rows = {garment_id: row for garment_id, row in truth_rows.items() if garment_id in raw_predictions}

    truth, predictions, valid_count = [], [], 0
    for garment_id, row in truth_rows.items():
        truth.append({k: row[k] for k in FIELDS})
        try:
            predictions.append(parse_prediction(raw_predictions[garment_id]))
            valid_count += 1
        except (ValueError, KeyError, TypeError, AttributeError, IndexError):
            predictions.append(dict.fromkeys(FIELDS, ""))

    labels = json.loads(args.labels.read_text())
    metrics = {k: classification_metrics([t[k] for t in truth], [p[k] for p in predictions], labels[k]) for k in FIELDS}
    metrics["joint_exact"] = sum(t == p for t, p in zip(truth, predictions)) / len(truth)
    metrics["valid_json_rate"] = valid_count / len(truth)
    metrics["count"] = len(truth)

    print(f"n = {len(truth)}, valid JSON {100 * metrics['valid_json_rate']:.1f}%")
    for k in FIELDS:
        print(f"{k:18s} acc {100 * metrics[k]['accuracy']:6.2f}   macro-F1 {100 * metrics[k]['macro_f1']:6.2f}")
    print(f"{'joint exact':18s} acc {100 * metrics['joint_exact']:6.2f}")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
