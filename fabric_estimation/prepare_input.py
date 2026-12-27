#!/usr/bin/env python3
"""Turn a folder of garment crops into the input JSON for predict_attributes.py.

    python prepare_input.py --images crops/ --output out/input.json

The file name without its extension becomes the ID. To score the output against I2G-Attributes, name each
image after its garment ID.
"""
import argparse
import json
from pathlib import Path

LABELS_PATH = Path(__file__).parent / "labels.json"

PROMPT_TEMPLATE = """<image>
Classify the visible target garment by its dominant material, construction structure, and fabric family.

Return exactly one compact JSON object with these keys in this order:
{{"dominant_material":"...","structure":"...","family":"..."}}

Dominant material must be one of: {materials}.
Structure must be one of: woven, knit, others.
Fabric family must be one of: {families}.
Do not add reasoning, percentages, markdown, or any other text."""


def build_prompt(labels: dict) -> str:
    return PROMPT_TEMPLATE.format(materials=", ".join(labels["dominant_material"]),
                         families=", ".join(labels["family"]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", type=Path, required=True, help="folder of cropped images")
    ap.add_argument("--labels", type=Path, default=LABELS_PATH)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    prompt = build_prompt(json.loads(args.labels.read_text()))
    image_suffixes = {".jpg", ".jpeg", ".png", ".webp"}
    records = [(p.stem, p.name) for p in sorted(args.images.iterdir()) if p.suffix.lower() in image_suffixes]
    if not records:
        raise SystemExit("no images selected")
    if len({image_id for image_id, _ in records}) != len(records):
        raise SystemExit("duplicate image ids")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(
        [{"id": image_id, "image": file_name, "conversations": [{"from": "human", "value": prompt}]} for image_id, file_name in records],
        indent=2) + "\n")
    print(f"{len(records)} images -> {args.output}")


if __name__ == "__main__":
    main()
