#!/usr/bin/env python3
"""Zero-shot FashionCLIP baseline: image embedding against prompt-ensembled text embeddings.

    python run_fashionclip_baseline.py --images images/ --output out/fashionclip.jsonl

Name each image after its garment ID and score the output with score_attributes.py.
"""
import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

LABELS_PATH = Path(__file__).resolve().parents[1] / "labels.json"
MATERIAL_TEMPLATES = ["a photo of a {} garment", "a garment made of {}", "clothing made of {} fabric",
                      "a close-up photo of {} fabric", "{} clothing"]
FAMILY_TEMPLATES = ["a photo of a {} garment", "a garment made of {} fabric", "a close-up photo of {} fabric",
                    "clothing made of {}", "{} fabric"]
# "others" is a catch-all, so it is described by its members
STRUCTURE_PROMPTS = {
    "woven": ["a photo of a woven fabric garment", "clothing made of woven fabric", "a garment made of woven cloth"],
    "knit": ["a photo of a knitted fabric garment", "clothing made of knit fabric", "a garment made of knitted jersey"],
    "others": ["a photo of a leather garment", "a photo of a mesh garment", "a photo of a lace garment",
               "a photo of a tulle garment", "a photo of a sequin garment", "a photo of a crochet garment"],
}


def label_prompts(field, label):
    if field == "structure":
        return STRUCTURE_PROMPTS[label]
    if field == "dominant_material":
        return [t.format(label.lower()) for t in MATERIAL_TEMPLATES]
    return [t.format(label.replace("_", " ")) for t in FAMILY_TEMPLATES]


def normalized(features):
    features = getattr(features, "pooler_output", features)     # transformers 5 returns an output object
    return torch.nn.functional.normalize(features, dim=-1)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--model", default="patrickjohncyh/fashion-clip")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch-size", type=int, default=128)
    args = ap.parse_args()

    labels = json.loads(LABELS_PATH.read_text())
    image_paths = [p for p in sorted(args.images.iterdir()) if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]
    model = CLIPModel.from_pretrained(args.model).to(args.device).eval()
    processor = CLIPProcessor.from_pretrained(args.model)

    text_embeddings = {}
    for field, names in labels.items():
        class_embeddings = []
        for name in names:
            tokens = processor(text=label_prompts(field, name), return_tensors="pt", padding=True).to(args.device)
            class_embeddings.append(normalized(model.get_text_features(**tokens)).mean(0))
        text_embeddings[field] = torch.nn.functional.normalize(torch.stack(class_embeddings), dim=-1)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as out:
        for start in range(0, len(image_paths), args.batch_size):
            batch = image_paths[start:start + args.batch_size]
            images = [Image.open(p).convert("RGB") for p in batch]
            pixels = processor(images=images, return_tensors="pt")["pixel_values"].to(args.device)
            image_embeddings = normalized(model.get_image_features(pixel_values=pixels))
            best_index = {field: (image_embeddings @ text_embeddings[field].T).argmax(1).tolist() for field in labels}
            for i, p in enumerate(batch):
                out.write(json.dumps({"id": p.stem, "prediction": {f: labels[f][best_index[f][i]] for f in labels}}) + "\n")
    print(f"{len(image_paths)} images -> {args.output}")


if __name__ == "__main__":
    main()
