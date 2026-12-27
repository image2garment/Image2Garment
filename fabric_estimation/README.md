# Fabric estimation (I2G-Attributes)

A fine-tuned Qwen3.5-9B processes a garment crop and predicts its dominant material (11 classes), structure (3) and
fabric family (40).

```
prepare_input.py            image folder -> model input
predict_attributes.py       Qwen3.5-9B (+ LoRA adapter) inference, resumable and shardable
score_attributes.py         accuracy, macro-F1, joint exact match
labels.json                 label vocabulary
baselines/                  FashionCLIP (zero-shot) and GPT-5.4 Mini
```

Run the commands from the repository root.

## Results on the 236 test images (Table 1)

| Accuracy (macro-F1), % | Input | Material | Structure | Family | Joint exact |
|---|---|---:|---:|---:|---:|
| FashionCLIP | Full | 23.30 (21.50) | 63.10 (61.40) | 28.80 (25.20) | 5.10 |
| Base Qwen3.5-9B | Full | 39.83 (24.46) | 77.54 (75.92) | 37.29 (32.50) | 15.68 |
| Base Qwen3.5-9B | Crop | 37.71 (23.23) | 76.27 (74.56) | 34.32 (30.17) | 16.10 |
| GPT-5.4 Mini | Full | 50.85 (37.02) | 77.54 (76.82) | 51.27 (44.19) | 26.69 |
| **Image2Garment** (Qwen3.5-9B) | Crop | **54.24 (44.70)** | **83.90 (83.21)** | **62.71 (54.76)** | **39.83** |

## Run the model

```bash
hf download image2garment/I2G-Attributes-Qwen3.5-9B --local-dir ckpt/i2g_attributes
python fabric_estimation/prepare_input.py --images crops/ --output out/input.json
python fabric_estimation/predict_attributes.py --adapter ckpt/i2g_attributes \
    --data out/input.json --image-folder crops/ --output out/predictions.jsonl
```

Running `predict_attributes.py` with Qwen3.5-9B takes about 20 GB of GPU memory. Omit `--adapter` for the base model. To
use several GPUs, run one process per GPU with `--num-shards N --shard-index i` and a separate `--output`, and score all
output files together.

## Score predictions

The fabric attribute labels are in [I2G-Attributes](https://huggingface.co/datasets/image2garment/I2G-Attributes). The
dataset is a set of CSV files and does not include images. Name each image after its garment ID (`<id>.jpg`), so that
predictions and labels can be matched.

```bash
hf download image2garment/I2G-Attributes --repo-type dataset --local-dir data/i2g_attributes
python fabric_estimation/score_attributes.py --truth data/i2g_attributes/test.csv --predictions out/predictions.jsonl
```

Garments without a prediction are skipped and counted in the output.

## Baselines

```bash
python fabric_estimation/baselines/run_fashionclip_baseline.py --images images/ --output out/fashionclip.jsonl
python fabric_estimation/baselines/run_gpt_baseline.py run --truth data/i2g_attributes/test.csv \
    --images images/ --output out/gpt        # needs OPENAI_API_KEY
```
