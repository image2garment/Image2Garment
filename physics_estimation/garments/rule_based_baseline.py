#!/usr/bin/env python3
"""Rule-based baseline: GPT-6 picks the closest material class for each garment image.

    python rule_based_baseline.py --images images/ --answers answers/ --out rule_based.csv

images/ holds one <garment>.png per garment of I2G-Dynamics (garments.csv). The classes are the
(structure, family, dominant fiber) groups with at least 5 fabrics in the training split. A class stands for
one real fabric, the one closest to the class median, and the prediction is that fabric's 18 parameters.
Needs the Codex CLI, logged in. Answers are cached in answers/, so an interrupted run resumes.
"""
import argparse
import json
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from score_physics import GARMENTS, I2G_MECHANICS, TARGET_PARAMS

CLASS_MEDIAN_PARAMS = [p for p in TARGET_PARAMS if not p.startswith('Buckling')]
MIN_FABRICS = 5
PROMPT = """You are a textile physics expert evaluating a garment render.

The garment in the image was rendered with some fabric. Your job is to:
1. Pick the ONE material class from the list below that most closely matches the
   fabric visible in the image (by appearance, drape, and surface detail).
2. Score FOUR high-level physical descriptors on a 1-10 scale, independently for
   the TARGET fabric in the image AND for the matched reference class.

Material classes:
{classes}

Scoring guide (1 = very low, 10 = very high):
  - rigid_soft           (1 = very rigid/stiff, 10 = very soft/floppy)
  - heavy_light          (1 = very heavy/dense, 10 = very light/airy)
  - wrinkle_smooth       (1 = very wrinkled/textured, 10 = perfectly smooth)
  - perceived_thickness  (1 = paper-thin, 10 = very thick/bulky)

Return STRICT JSON with EXACTLY this schema and no extra text:
{{"closest_class": <int 0..{last}>,
  "scores_target": {{"rigid_soft": <int>, "heavy_light": <int>, "wrinkle_smooth": <int>, "perceived_thickness": <int>}},
  "scores_class":  {{"rigid_soft": <int>, "heavy_light": <int>, "wrinkle_smooth": <int>, "perceived_thickness": <int>}},
  "rationale": "<one sentence>"}}
"""


def material_classes(table=I2G_MECHANICS):
    df = pd.read_csv(table)
    df = df[df['split'] == 'train'].reset_index(drop=True)
    pct_columns = [c for c in df if c.startswith('pct_')]
    df['fiber'] = df[pct_columns].idxmax(axis=1).str.replace('pct_', '', regex=False)
    rows = []
    for (structure, family, fiber), fabrics in df.groupby(['Fabric Structure', 'Fabric Family', 'fiber']):
        if len(fabrics) < MIN_FABRICS:
            continue
        log_params = np.log10(np.clip(fabrics[CLASS_MEDIAN_PARAMS].values.astype(float), 1e-9, None))
        std = log_params.std(axis=0)
        varies = std > 0
        dist = (((log_params[:, varies] - np.median(log_params, axis=0)[varies]) / std[varies]) ** 2).sum(axis=1)
        rows.append(dict(structure=structure, family=family, material=fiber, n=len(fabrics),
                         **fabrics.iloc[int(dist.argmin())][TARGET_PARAMS].astype(float)))
    return pd.DataFrame(rows)


def ask(image, prompt, model, last_class):
    # an empty folder and a neutral name: the model sees the image and nothing else
    with tempfile.TemporaryDirectory() as folder:
        shutil.copy(image, Path(folder) / 'image.png')
        run = subprocess.run(['codex', 'exec', '--skip-git-repo-check', '--model', model, '-i', 'image.png',
                              '-c', 'approval_policy="never"', '-c', 'sandbox_mode="read-only"', prompt],
                             cwd=folder, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=300)
    decoder, text = json.JSONDecoder(), run.stdout
    for start in reversed([i for i, c in enumerate(text) if c == '{']):
        try:
            answer, _ = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            continue
        if 'closest_class' in answer and 0 <= int(answer['closest_class']) <= last_class:
            return answer
    raise RuntimeError(f'no answer for {image.name}: {(text + run.stderr)[-300:]}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--images', type=Path, required=True)
    ap.add_argument('--answers', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--model', default='gpt-6-sol')
    ap.add_argument('--jobs', type=int, default=4)
    args = ap.parse_args()

    classes = material_classes()
    listing = '\n'.join(f'  {i:>2}. {c.material} / {c.structure} / {c.family}  (n={c.n})'
                        for i, c in enumerate(classes.itertuples()))
    prompt = PROMPT.format(classes=listing, last=len(classes) - 1)
    args.answers.mkdir(parents=True, exist_ok=True)
    garments = pd.read_csv(GARMENTS)

    def choose(garment):
        cached = args.answers / f'{garment}.json'
        if not cached.exists():
            cached.write_text(json.dumps(ask(args.images / f'{garment}.png', prompt, args.model, len(classes) - 1), indent=2))
        return int(json.loads(cached.read_text())['closest_class'])

    with ThreadPoolExecutor(args.jobs) as pool:
        chosen = list(pool.map(choose, garments.garment))
    params = classes.loc[chosen, TARGET_PARAMS].reset_index(drop=True)
    pd.concat([garments[['garment']], params], axis=1).to_csv(args.out, index=False)
    print(f'{len(garments)} garments, {len(classes)} classes -> {args.out}')


if __name__ == '__main__':
    main()
