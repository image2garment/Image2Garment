#!/usr/bin/env python3
"""Fabric attributes -> 18 simulator parameters.

    python predict_physics.py --input predictions.jsonl --output physics.csv

--input is the JSONL from fabric_estimation/predict_attributes.py, or a CSV with the columns
pred_material, pred_structure, pred_family. Other CSV columns are carried through.
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'physics_estimation' / 'src'), str(ROOT / 'physics_estimation'),
                str(ROOT / 'fabric_estimation'), str(Path(__file__).resolve().parent / 'vocab_bridge')]
import attributes_to_mechanics as vocab  # noqa: E402
from score_attributes import parse_prediction  # noqa: E402

# VLM label -> bridge key, where the two differ
MATERIAL_ALIASES = {'Viscose Rayon': 'Viscose'}
FAMILY_ALIASES = {'dobby jacquard': 'jacquard', 'rib': 'rib_knit', 'waffle': 'waffle_knit',
                  'double knit interlock': 'interlock'}


def read_input(path):
    if path.suffix != '.jsonl':
        return pd.read_csv(path)
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            record = json.loads(line)
            labels = parse_prediction(record['prediction'])
            rows.append({'id': record['id'], 'pred_material': labels['dominant_material'],
                         'pred_structure': labels['structure'], 'pred_family': labels['family']})
    return pd.DataFrame(rows)


def predict(df, model, leather_policy='pu100'):
    """The predicted dominant fibre enters the composition vector at 100%."""
    known = {str(f) for f in model.family_encoder.categories_[0]}
    model_inputs = {}
    for i, (material, structure, family) in enumerate(zip(df.pred_material, df.pred_structure, df.pred_family)):
        meta, report = vocab.convert_row(structure=structure, family=FAMILY_ALIASES.get(family, family),
                                         materials={MATERIAL_ALIASES.get(material, material): 100.0},
                                         known=known, leather_policy=leather_policy)
        if meta is None:
            raise ValueError(f"row {i} ({material}/{structure}/{family}): {report['dropped']}")
        model_inputs[i] = {'metadata': meta}
    ids = list(model_inputs)
    out = pd.DataFrame(model.predict(model_inputs, ids))
    return pd.concat([df.drop(columns=[c for c in out if c in df]).reset_index(drop=True), out], axis=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--input', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--model', type=Path, default=ROOT / 'physics_estimation/weights/tabpfn_mechanics.pkl')
    ap.add_argument('--leather-policy', choices=['keep', 'pu100'], default='pu100')
    ap.add_argument('--device', default='auto', help='TabPFN device: auto | cpu | cuda')
    args = ap.parse_args()

    model = joblib.load(args.model)
    model.device = args.device          # ignored by the random forest
    problems = vocab.validate_against_model(model)
    if problems:
        raise SystemExit('vocabulary bridge does not match this model:\n  ' + '\n  '.join(problems))
    out = predict(read_input(args.input), model, args.leather_policy)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    print(f'{len(out)} rows -> {args.output}')


if __name__ == '__main__':
    main()
