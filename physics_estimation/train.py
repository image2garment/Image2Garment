"""Fit a predictor on the train split and save it for predict_physics.py.

    python train.py --model tabpfn --out weights/my_tabpfn.pkl

TabPFN is in-context: "training" stores the train split, and the saved file contains it.
"""
import argparse

import joblib

from common import I2G_MECHANICS_CSV, PCT_COLS, STRUCTURE_COL, FAMILY_COL, TARGET_PARAMS, load_splits
from models import RF_PARAMS


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', default=I2G_MECHANICS_CSV)
    ap.add_argument('--model', default='tabpfn', choices=['tabpfn', 'rf'])
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='auto')
    args = ap.parse_args()

    train = load_splits(args.data)['train']
    if args.model == 'tabpfn':
        from tabpfn_mechanics.tabpfn_predictor import TabPFNPhysicsPredictor
        model = TabPFNPhysicsPredictor(device=args.device).fit_dataframe(train)
    else:
        from step3_physics_predictor import PhysicsParameterPredictor
        structured_data = {i: {'metadata': {'compositions': r[PCT_COLS].tolist(), 'structure': r[STRUCTURE_COL],
                                            'family': r[FAMILY_COL], 'weight': 0.0, 'thickness': 0.0},
                               'physics_params': r[TARGET_PARAMS].to_dict()} for i, r in train.iterrows()}
        rf_params = {k: v for k, v in RF_PARAMS.items() if k != 'random_state'}
        model = PhysicsParameterPredictor(target_params=list(TARGET_PARAMS), random_state=42, **rf_params)
        model.fit(structured_data, list(structured_data))
    joblib.dump(model, args.out)
    print('saved', args.out)


if __name__ == '__main__':
    main()
