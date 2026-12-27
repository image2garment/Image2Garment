"""Physics-regression comparison: NMAE and Spearman averaged over the 18 targets.

    python evaluate.py                       # shipped TabPFN and RF weights
    python evaluate.py --fit tabpfn rf mlp svr   # refit on the train split
"""
import argparse

import joblib

from common import I2G_MECHANICS_CSV, WEIGHTS_DIR, encode_features, load_splits, score, target_matrix
from models import MODELS


def predict_shipped(name, test, device):
    if name == 'tabpfn':
        model = joblib.load(WEIGHTS_DIR / 'tabpfn_mechanics.pkl')
        model.device = device
        return model.predict_dataframe(test)
    model = joblib.load(WEIGHTS_DIR / 'random_forest_mechanics.pkl')
    frame_reader = joblib.load(WEIGHTS_DIR / 'tabpfn_mechanics.pkl')     # reuse the frame reader with the RF's own encoders
    frame_reader.structure_encoder, frame_reader.family_encoder = model.structure_encoder, model.family_encoder
    X = model.feature_scaler.transform(frame_reader._extract_features_from_frame(test))
    return model.target_scaler.inverse_transform(model.model.predict(X))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', default=I2G_MECHANICS_CSV)
    ap.add_argument('--fit', nargs='+', choices=MODELS, help='refit these instead of loading weights')
    ap.add_argument('--device', default='auto')
    ap.add_argument('--out', help='per-target CSV')
    args = ap.parse_args()

    splits = load_splits(args.data)
    y_test = target_matrix(splits['test'])
    per_target_frames = []
    for name in args.fit or ['tabpfn', 'rf']:
        if args.fit:
            X_train, X_val, X_test = encode_features(splits['train'], [splits['val'], splits['test']])
            pred = MODELS[name](X_train, target_matrix(splits['train']), X_val, target_matrix(splits['val']), X_test, device=args.device)
        else:
            pred = predict_shipped(name, splits['test'], args.device)
        nmae, spearman, per_target = score(y_test, pred)
        print(f'{name:8s} NMAE {nmae:.4f}   Spearman {spearman:.4f}', flush=True)
        per_target_frames.append(per_target.assign(model=name))
    if args.out:
        import pandas as pd
        pd.concat(per_target_frames).to_csv(args.out, index=False)


if __name__ == '__main__':
    main()
