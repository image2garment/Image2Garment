"""Input ablation: drop one feature group, refit on the train split, score on the test split.

    python ablation.py [--data data/i2g_mechanics.csv] [--model tabpfn|rf] [--out ablation.csv]

Two further rows replace the fiber percentages with 100% of the dominant fiber, which is all the image
model predicts: 'dominant-query' for the test fabrics only (as at deployment), 'dominant-both' for the
training fabrics as well.
"""
import argparse

import numpy as np
import pandas as pd

from common import I2G_MECHANICS_CSV, PCT_COLS, encode_features, load_splits, score, target_matrix
from models import MODELS

ABLATIONS = {'none': {}, 'structure': {'structure': False}, 'family': {'family': False},
             'composition': {'composition': False}}


def dominant_only(df):
    pct = df[PCT_COLS].values.astype(float)
    onehot = np.zeros_like(pct)
    rows = np.where(pct.sum(1) > 0)[0]
    onehot[rows, pct[rows].argmax(1)] = 100.0
    out = df.copy()
    out[PCT_COLS] = onehot
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', default=I2G_MECHANICS_CSV)
    ap.add_argument('--model', default='tabpfn', choices=MODELS)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--out', help='summary CSV')
    args = ap.parse_args()

    splits = load_splits(args.data)
    train, val, test = splits['train'], splits['val'], splits['test']
    y_train, y_val, y_test = (target_matrix(f) for f in (train, val, test))
    runs = [(name, train, val, test, encode_options) for name, encode_options in ABLATIONS.items()]
    runs += [('dominant-query', train, val, dominant_only(test), {}),
             ('dominant-both', dominant_only(train), dominant_only(val), dominant_only(test), {})]
    rows = []
    print(f"{'removed':15s} {'#F':>3s} {'NMAE':>7s} {'delta':>7s} {'Spearman':>9s}")
    for name, run_train, run_val, run_test, encode_options in runs:
        X_train, X_val, X_test = encode_features(run_train, [run_val, run_test], **encode_options)
        nmae, spearman, _ = score(y_test, MODELS[args.model](X_train, y_train, X_val, y_val, X_test, device=args.device))
        baseline_nmae = rows[0]['nmae'] if rows else nmae
        rows.append(dict(removed=name, features=X_train.shape[1], nmae=nmae, delta_pct=100 * (nmae / baseline_nmae - 1),
                         spearman=spearman))
        print(f"{name:15s} {X_train.shape[1]:3d} {nmae:7.4f} {rows[-1]['delta_pct']:+6.1f}% {spearman:9.4f}", flush=True)
    if args.out:
        pd.DataFrame(rows).to_csv(args.out, index=False)


if __name__ == '__main__':
    main()
