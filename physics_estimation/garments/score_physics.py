#!/usr/bin/env python3
"""Physics NMAE over the 18 parameters on the I2G-Dynamics garments, for predictions and the most common material.

    python score_physics.py --predictions physics.csv

The predictions need a `garment` (or `id`) column with the I2G-Dynamics garment names and the 18 parameters. The error
of a parameter is |pred - gt| divided by that parameter's range on the 571 I2G-Mechanics test fabrics, the same
normalization as the regression tables. It is averaged over the 18 parameters, then over garments.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tabpfn_mechanics.feature_spec import TARGET_PARAMS  # noqa: E402

assert len(TARGET_PARAMS) == 18
DATA = Path(__file__).resolve().parent.parent / 'data'
I2G_MECHANICS = DATA / 'i2g_mechanics.csv'
I2G_DYNAMICS = DATA / 'i2g_dynamics'
GARMENTS = I2G_DYNAMICS / 'garments.csv'
MOST_COMMON_ITEM_ID = '18b3b8d15cbda18da6a1627495ce1b48'    # itemId in I2G-Mechanics


def test_ranges(table=I2G_MECHANICS):
    fabrics = pd.read_csv(table)
    test = fabrics.loc[fabrics['split'] == 'test', TARGET_PARAMS].astype(float)
    return test.max() - test.min()


def most_common_material(table=I2G_MECHANICS):
    """A canvas fabric listed at 18.0 mm. For a fairer comparison, 0.5 mm is used, as in the simulations."""
    fabrics = pd.read_csv(table)
    row = fabrics.loc[fabrics['itemId'] == MOST_COMMON_ITEM_ID, TARGET_PARAMS].iloc[0].astype(float)
    row['Thickness_mm'] = 0.5
    return row


def ground_truth(table=GARMENTS):
    return pd.read_csv(table).set_index('garment')[TARGET_PARAMS]


def nmae(pred, gt, ranges):
    return sum(abs(pred[p] - gt[p]) / ranges[p] for p in TARGET_PARAMS) / len(TARGET_PARAMS)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--predictions', type=Path, required=True)
    ap.add_argument('--ground-truth', type=Path, default=GARMENTS, help='garments.csv of I2G-Dynamics')
    ap.add_argument('--out', type=Path, help='per-garment CSV')
    args = ap.parse_args()

    gt, most_common, ranges = ground_truth(args.ground_truth), most_common_material(), test_ranges()
    pred = pd.read_csv(args.predictions).rename(columns={'id': 'garment'})
    pred['nmae'] = [nmae(r, gt.loc[r.garment], ranges) for _, r in pred.iterrows()]
    pred['nmae_most_common'] = [nmae(most_common, gt.loc[g], ranges) for g in pred.garment]
    print(f"n = {len(pred)}   predictions {pred['nmae'].mean():.4f}   "
          f"most common material {pred['nmae_most_common'].mean():.4f}")
    if args.out:
        pred.to_csv(args.out, index=False)


if __name__ == '__main__':
    main()
