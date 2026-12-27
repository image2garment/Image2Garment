"""Shared loading, encoding and scoring for the fabric-attribute -> physics regressors.

Input table: one row per fabric with the 33 pct_* columns, 'Fabric Structure', 'Fabric Family',
the 18 targets (see tabpfn_mechanics/feature_spec.py), 'itemId' and a 'split' column (train/val/test).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE / 'src'):          # the pickles import their classes from these two folders
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from tabpfn_mechanics.feature_spec import (FAMILY_COL, ID_COL, PCT_COLS, STRUCTURE_COL,  # noqa: E402
                                           TARGET_PARAMS, evaluate_preds)

WEIGHTS_DIR = HERE / 'weights'
I2G_MECHANICS_CSV = HERE / 'data/i2g_mechanics.csv'    # I2G-Mechanics: 1,361 fabrics, 669 train / 121 val / 571 test


def load_splits(csv):
    df = pd.read_csv(csv).drop_duplicates(subset=ID_COL)
    splits = {s: df[df['split'] == s].reset_index(drop=True) for s in ('train', 'val', 'test')}
    print('  '.join(f'{k}={len(v)}' for k, v in splits.items()))
    return splits


def target_matrix(df):
    return df[TARGET_PARAMS].values.astype(float)


def encode_features(train, others, composition=True, structure=True, family=True):
    """Feature matrices for train and each frame in `others`. Unseen categories encode to -1."""
    frames, blocks = [train, *others], []
    if composition:
        blocks.append([f[PCT_COLS].values.astype(float) for f in frames])
    if structure:
        classes = LabelEncoder().fit(train[STRUCTURE_COL].astype(str)).classes_
        structure_codes = {c: i for i, c in enumerate(classes)}
        blocks.append([np.array([[structure_codes.get(s, -1)] for s in f[STRUCTURE_COL].astype(str)]) for f in frames])
    if family:
        family_encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1, dtype=np.int64)
        family_encoder.fit(train[[FAMILY_COL]].astype(str).values)
        blocks.append([family_encoder.transform(f[[FAMILY_COL]].astype(str).values) for f in frames])
    return [np.hstack(parts).astype(float) for parts in zip(*blocks)]


def score(y_true, y_pred):
    """(mean NMAE, mean Spearman, per-target frame). NMAE = MAE / range of the target on this split."""
    per_target = pd.DataFrame(evaluate_preds(y_true, y_pred, 'test'))
    return per_target['nmae'].mean(), per_target['spearman'].mean(), per_target
