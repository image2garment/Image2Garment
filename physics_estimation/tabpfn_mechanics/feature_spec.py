"""
Shared feature/target spec for the TabPFN I2G-Mechanics module.

The column lists here are the same ones step3_physics_predictor.PhysicsParameterPredictor
uses, kept in the same order so a TabPFN predictor and the RF predictor consume an
identical feature matrix:

    [33 composition percentages] + [structure] + [family]

COMPOSITION_NAMES is the step3 naming (what a structured_data metadata['compositions']
vector is indexed by); PCT_COLS is the CSV naming of the same 33 features in the same
order. assert_alignment() checks that claim rather than trusting it.
"""

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error

TARGET_PARAMS = sorted([
    'Bending_Bias_Left_Stiffness_gmm2s2',
    'Bending_Bias_Right_Stiffness_gmm2s2',
    'Bending_Warp_Stiffness_gmm2s2',
    'Bending_Weft_Stiffness_gmm2s2',
    'Buckling_Ratio_Bias_Left',
    'Buckling_Ratio_Bias_Right',
    'Buckling_Ratio_Warp',
    'Buckling_Ratio_Weft',
    'Buckling_Stiffness_Bias_Left',
    'Buckling_Stiffness_Bias_Right',
    'Buckling_Stiffness_Warp',
    'Buckling_Stiffness_Weft',
    'Shear_Left_Stiffness_gs2',
    'Shear_Right_Stiffness_gs2',
    'Stretch_Warp_Stiffness_gs2',
    'Stretch_Weft_Stiffness_gs2',
    'Thickness_mm',
    'Weight_gsm',
])

# CSV column names for the 33 composition features.
PCT_COLS = [
    'pct_Acrylic', 'pct_Alpaca', 'pct_Angora', 'pct_Cashmere', 'pct_Cotton',
    'pct_Cupro', 'pct_Hemp', 'pct_Jute', 'pct_Linen', 'pct_Lyocell',
    'pct_Metallic', 'pct_Modal', 'pct_Nylon', 'pct_Organic_Cotton',
    'pct_PE_(Polyethylene)', 'pct_PP_(Polypropylene)', 'pct_PU_(Polyurethane)',
    'pct_PVC_(Polyvinyl_chloride)', 'pct_Polyester', 'pct_Raccoon',
    'pct_Recycled_Nylon', 'pct_Recycled_Polyester', 'pct_Silk', 'pct_Spandex',
    'pct_Supima_Cotton', 'pct_TENCEL™', 'pct_TPE(Thermoplastic_Elastomer)',
    'pct_TPU_(Thermoplastic_Poly_Urethane)', 'pct_Triacetate',
    'pct_Viscose_Rayon', 'pct_Viscose_from_Bamboo', 'pct_Wool',
    'pct_vinyl_acetate_copolymer)',
]

# step3 / vocab_bridge naming for the same 33 features, same order.
COMPOSITION_NAMES = [
    'Acrylic', 'Alpaca', 'Angora', 'Cashmere', 'Cotton',
    'Cupro', 'Hemp', 'Jute', 'Linen', 'Lyocell',
    'Metallic', 'Modal', 'Nylon', 'Organic_Cotton',
    'PE', 'PP', 'PU', 'PVC', 'Polyester', 'Raccoon',
    'Recycled_Nylon', 'Recycled_Polyester', 'Silk', 'Spandex',
    'Supima_Cotton', 'TENCEL', 'TPE', 'TPU', 'Triacetate',
    'Viscose_Rayon', 'Viscose_from_Bamboo', 'Wool',
    'vinyl_acetate_copolymer',
]

FEATURE_NAMES = COMPOSITION_NAMES + ['structure', 'family']

STRUCTURE_COL = 'Fabric Structure'
FAMILY_COL = 'Fabric Family'
ID_COL = 'itemId'


def assert_alignment():
    """PCT_COLS and COMPOSITION_NAMES must describe the same 33 features in the same order."""
    if len(PCT_COLS) != len(COMPOSITION_NAMES):
        raise AssertionError(
            f'{len(PCT_COLS)} pct columns vs {len(COMPOSITION_NAMES)} composition names'
        )
    for pct, name in zip(PCT_COLS, COMPOSITION_NAMES):
        stem = pct[len('pct_'):].split('(')[0].split('™')[0].strip().rstrip(')')
        if not stem.lower().startswith(name.split('_')[0].lower()):
            raise AssertionError(f'column order mismatch: {pct!r} vs {name!r}')


assert_alignment()


def calculate_metrics(y_true, y_pred, param_name):
    """MAE / range-normalised MAE / RMSE / Spearman for one parameter."""
    mae = mean_absolute_error(y_true, y_pred)
    value_range = np.max(y_true) - np.min(y_true)
    nmae = mae / value_range if value_range > 0 else 0.0
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    if np.std(y_true) == 0 or np.std(y_pred) == 0:
        spearman = float('nan')
    else:
        spearman, _ = spearmanr(y_true, y_pred)
    return {'parameter': param_name, 'mae': mae, 'nmae': nmae, 'rmse': rmse,
            'spearman': spearman}


def evaluate_preds(y_true, y_pred, split_name, target_params=None):
    """Per-parameter metrics for one split, as a list of records."""
    target_params = TARGET_PARAMS if target_params is None else target_params
    results = []
    for i, param in enumerate(target_params):
        metrics = calculate_metrics(y_true[:, i], y_pred[:, i], param)
        metrics['split'] = split_name
        results.append(metrics)
    return results
