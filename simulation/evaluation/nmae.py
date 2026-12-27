"""Range-normalized mean absolute error over the 18 fabric parameters.

    python -m evaluation.nmae --predictions predictions.csv --ground-truth ground_truth.csv

Both CSV files have one row per garment, a `garment` column and the 18 parameter columns
listed in configs/evaluation.yaml. --predictions may instead hold a single row without a
`garment` column: that fabric is then used for every garment (fixed material).
"""
import argparse

import numpy as np
import pandas as pd

from evaluation.config import DEFAULT_CONFIG, load_config


def nmae(predictions: np.ndarray, ground_truth: np.ndarray, ranges: np.ndarray) -> float:
    """mean over garments and parameters of |prediction - ground truth| / range."""
    predictions, ground_truth, ranges = (np.asarray(x, float) for x in (predictions, ground_truth, ranges))
    if ground_truth.ndim != 2 or predictions.shape != ground_truth.shape or ranges.shape != ground_truth.shape[1:]:
        raise ValueError("expected (garments, parameters) arrays and one range per parameter")
    if not (ranges > 0).all():
        raise ValueError("ranges must be positive")
    return float((np.abs(predictions - ground_truth) / ranges).mean())


def ranges_from_table(fabrics: pd.DataFrame, parameters) -> np.ndarray:
    """max - min of each parameter over the I2G-Mechanics test set."""
    values = fabrics[list(parameters)].astype(float).to_numpy()
    return values.max(axis=0) - values.min(axis=0)


def nmae_from_csv(predictions_csv, ground_truth_csv, config, garments=None) -> float:
    parameters = list(config["metrics"]["nmae"]["ranges"])
    ranges = np.array([config["metrics"]["nmae"]["ranges"][p] for p in parameters], float)
    truth = pd.read_csv(ground_truth_csv).set_index("garment")
    if garments is not None:
        truth = truth.loc[list(garments)]
    predictions = pd.read_csv(predictions_csv)
    if "garment" in predictions:
        predictions = predictions.set_index("garment").loc[truth.index, parameters].to_numpy()
    elif len(predictions) == 1:
        predictions = np.repeat(predictions[parameters].to_numpy(), len(truth), axis=0)
    else:
        raise ValueError("predictions need a `garment` column or exactly one row")
    return nmae(predictions, truth[parameters].to_numpy(), ranges)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--ground-truth", required=True)
    parser.add_argument("--garments", help="text file with one garment per line; default: all in --ground-truth")
    args = parser.parse_args()
    garments = open(args.garments, encoding="utf-8").read().split() if args.garments else None
    print(f"NMAE = {nmae_from_csv(args.predictions, args.ground_truth, load_config(args.config), garments):.3f}")


if __name__ == "__main__":
    main()
