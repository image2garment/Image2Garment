#!/usr/bin/env python3
"""Reproduce the physics NMAE of the garment tables (Tables 3 and 4).

    python reproduce_tables.py

Runs the TabPFN model on the predicted attributes of the 40 I2G-Dynamics garments and scores it, the rule-based
baseline and the most common material against the ground-truth fabrics, with the NMAE of score_physics.py.
ChatGarment* and AIpparel* use the most common material; AIpparel* covers 26 garments.

Files from I2G-Dynamics on Hugging Face, in physics_estimation/data/i2g_dynamics/:

    garments.csv                              the 18 ground-truth parameters per garment
    paper_results/predicted_attributes.csv    attributes predicted from the images; garments AIpparel can drape
    paper_results/rule_based_gpt6.csv         parameters chosen by the GPT-6 rule-based baseline
"""
import argparse
from pathlib import Path

import joblib
import pandas as pd

from predict_physics import ROOT, predict
from score_physics import I2G_DYNAMICS, ground_truth, most_common_material, nmae, test_ranges

PAPER_RESULTS = I2G_DYNAMICS / 'paper_results'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--device', default='auto', help='TabPFN device: auto | cpu | cuda')
    ap.add_argument('--out', type=Path, help='write our 18 predicted parameters per garment')
    args = ap.parse_args()

    garments = pd.read_csv(PAPER_RESULTS / 'predicted_attributes.csv')
    truth = ground_truth()
    model = joblib.load(ROOT / 'physics_estimation/weights/tabpfn_mechanics.pkl')
    model.device = args.device
    ours = predict(garments, model)
    if args.out:
        ours.to_csv(args.out, index=False)

    rule_based = pd.read_csv(PAPER_RESULTS / 'rule_based_gpt6.csv')
    most_common = garments.merge(most_common_material().to_frame().T, how='cross')
    aipparel_garments = set(garments.garment[garments.aipparel])     # the garments AIpparel could drape
    methods = [('Image2Garment (ours)', ours), ('Rule-based, GPT-6 / ChatGarment', rule_based),
               ('Most common material / ChatGarment*', most_common)]
    rows = methods + [('AIpparel*', most_common[most_common.aipparel])]
    rows += [(f'  {name}', pred[pred.garment.isin(aipparel_garments)]) for name, pred in methods]
    ranges = test_ranges()
    print(f"{'':36s} {'garments':>8s} {'NMAE':>8s}")
    for name, pred in rows:
        errors = [nmae(r, truth.loc[r.garment], ranges) for _, r in pred.iterrows()]
        print(f'{name:36s} {len(pred):8d} {sum(errors) / len(errors):8.4f}')


if __name__ == '__main__':
    main()
