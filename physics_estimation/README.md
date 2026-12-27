# Physics estimation (I2G-Mechanics)

TabPFN-2.5 maps fiber composition, structure and fabric family to 18 simulator parameters: bending, shear, stretch,
buckling, thickness and weight.

```
evaluate.py                 TabPFN, random forest, MLP and SVR comparison
ablation.py                 input ablation
train.py                    fit and save a predictor
data/                       I2G-Mechanics and I2G-Dynamics files (download)
weights/                    tabpfn_mechanics.pkl (download, or build with train.py), random_forest_mechanics.pkl (build)
garments/                   physics of the I2G-Dynamics garments
  reproduce_tables.py       NMAE of Tables 3 and 4
  predict_physics.py        attribute labels -> 18 parameters
  score_physics.py          18-parameter NMAE, ours against the baseline
  rule_based_baseline.py    GPT-6 rule-based baseline (needs the Codex CLI and the garment images)
  vocab_bridge/             attribute labels -> physics-model vocabulary
```

## Data and weights

The commands below need I2G-Mechanics (669 training, 121 validation and 571 test fabrics), the I2G-Dynamics tables and
the two saved models. From the repository root:

```bash
hf download image2garment/I2G-Mechanics i2g_mechanics.csv --repo-type dataset --local-dir physics_estimation/data
hf download image2garment/I2G-Dynamics --repo-type dataset --include garments.csv --include "paper_results/*" \
    --local-dir physics_estimation/data/i2g_dynamics
hf download image2garment/I2G-Mechanics-TabPFN tabpfn_mechanics.pkl --local-dir physics_estimation/weights
python physics_estimation/train.py --model rf --out physics_estimation/weights/random_forest_mechanics.pkl
```

To build the TabPFN model yourself, run `train.py` with `--model tabpfn --out physics_estimation/weights/tabpfn_mechanics.pkl`.
The weights contain or derive from I2G-Mechanics, so please do not redistribute them.

## Regression on I2G-Mechanics (Tables 5 and 6)

```bash
cd physics_estimation
python evaluate.py                           # saved weights
python evaluate.py --fit tabpfn rf mlp svr   # refit on the training split
python ablation.py
python train.py --model tabpfn --out weights/new.pkl
```

On the 571 test fabrics, refit on the 669 training fabrics (Table 6):

| | NMAE | Spearman |
|---|---:|---:|
| TabPFN-2.5 | 0.042 | 0.601 |
| Random forest | 0.047 | 0.574 |
| MLP | 0.056 | 0.561 |
| SVR | 0.070 | 0.521 |

Input ablation (Table 5):

| TabPFN without | NMAE | Spearman |
|---|---:|---:|
| nothing | 0.042 | 0.601 |
| structure | 0.048 | 0.604 |
| family | 0.043 | 0.576 |
| composition | 0.044 | 0.551 |

NMAE is the mean absolute error divided by the parameter's range on the test split, averaged over the 18 parameters.
`--data` takes another table with the same columns.

## Garment NMAE (Tables 3 and 4)

```bash
python physics_estimation/garments/reproduce_tables.py
```

| | 40 garments | 26 garments AIpparel can drape |
|---|---:|---:|
| Image2Garment | 0.039 | 0.040 |
| Rule-based, GPT-6 (ChatGarment) | 0.051 | 0.058 |
| Most common material (ChatGarment*, AIpparel*) | 0.117 | 0.122 |

This runs the saved TabPFN model on the predicted attributes of the garments and uses the parameter ranges above.
The rule-based row is scored from saved GPT-6 choices; `rule_based_baseline.py` makes new ones, which vary between runs.

## Notes

- The most common material is one I2G-Mechanics canvas fabric, listed with a thickness of 18.0 mm. To make the comparison
  fairer, the baseline uses 0.5 mm, as in our simulations. All other values are unchanged.
