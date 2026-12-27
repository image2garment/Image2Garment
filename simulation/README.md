# Simulation evaluation (I2G-Dynamics)

Evaluation code and reported results for the simulation experiments. Run all commands from this folder.

| Result | File |
|---|---|
| Table 3: end-to-end simulation | [`results/table3_end_to_end.csv`](results/table3_end_to_end.csv) |
| Table 4: physics ablation with ground-truth sewing patterns | [`results/table4_physics_ablation.csv`](results/table4_physics_ablation.csv) |
| Section 4.3: garment geometry adaptation | [`results/geometry_ablation.csv`](results/geometry_ablation.csv) |

This folder scores finished simulations. The code that runs the simulator is in [`marvelous_designer/`](marvelous_designer), with its own README and requirements. The garments, fabric files and body mesh are in [I2G-Dynamics](https://huggingface.co/datasets/image2garment/I2G-Dynamics) on Hugging Face (access on request). Simulations, motion data and models are not included.

## Reported averages

**Table 3.** `*` marks methods simulated with the most common fabric material.

| Method | Garments | NMAE ↓ | CD ×10⁴ ↓ | IoU (%) ↑ |
|---|---:|---:|---:|---:|
| AIpparel* | 26 | 0.122 | 90.15 | 19.0 |
| ChatGarment | 40 | 0.051 | 136.64 | 20.0 |
| ChatGarment* | 40 | 0.117 | 140.03 | 19.8 |
| **Image2Garment** | 40 | **0.039** | **46.10** | **23.4** |

**Table 4.** Every method uses the ground-truth sewing pattern; only the fabric parameters differ.

| Method | Garments | NMAE ↓ | CD ×10⁴ ↓ | IoU (%) ↑ |
|---|---:|---:|---:|---:|
| Fixed material | 40 | 0.117 | 29.90 | 31.6 |
| ChatGarment | 40 | 0.051 | 24.05 | 32.9 |
| **Image2Garment** | 40 | **0.039** | **22.19** | **34.1** |

**Section 4.3.** Both models use the same predicted fabric parameters for each garment.

| Method | Mean CD ×10⁴ ↓ | Successfully sewn |
|---|---:|---:|
| Released GarmentParticles | 140.46 | 29/40 |
| **Fine-tuned GarmentParticles** | **44.81** | **40/40** |

### Garment subsets

- **AIpparel\*, 26 garments.** AIpparel produces a garment that can be simulated for 26 of the 40 test images. Its rows, NMAE included, are means over those 26. All other rows of Tables 3 and 4 use all 40 garments.
- **Geometry adaptation, 29 garments.** CD is averaged over the 29 garments that both models sew. This is why the fine-tuned model has 44.81 here and 46.10 in Table 3, where the same simulations are averaged over all 40 garments.

## Installation

The mesh loader runs inside [Blender](https://www.blender.org/download/lts/) 4.5 LTS (scores were computed with 4.5.4), which reads the Alembic files. Install the packages into Blender's own Python:

```bash
# Windows: "<blender>/4.5/python/bin/python.exe"; Linux: <blender>/4.5/python/bin/python3.11
<blender-python> -m ensurepip
<blender-python> -m pip install -r requirements.txt
```

`evaluation.nmae` and the tests do not need Blender. They run in any Python 3.11 environment with the same requirements.

## Inputs

### Simulations

One Alembic file (`.abc`) per garment, method and sequence, holding one triangle mesh in metres:

```text
data/
├── end_to_end/                     # Table 3 and Section 4.3
│   ├── jumping_jack/
│   │   ├── <garment>__ground_truth.abc
│   │   ├── <garment>__image2garment.abc
│   │   ├── <garment>__chatgarment.abc
│   │   ├── <garment>__chatgarment_fixed_material.abc
│   │   ├── <garment>__aipparel_fixed_material.abc      # 26 garments
│   │   └── <garment>__garmentparticles_released.abc    # 29 garments
│   ├── joyful_jump/
│   └── hit_reaction/
└── physics_ablation/               # Table 4
    └── <sequence>/
        ├── <garment>__ground_truth.abc
        ├── <garment>__image2garment.abc
        ├── <garment>__chatgarment.abc
        └── <garment>__fixed_material.abc
```

`ground_truth` is the ground-truth sewing pattern simulated with the ground-truth fabric. Each folder has its own `ground_truth` files because the two experiments were simulated separately, and a simulation should be compared with the reference from its own run.

### Fabric parameters

For NMAE: one CSV with the ground-truth parameters and one per method, with a `garment` column and the 18 parameter columns listed in [`configs/evaluation.yaml`](configs/evaluation.yaml). For a fixed material, the CSV can hold a single row without `garment`.

## Protocol

| Sequence | FPS | Total frames | Evaluated frames |
|---|---:|---:|---|
| Jumping Jack | 24 | 175 | 42–174 |
| Joyful Jump | 30 | 134 | 42–120 |
| Hit Reaction | 30 | 121 | 42–120 |

Frames are numbered from 0, and both ends of the range are evaluated. Earlier frames are not evaluated.

- **Frame rate.** Alembic samples are stored by time. Blender's scene must run at the frame rate of the sequence *before* the file is imported, otherwise frames are read at the wrong times. The loader sets the rate, then checks the rate, the length of the cache and that the last frames are not frozen.
- **Temporal alignment.** Frame *t* of a method is compared with frame *t* of the ground truth. There is no temporal or rigid alignment.
- **Chamfer distance (CD).** 10,000 area-weighted random surface points per mesh and frame. CD = mean squared distance from each point to the nearest point of the other mesh, summed over both directions, ×10⁴.
- **IoU.** Both meshes are voxelized at 1 cm inside their common bounding box; IoU of the occupied surface voxels, in percent.
- **NMAE.** |prediction − ground truth| divided by the range (max − min) of that parameter over the I2G-Mechanics test set, averaged over the 18 parameters and all garments. It depends only on the fabric parameters, so it is the same for every sequence.
- **Aggregation.** CD and IoU are averaged over frames, then over garments. "Average" is the mean of the three sequences. Values are rounded only at the end: three decimals for NMAE, two for CD, one for IoU.

## Reproducing the results

**1. Score the simulations.** Repeat for each folder (`end_to_end`, `physics_ablation`) and sequence (`jumping_jack`, `joyful_jump`, `hit_reaction`):

```bash
blender -b --factory-startup -P evaluation/evaluate.py -- \
    --data data --out scores --folder end_to_end --sequence joyful_jump
```

Finished garments are skipped, so the command can be repeated. To use several processes, start one each with `--shard 0/8`, `--shard 1/8`, and so on. A process needs about 1–2 GB of memory.

**2. Compute NMAE** for each method. `../physics_estimation/garments/reproduce_tables.py` prints the published values from the saved predictions. For your own parameter files:

```bash
python -m evaluation.nmae --predictions image2garment.csv --ground-truth ground_truth.csv
```

For AIpparel\*, add `--garments aipparel_garments.txt`, a list of its 26 garments.

Step 1 saves one JSON file per garment and sequence, with CD in m² and IoU as a fraction. The tables report CD ×10⁴ and IoU in percent, averaged as described under Protocol, using these folders and methods:

| Result | Folder | Methods |
|---|---|---|
| Table 3 | `end_to_end` | `aipparel_fixed_material`, `chatgarment`, `chatgarment_fixed_material`, `image2garment` |
| Table 4 | `physics_ablation` | `fixed_material`, `chatgarment`, `image2garment` |
| Section 4.3 | `end_to_end` | `garmentparticles_released`, `image2garment`, on the common garments |

## Tests

```bash
python -m pytest
blender -b --factory-startup -P tests/check_frame_rate.py
```

## Notes

- Check each simulation for bad initialization or draping before scoring it, for example a garment that is badly placed on the body or has not settled. These problems can produce different results.
- Cloth simulation itself is not deterministic: simulating the same garment again gives slightly different motion and scores.
