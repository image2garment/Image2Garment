# Cloth simulation in Marvelous Designer

Simulates garments on a moving avatar in Marvelous Designer (MD) and exports them as Alembic files for the
[evaluation](../README.md). This is the code behind the I2G-Dynamics simulations (Tables 3 and 4, Section 4.3), cleaned
up for release. The garments, fabric files, body mesh and the steps to recreate the motions are in
[I2G-Dynamics](https://huggingface.co/datasets/image2garment/I2G-Dynamics) on Hugging Face (access on
request).

```
build_fabrics.py     CSV with the 18 fabric parameters -> MD fabric files (.jfab)
simulate.py          runs a job file: starts every step in MD, waits for it, resumes stopped jobs
md_simulate.py       runs inside MD: import, fabric, settling, recording, export
gui/                 the clicks that MD has no API for: run a script, press "Go to Start"
settings.json        settings of the paper for each sequence
example_job.json     job file with placeholder paths
```

## Requirements

- Windows, and Marvelous Designer Personal with a valid license. The paper used version 2025.1.157 (build 56202) on
  Windows 11. Other versions are not tested.
- An NVIDIA GPU: the simulations run in MD's GPU mode.
- Python 3.11 or newer outside MD (the paper used 3.12.4): `pip install -r requirements.txt`. Nothing has to be
  installed in MD's own Python.
- MD in English, maximised on a 1920×1080 screen at 100% scaling, because a few clicks use fixed positions. For another
  screen, adapt the constants at the top of `gui/run_script.py` and `gui/go_to_start.py`.

You supply:

| | |
|---|---|
| Base project (`.zprj`), one per sequence | The avatar with its motion. Frame 0 is the pose in which the garments were draped. In the paper this is an A-pose, and the avatar moves from it to the start of the motion until frame 42; the avatar is the mean SMPL body, without hands for Jumping Jack and Joyful Jump, with Mixamo motions. Garments in the project are not loaded. |
| Garments (`.obj`) | Triangle meshes in metres, Y up, already draped on the avatar's frame-0 pose. The mesh must be connected: panels that are not joined fall apart. |
| Fabric parameters (`.csv`) | The 18 parameter columns listed in [`../configs/evaluation.yaml`](../configs/evaluation.yaml) and a `garment` column. |
| Fabric template (`.jfab`) | Any fabric exported from MD. It supplies the fields that the 18 parameters do not cover. In the paper's template, `bUseExpApproximation` and `bEband` are false and the `listNonlinear…` lists are empty. |

Measured fabrics are in [I2G-Mechanics](https://huggingface.co/datasets/image2garment/I2G-Mechanics) on Hugging Face
(access on request), and [`../../physics_estimation/`](../../physics_estimation) predicts the parameters from fabric
attributes. For access and questions, contact selimcan@stanford.edu. Avatars and motions have their own licenses.

## Setup

1. In MD, import the avatar and its motion into an empty project.
2. In the Animation Editor, set **FPS** and **Scene Time Warp** to the values below. MD has no API for these two, so
   the scripts neither set nor check them.
3. Compare the simulation properties with the table below, and save the project as `.zprj`.
4. Leave MD open, logged in, with the Animation Editor visible. Close the welcome window: the scripts would take it for
   the Python Editor.

## Example

Fabric files for two methods, from this folder:

```bash
python build_fabrics.py --csv ground_truth.csv --template template.jfab --out fabrics/ground_truth
python build_fabrics.py --csv image2garment.csv --template template.jfab --out fabrics/image2garment
```

Each row gives `<garment>.jfab`. Use `--id-column id` if the names are in another column. A CSV with one row and no
`garment` column, for a fixed material, gives one file named after the CSV.

Copy `example_job.json` to `job.json` and fill in the paths. Relative paths start at the job file. Then:

```bash
python simulate.py job.json --status                 # lists missing files and what is done; does not need MD
python simulate.py job.json --garments garment_01    # try one garment first
python simulate.py job.json
```

Do not use the computer while it runs: the script clicks in the MD window. The result is
`<output_dir>/<garment>__<method>.abc`, in metres, garment only, with the names and folders that the
[evaluation](../README.md#simulations) expects. Logs are in `work/`: `simulate.log`, `md.log`, and `runs.jsonl` with
the fabric values that MD reported for each run. Finished runs are skipped, so the same command continues a stopped job.

### Job file

| Key | |
|---|---|
| `experiment` | `end_to_end` or `physics_ablation`, see below |
| `sequence` | `jumping_jack`, `joyful_jump` or `hit_reaction` |
| `runs` | one entry per simulation: `garment`, `method`, `mesh`, `fabric`. List the ground truth first, with the method name `ground_truth`. |
| `save_projects` | also save MD projects next to the Alembic files (default true, as in the paper; roughly 100 MB per simulation) |
| `settings` | optional: replaces values of `settings.json`, for example `{"avatar_vertices": null}` to accept any avatar, or all settings of a new sequence |

The two experiments of the paper:

- **`end_to_end`** (Table 3, Section 4.3). Every run has its own scene: import the garment at frame 0, bind its fabric,
  settle for 150 steps, record from frame 0 to the end.
- **`physics_ablation`** (Table 4). All fabrics of a garment share one scene. The first run, the ground truth, is
  simulated as above. For each other fabric, the scene goes back to frame 42, the fabric is replaced, and the rest is
  recorded again. All fabrics therefore start from the same state at frame 42.

## Settings used in the paper

| | Jumping Jack | Joyful Jump | Hit Reaction |
|---|---:|---:|---:|
| FPS | 24 | 30 | 30 |
| Scene Time Warp | 1.0 | 1.0 | 1.0 |
| Simulated frames | 0–174 | 0–133 | 0–120 |
| End of the transition; fabrics are replaced here in Table 4 | 42 | 42 | 42 |
| Avatar vertices | 21,001 | 19,631 | 23,752 |

Set by the scripts, the same for all sequences:

| | |
|---|---|
| Simulation quality | Fitting (Accurate Fabric), GPU |
| Settling before the recording | 150 simulation steps at frame 0 |
| Fabric | the 18 parameters from the CSV; friction 0.03 and internal damping 0.0001 for every fabric |
| Import / export scale | 1000 (metres to millimetres) / 0.001 (back to metres) |

Stored in the base projects, not set by the scripts:

| | |
|---|---|
| Time step, simulations per frame | 1/30 s (also at 24 FPS), 5 |
| Solver | CG, residual 1e-5, at most 50 iterations; nonlinear simulation on |
| Self-collision | 1 iteration; triangle–vertex and edge–edge on; avoidance stiffness 0.001 |
| Avatar–cloth collision | triangle–vertex on, edge–edge off |
| Proximity detection, intersection resolution, layer-based collision detection | on |
| Air damping, gravity | 1.0, −9800 mm/s² |
| Additional collision thickness of the garment | 2.5 mm (MD default) |
| Particle distance | not recorded; the garments are imported meshes and keep their own triangles |
| Avatar skin offset | not recorded |

The time step, simulations per frame, FPS and time warp were read from MD for all three projects. The other values of
this table were read from the Hit Reaction project only; for the other two they are not recorded.

## Checks

MD often reports no error when something fails, so the scripts stop a run if the avatar or the garment is not the
expected one, the garment is not 0.3–2.5 m tall, MD does not hold the requested fabric values, the recording does not
cover all frames, the garment falls off before the transition ends, or a file is not written. A garment that falls off
later is kept and reported as `FELL`.
