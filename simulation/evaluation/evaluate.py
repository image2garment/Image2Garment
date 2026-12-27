"""Score simulated garments against the ground-truth simulation (CD and IoU per garment).

Runs inside Blender:

    blender -b --factory-startup -P evaluation/evaluate.py -- \
        --data data --out scores --folder end_to_end --sequence joyful_jump

Writes <out>/<folder>/<sequence>/<garment>.json. Existing files are skipped, so a run can be
resumed, and several processes can share the work with --shard 0/8, --shard 1/8, ...
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from evaluation.alembic import frozen_frames_at_end, load_frames  # noqa: E402
from evaluation.chamfer import mesh_chamfer  # noqa: E402
from evaluation.config import DEFAULT_CONFIG, load_config  # noqa: E402
from evaluation.iou import voxel_iou  # noqa: E402


def evaluate_sequence(frames, reference_frames, num_points, voxel_size):
    """Frame-averaged CD (squared metres) and IoU (fraction)."""
    if len(frames) != len(reference_frames):
        raise ValueError("sequences have different numbers of frames")
    cd_per_frame, iou_per_frame = [], []
    for mesh, reference in zip(frames, reference_frames):
        cd_per_frame.append(mesh_chamfer(mesh, reference, num_points))
        iou_per_frame.append(voxel_iou(mesh, reference, voxel_size))
    return float(np.mean(cd_per_frame)), float(np.mean(iou_per_frame))


def evaluate_garment(directory: Path, garment: str, methods: dict, sequence: dict, metrics: dict, seed=None) -> dict:
    """Score every available method of one garment. `methods` maps a method key to optional (bool)."""
    def load(method):
        path = directory / f"{garment}__{method}.abc"
        frames = load_frames(path, sequence["start"], sequence["end"], sequence["fps"], sequence["total_frames"] - 1)
        num_frozen = frozen_frames_at_end(frames)
        if num_frozen:
            raise RuntimeError(f"{path}: last {num_frozen + 1} evaluated frames are identical")
        return frames

    available = {}
    for method, optional in methods.items():
        if (directory / f"{garment}__{method}.abc").exists():
            available[method] = True
        elif not optional:
            raise FileNotFoundError(directory / f"{garment}__{method}.abc")
    reference = load("ground_truth")
    scores = {}
    for method in available:
        frames = load(method)
        if seed is not None:
            np.random.seed(seed)
        cd, iou = evaluate_sequence(frames, reference, metrics["chamfer"]["num_points"], metrics["iou"]["voxel_size"])
        scores[method] = {"cd": cd, "iou": iou}
        print(f"{garment} {method}: CD x1e4 = {cd * 1e4:.2f}, IoU = {iou * 100:.2f}%", flush=True)
    return scores


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--data", type=Path, required=True, help="folder with <folder>/<sequence>/<garment>__<method>.abc")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--folder", required=True, choices=["end_to_end", "physics_ablation"])
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--garments", nargs="*", help="score only these garments")
    parser.add_argument("--shard", default="0/1", help="i/n: score every n-th garment, starting at i")
    parser.add_argument("--seed", type=int, help="seed for point sampling; the published scores were not seeded")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    sequence, methods = config["sequences"][args.sequence], config["folders"][args.folder]
    directory = args.data / args.folder / args.sequence
    garments = args.garments or sorted(p.name[: -len("__ground_truth.abc")] for p in directory.glob("*__ground_truth.abc"))
    if not garments:
        sys.exit(f"no ground-truth simulations in {directory}")
    shard_index, shard_count = map(int, args.shard.split("/"))
    for garment in garments[shard_index::shard_count]:
        score_file = args.out / args.folder / args.sequence / f"{garment}.json"
        if score_file.exists():
            continue
        scores = evaluate_garment(directory, garment, methods, sequence, config["metrics"], args.seed)
        score_file.parent.mkdir(parents=True, exist_ok=True)
        temporary_file = score_file.with_suffix(".tmp")
        temporary_file.write_text(json.dumps({"garment": garment, "sequence": args.sequence, "fps": sequence["fps"],
                                              "frames": [sequence["start"], sequence["end"]], "methods": scores}, indent=1))
        os.replace(temporary_file, score_file)


if __name__ == "__main__":
    try:
        main()
    except Exception:  # Blender would otherwise print the traceback and exit with code 0
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
        os._exit(1)
