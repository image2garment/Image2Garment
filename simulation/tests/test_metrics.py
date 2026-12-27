import numpy as np
import pandas as pd
import pytest
import trimesh

from evaluation.chamfer import chamfer_distance, mesh_chamfer
from evaluation.config import load_config
from evaluation.iou import voxel_iou
from evaluation.nmae import nmae, nmae_from_csv, ranges_from_table


def test_chamfer_matches_brute_force():
    rng = np.random.default_rng(0)
    a, b = rng.random((200, 3)), rng.random((150, 3))
    squared = ((a[:, None] - b[None]) ** 2).sum(-1)
    assert chamfer_distance(a, b) == pytest.approx(squared.min(1).mean() + squared.min(0).mean())


def test_chamfer_is_squared_and_summed_over_both_directions():
    a = np.zeros((1, 3))
    assert chamfer_distance(a, a + [0.1, 0, 0]) == pytest.approx(2 * 0.1 ** 2)


def test_mesh_chamfer_is_near_zero_for_the_same_surface():
    np.random.seed(0)
    box = trimesh.creation.box((1, 1, 1))
    assert 0 < mesh_chamfer(box, box) < 1e-3


def test_iou():
    # Curved surfaces: Open3D does not count faces that lie exactly on the grid boundary.
    ball = trimesh.creation.icosphere(4, 0.1)
    far, near = ball.copy(), ball.copy()
    far.apply_translation([1, 0, 0])
    near.apply_translation([0.02, 0, 0])
    assert voxel_iou(ball, ball) == 1.0
    assert voxel_iou(ball, far) == 0.0
    assert 0 < voxel_iou(ball, near) < 1
    assert voxel_iou(ball, near) == pytest.approx(voxel_iou(near, ball))


def test_nmae_is_the_mean_over_garments_and_parameters():
    truth = np.array([[0.0, 10.0], [1.0, 30.0]])
    predictions = np.array([[0.5, 10.0], [1.0, 10.0]])
    assert nmae(predictions, truth, np.array([1.0, 40.0])) == pytest.approx((0.5 + 0 + 0 + 0.5) / 4)
    with pytest.raises(ValueError):
        nmae(predictions, truth, np.array([1.0, 0.0]))


def test_nmae_from_csv(tmp_path):
    config = load_config()
    ranges = config["metrics"]["nmae"]["ranges"]
    truth = pd.DataFrame({"garment": ["a", "b"], **{p: [0.0, r] for p, r in ranges.items()}})
    truth.to_csv(tmp_path / "truth.csv", index=False)
    truth.iloc[::-1].to_csv(tmp_path / "shuffled.csv", index=False)
    truth.iloc[:1].drop(columns="garment").to_csv(tmp_path / "fixed.csv", index=False)
    assert nmae_from_csv(tmp_path / "shuffled.csv", tmp_path / "truth.csv", config) == 0
    assert nmae_from_csv(tmp_path / "fixed.csv", tmp_path / "truth.csv", config) == pytest.approx(0.5)
    assert nmae_from_csv(tmp_path / "fixed.csv", tmp_path / "truth.csv", config, ["b"]) == pytest.approx(1.0)


def test_ranges_from_table():
    table = pd.DataFrame({"x": [1, 5, 3], "y": [2.0, 2.5, 2.0]})
    assert ranges_from_table(table, ["x", "y"]).tolist() == [4.0, 0.5]
