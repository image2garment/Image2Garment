"""Symmetric squared Chamfer distance between two surfaces."""
import numpy as np
from scipy.spatial import cKDTree

NUM_POINTS = 10_000


def chamfer_distance(points_a: np.ndarray, points_b: np.ndarray) -> float:
    """mean_a min_b ||a - b||^2 + mean_b min_a ||b - a||^2 (summed, not halved)."""
    if points_a.ndim != 2 or points_b.ndim != 2 or points_a.shape[1] != 3 or points_b.shape[1] != 3:
        raise ValueError("expected two (N, 3) point arrays")
    d_ab, _ = cKDTree(points_b).query(points_a, k=1)
    d_ba, _ = cKDTree(points_a).query(points_b, k=1)
    return float((d_ab ** 2).mean() + (d_ba ** 2).mean())


def mesh_chamfer(mesh, reference, num_points: int = NUM_POINTS) -> float:
    """Chamfer distance between area-weighted random surface samples of two trimesh meshes.

    No alignment is applied: both meshes are compared in the shared simulation frame.
    """
    points = mesh.sample(num_points)
    reference_points = reference.sample(num_points)
    return chamfer_distance(points, reference_points)
