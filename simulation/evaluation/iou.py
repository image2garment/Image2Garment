"""Surface-voxel IoU between two meshes on a shared grid."""
import numpy as np
import open3d as o3d

VOXEL_SIZE = 0.01  # metres


def _to_open3d(mesh):
    open3d_mesh = o3d.geometry.TriangleMesh()
    open3d_mesh.vertices = o3d.utility.Vector3dVector(mesh.vertices)
    open3d_mesh.triangles = o3d.utility.Vector3iVector(mesh.faces)
    return open3d_mesh


def voxel_iou(mesh_a, mesh_b, voxel_size: float = VOXEL_SIZE) -> float:
    """IoU of the voxels touched by each surface, in [0, 1].

    Both meshes are voxelized inside their common bounding box, so the grid origin
    depends on the pair. Garments are open surfaces: this is surface occupancy, not volume.
    """
    lower = np.minimum(mesh_a.bounds[0], mesh_b.bounds[0]).astype(np.float64)
    upper = np.maximum(mesh_a.bounds[1], mesh_b.bounds[1]).astype(np.float64)

    def occupied(mesh):
        grid = o3d.geometry.VoxelGrid.create_from_triangle_mesh_within_bounds(
            _to_open3d(mesh), voxel_size=float(voxel_size), min_bound=lower, max_bound=upper)
        return np.array([v.grid_index for v in grid.get_voxels()], dtype=np.int32)

    voxels_a, voxels_b = occupied(mesh_a), occupied(mesh_b)
    if voxels_a.size == 0 or voxels_b.size == 0:
        return 0.0

    grid_shape = np.ceil((upper - lower) / voxel_size).astype(np.int64)

    def flatten(voxels):
        return voxels[:, 0] + grid_shape[0] * (voxels[:, 1] + grid_shape[1] * voxels[:, 2])

    flat_a, flat_b = flatten(voxels_a), flatten(voxels_b)
    union = np.union1d(flat_a, flat_b).size
    return np.intersect1d(flat_a, flat_b).size / union if union else 0.0
