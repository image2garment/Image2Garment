"""Load simulated garments from Alembic caches. Runs inside Blender (`bpy`)."""
import bpy
import numpy as np
import trimesh


class Frames(list):
    """List of per-frame meshes that hands out a copy of each mesh.

    trimesh caches derived data on a mesh; yielding copies frees that data after each frame.
    """

    def __iter__(self):
        return (list.__getitem__(self, i).copy(include_cache=False) for i in range(len(self)))


def load_frames(path: str, start: int, end: int, fps: int, last_frame: int) -> Frames:
    """Return one trimesh per scene frame in [start, end], both ends included.

    Alembic samples are stored by time, and Blender maps scene frames to times with the
    scene frame rate. `read_factory_settings` resets that rate to 24, so it has to be set
    to the rate of the sequence after the reset and before the import. Otherwise a 30 fps
    cache is read at the wrong times and its last frames repeat.
    """
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.render.fps = fps
    bpy.ops.wm.alembic_import(filepath=str(path), as_background_job=False, set_frame_range=True)

    scene = bpy.context.scene
    if scene.render.fps != fps:
        raise RuntimeError(f"{path}: scene runs at {scene.render.fps} fps, expected {fps}")
    if (int(scene.frame_start), int(scene.frame_end)) != (0, last_frame):
        raise RuntimeError(f"{path}: cache covers frames {scene.frame_start}-{scene.frame_end}, expected 0-{last_frame}")

    garment = [o for o in scene.objects if o.type == "MESH"][0]
    depsgraph = bpy.context.evaluated_depsgraph_get()
    rotation = trimesh.transformations.rotation_matrix(np.pi / 2, [-1, 0, 0])  # Blender Z-up to Y-up
    frames = Frames()
    for frame in range(start, end + 1):
        scene.frame_set(frame)
        evaluated = garment.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        vertices = np.empty(len(mesh.vertices) * 3, np.float32)
        mesh.vertices.foreach_get("co", vertices)  # object-local coordinates
        polygon_starts = np.empty(len(mesh.polygons), np.int32)
        mesh.polygons.foreach_get("loop_start", polygon_starts)
        loop_vertices = np.empty(len(mesh.loops), np.int32)
        mesh.loops.foreach_get("vertex_index", loop_vertices)
        faces = loop_vertices[polygon_starts[:, None] + np.arange(3, dtype=np.int32)]  # garments are triangle meshes
        frame_mesh = trimesh.Trimesh(vertices.reshape(-1, 3), faces)
        frame_mesh.apply_transform(rotation)
        evaluated.to_mesh_clear()
        frame_mesh._cache.clear()
        frames.append(frame_mesh)
    return frames


def frozen_frames_at_end(frames: Frames) -> int:
    """Number of frames before the last one that are identical to it (0 for a valid read)."""
    last_vertices = list.__getitem__(frames, -1).vertices
    count = 0
    for i in range(len(frames) - 2, -1, -1):
        if np.abs(list.__getitem__(frames, i).vertices - last_vertices).max() > 1e-7:
            break
        count += 1
    return count
