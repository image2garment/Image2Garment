"""Blender check: frames are read at the cache's own frame rate.

    blender -b --factory-startup -P tests/check_frame_rate.py

Writes a moving triangle at 24 and 30 fps and checks its position at every loaded frame.
"""
import os
import sys
import tempfile
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import bpy  # noqa: E402

from evaluation.alembic import frozen_frames_at_end, load_frames  # noqa: E402

LAST_FRAME = 60


def write_cache(path, fps):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = fps
    scene.frame_start, scene.frame_end = 0, LAST_FRAME
    mesh = bpy.data.meshes.new("garment")
    mesh.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
    garment = bpy.data.objects.new("garment", mesh)
    scene.collection.objects.link(garment)
    garment.shape_key_add(name="Basis")
    shape_key = garment.shape_key_add(name="moved")
    for point in shape_key.data:
        point.co.x += LAST_FRAME
    for frame in range(LAST_FRAME + 1):  # x offset in metres = frame number
        shape_key.value = frame / LAST_FRAME
        shape_key.keyframe_insert("value", frame=frame)
    bpy.ops.wm.alembic_export(filepath=path, start=0, end=LAST_FRAME, as_background_job=False)


def main():
    with tempfile.TemporaryDirectory() as folder:
        for fps in (24, 30):
            path = os.path.join(folder, f"{fps}.abc")
            write_cache(path, fps)
            frames = load_frames(path, 10, LAST_FRAME, fps, LAST_FRAME)
            for frame, mesh in zip(range(10, LAST_FRAME + 1), frames):
                assert abs(mesh.vertices[:, 0].min() - frame) < 1e-3, (fps, frame, mesh.vertices[:, 0].min())
            assert frozen_frames_at_end(frames) == 0
            print(f"{fps} fps: ok")
        try:
            load_frames(path, 10, LAST_FRAME, 24, LAST_FRAME)  # a 30 fps cache read at 24 fps must not pass
        except RuntimeError as error:
            print("wrong frame rate rejected:", os.path.basename(str(error)))
        else:
            raise AssertionError("wrong frame rate was not detected")


try:
    main()
except Exception:
    traceback.print_exc()
    sys.stdout.flush()
    os._exit(1)
