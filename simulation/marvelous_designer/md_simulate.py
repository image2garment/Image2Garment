"""Simulate one garment. This script runs inside Marvelous Designer (MD); simulate.py loads and starts it.

simulate.py writes work/job.json and runs this script once per step. The scene stays open between the steps.

    load   open the base project (avatar and motion) without garments
    first  import a garment at frame 0, bind its fabric, let it settle, record frame 0 to the end, export
    swap   in the same scene, bind another fabric at the end of the transition and record from there to the end, export

`first` alone gives the simulations of Table 3; `first` with the ground-truth fabric followed by one `swap` per method
gives those of Table 4.

Most MD functions report no error when they fail, so every step checks its effect: it exports the cloth and measures
it, reads the fabric back, and looks at the files on disk. MD's Python has no numpy.
"""
import json
import os
import time
import traceback

import ApiTypes
import export_api
import fabric_api
import import_api
import pattern_api
import utility_api

WORK_DIR = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/") + "/work"
TEMP_DIR = WORK_DIR + "/temp"

GPU_MODE = 1  # simulation mode; 0 is CPU
IMPORT_AS_GARMENT = 2  # ImportObjectType, not documented; the default, 0, imports the mesh as a second avatar
ALEMBIC_SCALE = 0.001  # MD works in millimetres, the Alembic files are in metres
GARMENT_HEIGHT_MM = (300.0, 2500.0)  # outside this range, the mesh has the wrong unit
FALLEN_HEIGHT_MM = 300.0  # a garment whose mean height is below this has fallen off the body
FALL_CHECK_INTERVAL = 12  # frames between two checks for a fallen garment

# MD stores fabric values with 6 significant digits, so a smaller tolerance rejects correct values.
FABRIC_TOLERANCE = 1e-4
FABRIC_FIELDS = [
    "fSuK", "fSvK", "fLeftShearK_v2", "fRightShearK_v2",
    "fBvK_v2", "fBuK_v2", "fBLeftShearK_v2", "fBRightShearK_v2",
    "fBucklingStiffnessV", "fBucklingStiffnessU", "fBucklingStiffnessLeftShear", "fBucklingStiffnessH",
    "fBvLR", "fBuLR", "fBLeftShearLR", "fBhLR",
    "fThickness", "fDensity", "fFriction", "fIDS",
]


def log(message):
    line = f"[{time.strftime('%H:%M:%S')}] {message}"
    print(line)
    with open(WORK_DIR + "/md.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def call(name, *args):
    """Call an API function by name. Some functions are in another module than the documentation says.

    Errors are returned as text: the callers check the effect of the call instead.
    """
    for module in (utility_api, pattern_api, fabric_api, export_api, import_api):
        function = getattr(module, name, None)
        if function is not None:
            try:
                return function(*args)
            except Exception as error:
                return f"ERR: {error}"
    return f"MISSING: {name}"


def set_fields(options, **fields):
    """Fill an MD option object. The available fields depend on the MD version."""
    for name, value in fields.items():
        if hasattr(options, name):
            setattr(options, name, value)
    return options


def remove(path):
    if os.path.exists(path):
        os.remove(path)


# ---------------------------------------------------------------- meshes and files

def garment_export_options(scale):
    return set_fields(ApiTypes.ImportExportOption(), bExportGarment=True, bExportAvatar=False,
                      bIncludeAvatarShape=False, bSingleObject=False, bThin=True, scale=scale)


def read_obj(path):
    """Vertices and number of faces."""
    vertices, faces = [], 0
    with open(path, errors="ignore") as f:
        for line in f:
            if line.startswith("v "):
                vertices.append(tuple(float(x) for x in line.split()[1:4]))
            elif line.startswith("f "):
                faces += 1
    return vertices, faces


def export_cloth(name):
    """Export the garment in its current state, in millimetres, and read it back. No cloth gives no vertices."""
    path = f"{TEMP_DIR}/{name}.obj"
    remove(path)
    call("ExportOBJ", path, garment_export_options(1.0))
    return read_obj(path) if os.path.exists(path) else ([], 0)


def mean_height(vertices):
    return sum(v[1] for v in vertices) / len(vertices) if vertices else 0.0


def export_file(function_name, path, options, min_bytes):
    """ExportAlembic can write nothing in a long session and still return normally, so look at the file."""
    remove(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    call(function_name, path, options)
    if not (os.path.exists(path) and os.path.getsize(path) > min_bytes):
        raise RuntimeError(f"{function_name} did not write {path}")
    log(f"  wrote {path} ({os.path.getsize(path) / 1e6:.1f} MB)")


def preview(name):
    call("ExportThumbnail3D", f"{TEMP_DIR}/{name}.png")


# ---------------------------------------------------------------- timeline

def extend_timeline(end):
    """Moving the current frame past the end is what extends the timeline; SetEndAnimationFrame alone does not.

    On a timeline that is too short, the recorder stops early without an error. GetTotalEndAnimationFrame is not
    reliable, so this only warns; record() checks the recorded range.
    """
    def long_enough(total):
        return isinstance(total, float) and total >= end - 0.5

    if long_enough(call("GetTotalEndAnimationFrame")):
        return
    utility_api.MoveAnimationFrame(end)
    total = call("GetTotalEndAnimationFrame")
    if not long_enough(total):
        log(f"  WARNING: the timeline ends at {total}, before frame {end:g}")


def set_range(start, end):
    extend_timeline(end)
    utility_api.MoveAnimationFrame(start)
    utility_api.SetStartAnimationFrame(start)
    utility_api.SetEndAnimationFrame(end)
    actual = call("GetStartAnimationFrame"), call("GetEndAnimationFrame")
    if actual != (start, end):
        raise RuntimeError(f"the playback range is {actual}, not {(start, end)}")


def recorded_ranges():
    """[start, end] of every recording in the scene. Unused layers return -FLT_MAX."""
    ranges = []
    for layer in range(12):
        frames = call("GetAnimationLayerFrameRange", layer)
        if not isinstance(frames, (list, tuple)):
            break
        if any(frame > -1e30 for frame in frames):
            ranges.append([round(float(frame), 1) for frame in frames])
    return ranges


def record(start, end):
    """Simulate and record. The playback range must start at frame 0, even if `start` is later.

    Recording a range again writes into the existing recording, so a new one is not a condition for success.
    """
    utility_api.MoveAnimationFrame(start)
    started = time.time()
    utility_api.RunAnimationRecording(start, end)
    seconds = time.time() - started
    covered = any(a <= start + 0.5 and b >= end - 0.5 for a, b in recorded_ranges())
    current = call("GetCurrentAnimationFrame")
    if seconds < 0.5 or not covered or not (isinstance(current, float) and current >= end - 1.0):
        raise RuntimeError(f"frames {start:g}-{end:g} were not recorded: stopped after {seconds:.1f} s at frame "
                           f"{current}, recordings {recorded_ranges()}")
    log(f"  recorded frames {start:g}-{end:g} in {seconds:.1f} s")


def settle(steps):
    """Simulate on the frame-0 pose. Simulate() moves along the timeline unless the range is a single frame."""
    set_range(0.0, 0.0)
    call("Simulate", steps)
    current = call("GetCurrentAnimationFrame")
    if isinstance(current, float) and abs(current) > 0.5:
        raise RuntimeError(f"settling moved the timeline to frame {current}")


def check_fall(start, end, transition_end):
    """A garment may come off during the motion: that is reported, not an error. During the transition it is one."""
    heights = {}
    for frame in range(int(start), int(end) + 1, FALL_CHECK_INTERVAL):
        utility_api.MoveAnimationFrame(float(frame))
        heights[frame] = mean_height(export_cloth("check")[0])
    fallen = [frame for frame, height in heights.items() if height < FALLEN_HEIGHT_MM]
    if fallen and fallen[0] <= transition_end:
        raise RuntimeError(f"the garment fell off the body during the transition (frame {fallen[0]})")
    if fallen:
        log(f"  NOTE: the garment is on the floor from frame {fallen[0]}")
    return fallen[0] if fallen else None


# ---------------------------------------------------------------- fabric

def fabric_names():
    count = call("GetFabricCount", False)
    return [call("GetFabricName", i) for i in range(count)] if isinstance(count, int) else []


def bind_fabric(jfab_path, slot, name):
    """Put a .jfab into the fabric slot that the garment uses, and check the values that MD then holds.

    AddFabric only adds a slot, which an imported mesh ignores: it has no patterns to assign a fabric to. The content
    of the garment's own slot must be replaced instead, and ReplaceFabric accepts only .zfab files. So the .jfab is
    added, exported as .zfab, and removed again.
    """
    added_slot = fabric_api.AddFabric(jfab_path)
    if not isinstance(added_slot, int) or added_slot < 0:
        raise RuntimeError(f"could not add the fabric {jfab_path}")
    zfab_path, bound_path = f"{TEMP_DIR}/{name}.zfab", f"{TEMP_DIR}/{name}_bound.jfab"
    remove(zfab_path)
    remove(bound_path)
    fabric_api.ExportFabric(zfab_path, added_slot)
    replaced = fabric_api.ReplaceFabric(slot, zfab_path)
    fabric_api.DeleteFabric(added_slot)

    fabric_api.ExportFabric(bound_path, slot)
    with open(bound_path, encoding="utf-8") as f:
        bound = json.load(f)["mapPhysical"]
    with open(jfab_path, encoding="utf-8") as f:
        wanted = json.load(f)["mapPhysical"]
    wrong = [k for k in FABRIC_FIELDS
             if abs(float(bound[k]) - float(wanted[k])) > max(1e-9, abs(float(wanted[k])) * FABRIC_TOLERANCE)]
    if wrong or not replaced:
        raise RuntimeError(f"the garment does not have the fabric {jfab_path}; different values: {wrong}")
    call("SetFabricName", slot, name)
    log(f"  bound {jfab_path}")
    return {"fabric_name": fabric_names()[slot], "fabric_values": {k: bound[k] for k in FABRIC_FIELDS}}


def set_quality(quality):
    """0 Normal, 1 Animation, 2 Fitting (Accurate Fabric). Larger values silently become 2."""
    utility_api.SetSimulationQuality(quality, GPU_MODE)
    actual = call("GetSimulationQuality")
    if list(actual)[:1] != [quality]:
        raise RuntimeError(f"the simulation quality is {actual}, not {quality}")


# ---------------------------------------------------------------- steps

def load(job):
    options = set_fields(ApiTypes.ImportZPRJOption(), bAppend=False, bLoadGarment=False, bLoadAvatar=True,
                         bLoadSceneAndProps=True, bLoadDisplaySettings=True, bLoadRenderProperties=True)
    if not import_api.ImportZprj(job["base_project"], options):
        raise RuntimeError(f"could not open {job['base_project']}")
    utility_api.SetStartAnimationFrame(0.0)
    utility_api.SetEndAnimationFrame(job["end_frame"])
    extend_timeline(job["end_frame"])
    utility_api.MoveAnimationFrame(0.0)
    if export_cloth("load")[0]:
        raise RuntimeError("the scene still contains a garment")

    # A garment also drapes on a wrong avatar without any error, so compare the number of vertices.
    path = f"{TEMP_DIR}/avatar.obj"
    remove(path)
    call("ExportOBJ", path, set_fields(ApiTypes.ImportExportOption(), bExportGarment=False, bExportAvatar=True,
                                       bIncludeAvatarShape=True, bThin=True, scale=1.0))
    vertex_count = len(read_obj(path)[0]) if os.path.exists(path) else 0
    log(f"  opened {job['base_project']}, avatar with {vertex_count} vertices")
    if job.get("avatar_vertices") and vertex_count != job["avatar_vertices"]:
        raise RuntimeError(f"the avatar has {vertex_count} vertices, expected {job['avatar_vertices']}")
    return {"avatar_vertices": vertex_count}


def first(job):
    transition_end, end = job["transition_end"], job["end_frame"]
    if abs(call("GetCurrentAnimationFrame")) > 0.1:
        raise RuntimeError("the scene is not at frame 0")
    preview("pose_at_import")

    # ImportOBJ returns False when it works. Vertices are split on import, so compare the number of faces.
    slots_before = len(fabric_names())
    options = set_fields(ApiTypes.ImportExportOption(), bAdd=True, bTrace2DPatternsUVMap=False,
                         bAutoCreateFittingSuit=False, bAddArrangementPoints=False, bAutoTranslate=False,
                         bMoveGarment=False, scale=job["import_scale"], axisX=0, axisY=1, axisZ=2,
                         ImportObjectType=IMPORT_AS_GARMENT)
    import_api.ImportOBJ(job["mesh"], options)
    vertices, faces = export_cloth("imported")
    if not vertices or faces != read_obj(job["mesh"])[1]:
        raise RuntimeError(f"{job['mesh']} was not imported completely ({faces} faces)")
    height = max(v[1] for v in vertices) - min(v[1] for v in vertices)
    if not GARMENT_HEIGHT_MM[0] <= height <= GARMENT_HEIGHT_MM[1]:
        raise RuntimeError(f"the garment is {height:.1f} mm tall; the mesh must be in metres")
    slots = len(fabric_names())
    if slots <= slots_before:
        raise RuntimeError("the import added no fabric slot")
    log(f"  imported {job['mesh']}: {faces} faces, {height:.0f} mm tall")

    result = bind_fabric(job["fabric"], slots - 1, job["method"])
    set_quality(job["quality"])
    settle(job["settle_steps"])
    if mean_height(export_cloth("settled")[0]) < FALLEN_HEIGHT_MM:
        raise RuntimeError("the garment fell while settling at frame 0")

    set_range(0.0, end)
    record(0.0, end)
    result["fell_at_frame"] = check_fall(0, end, transition_end)
    if job["fabrics_follow"]:
        utility_api.MoveAnimationFrame(transition_end)
        export_cloth("reference")
    export_results(job, (0.0, transition_end, (transition_end + end) / 2, end))
    utility_api.MoveAnimationFrame(transition_end if job["fabrics_follow"] else 0.0)
    return result


def swap(job):
    """All fabrics of a garment start from the same state: the first simulation at the end of the transition."""
    transition_end, end = job["transition_end"], job["end_frame"]
    utility_api.MoveAnimationFrame(transition_end)
    vertices, reference = export_cloth("start")[0], read_obj(f"{TEMP_DIR}/reference.obj")[0]
    if not vertices or len(vertices) != len(reference):
        raise RuntimeError("the garment is not the one of the previous step")
    max_distance = max(sum((a - b) ** 2 for a, b in zip(v, r)) ** 0.5 for v, r in zip(vertices, reference))
    if max_distance > 5.0:
        raise RuntimeError(f"frame {transition_end:g} differs by {max_distance:.1f} mm from the first simulation")

    # Slot numbers can change, so find the garment's slot by the name it was given.
    result = bind_fabric(job["fabric"], fabric_names().index(job["bound_fabric"]), job["method"])
    set_quality(job["quality"])
    set_range(0.0, end)
    record(transition_end, end)
    result["fell_at_frame"] = check_fall(transition_end, end, transition_end)
    export_results(job, (transition_end, (transition_end + end) / 2, end))
    utility_api.MoveAnimationFrame(transition_end)
    return result


def export_results(job, preview_frames):
    export_file("ExportAlembic", job["alembic"], garment_export_options(ALEMBIC_SCALE), 1e6)
    if job.get("project"):
        export_file("ExportZPrj", job["project"], False, 1e5)
    for frame in preview_frames:
        utility_api.MoveAnimationFrame(frame)
        preview(f"frame_{frame:g}")


def main():
    os.makedirs(TEMP_DIR, exist_ok=True)
    with open(WORK_DIR + "/job.json", encoding="utf-8") as f:
        job = json.load(f)
    log(f"{job['step']}: {job['garment']} {job['method']}")
    try:
        result = {"ok": True, **{"load": load, "first": first, "swap": swap}[job["step"]](job)}
    except Exception:
        result = {"ok": False, "error": traceback.format_exc()}
        log(result["error"])
    with open(WORK_DIR + "/result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1, default=str)
    log(f"{job['step']}: {'ok' if result['ok'] else 'FAILED'}")


main()  # MD's Python Editor runs the file directly
