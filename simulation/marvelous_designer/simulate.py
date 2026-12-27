"""Simulate garments in Marvelous Designer (MD) and export them as Alembic files.

    python simulate.py job.json --status                    # check the paths and list what is done; does not need MD
    python simulate.py job.json
    python simulate.py job.json --garments garment_01 garment_02

MD must be open, logged in and visible, and nobody may use the computer while this runs: the script clicks in the MD
window. See README.md for the job file. Finished simulations are skipped, so a stopped job can be started again.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from itertools import groupby
from pathlib import Path

import psutil

HERE = Path(__file__).resolve().parent
WORK_DIR = HERE / "work"
STEP_JOB, STEP_RESULT, LOCK = WORK_DIR / "job.json", WORK_DIR / "result.json", WORK_DIR / "driver.lock"
MD_SCRIPT, MD_LOG = HERE / "md_simulate.py", WORK_DIR / "md.log"


def log(message):
    line = f"[{time.strftime('%H:%M:%S')}] {message}"
    print(line, flush=True)
    with open(WORK_DIR / "simulate.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_job(path: Path):
    """Return (settings, scenes). A scene is a list of runs that are simulated one after the other in one MD scene."""
    job = json.loads(path.read_text(encoding="utf-8"))
    settings = json.loads((HERE / "settings.json").read_text(encoding="utf-8"))
    settings = {**settings["simulation"], **settings["sequences"].get(job["sequence"], {}), **job.get("settings", {})}
    settings["transition_end"] = float(settings["transition_end"])
    settings["end_frame"] = float(settings["end_frame"])

    def absolute(p):  # relative paths start at the job file; MD needs absolute ones
        return (path.resolve().parent / p).resolve().as_posix()

    settings["base_project"] = absolute(job["base_project"])
    output = absolute(job["output_dir"])
    runs = [{**run, "mesh": absolute(run["mesh"]), "fabric": absolute(run["fabric"]),
             "alembic": f"{output}/{run['garment']}__{run['method']}.abc"} for run in job["runs"]]
    if len({run["alembic"] for run in runs}) != len(runs):
        raise SystemExit("two runs have the same garment and method")

    save_projects = job.get("save_projects", True)
    if job["experiment"] == "end_to_end":  # every run has its own scene
        scenes = [[run] for run in runs]
        projects = [run["alembic"][: -len(".abc")] + ".zprj" for run in runs]
    elif job["experiment"] == "physics_ablation":  # one scene per garment, saved after its last fabric
        garment_order = list(dict.fromkeys(run["garment"] for run in runs))
        runs.sort(key=lambda run: garment_order.index(run["garment"]))
        scenes = [list(group) for _, group in groupby(runs, key=lambda run: run["garment"])]
        projects = [f"{output}/{scene[0]['garment']}.zprj" for scene in scenes]
        for scene in scenes:
            if len({run["mesh"] for run in scene}) != 1:
                raise SystemExit(f"{scene[0]['garment']}: all runs of a physics ablation need the same mesh")
    else:
        raise SystemExit("experiment must be end_to_end or physics_ablation")
    if save_projects:
        for scene, project in zip(scenes, projects):
            scene[-1]["project"] = project
    return settings, scenes


def is_done(run):
    files = [(run["alembic"], 1e6)] + ([(run["project"], 1e5)] if "project" in run else [])
    return all(os.path.exists(path) and os.path.getsize(path) > min_bytes for path, min_bytes in files)


def print_status(settings, scenes):
    paths = {settings["base_project"], *(run[key] for scene in scenes for run in scene for key in ("mesh", "fabric"))}
    for path in sorted(p for p in paths if not os.path.exists(p)):
        print(f"missing: {path}")
    for scene in scenes:
        for run in scene:
            print(f"{'done' if is_done(run) else 'to do'}: {run['garment']} {run['method']}")


# ---------------------------------------------------------------- driving MD

def run_gui(module, *args, timeout):
    """Run a script from gui/ in its own process, because calls into the MD window can hang."""
    for attempt in range(1, 7):
        try:
            process = subprocess.run([sys.executable, "-m", f"gui.{module}", *args], cwd=HERE, capture_output=True,
                                     text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            log(f"    {module}: attempt {attempt} timed out")
            time.sleep(10)
            continue
        if process.returncode == 0:
            return
        log(f"    {module}: attempt {attempt} failed: {(process.stdout + process.stderr).strip()[-200:]}")
        time.sleep(5)
    raise RuntimeError(f"{module} failed 6 times")


def run_step(step, settings, run, **extra):
    """Run one step of md_simulate.py and return its result."""
    from gui.windows import dismiss_information

    STEP_JOB.write_text(json.dumps({"step": step, **settings, **run, **extra}, indent=1), encoding="utf-8")
    STEP_RESULT.unlink(missing_ok=True)
    run_gui("run_script", str(MD_SCRIPT), str(MD_LOG), timeout=180)
    for i in range(240):  # 20 minutes
        if STEP_RESULT.exists():
            time.sleep(1)  # until it is written completely
            result = json.loads(STEP_RESULT.read_text(encoding="utf-8"))
            if not result["ok"]:
                raise RuntimeError(result["error"].strip().splitlines()[-1])  # all of it is in md.log
            return result
        if i % 6 == 5:
            dismiss_information()  # such a message blocks the script in MD
        time.sleep(5)
    raise RuntimeError("MD returned no result")


def simulate_scene(settings, scene):
    run_step("load", settings, scene[0])
    # After a project is opened from a script, the avatar keeps the pose of the frame it was saved at, also when the
    # current frame is set to 0. Only this button updates it. Without it, the garment is dropped onto a wrong pose, or
    # nothing is recorded.
    run_gui("go_to_start", timeout=120)
    bound_fabric = None
    for i, run in enumerate(scene):
        started = time.time()
        result = run_step("swap" if i else "first", settings, run, bound_fabric=bound_fabric,
                          fabrics_follow=len(scene) > 1)
        bound_fabric = result["fabric_name"]
        seconds = round(time.time() - started, 1)
        with open(WORK_DIR / "runs.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({**run, **result, "seconds": seconds}) + "\n")
        fell = result["fell_at_frame"]
        log(f"  {run['garment']} {run['method']}: ok, {seconds:.0f} s" + (f", FELL at frame {fell}" if fell else ""))


def take_lock():
    """Two drivers in one MD window give wrong results without an error."""
    if LOCK.exists():
        pid = int(LOCK.read_text())
        if pid != os.getpid() and psutil.pid_exists(pid):
            raise SystemExit(f"process {pid} is already driving MD; stop it, or delete {LOCK} if it is another program")
    LOCK.write_text(str(os.getpid()))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("job", type=Path)
    parser.add_argument("--garments", nargs="+", help="only these garments")
    parser.add_argument("--status", action="store_true", help="list the runs and missing files, then stop")
    args = parser.parse_args()

    settings, scenes = load_job(args.job)
    if args.garments:
        scenes = [scene for scene in scenes if scene[0]["garment"] in args.garments]
    if args.status:
        return print_status(settings, scenes)

    WORK_DIR.mkdir(exist_ok=True)
    take_lock()
    failed = 0
    try:
        log(f"{settings.get('name', args.job.stem)}: frames 0-{settings['end_frame']:g}. The base project must be set "
            f"to {settings['fps']} fps and time warp {settings['time_warp']:g}; this is not checked.")
        for scene in scenes:
            # The fabrics of an ablation continue from the open scene, so an incomplete garment is simulated again.
            if all(is_done(run) for run in scene):
                continue
            log(f"{scene[0]['garment']} ({', '.join(run['method'] for run in scene)})")
            try:
                simulate_scene(settings, scene)
            except RuntimeError as error:  # continue with the next garment
                failed += 1
                log(f"  FAILED: {error}")
    finally:
        LOCK.unlink(missing_ok=True)
    log(f"finished, {failed} failed")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
