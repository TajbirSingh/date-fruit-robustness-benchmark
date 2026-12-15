"""
Kaggle runner: trains two configurations at once, one per GPU (Accelerator = "GPU T4 x2").
Edit DATA and JOBS, then in a notebook cell:   !python /kaggle/working/mcfnet/kaggle_run.py
All results go to /kaggle/working/mcfnet/runs/<name>/ (download them from the notebook's Output tab).
"""
import subprocess
import sys
from pathlib import Path

DATA = "/kaggle/input/date-fruit-image-dataset-in-controlled-environment"   # <- copy the exact path from the Input panel
SPLITS = "/kaggle/working/mcfnet/splits.json"

# (run name, extra arguments). Two per session: they run in parallel on GPU 0 and GPU 1.
JOBS = [
    ("abl_no_shape", ["--arch", "mcfnet", "--cues", "global,texture,color"]),
    ("abl_no_color", ["--arch", "mcfnet", "--cues", "global,texture,shape"]),
]

root = Path(__file__).parent
procs = []
for gpu, (name, extra) in enumerate(JOBS[:2]):
    cmd = [sys.executable, "train.py", "--data", DATA, "--splits", SPLITS, "--robust", "--seeds", "0",
           "--workers", "2", "--resume", "--cache-dir", f"cache{gpu}", "--out", f"runs/{name}", *extra]
    log = open(root / f"log_{name}.txt", "a")
    procs.append((name, subprocess.Popen(cmd, cwd=root, stdout=log, stderr=subprocess.STDOUT,
                                         env={**__import__("os").environ, "CUDA_VISIBLE_DEVICES": str(gpu),
                                              "PYTHONUNBUFFERED": "1"})))
    print(f"started {name} on GPU {gpu}; log: {root / f'log_{name}.txt'}")
for name, p in procs:
    p.wait()
    print(f"{name} finished with exit code {p.returncode}")
    print(open(root / f"log_{name}.txt").read()[-1200:])
