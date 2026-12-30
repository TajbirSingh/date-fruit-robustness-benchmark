"""
Kaggle runner for the external test (Accelerator = "GPU T4 x2").

Retrains the paper's models on the released folds, saves every fold model (--save-weights) and tests each
fold model on the external photos (--external-manifest). Two queues run in parallel, one per GPU.

In a notebook cell (after adding the code, the date-fruit dataset and the external_test dataset as inputs):
    !python /kaggle/working/mcfnet/kaggle_external.py --part A
Edit DATA and EXT below if the Input panel shows other paths. Results: /kaggle/working/mcfnet/runs_ext/<name>/
"""
import argparse
import os
import subprocess
import sys
import threading
from pathlib import Path

DATA = "/kaggle/input/date-fruit-image-dataset-in-controlled-environment"   # <- training images
EXT = "/kaggle/input/external-test"                                         # <- folder holding manifest.csv
SPLITS = "splits/splits.json"

REF_VGG = ["--arch", "timm:vgg19_bn", "--opt", "adam", "--lr", "1e-4"]
REF_DN = ["--arch", "timm:densenet121+se", "--opt", "nadam", "--lr", "2e-3"]
CNX = "timm:convnext_tiny.fb_in22k_ft_in1k"

# part -> (queue for GPU 0, queue for GPU 1); each job = (run name, extra arguments)
PARTS = {
    "A": ([("convnext_tiny", ["--arch", CNX]),
           ("densenet121_se_reference", REF_DN)],
          [("vgg19_bn_reference", REF_VGG)]),
    "B": ([("efficientnet_b0", ["--arch", "timm:efficientnet_b0"]),
           ("mobilenetv2", ["--arch", "timm:mobilenetv2_100"]),
           ("mcfnet_global_only", ["--arch", "mcfnet", "--cues", "global", "--no-mask"])],
          [("convnext_tiny_gem", ["--arch", CNX + "+gem"]),
           ("densenet121_se_common", ["--arch", "timm:densenet121+se"])]),
    "C": ([("vgg19_bn_common", ["--arch", "timm:vgg19_bn"])],
          [("mcfnet_full", ["--arch", "mcfnet"])]),
}


def find_manifest(ext):
    hits = sorted(Path(ext).rglob("manifest.csv"))
    if not hits:
        raise SystemExit(f"no manifest.csv under {ext}: check EXT against the Input panel")
    return hits[0]


def run_queue(gpu, jobs, root, manifest):
    for name, extra in jobs:
        cmd = [sys.executable, "train.py", "--data", DATA, "--splits", SPLITS, "--seeds", "0",
               "--workers", "2", "--resume", "--cache-dir", f"cache{gpu}", "--out", f"runs_ext/{name}",
               "--save-weights", "--external-manifest", str(manifest), "--external-root", str(manifest.parent),
               *extra]
        log = open(root / f"log_{name}.txt", "a")
        print(f"[GPU {gpu}] start {name}", flush=True)
        p = subprocess.run(cmd, cwd=root, stdout=log, stderr=subprocess.STDOUT,
                           env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONUNBUFFERED": "1"})
        print(f"[GPU {gpu}] {name} finished with exit code {p.returncode}", flush=True)
        print(open(root / f"log_{name}.txt").read()[-800:], flush=True)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--part", choices=sorted(PARTS), required=True)
    a.add_argument("--data", default=None, help="override DATA")
    a.add_argument("--ext", default=None, help="override EXT")
    args = a.parse_args()
    part = args.part
    global DATA
    DATA = args.data or DATA
    root = Path(__file__).resolve().parent
    manifest = find_manifest(args.ext or EXT)
    print(f"external manifest: {manifest}")
    threads = [threading.Thread(target=run_queue, args=(g, q, root, manifest)) for g, q in enumerate(PARTS[part])]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    # one small zip of results without weights, one of the weights (download both from the Output tab)
    subprocess.run(["zip", "-qr", f"/kaggle/working/results_part{part}.zip", "runs_ext", "-x", "*/weights/*"], cwd=root)
    subprocess.run(["zip", "-qr", f"/kaggle/working/weights_part{part}.zip", "runs_ext", "-i", "*/weights/*"], cwd=root)
    print("done: download results_part%s.zip and weights_part%s.zip from the Output tab" % (part, part))


if __name__ == "__main__":
    main()
