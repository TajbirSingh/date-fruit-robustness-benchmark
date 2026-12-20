"""
Export this machine's exact folds so another machine (e.g. Kaggle) trains and tests on the same images.

  python export_splits.py --data "C:\\datasets\\date_fruits" --check runs/mcfnet

Writes splits.json (CV seeds 0-2 and 80/20 holdout seeds 0-4). With --check, verifies the exported folds
are identical to the ones an existing run used.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from mcfnet.data import duplicate_groups, load_cached, scan
from train import image_key, make_splits

a = argparse.ArgumentParser()
a.add_argument("--data", required=True)
a.add_argument("--img", type=int, default=384)
a.add_argument("--cache-dir", default="cache")
a.add_argument("--folds", type=int, default=5)
a.add_argument("--out", default="splits.json")
a.add_argument("--check", default=None, help="a finished run folder to verify against")
args = a.parse_args()

paths, labels, classes = scan(args.data)
imgs, masks, bgs = load_cached(paths, args.img, args.cache_dir)
groups, n_pairs = duplicate_groups(imgs)
out = {"classes": classes, "keys": [image_key(p) for p in paths], "dup_pairs": int(n_pairs), "cv": {}, "holdout": {}}
assert len(set(out["keys"])) == len(paths), "two images share class/filename; cannot build machine-independent ids"
for seed in (0, 1, 2):
    out["cv"][str(seed)] = [te.tolist() for _, te in make_splits("cv", args.folds, seed, labels, groups)]
for seed in (0, 1, 2, 3, 4):
    out["holdout"][str(seed)] = [te.tolist() for _, te in make_splits("holdout", args.folds, seed, labels, groups)]
json.dump(out, open(args.out, "w"))
print(f"wrote {args.out}: {len(paths)} images, {len(classes)} classes, {n_pairs} near-duplicate pairs")

if args.check:
    ok = 0
    for f in sorted(Path(args.check).glob("oof_*.npz")):
        seed, k = f.stem[4:].split("_")
        split = json.load(open(Path(args.check) / "args.json"))["split"]
        te = sorted(out[split][seed[1:]][int(k[1:])])
        same = sorted(np.load(f)["ids"].tolist()) == te
        print(f"  {f.stem}: {'identical' if same else 'DIFFERENT'}")
        ok += same
    print("all folds match" if ok else "WARNING: mismatch, do not use this splits.json")
