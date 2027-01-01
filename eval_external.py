"""Evaluate the saved fold models of a finished run on an external test set.

    python eval_external.py --run runs/convnext_tiny --external-manifest external/manifest.csv \
        --external-root C:/datasets/external

Needs a run trained with --save-weights. Writes ext_<tag>.npz and external_summary.json into the run folder,
in the same format as train.py --external-manifest, so new photo sets can be tested later without retraining.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from mcfnet.model import build_model
from train import evaluate_external, load_external


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--run", required=True)
    a.add_argument("--external-manifest", required=True)
    a.add_argument("--external-root", default=None)
    a.add_argument("--out-name", default="ext", help="prefix of the output files")
    a.add_argument("--out-dir", default=None, help="where to write the outputs (default: the run folder)")
    a.add_argument("--cache-dir", default="cache_eval", help="where to cache the letterboxed external images")
    a.add_argument("--workers", type=int, default=0)
    a.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    cli = a.parse_args()

    run = Path(cli.run)
    args = SimpleNamespace(**json.load(open(run / "args.json")))
    args.external_manifest, args.external_root = cli.external_manifest, cli.external_root
    args.workers, args.device = cli.workers, cli.device
    args.cache_dir = cli.cache_dir
    out = Path(cli.out_dir) if cli.out_dir else run
    out.mkdir(parents=True, exist_ok=True)
    classes = json.load(open(run / "dataset.json"))["classes"]
    ext = load_external(args, classes)

    kw = {}
    if args.arch == "mcfnet":
        kw = dict(backbone=args.backbone, cues=args.cues.split(","), cue_drop=args.cue_drop, use_mask=not args.no_mask)
    summary = {}
    for wf in sorted((run / "weights").glob("*.pt")):
        model = build_model(args.arch, len(classes), pretrained=False, **kw)
        sd = torch.load(wf, map_location="cpu")
        model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd.items()})
        model.to(cli.device).eval()
        prob, prob1, y, ids = evaluate_external(model, ext, args)
        np.savez(out / f"{cli.out_name}_{wf.stem}.npz", prob=prob, prob_no_tta=prob1, y=y, ids=ids)
        summary[wf.stem] = {"acc": 100 * float((prob.argmax(1) == y).mean()),
                            "acc_no_tta": 100 * float((prob1.argmax(1) == y).mean())}
        print(f"{wf.stem}: external acc {summary[wf.stem]['acc']:.2f}", flush=True)
    if not summary:
        raise SystemExit(f"no weights in {run / 'weights'}: train with --save-weights")
    json.dump(summary, open(out / f"{cli.out_name}_summary.json", "w"), indent=2)


if __name__ == "__main__":
    main()
