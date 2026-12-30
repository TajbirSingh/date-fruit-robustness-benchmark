"""
Train / evaluate MCF-Net or a baseline under a leakage-safe protocol.

  python train.py --data /path/to/dataset --arch mcfnet --out runs/mcfnet
  python train.py --data ... --arch timm:densenet121+se --opt nadam --lr 2e-3 --out runs/paper_densenet_se
  python train.py --data ... --arch mcfnet --cues global,texture,color --out runs/abl_no_shape

Protocol: near-duplicate-grouped, stratified K-fold, repeated over seeds. Fixed epoch budget,
no model selection on the test fold. Final weights = EMA. Out-of-fold predictions are saved for
paired significance tests (compare.py).
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, cohen_kappa_score, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit
from torch.utils.data import DataLoader

from mcfnet.data import (CORRUPTIONS, MEAN, STD, DateDataset, corrupt, duplicate_groups,
                         load_cached, scan)
from mcfnet.model import build_model


def get_args():
    a = argparse.ArgumentParser()
    a.add_argument("--data", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--arch", default="mcfnet")
    a.add_argument("--backbone", default="convnext_tiny.fb_in22k_ft_in1k")
    a.add_argument("--cues", default="global,texture,color,shape")
    a.add_argument("--no-mask", action="store_true", help="ablation: uniform mask (no foreground head)")
    a.add_argument("--cue-drop", type=float, default=0.15)
    a.add_argument("--no-pretrained", action="store_true")
    a.add_argument("--split", choices=["cv", "holdout"], default="cv",
                   help="cv = grouped stratified K-fold; holdout = single 80/20 split like the paper")
    a.add_argument("--folds", type=int, default=5)
    a.add_argument("--seeds", default="0,1,2")
    a.add_argument("--max-folds", type=int, default=0, help="debug: stop after N folds")
    a.add_argument("--splits", default=None,
                   help="splits.json from export_splits.py: reuse another machine's exact folds (e.g. on Kaggle)")
    a.add_argument("--resume", action="store_true",
                   help="skip folds already saved in <out>/results.json (rerun the exact same command)")
    a.add_argument("--epochs", type=int, default=40)
    a.add_argument("--warmup", type=int, default=3)
    a.add_argument("--img", type=int, default=384)
    a.add_argument("--cache-img", type=int, default=0, help="stored resolution (default = --img)")
    a.add_argument("--bs", type=int, default=24)
    a.add_argument("--opt", choices=["adamw", "adam", "nadam"], default="adamw")
    a.add_argument("--lr", type=float, default=1e-4, help="backbone lr; new modules use 10x")
    a.add_argument("--wd", type=float, default=0.05)
    a.add_argument("--smooth", type=float, default=0.1)
    a.add_argument("--w-mask", type=float, default=0.2)
    a.add_argument("--w-aux", type=float, default=0.1)
    a.add_argument("--ema", type=float, default=0.999)
    a.add_argument("--tta", type=int, default=8, choices=[1, 2, 4, 8])
    a.add_argument("--robust", action="store_true", help="also evaluate on synthetic corruptions")
    a.add_argument("--workers", type=int, default=4)
    a.add_argument("--cache-dir", default="cache", help="needed on Windows for multi-worker loading")
    a.add_argument("--save-weights", action="store_true",
                   help="save the final (EMA) model of every fold as weights/<tag>.pt (fp16)")
    a.add_argument("--external-manifest", default=None,
                   help="CSV (path,label,source) of external test images; every fold model is evaluated on them")
    a.add_argument("--external-root", default=None, help="folder that the manifest's paths are relative to")
    a.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return a.parse_args()


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


# --------------------------------------------------------------------------- metrics
def metrics(y, prob):
    pred = prob.argmax(1)
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    conf = prob.max(1)
    bins = np.linspace(0, 1, 16)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        sel = (conf > lo) & (conf <= hi)
        if sel.any():
            ece += sel.mean() * abs((pred[sel] == y[sel]).mean() - conf[sel].mean())
    return dict(acc=100 * accuracy_score(y, pred), precision=100 * p, recall=100 * r, f1=100 * f,
                kappa=cohen_kappa_score(y, pred), ece=100 * ece)


# --------------------------------------------------------------------------- train / eval
def make_optimizer(model, args):
    bb, new = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (bb if n.startswith(("backbone.", "net.")) else new).append(p)
    groups = [dict(params=bb, lr=args.lr), dict(params=new, lr=args.lr * 10)]
    if args.opt == "adamw":
        return torch.optim.AdamW(groups, weight_decay=args.wd)
    if args.opt == "nadam":
        return torch.optim.NAdam(groups, weight_decay=0.0)
    return torch.optim.Adam(groups, weight_decay=0.0)


def loss_fn(out, y, msk, args):
    loss = F.cross_entropy(out["logits"], y, label_smoothing=args.smooth)
    if out["aux"]:
        loss = loss + args.w_aux * sum(F.cross_entropy(l, y, label_smoothing=args.smooth)
                                       for l in out["aux"].values()) / len(out["aux"])
    if out["mask_logits"] is not None and args.w_mask > 0 and not args.no_mask:
        ml = out["mask_logits"]
        tgt = F.interpolate(msk, size=ml.shape[-2:], mode="area")
        loss = loss + args.w_mask * F.binary_cross_entropy_with_logits(ml, tgt)
    return loss


def tta_views(x, n):
    views = [x]
    if n >= 2: views.append(torch.flip(x, [3]))
    if n >= 4: views += [torch.rot90(x, 1, [2, 3]), torch.rot90(x, 3, [2, 3])]
    if n >= 8: views += [torch.flip(torch.rot90(x, k, [2, 3]), [2]) for k in (0, 1, 2)] + [torch.rot90(x, 2, [2, 3])]
    return views[:n]


@torch.no_grad()
def predict(model, loader, device, tta=1, corruption=("none", 0)):
    model.eval()
    probs, ys, ids = [], [], []
    mean, std = MEAN.to(device), STD.to(device)
    for x, _, y, i in loader:
        x = x.to(device)
        if corruption[0] != "none":
            x = (corrupt(x * std + mean, *corruption) - mean) / std
        with torch.autocast(device_type=device.split(":")[0], enabled=device.startswith("cuda")):
            p = sum(F.softmax(model(v)["logits"].float(), 1) for v in tta_views(x, tta)) / tta
        probs.append(p.cpu()); ys.append(y); ids.append(i)
    return torch.cat(probs).numpy(), torch.cat(ys).numpy(), torch.cat(ids).numpy()


class EMA:
    """EMA of weights and buffers with warm-up: decay = min(d, (1+n)/(10+n))."""

    def __init__(self, model, decay):
        import copy
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.decay, self.n = decay, 0

    @torch.no_grad()
    def update_parameters(self, model):
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        for e, m in zip(self.module.state_dict().values(), model.state_dict().values()):
            if e.dtype.is_floating_point:
                e.mul_(d).add_(m.detach(), alpha=1 - d)
            else:
                e.copy_(m)


def load_external(args, classes):
    """Read the external-test manifest and cache its images like the training data (letterboxed)."""
    import csv
    rows = list(csv.DictReader(open(args.external_manifest, newline="", encoding="utf-8")))
    cidx = {c: i for i, c in enumerate(classes)}
    bad = sorted({r["label"] for r in rows} - set(cidx))
    if bad:
        raise SystemExit(f"external labels not among the training classes {classes}: {bad}")
    root = Path(args.external_root or ".")
    paths = [str(root / r["path"]) for r in rows]
    labels = np.array([cidx[r["label"]] for r in rows])
    import hashlib
    h = hashlib.sha1(open(args.external_manifest, "rb").read()).hexdigest()[:8]
    imgs, masks, bgs = load_cached(paths, args.cache_img or args.img, args.cache_dir, tag=f"_ext{h}")
    print(f"external test set: {len(paths)} images from {sorted({r['source'] for r in rows})}")
    return imgs, masks, bgs, labels


def evaluate_external(model, ext, args):
    """Class probabilities of one model on the external images (with and without TTA)."""
    imgs, masks, bgs, labels = ext
    ds = DateDataset(imgs, masks, bgs, labels, np.arange(len(labels)), False, args.img)
    dl = DataLoader(ds, args.bs, shuffle=False, num_workers=args.workers)
    prob, y, ids = predict(model, dl, args.device, tta=args.tta)
    prob1, _, _ = predict(model, dl, args.device, tta=1)
    return prob, prob1, y, ids


def run_fold(args, data, tr_idx, te_idx, n_cls, seed, tag, out_dir, ext=None):
    imgs, masks, bgs, labels = data
    seed_all(seed)
    dev = args.device
    ds_tr = DateDataset(imgs, masks, bgs, labels, tr_idx, True, args.img)
    ds_te = DateDataset(imgs, masks, bgs, labels, te_idx, False, args.img)
    dl_tr = DataLoader(ds_tr, args.bs, shuffle=True, drop_last=len(ds_tr) > args.bs, num_workers=args.workers,
                       pin_memory=dev.startswith("cuda"), persistent_workers=args.workers > 0)
    dl_te = DataLoader(ds_te, args.bs, shuffle=False, num_workers=args.workers)

    kw = {}
    if args.arch == "mcfnet":
        kw = dict(backbone=args.backbone, cues=args.cues.split(","), cue_drop=args.cue_drop,
                  use_mask=not args.no_mask)
    model = build_model(args.arch, n_cls, pretrained=not args.no_pretrained, **kw).to(dev)
    ema = EMA(model, args.ema)
    opt = make_optimizer(model, args)
    steps = args.epochs * len(dl_tr)
    warm = args.warmup * len(dl_tr)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    scaler = torch.amp.GradScaler(enabled=dev.startswith("cuda"))

    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        tot, nb = 0.0, 0
        for x, m, y, _ in dl_tr:
            x, m, y = x.to(dev, non_blocking=True), m.to(dev), y.to(dev)
            with torch.autocast(device_type=dev.split(":")[0], enabled=dev.startswith("cuda")):
                out = model(x)
                loss = loss_fn(out, y, m, args)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update(); sched.step()
            ema.update_parameters(model)
            tot += loss.item(); nb += 1
        print(f"[{tag}] epoch {ep + 1}/{args.epochs} loss {tot / max(nb, 1):.4f} ({time.time() - t0:.0f}s)", flush=True)

    final = ema.module
    prob, y, ids = predict(final, dl_te, dev, tta=args.tta)
    res = {"tag": tag, "seed": seed, "n_test": len(y), **metrics(y, prob),
           "confusion": confusion_matrix(y, prob.argmax(1), labels=list(range(n_cls))).tolist()}
    prob1, _, _ = predict(final, dl_te, dev, tta=1)
    res["acc_no_tta"] = 100 * (prob1.argmax(1) == y).mean()
    if args.robust:
        res["robustness"] = {}
        for c in CORRUPTIONS:
            for s in (1, 2, 3):
                pc, yc, _ = predict(final, dl_te, dev, tta=1, corruption=(c, s))
                res["robustness"][f"{c}@{s}"] = 100 * (pc.argmax(1) == yc).mean()
    if args.arch == "mcfnet":
        attr = {c: [] for c in final.cues}
        mean, std = MEAN.to(dev), STD.to(dev)
        for x, _, _, _ in dl_te:
            for c, v in final.cue_attribution(x.to(dev)).items():
                attr[c].append(v.cpu())
        res["cue_attention"] = {c: float(torch.cat(v).mean()) for c, v in attr.items()}
    res["params_M"] = sum(p.numel() for p in final.parameters()) / 1e6
    if ext is not None:
        pe, pe1, ye, ie = evaluate_external(final, ext, args)
        np.savez(out_dir / f"ext_{tag}.npz", prob=pe, prob_no_tta=pe1, y=ye, ids=ie)
        res["external_acc"] = 100 * float((pe.argmax(1) == ye).mean())
        res["external_acc_no_tta"] = 100 * float((pe1.argmax(1) == ye).mean())
        print(f"[{tag}] external acc {res['external_acc']:.2f} (no TTA {res['external_acc_no_tta']:.2f})", flush=True)
    if args.save_weights:
        (out_dir / "weights").mkdir(exist_ok=True)
        sd = {k: (v.half() if v.is_floating_point() else v) for k, v in final.state_dict().items()}
        torch.save(sd, out_dir / "weights" / f"{tag}.pt")
    np.savez(out_dir / f"oof_{tag}.npz", prob=prob, y=y, ids=ids)
    print(f"[{tag}] acc {res['acc']:.2f} P {res['precision']:.2f} R {res['recall']:.2f} "
          f"F1 {res['f1']:.2f} kappa {res['kappa']:.4f} ECE {res['ece']:.2f}", flush=True)
    return res


def make_splits(split, folds, seed, labels, groups):
    if split == "cv":
        return StratifiedGroupKFold(folds, shuffle=True, random_state=seed).split(np.zeros(len(labels)), labels, groups)
    return StratifiedShuffleSplit(1, test_size=0.2, random_state=seed).split(np.zeros(len(labels)), labels)


def image_key(p):
    """Machine-independent id of an image: '<class folder>/<file name>'."""
    p = Path(p)
    return f"{p.parent.name}/{p.name}"


def reorder_to_splits(paths, shared):
    by_key = {image_key(p): p for p in paths}
    missing = [k for k in shared["keys"] if k not in by_key]
    if missing or len(by_key) != len(shared["keys"]):
        raise SystemExit(f"dataset differs from the one splits.json was made from: {len(missing)} missing, "
                         f"{len(by_key)} here vs {len(shared['keys'])} there; e.g. {missing[:3]}")
    paths = [by_key[k] for k in shared["keys"]]
    cidx = {c: i for i, c in enumerate(shared["classes"])}
    return paths, np.array([cidx[Path(p).parent.name] for p in paths]), shared["classes"]


def main():
    args = get_args()
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    old = out_dir / "args.json"
    if args.resume and old.exists():
        prev = json.load(open(old))
        diff = {k: (prev.get(k), v) for k, v in vars(args).items()
                if k not in ("resume", "workers", "device", "max_folds", "seeds") and prev.get(k) != v}
        diff = {k: v for k, v in diff.items() if k not in ("save_weights", "external_manifest", "external_root")}
        if diff:
            raise SystemExit(f"--resume with different settings than the saved run: {diff}")
    json.dump(vars(args), open(out_dir / "args.json", "w"), indent=2)
    paths, labels, classes = scan(args.data)
    print(f"{len(paths)} images, {len(classes)} classes: {classes}")
    shared = None
    if args.splits:
        shared = json.load(open(args.splits))
        paths, labels, classes = reorder_to_splits(paths, shared)
        print(f"using folds from {args.splits} (image order matched to the exporting machine)")
    imgs, masks, bgs = load_cached(paths, args.cache_img or args.img, args.cache_dir,
                                   tag="_shared" if shared else "")
    if shared:
        groups, n_pairs = None, shared.get("dup_pairs", -1)
    else:
        groups, n_pairs = duplicate_groups(imgs)
    print(f"near-duplicate pairs: {n_pairs}")
    json.dump({"classes": classes, "dup_pairs": int(n_pairs)}, open(out_dir / "dataset.json", "w"), indent=2)
    data = (imgs, masks, bgs, labels)
    ext = load_external(args, classes) if args.external_manifest else None

    results = []
    res_file = out_dir / "results.json"
    if args.resume and res_file.exists():
        results = [r for r in json.load(open(res_file)) if (out_dir / f"oof_{r['tag']}.npz").exists()]
        print(f"resuming: {len(results)} fold(s) already done: {[r['tag'] for r in results]}")
    finished = {r["tag"] for r in results}
    done = 0
    for seed in [int(s) for s in args.seeds.split(",")]:
        if shared:
            tests = shared[args.split][str(seed)]
            n = len(labels)
            splits = [(np.setdiff1d(np.arange(n), te), np.array(te)) for te in tests]
        else:
            splits = make_splits(args.split, args.folds, seed, labels, groups)
        for k, (tr, te) in enumerate(splits):
            tag = f"s{seed}_f{k}"
            if tag in finished:
                continue
            results.append(run_fold(args, data, tr, te, len(classes), seed, tag, out_dir, ext))
            json.dump(results, open(out_dir / "results.json", "w"), indent=2)
            done += 1
            if args.max_folds and done >= args.max_folds:
                break
        if args.max_folds and done >= args.max_folds:
            break

    keys = ["acc", "precision", "recall", "f1", "kappa", "ece", "acc_no_tta"]
    summ = {k: (float(np.mean([r[k] for r in results])), float(np.std([r[k] for r in results]))) for k in keys}
    if args.robust:
        rk = results[0]["robustness"].keys()
        summ["robustness_mean_acc"] = float(np.mean([np.mean(list(r["robustness"].values())) for r in results]))
        summ["robustness"] = {k: float(np.mean([r["robustness"][k] for r in results])) for k in rk}
    if ext is not None:
        for k in ("external_acc", "external_acc_no_tta"):
            v = [r[k] for r in results if k in r]
            if v:
                summ[k] = (float(np.mean(v)), float(np.std(v)))
    json.dump(summ, open(out_dir / "summary.json", "w"), indent=2)
    print("\n=== SUMMARY (mean ± std over folds x seeds) ===")
    for k in keys:
        print(f"{k:>11}: {summ[k][0]:.3f} ± {summ[k][1]:.3f}")


if __name__ == "__main__":
    main()
