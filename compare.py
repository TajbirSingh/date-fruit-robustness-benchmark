"""
Summary table + paired significance between runs that share seeds/folds.

  python compare.py runs/mcfnet runs/paper_densenet_se runs/vgg19 ...

The first run is the reference; each other run is compared to it with an exact McNemar test
on the pooled out-of-fold predictions (same images, same folds).
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest


def load_oof(d):
    out = {}
    for f in sorted(Path(d).glob("oof_*.npz")):
        z = np.load(f)
        out[f.stem[4:]] = (z["ids"], z["prob"].argmax(1), z["y"])
    return out


def mcnemar(ref, other):
    b = c = 0
    for tag in sorted(set(ref) & set(other)):
        i1, p1, y1 = ref[tag]
        i2, p2, y2 = other[tag]
        o1, o2 = np.argsort(i1), np.argsort(i2)
        assert (i1[o1] == i2[o2]).all(), f"fold {tag} differs between runs"
        r_ok, o_ok = p1[o1] == y1[o1], p2[o2] == y2[o2]
        b += int((r_ok & ~o_ok).sum()); c += int((~r_ok & o_ok).sum())
    p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    return b, c, p


def main(runs):
    ref = load_oof(runs[0])
    print("| run | acc | macro-P | macro-R | macro-F1 | kappa | ECE | robust acc | ref-only correct / other-only correct | McNemar p |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in runs:
        s = json.load(open(Path(r) / "summary.json"))
        f = lambda k: f"{s[k][0]:.2f} ± {s[k][1]:.2f}"
        rob = f"{s['robustness_mean_acc']:.2f}" if "robustness_mean_acc" in s else "-"
        if r == runs[0]:
            sig = "reference", "-"
        else:
            b, c, p = mcnemar(ref, load_oof(r))
            sig = f"{b} / {c}", f"{p:.2e}"
        print(f"| {Path(r).name} | {f('acc')} | {f('precision')} | {f('recall')} | {f('f1')} | "
              f"{s['kappa'][0]:.4f} | {s['ece'][0]:.2f} | {rob} | {sig[0]} | {sig[1]} |")


if __name__ == "__main__":
    main(sys.argv[1:])
