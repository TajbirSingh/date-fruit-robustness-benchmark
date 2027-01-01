"""Reproduce Table 10 and Fig. 8 (independent external test on SODA photographs).

    python external/external_stats.py            # run from the repository root

Reads external/manifest_external.csv, the fold-model predictions in external/results/<run>/ and the synthetic
robustness of the original runs in results/. Confidence intervals: cluster bootstrap over fruits (10,000 resamples, seed 0).
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr, kendalltau

ROOT = Path(__file__).resolve().parent.parent
M = pd.read_csv(ROOT / "external/manifest_external.csv")
cls = json.load(open(ROOT / "external/results/convnext_tiny/dataset.json"))["classes"]
y = np.array([cls.index(l) for l in M.label])
MODELS = {  # name: (external run, original run with synthetic robustness)
    "DenseNet121+SE (reference recipe)": ("densenet121_se_reference", "paper_densenet_se_nadam"),
    "EfficientNet-B0": ("efficientnet_b0", "kg_efficientnet_b0"),
    "MobileNetV2": ("mobilenetv2", "kg_mobilenetv2"),
    "DenseNet121+SE (common recipe)": ("densenet121_se_common", "kg_densenet_se_common"),
    "VGG19-BN (reference recipe)": ("vgg19_bn_reference", "vgg19_adam"),
    "ConvNeXt-T": ("convnext_tiny", "kg_convnext_plain"),
    "ConvNeXt-T + GeM": ("convnext_tiny_gem", "kg_convnext_gem"),
    "MCF-Net (global only)": ("mcfnet_global_only", "v3_global_only"),
}

def probs(run, prefix):
    P = []
    for k in range(5):
        f = ROOT / f"external/results/{run}/{prefix}_s0_f{k}.npz"
        if not f.exists(): return None
        z = np.load(f); assert (z["ids"] == np.arange(len(M))).all() and (z["y"] == y).all(); P.append(z["prob"])
    return np.array(P)

rng = np.random.default_rng(0)
groups = M.fruit_group.values; U = np.unique(groups); IDX = {g: np.nonzero(groups == g)[0] for g in U}
BS = rng.integers(0, len(U), (10000, len(U)))
def ci(v, mask=None):
    mask = np.ones(len(v), bool) if mask is None else mask
    s = np.array([v[IDX[g]][mask[IDX[g]]].sum() for g in U]); n = np.array([mask[IDX[g]].sum() for g in U])
    d = s[BS].sum(1) / n[BS].sum(1) * 100
    return np.percentile(d, [2.5, 97.5])

rows, C = [], {}
prim = (M.subset == "primary").values
for no, (name, (run, orig)) in enumerate(MODELS.items(), 1):
    s = json.load(open(ROOT / f"results/{orig}/summary.json"))
    R = s["robustness_mean_acc"]; R = R[0] if isinstance(R, list) else R
    c = (probs(run, "ext").mean(0).argmax(1) == y).astype(float); C[name] = c
    lo, hi = ci(c)
    row = dict(no=no, model=name, clean_acc=round(s["acc"][0], 2), R=round(R, 1), external=round(c.mean() * 100, 1),
               external_ci=f"{lo:.1f}-{hi:.1f}", primary=round(c[prim].mean() * 100, 1),
               ajwa=round(c[M.label == "Ajwa"].mean() * 100, 1), non_ajwa=round(c[M.label != "Ajwa"].mean() * 100, 1))
    Pc = probs(run, "crop")
    if Pc is not None:
        cc = (Pc.mean(0).argmax(1) == y).astype(float); C[name + " | crop"] = cc; lo, hi = ci(cc)
        row.update(crop=round(cc.mean() * 100, 1), crop_ci=f"{lo:.1f}-{hi:.1f}")
    rows.append(row)
T = pd.DataFrame(rows)
pd.set_option("display.width", 200); print(f"{len(M)} photographs, {len(U)} fruits ({M.fruit_group[prim].nunique()} in the primary subset)\n")
print(T.to_string(index=False))
print("\nSpearman R vs external: rho=%.2f p=%.3f" % spearmanr(T.R, T.external))
print("Kendall  R vs external: tau=%.2f p=%.3f" % kendalltau(T.R, T.external))
print("Spearman R vs primary subset: rho=%.2f p=%.3f" % spearmanr(T.R, T.primary))
print("Spearman clean accuracy vs external: rho=%.2f p=%.3f" % spearmanr(T.clean_acc, T.external))
loo = [spearmanr(T.R.drop(i), T.external.drop(i))[0] for i in T.index]; print("leave-one-model-out rho: %.2f to %.2f" % (min(loo), max(loo)))

def diff(a, b):
    d = C[a] - C[b]; s = np.array([d[IDX[g]].sum() for g in U]); n = np.array([len(IDX[g]) for g in U]); dist = s[BS].sum(1) / n[BS].sum(1) * 100
    return f"{a} minus {b}: {d.mean()*100:+.1f} points (95% CI {np.percentile(dist, 2.5):+.1f} to {np.percentile(dist, 97.5):+.1f})"
print()
for a, b in [("MCF-Net (global only)", "ConvNeXt-T"), ("MCF-Net (global only)", "MobileNetV2"), ("ConvNeXt-T", "VGG19-BN (reference recipe)"),
             ("ConvNeXt-T", "DenseNet121+SE (reference recipe)"), ("VGG19-BN (reference recipe)", "DenseNet121+SE (reference recipe)"),
             ("ConvNeXt-T | crop", "ConvNeXt-T"), ("VGG19-BN (reference recipe) | crop", "VGG19-BN (reference recipe)"),
             ("DenseNet121+SE (reference recipe) | crop", "DenseNet121+SE (reference recipe)"),
             ("ConvNeXt-T | crop", "VGG19-BN (reference recipe) | crop"), ("ConvNeXt-T | crop", "DenseNet121+SE (reference recipe) | crop")]:
    print(diff(a, b))
T.to_csv(ROOT / "external/table10.csv", index=False)

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(4.11, 3.0))
for _, r in T.iterrows():
    lo, hi = map(float, r.external_ci.split("-"))
    ax.errorbar(r.R, r.external, yerr=[[r.external - lo], [hi - r.external]], fmt="o", ms=4.5, color="#1f5fa8", ecolor="#9db8d9", elinewidth=0.8, zorder=3)
    ax.text(r.R + (1.1 if r.no in (3, 7, 8) else -1.1), r.external, str(r.no), fontsize=7, ha="center", va="center", color="#1f5fa8", fontweight="bold")
    if isinstance(r.get("crop_ci"), str):
        ax.annotate("", xy=(r.R + 0.35, r.crop), xytext=(r.R + 0.35, r.external + 0.8), arrowprops=dict(arrowstyle="-|>", lw=0.7, color="#c0392b", mutation_scale=6))
        ax.plot(r.R + 0.35, r.crop, "D", ms=4, mfc="white", mec="#c0392b", mew=1.0, zorder=4)
ax.set_xlabel("Mean accuracy under synthetic corruption, R (%)"); ax.set_ylabel("Accuracy on independent SODA photos (%)")
ax.set_xlim(55, 95); ax.set_ylim(0, 55); ax.spines[["top", "right"]].set_visible(False)
ax.plot([], [], "o", color="#1f5fa8", ms=4.5, label="Full photo (95% CI)"); ax.plot([], [], "D", mfc="white", mec="#c0392b", ms=4, label="Fruit-centred crop")
ax.legend(frameon=False, fontsize=6.5, loc="upper left"); fig.tight_layout(pad=0.3)
fig.savefig(ROOT / "external/Fig8.png", dpi=300); print("\nwrote external/table10.csv and external/Fig8.png")
