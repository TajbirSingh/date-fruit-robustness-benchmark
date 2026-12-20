import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = 'figures'
os.makedirs(OUT, exist_ok=True)
R = 'results/'
plt.rcParams.update({  # Liberation Sans is metric-compatible with Arial; falls back to the default sans font if absent

    'font.family': 'Liberation Sans', 'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7.5,
    'ytick.labelsize': 7.5, 'legend.fontsize': 7.5, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6,
    'ytick.major.width': 0.6, 'lines.linewidth': 1.2, 'ps.fonttype': 42, 'pdf.fonttype': 42,
    'axes.spines.top': False, 'axes.spines.right': False})
MM = 1 / 25.4
W = 174 * MM
GREY, RED, BLUE, ORANGE, GREEN, NAVY = '#9a9a9a', '#c8423b', '#2f6fd0', '#e0702a', '#1f9e74', '#17306b'


def save(fig, name):
    fig.savefig(f'{OUT}/{name}.eps', bbox_inches='tight', pad_inches=0.02)
    fig.savefig(f'{OUT}/{name}.tif', dpi=600, bbox_inches='tight', pad_inches=0.02, pil_kwargs={'compression': 'tiff_lzw'})
    fig.savefig(f'{OUT}/{name}.png', dpi=300, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)


# ---------------------------------------------------------------- Fig 1
rows = [('80/20 split', None), ('DenseNet+attention, Adam', 1.08), ('DenseNet+attention, Nadam (proposed)', 0.80),
        ('EfficientNet', -0.19), ('GoogleNet', 0.52), ('HRNet', 0.59), ('MobileNet', -0.53), ('VGG, Nadam', -0.60),
        ('VGG, Adam', -0.18), ('Fivefold cross-validation', None), ('DenseNet+attention, Adam', 0.40),
        ('DenseNet+attention, Nadam (proposed)', 0.00), ('EfficientNet', 0.00), ('GoogleNet', 0.00), ('HRNet', 0.35),
        ('MobileNet', 0.00), ('VGG, Nadam', 0.00), ('VGG, Adam', 0.00)]
fig, ax = plt.subplots(figsize=(W, 105 * MM))
fig.subplots_adjust(left=0.33, right=0.97, top=0.95, bottom=0.11)
tr = ax.get_yaxis_transform()
y = 0; yt = []; yl = []
fmt = lambda v: ('+' if v > 0 else '\u2212' if v < 0 else '') + f'{abs(v):.2f}'
for name, v in rows:
    if v is None:
        ax.text(-0.02, y, name, fontweight='bold', va='center', ha='right', transform=tr); y -= 1; continue
    pos = v > 0
    ax.barh(y, v, height=0.62, color=RED if pos else GREY, hatch='////' if pos else None, edgecolor='white' if pos else GREY, linewidth=0)
    ax.text(v + (0.025 if v >= 0 else -0.025), y, fmt(v), va='center', ha='left' if v >= 0 else 'right', fontsize=7)
    yt.append(y); yl.append(name); y -= 1
ax.set_yticks(yt); ax.set_yticklabels(yl)
ax.axvline(0, color='#333', lw=0.8)
ax.set_xlim(-0.75, 1.25); ax.set_ylim(y + 0.4, 0.6)
ax.set_xticks([-0.5, 0, 0.5, 1.0]); ax.set_xticklabels(['\u22120.5', '0', '+0.5', '+1.0'])
ax.set_xlabel('Reported F1 minus upper bound of Eq. (1) (percentage points)')
ax.text(0.6, 0.35, 'Above zero: impossible', ha='center', fontsize=7.5, color='#444')
ax.tick_params(axis='y', length=0); ax.spines['left'].set_visible(False)
fig.savefig(f'{OUT}/Fig1.eps'); fig.savefig(f'{OUT}/Fig1.tif', dpi=600, pil_kwargs={'compression': 'tiff_lzw'}); fig.savefig(f'{OUT}/Fig1.png', dpi=300); plt.close(fig)

# ---------------------------------------------------------------- boxes helper
def box(ax, x, y, w, h, title, lines, hl=False, fs=7.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.2', lw=1.0 if hl else 0.7,
                                ec=BLUE if hl else '#8c8c80', fc='#e6eefb' if hl else 'white'))
    ax.text(x + w / 2, y + h - 3.2, title, ha='center', va='top', fontweight='bold', fontsize=fs + 0.5)
    for i, l in enumerate(lines):
        ax.text(x + w / 2, y + h - 7.6 - 3.6 * i, l, ha='center', va='top', fontsize=fs - 0.5, color='#333')


def arrow(ax, x1, y1, x2, y2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle='-|>', lw=0.7, color='#777', mutation_scale=7))


# ---------------------------------------------------------------- Fig 3
fig, ax = plt.subplots(figsize=(W, 58 * MM)); ax.set_xlim(0, 174); ax.set_ylim(0, 58); ax.axis('off')
bw, bh = 50, 19
xs = [2, 62, 122]
top = [('Dataset', ['1,658 images, 9 cultivars', 'letterboxed to 384 × 384 px'], False),
       ('Near-duplicate grouping', ['difference hash + pixel check', 'duplicates kept in one fold'], False),
       ('Grouped 5-fold split', ['stratified by cultivar', 'exported, reused everywhere'], True)]
bot = [('Statistical analysis', ['corrected t-test + Holm', 'ECE, robustness score R'], False),
       ('Held-out evaluation', ['clean images, 8-view TTA', '21 corruption conditions'], False),
       ('Training, per fold', ['fixed 40 epochs, weight EMA', 'no checkpoint selection'], False)]
for x, (t, l, h) in zip(xs, top): box(ax, x, 36, bw, bh, t, l, h)
for x, (t, l, h) in zip(xs, bot): box(ax, x, 3, bw, bh, t, l, h)
arrow(ax, 52, 45.5, 62, 45.5); arrow(ax, 112, 45.5, 122, 45.5); arrow(ax, 147, 36, 147, 22)
arrow(ax, 122, 12.5, 112, 12.5); arrow(ax, 62, 12.5, 52, 12.5)
save(fig, 'Fig3')

# ---------------------------------------------------------------- Fig 4
fig, ax = plt.subplots(figsize=(W, 112 * MM)); ax.set_xlim(0, 174); ax.set_ylim(0, 112); ax.axis('off')
box(ax, 0, 83, 26, 16, 'Input image', ['384 \u00d7 384 px'])
ax.add_patch(FancyBboxPatch((32, 4), 38, 104, boxstyle='round,pad=0,rounding_size=1.2', lw=0.7, ec='#8c8c80', fc='white'))
ax.text(51, 104.5, 'ConvNeXt-T', ha='center', va='top', fontweight='bold', fontsize=8.5)
ax.text(51, 100.5, 'backbone', ha='center', va='top', fontweight='bold', fontsize=8.5)
for yy, t in [(91, 'stage 1 \u00b7 stride 4'), (34.5, 'stage 3 \u00b7 stride 16'), (13, 'stage 4 \u00b7 stride 32')]:
    ax.text(51, yy, t, ha='center', va='center', fontsize=7, color='#333')
cue = [(89, 'Foreground mask head', ['Otsu pseudo-mask supervision', 'Removal: no effect'], False),
       (68, 'Shape cue', ['8 moments of the soft mask', 'Removal: +7 images (n.s.)'], False),
       (47, 'Colour cue', ['histogram of input pixels', 'Removal: no clear effect'], False),
       (26, 'Texture cue', ['covariance pooling, 64 \u00d7 64', 'Removal: no clear effect'], False),
       (5, 'Global cue', ['GeM pooling of stage 4', 'kept in all variants'], True)]
for yy, t, l, h in cue: box(ax, 76, yy, 46, 17, t, l, h)
ax.add_patch(FancyBboxPatch((128, 4), 26, 104, boxstyle='round,pad=0,rounding_size=1.2', lw=0.7, ec='#8c8c80', fc='white'))
for k, t in enumerate(['Cue-token', 'fusion']): ax.text(141, 66 - 4 * k, t, ha='center', va='top', fontweight='bold', fontsize=8.5)
for k, t in enumerate(['2-layer', 'transformer,', 'cue dropout', '0.15, auxiliary', 'cue heads']):
    ax.text(141, 56 - 3.6 * k, t, ha='center', va='top', fontsize=7, color='#333')
box(ax, 159, 47, 15, 14, '9', ['cultivars'])
arrow(ax, 26, 91, 32, 91)
arrow(ax, 70, 91, 76, 95); arrow(ax, 70, 34.5, 76, 34.5); arrow(ax, 70, 13, 76, 13)
arrow(ax, 99, 89, 99, 85)
for yy in (76.5, 55.5, 34.5, 13.5): arrow(ax, 122, yy, 128, yy)
arrow(ax, 154, 54, 159, 54)
fig.savefig(f'{OUT}/Fig4.eps', bbox_inches='tight', pad_inches=0.02); fig.savefig(f'{OUT}/Fig4.tif', dpi=600, bbox_inches='tight', pad_inches=0.02, pil_kwargs={'compression': 'tiff_lzw'}); fig.savefig(f'{OUT}/Fig4.png', dpi=300, bbox_inches='tight', pad_inches=0.02); plt.close(fig)

# ---------------------------------------------------------------- Fig 6
models = [('MCF-Net, global only', 99.28, 91.7), ('ConvNeXt-T + GeM', 99.40, 88.7), ('ConvNeXt-T', 99.76, 88.1),
          ('VGG19-BN', 99.82, 70.3), ('MobileNetV2', 99.52, 65.0), ('EfficientNet-B0', 99.64, 63.7),
          ('DenseNet121+SE (reference)', 99.64, 59.2)]
fig, ax = plt.subplots(figsize=(W, 72 * MM))
for i, (n, c, r) in enumerate(models):
    yy = -i
    ax.plot([r, c], [yy, yy], color='#c9c9c9', lw=1.6, zorder=1)
    ax.scatter([c], [yy], s=28, color=GREY, marker='s', zorder=2)
    ax.scatter([r], [yy], s=30, color=BLUE, marker='o', zorder=3)
    ax.text(r - 0.8, yy, f'{r:.1f}', ha='right', va='center', fontsize=7)
    ax.text(c + 0.8, yy, f'{c:.2f}', ha='left', va='center', fontsize=7)
ax.set_yticks([-i for i in range(len(models))]); ax.set_yticklabels([m[0] for m in models])
ax.set_xlim(50, 106); ax.set_xticks(range(50, 101, 10)); ax.set_xticklabels([f'{v}%' for v in range(50, 101, 10)])
ax.set_xlabel('Accuracy, mean of 5 out-of-fold test sets'); ax.tick_params(axis='y', length=0); ax.spines['left'].set_visible(False)
ax.grid(axis='x', color='#eee', lw=0.6); ax.set_axisbelow(True)
ax.scatter([], [], s=28, color=GREY, marker='s', label='Clean test images (8-view TTA)')
ax.scatter([], [], s=30, color=BLUE, marker='o', label='Mean over 21 corruption conditions (no TTA)')
ax.legend(loc='lower center', bbox_to_anchor=(0.45, 1.0), ncol=2, frameon=False)
save(fig, 'Fig6')

# ---------------------------------------------------------------- Fig 7
runs = [('ConvNeXt-T', 'kg_convnext_plain', BLUE, 'o', '-'), ('MCF-Net, global only', 'v3_global_only', ORANGE, 's', '--'),
        ('VGG19-BN', 'vgg19_adam', GREEN, '^', '-.'), ('DenseNet121+SE (ref.)', 'paper_densenet_se_nadam', NAVY, 'D', ':')]
fam = [('gaussian_noise', 'Gaussian noise'), ('blur', 'Blur'), ('brightness', 'Brightness'), ('contrast', 'Contrast'),
       ('color_temp', 'Colour cast'), ('jpeg', 'JPEG'), ('occlusion', 'Occlusion')]
S = {n: json.load(open(R + r + '/summary.json')) for n, r, *_ in runs}
fig, axs = plt.subplots(2, 4, figsize=(W, 92 * MM), sharey=True)
for k, (key, title) in enumerate(fam):
    ax = axs.flat[k]
    for n, r, col, mk, ls in runs:
        s = S[n]; ys = [s['acc_no_tta'][0]] + [s['robustness'][f'{key}@{j}'] for j in (1, 2, 3)]
        ax.plot(range(4), ys, color=col, marker=mk, ls=ls, ms=3.2, lw=1.1, label=n)
    ax.set_title(title, fontsize=8, fontweight='bold', loc='left')
    ax.set_xticks(range(4)); ax.set_xticklabels(['C', '1', '2', '3']); ax.set_ylim(0, 103); ax.set_yticks([0, 50, 100])
    ax.grid(axis='y', color='#eee', lw=0.6)
for ax in axs[:, 0]: ax.set_ylabel('Accuracy (%)')
for ax in axs[1, :3]: ax.set_xlabel('Severity')
lax = axs.flat[7]; lax.axis('off')
h, l = axs.flat[0].get_legend_handles_labels()
lax.legend(h, l, loc='center', frameon=False, fontsize=7.5)
fig.tight_layout(w_pad=0.6, h_pad=0.8)
save(fig, 'Fig7')
print('done')
