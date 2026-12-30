"""Reproduce the cross-validation-aware statistics reported in the paper (Tables 6, 8, 9 and Table A1).

Uses the per-fold results in results/<run>/results.json. The primary test is the corrected resampled
t-test of Nadeau and Bengio (2003): t = mean(d) / sqrt((1/k + n_test/n_train) * var(d)), df = k - 1.
Usage: python paper_stats.py
"""
import json, numpy as np
from scipy import stats

R = 'results/'
N = 1658


def folds(run):
    r = sorted([x for x in json.load(open(R + run + '/results.json')) if x['seed'] == 0], key=lambda x: x['tag'])
    acc = np.array([x['acc'] for x in r]); rob = np.array([np.mean(list(x['robustness'].values())) for x in r])
    return acc, rob, np.array([x['n_test'] for x in r])


def corrected(a, b, nt):
    d = a - b; k = len(d); s2 = d.var(ddof=1); rho = np.mean(nt / (N - nt))
    se = np.sqrt((1 / k + rho) * s2)
    if se == 0: return d.mean(), 1.0, (d.mean(), d.mean())
    t = d.mean() / se; h = stats.t.ppf(0.975, k - 1) * se
    return d.mean(), 2 * stats.t.sf(abs(t), k - 1), (d.mean() - h, d.mean() + h)


def holm(ps):
    ps = np.array(ps); o = np.argsort(ps); m = len(ps); out = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, min(1, (m - r) * ps[i])); out[i] = run
    return out


def family(title, pairs, metric):
    print(f'\n## {title}')
    res = []
    for ref, var in pairs:
        A, Ar, nt = folds(ref); B, Br, _ = folds(var)
        res.append((ref, var) + (corrected(B, A, nt) if metric == 'acc' else corrected(Br, Ar, nt)))
    adj = holm([r[3] for r in res])
    for (ref, var, m, p, ci), h in zip(res, adj):
        print(f'{var:24s} vs {ref:20s}  diff {m:+6.2f}  95% CI ({ci[0]:+.2f}, {ci[1]:+.2f})  p {p:.3f}  Holm p {h:.3f}')


C = 'kg_convnext_plain'
family('Table 6: clean accuracy vs ConvNeXt-T', [(C, r) for r in ['vgg19_adam', 'kg_efficientnet_b0',
       'paper_densenet_se_nadam', 'kg_mobilenetv2', 'kg_convnext_gem', 'v3_global_only']], 'acc')
family('Robustness vs ConvNeXt-T (ConvNeXt-T minus model shown as negative)', [(C, r) for r in ['vgg19_adam',
       'kg_efficientnet_b0', 'kg_mobilenetv2', 'paper_densenet_se_nadam', 'kg_densenet_se_common']], 'rob')
family('Table 8: ablation, clean accuracy', [('mcfnet', 'abl_no_shape'), ('mcfnet', 'abl_no_color'),
       ('abl_no_shape', 'v2_no_texture'), ('abl_no_shape', 'v2_no_mask'), (C, 'kg_convnext_gem'),
       (C, 'v3_global_texture'), (C, 'v3_global_only')], 'acc')
family('Table 9: reference vs common recipe (common minus reference)', [('vgg19_adam', 'kg_vgg19_common'),
       ('paper_densenet_se_nadam', 'kg_densenet_se_common')], 'rob')
print('\n## Table A1: errors / robustness per fold')
for name, run in [('VGG19-BN', 'vgg19_adam'), ('ConvNeXt-T', C), ('EfficientNet-B0', 'kg_efficientnet_b0'),
                  ('DenseNet121+SE (reference)', 'paper_densenet_se_nadam'), ('MobileNetV2', 'kg_mobilenetv2'),
                  ('ConvNeXt-T + GeM', 'kg_convnext_gem'), ('MCF-Net, global only', 'v3_global_only')]:
    a, r, nt = folds(run); e = np.round((100 - a) / 100 * nt).astype(int)
    print(f'{name:28s}', ' | '.join(f'{x} / {y:.1f}' for x, y in zip(e, r)), f'| {e.sum()} / {r.mean():.1f}')
