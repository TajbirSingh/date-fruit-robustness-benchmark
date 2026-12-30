"""
MCF-Net: Mask-guided Cue-Fusion Network for fine-grained date-fruit cultivar recognition.

Four explicit, complementary cues are extracted under a jointly learned foreground mask
and fused by a small cue-token transformer:

  1. Global semantic cue  - mask-weighted GeM pooling of the last backbone stage.
  2. Texture cue          - mask-weighted second-order (covariance) pooling of a mid stage,
                            normalised with iterative matrix square root (Newton-Schulz).
                            Captures skin wrinkling / crystallisation statistics.
  3. Chromatic cue        - Learnable Chromatic Histogram (LCH): pixels are projected onto
                            learnable colour axes and soft-binned with learnable Gaussian
                            kernels, weighted by the mask (background paper ignored).
  4. Geometric cue        - Differentiable shape moments of the soft mask (area, axis lengths,
                            elongation, compactness). Because the dataset is captured at a
                            fixed camera distance, absolute size is informative, so the
                            training pipeline is scale-preserving.

Fusion: [CLS, g, t, c, s] tokens + cue-type embeddings -> 2-layer transformer encoder.
Training-time "cue dropout" masks whole cue tokens so that no single cue dominates, and
per-cue auxiliary heads provide deep supervision. CLS->cue attention gives per-image
cue attribution (interpretability).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


# --------------------------------------------------------------------------- utilities
def masked_gem(x, m, p=3.0, eps=1e-6):
    """x: B,C,H,W  m: B,1,H,W in [0,1]."""
    w = m / (m.sum(dim=(2, 3), keepdim=True) + eps)
    return (x.clamp(min=eps).pow(p) * w).sum(dim=(2, 3)).pow(1.0 / p)


def newton_schulz_sqrt(A, iters=5):
    """Batched matrix square root of SPD matrices (iSQRT-COV, Li et al., CVPR 2018)."""
    B, n, _ = A.shape
    I = torch.eye(n, device=A.device, dtype=A.dtype).expand(B, n, n)
    normA = A.diagonal(dim1=1, dim2=2).sum(-1).view(B, 1, 1)  # trace
    Y = A / normA
    Z = I.clone()
    T = 0.5 * (3.0 * I - Y)  # first iteration unrolled
    Y, Z = Y.bmm(T), T
    for _ in range(iters - 2):
        T = 0.5 * (3.0 * I - Z.bmm(Y))
        Y, Z = Y.bmm(T), T.bmm(Z)
    Y = 0.5 * Y.bmm(3.0 * I - Z.bmm(Y))
    return Y * normA.sqrt()


# --------------------------------------------------------------------------- cue modules
class MaskHead(nn.Module):
    """Light foreground head on a stride-4/8 feature map; weakly supervised by pseudo-masks."""

    def __init__(self, c_in):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.GELU(),
            nn.Conv2d(64, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.GELU(),
            nn.Conv2d(32, 1, 1),
        )

    def forward(self, f):
        return self.net(f)  # logits


class TextureCue(nn.Module):
    """Mask-weighted covariance pooling + matrix sqrt normalisation."""

    def __init__(self, c_in, d_red=64, d_out=256):
        super().__init__()
        self.reduce = nn.Sequential(nn.Conv2d(c_in, d_red, 1, bias=False), nn.BatchNorm2d(d_red), nn.GELU())
        iu = torch.triu_indices(d_red, d_red)
        self.register_buffer("iu", iu, persistent=False)
        self.proj = nn.Sequential(nn.LayerNorm(iu.shape[1]), nn.Linear(iu.shape[1], d_out))

    def forward(self, f, m, eps=1e-5):
        with torch.autocast(device_type=f.device.type, enabled=False):  # SPD maths in fp32
            return self._forward(f.float(), m.float(), eps)

    def _forward(self, f, m, eps):
        x = self.reduce(f)                                        # B,d,H,W
        B, d, H, W = x.shape
        w = m.float().flatten(1)                                  # B,HW
        w = w / (w.sum(1, keepdim=True) + eps)
        X = x.flatten(2)                                          # B,d,HW
        mu = (X * w.unsqueeze(1)).sum(-1, keepdim=True)
        Xc = X - mu
        cov = (Xc * w.unsqueeze(1)).bmm(Xc.transpose(1, 2))       # B,d,d
        cov = cov + eps * torch.eye(d, device=x.device).unsqueeze(0)
        S = newton_schulz_sqrt(cov)
        v = S[:, self.iu[0], self.iu[1]]
        return self.proj(v)


class ChromaticCue(nn.Module):
    """Learnable Chromatic Histogram (LCH)."""

    def __init__(self, n_axes=8, n_bins=16, d_out=256):
        super().__init__()
        self.axes = nn.Conv2d(3, n_axes, 1)                       # learnable colour axes
        nn.init.orthogonal_(self.axes.weight.view(n_axes, 3))
        self.centers = nn.Parameter(torch.linspace(-2.5, 2.5, n_bins).repeat(n_axes, 1))  # A,K
        self.log_sigma = nn.Parameter(torch.full((n_axes, 1), math.log(5.0 / n_bins)))
        self.norm = nn.BatchNorm2d(n_axes, affine=False)
        self.proj = nn.Sequential(nn.LayerNorm(n_axes * n_bins), nn.Linear(n_axes * n_bins, d_out))

    def forward(self, img, m, eps=1e-6):
        x = F.interpolate(img, size=m.shape[-2:], mode="bilinear", align_corners=False)
        a = self.norm(self.axes(x)).flatten(2)                    # B,A,P
        c = self.centers.unsqueeze(0).unsqueeze(-1)               # 1,A,K,1
        s = self.log_sigma.exp().unsqueeze(0).unsqueeze(-1)       # 1,A,1,1
        k = torch.exp(-0.5 * ((a.unsqueeze(2) - c) / s) ** 2)     # B,A,K,P
        k = k / (k.sum(2, keepdim=True) + eps)                    # soft assignment per pixel
        w = m.flatten(1)
        w = (w / (w.sum(1, keepdim=True) + eps)).view(w.shape[0], 1, 1, -1)
        h = (k * w).sum(-1)                                       # B,A,K
        h = torch.sqrt(h + eps)                                   # Hellinger normalisation
        return self.proj(h.flatten(1))


class GeometricCue(nn.Module):
    """Differentiable shape descriptors from the soft mask."""

    N_FEAT = 8

    def __init__(self, d_out=256):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(self.N_FEAT, 64), nn.GELU(), nn.Linear(64, d_out))
        self.bn = nn.BatchNorm1d(self.N_FEAT)

    @staticmethod
    def descriptors(m, eps=1e-6):
        m = m.float()
        B, _, H, W = m.shape
        ys = torch.linspace(-1, 1, H, device=m.device).view(1, 1, H, 1)
        xs = torch.linspace(-1, 1, W, device=m.device).view(1, 1, 1, W)
        area = m.mean(dim=(1, 2, 3))
        msum = m.sum(dim=(1, 2, 3)) + eps
        cx = (m * xs).sum(dim=(1, 2, 3)) / msum
        cy = (m * ys).sum(dim=(1, 2, 3)) / msum
        dx = xs - cx.view(B, 1, 1, 1)
        dy = ys - cy.view(B, 1, 1, 1)
        mu20 = (m * dx * dx).sum(dim=(1, 2, 3)) / msum
        mu02 = (m * dy * dy).sum(dim=(1, 2, 3)) / msum
        mu11 = (m * dx * dy).sum(dim=(1, 2, 3)) / msum
        tr = mu20 + mu02
        disc = torch.sqrt(((mu20 - mu02) ** 2) / 4 + mu11 ** 2 + eps)
        l1 = tr / 2 + disc
        l2 = (tr / 2 - disc).clamp(min=eps)
        major, minor = torch.sqrt(l1), torch.sqrt(l2)
        elong = minor / (major + eps)
        gy, gx = torch.gradient(m, dim=(2, 3))
        perim = torch.sqrt(gx ** 2 + gy ** 2 + eps).sum(dim=(1, 2, 3)) / (H + W)
        compact = perim / (torch.sqrt(area) + eps)
        fill = area / (math.pi * major * minor + eps)             # solidity proxy vs fitted ellipse
        return torch.stack([area, torch.sqrt(area), major, minor, elong, perim, compact, fill], 1)

    def forward(self, m):
        return self.mlp(self.bn(self.descriptors(m)))


class CueFusion(nn.Module):
    def __init__(self, d=256, n_cues=4, depth=2, heads=4, cue_drop=0.15):
        super().__init__()
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.type_emb = nn.Parameter(torch.zeros(1, n_cues + 1, d))
        nn.init.trunc_normal_(self.cls, std=0.02)
        nn.init.trunc_normal_(self.type_emb, std=0.02)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(d, heads, dim_feedforward=2 * d, dropout=0.1,
                                       activation="gelu", batch_first=True, norm_first=True)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(d)
        self.cue_drop = cue_drop

    def forward(self, cues):
        B = cues[0].shape[0]
        tok = torch.cat([self.cls.expand(B, -1, -1)] + [c.unsqueeze(1) for c in cues], 1) + self.type_emb
        pad = None
        if self.training and self.cue_drop > 0:
            drop = torch.rand(B, len(cues), device=tok.device) < self.cue_drop
            all_dropped = drop.all(1)
            drop[all_dropped, 0] = False                          # keep >=1 cue
            pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=tok.device), drop], 1)
        for layer in self.layers:
            tok = layer(tok, src_key_padding_mask=pad)
        return self.norm(tok[:, 0])

    @torch.no_grad()
    def attribution(self, cues):
        """CLS->cue attention of the last layer, averaged over heads."""
        B = cues[0].shape[0]
        tok = torch.cat([self.cls.expand(B, -1, -1)] + [c.unsqueeze(1) for c in cues], 1) + self.type_emb
        for layer in self.layers[:-1]:
            tok = layer(tok)
        last = self.layers[-1]
        h = last.norm1(tok)
        _, attn = last.self_attn(h, h, h, need_weights=True, average_attn_weights=True)
        return attn[:, 0, 1:]                                     # B,n_cues


# --------------------------------------------------------------------------- full model
CUES = ("global", "texture", "color", "shape")


class MCFNet(nn.Module):
    def __init__(self, num_classes, backbone="convnext_tiny.fb_in22k_ft_in1k", pretrained=True,
                 d=256, cues=CUES, cue_drop=0.15, use_mask=True, drop_path=0.1):
        super().__init__()
        self.cues = tuple(cues)
        self.use_mask = use_mask
        self.backbone = timm.create_model(backbone, pretrained=pretrained, features_only=True,
                                          out_indices=(0, 2, 3), drop_path_rate=drop_path)
        ch = self.backbone.feature_info.channels()              # [stride4, stride16, stride32]
        self.mask_head = MaskHead(ch[0])
        heads = {}
        if "global" in self.cues:
            self.g_proj = nn.Sequential(nn.LayerNorm(ch[2]), nn.Linear(ch[2], d))
            self.gem_p = nn.Parameter(torch.tensor(3.0))
        if "texture" in self.cues:
            self.texture = TextureCue(ch[1], d_out=d)
        if "color" in self.cues:
            self.color = ChromaticCue(d_out=d)
        if "shape" in self.cues:
            self.shape = GeometricCue(d_out=d)
        for c in self.cues:
            heads[c] = nn.Linear(d, num_classes)
        self.aux_heads = nn.ModuleDict(heads)
        self.fusion = CueFusion(d, n_cues=len(self.cues), cue_drop=cue_drop)
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(d, num_classes))

    def _cue_tokens(self, img):
        f4, f16, f32 = self.backbone(img)
        mask_logits = self.mask_head(f4)
        m4 = torch.sigmoid(mask_logits) if self.use_mask else torch.ones_like(mask_logits)
        out = {}
        if "global" in self.cues:
            m32 = F.adaptive_avg_pool2d(m4, f32.shape[-2:])
            out["global"] = self.g_proj(masked_gem(f32, m32, p=self.gem_p.clamp(1, 6)))
        if "texture" in self.cues:
            m16 = F.adaptive_avg_pool2d(m4, f16.shape[-2:])
            out["texture"] = self.texture(f16, m16)
        if "color" in self.cues:
            out["color"] = self.color(img, m4)
        if "shape" in self.cues:
            out["shape"] = self.shape(m4)
        return [out[c] for c in self.cues], mask_logits

    def forward(self, img):
        tokens, mask_logits = self._cue_tokens(img)
        logits = self.head(self.fusion(tokens))
        aux = {c: self.aux_heads[c](t) for c, t in zip(self.cues, tokens)}
        return {"logits": logits, "aux": aux, "mask_logits": mask_logits}

    @torch.no_grad()
    def cue_attribution(self, img):
        tokens, _ = self._cue_tokens(img)
        return dict(zip(self.cues, self.fusion.attribution(tokens).unbind(1)))


# --------------------------------------------------------------------------- baselines
class SEHead(nn.Module):
    """Re-implementation of the paper's 'attention' (SE after DenseNet features) for fair comparison."""

    def __init__(self, c, r=16):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(c, c // r), nn.ReLU(), nn.Linear(c // r, c), nn.Sigmoid())

    def forward(self, x):
        return x * self.fc(x.mean((2, 3)))[:, :, None, None]


class TimmBaseline(nn.Module):
    def __init__(self, name, num_classes, pretrained=True, se=False, gem=False):
        super().__init__()
        self.gem = nn.Parameter(torch.tensor(3.0)) if gem else None
        self.net = timm.create_model(name, pretrained=pretrained, num_classes=0, global_pool="")
        c = self.net.num_features
        self.se = SEHead(c) if se else nn.Identity()
        self.fc = nn.Linear(c, num_classes)

    def forward(self, x):
        f = self.se(self.net.forward_features(x))
        if f.dim() == 4 and self.gem is not None:
            p = self.gem.clamp(1, 6)
            f = f.float().clamp(min=1e-6).pow(p).mean((2, 3)).pow(1.0 / p)
        elif f.dim() == 4:
            f = f.mean((2, 3))
        elif f.dim() == 3:
            f = f[:, 0]
        return {"logits": self.fc(f), "aux": {}, "mask_logits": None}


def build_model(arch, num_classes, pretrained=True, **kw):
    if arch == "mcfnet":
        return MCFNet(num_classes, pretrained=pretrained, **kw)
    if arch.startswith("timm:"):
        name = arch[5:]
        se, gem = name.endswith("+se"), name.endswith("+gem")
        return TimmBaseline(name.replace("+se", "").replace("+gem", ""), num_classes, pretrained, se=se, gem=gem)
    raise ValueError(arch)
