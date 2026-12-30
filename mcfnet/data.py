"""Data loading, pseudo-masks, near-duplicate grouping and scale-preserving augmentation."""
import math
import os
import random
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image, ImageFilter
from torch.utils.data import Dataset

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


# --------------------------------------------------------------------------- scanning
def scan(root):
    """Class = name of the image's parent folder. Works for any nesting depth."""
    paths = sorted(p for p in Path(root).rglob("*") if p.suffix.lower() in IMG_EXT)
    if not paths:
        raise FileNotFoundError(f"No images under {root}")
    classes = sorted({p.parent.name for p in paths})
    cidx = {c: i for i, c in enumerate(classes)}
    labels = [cidx[p.parent.name] for p in paths]
    return [str(p) for p in paths], np.array(labels), classes


# --------------------------------------------------------------------------- preprocessing
def letterbox(img, size, fill):
    """Resize the longer side to `size` and pad to a square: keeps the fixed camera scale."""
    w, h = img.size
    s = size / max(w, h)
    img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)
    out = Image.new("RGB", (size, size), tuple(int(v) for v in fill))
    out.paste(img, ((size - img.size[0]) // 2, (size - img.size[1]) // 2))
    return out


def border_color(arr, k=8):
    b = np.concatenate([arr[:k].reshape(-1, 3), arr[-k:].reshape(-1, 3),
                        arr[:, :k].reshape(-1, 3), arr[:, -k:].reshape(-1, 3)])
    return np.median(b, 0)


def otsu(x):
    hist, edges = np.histogram(x, bins=256)
    p = hist / max(hist.sum(), 1)
    w0 = np.cumsum(p)
    mu = np.cumsum(p * edges[:-1])
    w1 = 1 - w0
    between = (mu[-1] * w0 - mu) ** 2 / (w0 * w1 + 1e-12)
    return edges[np.nanargmax(between)]


def pseudo_mask(arr):
    """Foreground = pixels far (in colour) from the background estimated on the image border."""
    bg = border_color(arr).astype(np.float32)
    d = np.linalg.norm(arr.astype(np.float32) - bg, axis=-1)
    m = (d > otsu(d)).astype(np.uint8) * 255
    im = Image.fromarray(m).filter(ImageFilter.MedianFilter(5))
    im = im.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.MinFilter(5))  # close holes
    return (np.asarray(im) > 127).astype(np.uint8)


def load_cached(paths, size, cache_dir=None, tag=""):
    """Returns uint8 images (N,S,S,3), masks (N,S,S), background colours (N,3).
    With a cache_dir the arrays are stored as .npy files and returned as LazyArray objects:
    DataLoader workers (Windows 'spawn') then receive only the file path and memory-map the
    file themselves, instead of being sent a copy of every image."""
    stems = {k: Path(cache_dir) / f"{k}_{size}_{len(paths)}{tag}.npy" for k in ("imgs", "masks", "bgs")} if cache_dir else None
    if stems and all(f.exists() for f in stems.values()):
        return tuple(LazyArray(stems[k]) for k in ("imgs", "masks", "bgs"))
    imgs, masks, bgs = [], [], []
    for i, p in enumerate(paths):
        im = Image.open(p)
        im.draft("RGB", (size * 2, size * 2))   # fast JPEG downscale on decode
        im = im.convert("RGB")
        a0 = np.asarray(im)
        bg = border_color(a0)
        a = np.asarray(letterbox(im, size, bg))
        imgs.append(a)
        masks.append(pseudo_mask(a))
        bgs.append(bg)
        if (i + 1) % 200 == 0:
            print(f"  cached {i + 1}/{len(paths)}", flush=True)
    imgs, masks, bgs = np.stack(imgs), np.stack(masks), np.stack(bgs).astype(np.float32)
    if stems:
        os.makedirs(cache_dir, exist_ok=True)
        for k, a in (("imgs", imgs), ("masks", masks), ("bgs", bgs)):
            np.save(stems[k], a)
        return tuple(LazyArray(stems[k]) for k in ("imgs", "masks", "bgs"))
    return imgs, masks, bgs


class LazyArray:
    """Memory-mapped .npy that pickles as its path only (cheap to send to worker processes)."""

    def __init__(self, path):
        self.path = str(path)
        self._a = None

    @property
    def a(self):
        if self._a is None:
            self._a = np.load(self.path, mmap_mode="r")
        return self._a

    def __getitem__(self, i):
        return np.array(self.a[i])            # copy out of the memory map

    def __len__(self):
        return len(self.a)

    def __getstate__(self):
        return {"path": self.path, "_a": None}


# --------------------------------------------------------------------------- near duplicates
def dhash(arr, n=16):
    g = np.asarray(Image.fromarray(arr).convert("L").resize((n + 1, n), Image.BILINEAR), dtype=np.int16)
    return (g[:, 1:] > g[:, :-1]).flatten()


def _thumb(arr, n=64):
    return np.asarray(Image.fromarray(arr).convert("L").resize((n, n), Image.BILINEAR), dtype=np.float32)


def duplicate_groups(imgs, max_hamming=6, max_mad=3.0):
    """Union-find over near-identical images so they never straddle train/test.
    Candidate pairs come from dHash; a pair is merged only if the 64x64 grey thumbnails also
    agree pixel-wise (mean abs diff <= max_mad grey levels), so images that merely share the
    same background are not merged."""
    H = np.stack([dhash(imgs[i]) for i in range(len(imgs))]).astype(np.uint8)
    T = np.stack([_thumb(imgs[i]) for i in range(len(imgs))])
    n = len(H)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    pairs = 0
    for i in range(n):
        d = (H[i + 1:] != H[i]).sum(1)
        for j in np.nonzero(d <= max_hamming)[0] + i + 1:
            if np.abs(T[i] - T[j]).mean() <= max_mad:
                parent[find(i)] = find(j)
                pairs += 1
    groups = np.array([find(i) for i in range(n)])
    return groups, pairs


# --------------------------------------------------------------------------- dataset
class DateDataset(Dataset):
    def __init__(self, imgs, masks, bgs, labels, idx, train, img_size, color_jitter=0.1):
        self.imgs, self.masks, self.bgs, self.labels = imgs, masks, bgs, labels
        self.idx = np.asarray(idx)
        self.train = train
        self.size = img_size
        self.cj = color_jitter

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        i = self.idx[k]
        img = torch.from_numpy(self.imgs[i]).permute(2, 0, 1).float() / 255.0
        msk = torch.from_numpy(self.masks[i])[None].float()
        bg = (torch.from_numpy(self.bgs[i]) / 255.0).tolist()
        if self.train:
            img, msk = scale_preserving_aug(img, msk, bg, self.cj)
        if img.shape[-1] != self.size:
            img = TF.resize(img, [self.size, self.size], antialias=True)
            msk = TF.resize(msk, [self.size, self.size], antialias=False)
        img = (img - MEAN) / STD
        return img, msk, int(self.labels[i]), int(i)


def scale_preserving_aug(img, msk, bg, cj):
    """Rotations / flips / translations / mild photometric jitter. No scale change, no crops,
    and almost no hue shift, because size and colour are discriminative for cultivars."""
    if random.random() < 0.5:
        img, msk = TF.hflip(img), TF.hflip(msk)
    if random.random() < 0.5:
        img, msk = TF.vflip(img), TF.vflip(msk)
    ang = random.uniform(-180, 180)
    S = img.shape[-1]
    t = [int(random.uniform(-0.08, 0.08) * S) for _ in range(2)]
    img = TF.affine(img, angle=ang, translate=t, scale=1.0, shear=[0.0],
                    interpolation=TF.InterpolationMode.BILINEAR, fill=bg)
    msk = TF.affine(msk, angle=ang, translate=t, scale=1.0, shear=[0.0],
                    interpolation=TF.InterpolationMode.NEAREST, fill=[0.0])
    if cj > 0:
        img = TF.adjust_brightness(img, 1 + random.uniform(-cj, cj))
        img = TF.adjust_contrast(img, 1 + random.uniform(-cj, cj))
        img = TF.adjust_saturation(img, 1 + random.uniform(-cj, cj))
        img = TF.adjust_hue(img, random.uniform(-0.01, 0.01))
    if random.random() < 0.2:
        img = TF.gaussian_blur(img, 5, sigma=random.uniform(0.1, 1.2))
    return img.clamp(0, 1), msk


# --------------------------------------------------------------------------- corruptions (robustness study)
def corrupt(img01, kind, sev):
    """img01: B,3,H,W in [0,1]. sev in 1..3. Used only at test time."""
    if kind == "none":
        return img01
    if kind == "gaussian_noise":
        return (img01 + torch.randn_like(img01) * [0.04, 0.08, 0.14][sev - 1]).clamp(0, 1)
    if kind == "blur":
        return TF.gaussian_blur(img01, 9, sigma=[1.0, 2.0, 3.5][sev - 1])
    if kind == "brightness":
        return TF.adjust_brightness(img01, [0.6, 0.45, 0.3][sev - 1])
    if kind == "contrast":
        return TF.adjust_contrast(img01, [0.6, 0.4, 0.25][sev - 1])
    if kind == "color_temp":  # warm light cast
        g = torch.tensor([1.0, 0.92, 0.8]).view(1, 3, 1, 1) ** [1, 2, 3][sev - 1]
        return (img01 * g.to(img01.device)).clamp(0, 1)
    if kind == "jpeg":
        q = [30, 15, 7][sev - 1]
        out = []
        for x in img01:
            from io import BytesIO
            buf = BytesIO()
            TF.to_pil_image(x.cpu()).save(buf, "JPEG", quality=q)
            out.append(TF.to_tensor(Image.open(buf)).to(img01.device))
        return torch.stack(out)
    if kind == "occlusion":
        out = img01.clone()
        B, _, H, W = out.shape
        s = int([0.2, 0.3, 0.4][sev - 1] * H)
        for b in range(B):
            y, x = random.randint(H // 4, 3 * H // 4 - s // 2), random.randint(W // 4, 3 * W // 4 - s // 2)
            out[b, :, y:y + s, x:x + s] = torch.rand(3, 1, 1, device=out.device)
        return out
    raise ValueError(kind)


CORRUPTIONS = ["gaussian_noise", "blur", "brightness", "contrast", "color_temp", "jpeg", "occlusion"]
