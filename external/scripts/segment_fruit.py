"""Fruit bounding boxes with rembg (U2-Net).  python segment_fruit.py boxes.json <image> [<image> ...]"""
import sys, os, glob, json, numpy as np
from PIL import Image, ImageOps
from rembg import new_session, remove
sess = new_session("u2net")
def bbox(path, n=1024):
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB"); W, H = im.size
    s = n / max(W, H); sm = im.resize((round(W*s), round(H*s)))
    m = np.asarray(remove(sm, session=sess, only_mask=True)) > 128
    if m.sum() == 0: return None, (W, H)
    ys, xs = np.nonzero(m)
    return [xs.min()/s, ys.min()/s, (xs.max()+1)/s, (ys.max()+1)/s, float(m.mean())], (W, H)
out = {}
paths = sys.argv[2:]
for i, p in enumerate(paths):
    b, wh = bbox(p); out[p] = dict(box=b, size=wh)
    if i % 20 == 0: print(i, len(paths), flush=True)
json.dump(out, open(sys.argv[1], "w"))
