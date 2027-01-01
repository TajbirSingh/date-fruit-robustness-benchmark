"""Fruit-centred crops at the training scale (fruit long side = 0.58 of the crop side).
Expects soda_boxes.json from segment_fruit.py and test/manifest.csv with the photographs under test/."""
import json, os, numpy as np, pandas as pd
from PIL import Image, ImageOps, ImageDraw
d = json.load(open("soda_boxes.json")); m = pd.read_csv("test/manifest.csv")
TRAIN_RATIO = 0.58          # fruit long side / image long side in the training photos (measured on 5 images)
rows = []
for _, r in m.iterrows():
    src = "test/" + r.path; v = d[src]; x0, y0, x1, y1, _ = v["box"]
    im = ImageOps.exif_transpose(Image.open(src)).convert("RGB"); W, H = im.size
    side = max(x1 - x0, y1 - y0) / TRAIN_RATIO; cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    box = [round(cx - side / 2), round(cy - side / 2), round(cx + side / 2), round(cy + side / 2)]
    a = np.asarray(im); edge = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]]); fill = tuple(int(c) for c in np.median(edge, 0))
    canvas = Image.new("RGB", (box[2] - box[0], box[3] - box[1]), fill)
    canvas.paste(im, (-box[0], -box[1]))
    canvas = canvas.resize((1024, 1024), Image.LANCZOS)
    rel = r.path.replace("SODA/", "SODA_crop/"); os.makedirs(os.path.dirname("test/" + rel), exist_ok=True)
    canvas.save("test/" + rel, quality=95)
    rows.append({**r.to_dict(), "path": rel, "crop_box": json.dumps(box)})
pd.DataFrame(rows).to_csv("test/manifest_crop.csv", index=False)
# check sheet: 4 random crops per class
import random; random.seed(1); sz = 160
labs = sorted(m.label.unique()); sheet = Image.new("RGB", (8 * sz, len(labs) * sz), "white"); dr = ImageDraw.Draw(sheet)
cm = pd.DataFrame(rows)
for i, l in enumerate(labs):
    ps = cm[cm.label == l].path.tolist(); pick = random.sample(ps, 4)
    for j, p in enumerate(pick):
        orig = ImageOps.exif_transpose(Image.open("test/" + p.replace("SODA_crop/", "SODA/"))).convert("RGB"); orig.thumbnail((sz, sz))
        c = Image.open("test/" + p); c.thumbnail((sz, sz))
        sheet.paste(orig, (2 * j * sz, i * sz)); sheet.paste(c, ((2 * j + 1) * sz, i * sz))
    dr.text((2, i * sz + 2), l, fill="red")
sheet.save("crop_check.png"); print(len(rows))
