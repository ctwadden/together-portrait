"""Cut per-spot "clean plate" patches for hair mode.

Usage: python3 tools/plates.py family4 /path/to/plate4.png
The plate is the whole scene with every hat removed (made with an image editor; same size and
framing as scenes/familyN.webp). For each spot this keeps only the part of the plate that differs
from the scene around that person's head (the hat and what was behind it), feathered, and writes
scenes/plates/familyN-<i>.webp plus "plate": [x, y] in scenes/familyN.json.
"""
import json, sys, os
from collections import deque
import numpy as np
from PIL import Image, ImageFilter, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
key, plate_path = sys.argv[1], sys.argv[2]
spec_path = os.path.join(ROOT, 'scenes', key + '.json')
spec = json.load(open(spec_path))
W, H = spec['W'], spec['H']
scene = Image.open(os.path.join(ROOT, 'scenes', key + '.webp')).convert('RGB').resize((W, H))
plate = Image.open(plate_path).convert('RGB').resize((W, H), Image.LANCZOS)
A, B = np.asarray(scene, np.float32), np.asarray(plate, np.float32)
diff = np.abs(A - B).max(axis=2)
K = 4                                                     # work on a 1/4 size grid for the masks
small = Image.fromarray(np.clip(diff, 0, 255).astype(np.uint8)).resize((W // K, H // K), Image.BOX)
small = np.asarray(small.filter(ImageFilter.GaussianBlur(2)), np.float32)
os.makedirs(os.path.join(ROOT, 'scenes', 'plates'), exist_ok=True)

def dilate(m, r):
    img = Image.fromarray((m * 255).astype(np.uint8))
    for _ in range(r): img = img.filter(ImageFilter.MaxFilter(3))
    return np.asarray(img) > 127

for i, sp in enumerate(spec['spots']):
    xs = [p[0] for p in sp['poly']]; ys = [p[1] for p in sp['poly']]
    fw, fh = max(xs) - min(xs), max(ys) - min(ys)
    bx0, bx1 = max(0, min(xs) - 0.9 * fw), min(W, max(xs) + 0.9 * fw)
    by0, by1 = max(0, min(ys) - 1.7 * fh), min(H, max(ys) + 1.6 * fh)   # low enough for ear-flap ties and their pom-poms
    box = np.zeros((H // K, W // K), bool)
    box[int(by0 / K):int(by1 / K), int(bx0 / K):int(bx1 / K)] = True
    # the head itself (face opening, a bit bigger) always counts
    head = Image.new('L', (W // K, H // K), 0)
    cx, cy = sp['c']['x'], sp['c']['y']
    ImageDraw.Draw(head).polygon([((cx + (x - cx) * 1.15) / K, (cy + (y - cy) * 1.1) / K) for x, y in sp['poly']], fill=255)
    head = np.asarray(head) > 0
    changed = (small > 22) & box
    # keep the changed blobs that touch this head
    seen = np.zeros_like(changed); q = deque(zip(*np.nonzero(head & changed)))
    for p in q: seen[p] = True
    while q:
        y, x = q.popleft()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < seen.shape[0] and 0 <= nx < seen.shape[1] and changed[ny, nx] and not seen[ny, nx]:
                seen[ny, nx] = True; q.append((ny, nx))
    m = dilate(seen | head, max(2, int(fw * 0.05 / K))) & box
    feather = max(2, fw * 0.04)
    mask = Image.fromarray((m * 255).astype(np.uint8)).resize((W, H), Image.BILINEAR).filter(ImageFilter.GaussianBlur(feather))
    ma = np.asarray(mask)
    yy, xx = np.nonzero(ma > 3)
    x0, x1, y0, y1 = xx.min(), xx.max() + 1, yy.min(), yy.max() + 1
    patch = np.dstack([B[y0:y1, x0:x1].astype(np.uint8), ma[y0:y1, x0:x1]])
    out = os.path.join(ROOT, 'scenes', 'plates', f'{key}-{i}.webp')
    Image.fromarray(patch, 'RGBA').save(out, 'WEBP', quality=88, method=6)
    sp['plate'] = [int(x0), int(y0)]
    print(f'{key} spot {i + 1}: {x1 - x0}x{y1 - y0} at {x0},{y0}  {os.path.getsize(out) // 1024} KB')

json.dump(spec, open(spec_path, 'w'), separators=(',', ':'))
