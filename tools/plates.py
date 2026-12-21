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

def head_mask(sp, k=1.15, j=1.1):
    im = Image.new('L', (W // K, H // K), 0)
    cx, cy = sp['c']['x'], sp['c']['y']
    ImageDraw.Draw(im).polygon([((cx + (x - cx) * k) / K, (cy + (y - cy) * j) / K) for x, y in sp['poly']], fill=255)
    return np.asarray(im) > 0

def grow(seed, allowed):
    """The pixels of `allowed` joined to `seed` (4-neighbour flood fill)."""
    seen = seed & allowed; q = deque(zip(*np.nonzero(seen)))
    while q:
        y, x = q.popleft()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < seen.shape[0] and 0 <= nx < seen.shape[1] and allowed[ny, nx] and not seen[ny, nx]:
                seen[ny, nx] = True; q.append((ny, nx))
    return seen

def save(m, src, name, fw):
    """Feather mask m (grid size), cut src (full size RGB) to it, save as RGBA WebP; return [x, y]."""
    mask = Image.fromarray((m * 255).astype(np.uint8)).resize((W, H), Image.BILINEAR).filter(ImageFilter.GaussianBlur(max(2, fw * 0.04)))
    ma = np.asarray(mask)
    yy, xx = np.nonzero(ma > 3)
    x0, x1, y0, y1 = xx.min(), xx.max() + 1, yy.min(), yy.max() + 1
    out = os.path.join(ROOT, 'scenes', 'plates', name)
    Image.fromarray(np.dstack([src[y0:y1, x0:x1].astype(np.uint8), ma[y0:y1, x0:x1]]), 'RGBA').save(out, 'WEBP', quality=88, method=6)
    return [int(x0), int(y0)], f'{x1 - x0}x{y1 - y0} {os.path.getsize(out) // 1024} KB'

# Two pieces per spot:
#  - the hair patch (hats off): generous. Every changed blob joined to this head goes, even where
#    it runs into a neighbour's hat, so no tie or pom-pom of this person is left behind.
#  - the hat piece (the original scene, this person's own hat only): narrow, just what sits right
#    above the face. When someone keeps their hat, the app puts this back on top, so a neighbour's
#    generous patch or long hair never takes it off.
changed = small > 22
gy, gx = np.mgrid[0:H // K, 0:W // K].astype(np.float32) * K
for i, sp in enumerate(spec['spots']):
    xs = [p[0] for p in sp['poly']]; ys = [p[1] for p in sp['poly']]
    fw, fh, top = max(xs) - min(xs), max(ys) - min(ys), min(ys)
    cx = sp['c']['x']
    box = (gx > min(xs) - 0.9 * fw) & (gx < max(xs) + 0.9 * fw) & (gy > top - 1.7 * fh) & (gy < max(ys) + 1.6 * fh)   # low enough for ear-flap ties
    head = head_mask(sp)
    m = dilate(grow(head, changed & box) | head, max(2, int(fw * 0.05 / K))) & box
    sp['plate'], info = save(m, B, f'{key}-{i}.webp', fw)
    # hat-shaped: an oval over the head plus a narrow column for a pom-pom or an elf-hat tip
    oval = ((gx - cx) / (0.72 * fw)) ** 2 + ((gy - (top - 0.25 * fh)) / (0.8 * fh)) ** 2 < 1
    crown = (gy < top + 0.2 * fh) & (oval | ((np.abs(gx - cx) < 0.38 * fw) & (top - gy < 1.45 * fh)))
    # an opening (shrink, then grow back) drops thin strands, so the braided ties of the person
    # behind, which hang beside this person's hat, stay out of it; the hat itself is a round blob
    r = max(3, int(fw * 0.11 / K))
    body = changed & crown
    opened = dilate(~dilate(~body, r), r) & body
    hat = dilate(grow(head_mask(sp, 1.0, 1.0), opened | head_mask(sp, 1.0, 1.0)), max(1, int(fw * 0.03 / K))) & crown
    if hat.any(): sp['hat'], info2 = save(hat, A, f'{key}-{i}-hat.webp', fw * 0.6)
    else: sp.pop('hat', None); info2 = 'none'
    print(f'{key} spot {i + 1}: patch {info} at {sp["plate"]}, hat {info2}')

json.dump(spec, open(spec_path, 'w'), separators=(',', ':'))
