// Together Portrait: face engine (runs on the device; photos are never uploaded whole).
// Finds faces with MediaPipe, colour-matches a selfie to a spot, lines it up and cuts it out.
export const MP = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14';
const MODEL = 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';

export const mk = (w, h) => { const c = document.createElement('canvas'); c.width = w; c.height = h; return c; };
export const load = src => new Promise((ok, no) => { const i = new Image(); i.crossOrigin = 'anonymous'; i.onload = () => ok(i); i.onerror = no; i.src = src; });
export const avg = (...ps) => ({ x: ps.reduce((s, p) => s + p.x, 0) / ps.length, y: ps.reduce((s, p) => s + p.y, 0) / ps.length });
export const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
const ang = (a, b) => Math.atan2(b.y - a.y, b.x - a.x);
const lum = (r, g, b) => 0.3 * r + 0.59 * g + 0.11 * b;
const OVAL = [10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109];

let finderP = null;
export function getFinder() {
  if (!finderP) finderP = (async () => {
    const V = await import(MP + '/vision_bundle.mjs');
    const fs = await V.FilesetResolver.forVisionTasks(MP + '/wasm');
    const opts = d => ({ baseOptions: { modelAssetPath: MODEL, delegate: d }, runningMode: 'IMAGE', numFaces: 1 });
    try { return await V.FaceLandmarker.createFromOptions(fs, opts('GPU')); }
    catch (e) { return await V.FaceLandmarker.createFromOptions(fs, opts('CPU')); }
  })();
  finderP.catch(() => { finderP = null; });
  return finderP;
}

// average colour in a circle, ignoring very dark and very bright pixels
export function meanIn(canvas, cx, cy, r) {
  const x0 = Math.max(0, Math.round(cx - r)), y0 = Math.max(0, Math.round(cy - r));
  const w = Math.min(canvas.width - x0, Math.round(2 * r)), h = Math.min(canvas.height - y0, Math.round(2 * r));
  if (w < 1 || h < 1) return null;
  const d = canvas.getContext('2d').getImageData(x0, y0, w, h).data, t = [0, 0, 0]; let n = 0;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    if ((x0 + x - cx) ** 2 + (y0 + y - cy) ** 2 > r * r) continue;
    const i = (y * w + x) * 4, L = lum(d[i], d[i + 1], d[i + 2]);
    if (L < 35 || L > 240) continue;
    t[0] += d[i]; t[1] += d[i + 1]; t[2] += d[i + 2]; n++;
  }
  return n ? t.map(v => v / n) : null;
}
const keyPoints = P => ({ eA: avg(P(33), P(133)), eB: avg(P(362), P(263)), m: avg(P(13), P(14)) });
const skinOf = (c, t) => meanIn(c, (t.eA.x + t.eB.x) / 2, (t.eA.y + t.eB.y + 2 * t.m.y) / 4, dist(t.eA, t.eB) * 0.55);

// ---- the selfie ----
export async function photoFromFile(file) {
  const url = URL.createObjectURL(file);
  try {
    const img = await load(url);
    const MAX = 1400, k = Math.min(1, MAX / Math.max(img.naturalWidth, img.naturalHeight));
    const c = mk(Math.round(img.naturalWidth * k), Math.round(img.naturalHeight * k));
    c.getContext('2d').drawImage(img, 0, 0, c.width, c.height);
    return c;
  } finally { URL.revokeObjectURL(url); }
}
export async function findFace(photo) {
  const fl = await getFinder(), L = (fl.detect(photo).faceLandmarks || [])[0];
  if (!L) return null;
  const t = keyPoints(i => ({ x: L[i].x * photo.width, y: L[i].y * photo.height }));
  return { ...t, skin: skinOf(photo, t) };
}
// brightness + colour match to the spot's skin tone
export function processPhoto(photo, eyes, spotSkin, { bright = 100, match = 70 } = {}) {
  const w = photo.width, h = photo.height, c = mk(w, h), x = c.getContext('2d');
  const d = photo.getContext('2d').getImageData(0, 0, w, h), p = d.data;
  const br = bright / 100, m = match / 100, cl = v => Math.max(0.5, Math.min(2.5, v));
  const gain = (spotSkin && eyes && eyes.skin && m > 0)
    ? [0, 1, 2].map(i => 1 + (cl(spotSkin[i] / Math.max(1, eyes.skin[i])) - 1) * m) : [1, 1, 1];
  for (let i = 0; i < p.length; i += 4) {
    p[i] = Math.min(255, p[i] * br * gain[0]); p[i + 1] = Math.min(255, p[i + 1] * br * gain[1]); p[i + 2] = Math.min(255, p[i + 2] * br * gain[2]);
  }
  x.putImageData(d, 0, 0);
  return c;
}
// face transform {x,y,s,r} that puts the photo's eyes and mouth on the spot's
export function alignTo(target, e, photo) {
  const tMid = avg(target.eA, target.eB), pMid = avg(e.eA, e.eB);
  const r = Math.max(-0.5, Math.min(0.5, ang(target.eA, target.eB) - ang(e.eA, e.eB)));
  const s = (dist(target.eA, target.eB) / dist(e.eA, e.eB)) * 0.6 + (dist(tMid, target.m) / Math.max(1, dist(pMid, e.m))) * 0.4;
  const tP = avg(tMid, target.m), pP = avg(pMid, e.m);
  const dx = (pP.x - photo.width / 2) * s, dy = (pP.y - photo.height / 2) * s;
  return { s, r, x: tP.x - (dx * Math.cos(r) - dy * Math.sin(r)), y: tP.y - (dx * Math.sin(r) + dy * Math.cos(r)) };
}
// first guess when no face is found: photo centred on the spot, face ~55% of its width
export function guessFace(spot, photo) {
  const ed = dist(spot.target.eA, spot.target.eB);
  return { s: (ed * 2.6) / (photo.width * 0.55), r: 0, x: spot.c.x, y: spot.c.y };
}
export function drawPhoto(x, img, f) {
  x.save(); x.translate(f.x, f.y); x.rotate(f.r); x.scale(f.s, f.s); x.drawImage(img, -img.width / 2, -img.height / 2); x.restore();
}

// ---- spots (face holes in a scene) ----
// A spot is { poly:[[x,y]...], target:{eA,eB,m}, skin:[r,g,b], c:{x,y}, feather } in scene pixels.
const holeCache = new WeakMap();
function holeMask(spot, W, H, feather) {
  let m = holeCache.get(spot); if (!m) holeCache.set(spot, m = new Map());
  const k = W + 'x' + H + ':' + feather; if (m.has(k)) return m.get(k);
  const c = mk(W, H), x = c.getContext('2d');
  x.fillStyle = '#fff'; x.beginPath(); spot.poly.forEach(([px, py], i) => i ? x.lineTo(px, py) : x.moveTo(px, py)); x.closePath(); x.fill();
  const out = feather > 0 ? blurAlpha(c, feather) : c;
  m.set(k, out); return out;
}
function blurAlpha(src, radius) {
  const k = 2, w = Math.round(src.width / k), h = Math.round(src.height / k);
  const c = mk(w, h), x = c.getContext('2d'); x.drawImage(src, 0, 0, w, h);
  const d = x.getImageData(0, 0, w, h), p = d.data;
  let a = new Float32Array(w * h), b = new Float32Array(w * h);
  for (let i = 0; i < w * h; i++) a[i] = p[i * 4 + 3];
  const r = Math.max(1, Math.round(radius / k / 1.7));
  for (let pass = 0; pass < 3; pass++) {
    for (let y = 0; y < h; y++) { let s = 0, row = y * w;
      for (let i = -r; i <= r; i++) s += a[row + Math.min(w - 1, Math.max(0, i))];
      for (let xx = 0; xx < w; xx++) { b[row + xx] = s / (2 * r + 1); s += a[row + Math.min(w - 1, xx + r + 1)] - a[row + Math.max(0, xx - r)]; } }
    for (let xx = 0; xx < w; xx++) { let s = 0;
      for (let i = -r; i <= r; i++) s += b[Math.min(h - 1, Math.max(0, i)) * w + xx];
      for (let y = 0; y < h; y++) { a[y * w + xx] = s / (2 * r + 1); s += b[Math.min(h - 1, y + r + 1) * w + xx] - b[Math.max(0, y - r) * w + xx]; } }
  }
  for (let i = 0; i < w * h; i++) { p[i * 4] = p[i * 4 + 1] = p[i * 4 + 2] = 255; p[i * 4 + 3] = a[i]; }
  x.putImageData(d, 0, 0);
  const big = mk(src.width, src.height); big.getContext('2d').drawImage(c, 0, 0, src.width, src.height);
  return big;
}
// Cut the lined-up face out for one spot. Returns { canvas, x, y } (a small PNG-able piece + where it goes).
export function cutFace(scene, spot, processed, face, { size = 100, soft = 100 } = {}) {
  const { W, H } = scene, feather = Math.round(spot.feather * soft / 100);
  const xs = spot.poly.map(p => p[0]), ys = spot.poly.map(p => p[1]);
  const k = size / 100, pad = feather + 6;
  const bx0 = spot.c.x + (Math.min(...xs) - spot.c.x) * k - pad, bx1 = spot.c.x + (Math.max(...xs) - spot.c.x) * k + pad;
  const by0 = spot.c.y + (Math.min(...ys) - spot.c.y) * k - pad, by1 = spot.c.y + (Math.max(...ys) - spot.c.y) * k + pad;
  const x0 = Math.max(0, Math.floor(bx0)), y0 = Math.max(0, Math.floor(by0));
  const w = Math.min(W, Math.ceil(bx1)) - x0, h = Math.min(H, Math.ceil(by1)) - y0;
  const c = mk(w, h), x = c.getContext('2d');
  x.translate(-x0, -y0);
  drawPhoto(x, processed, face);
  x.globalCompositeOperation = 'destination-in';
  x.translate(spot.c.x, spot.c.y); x.scale(k, k); x.translate(-spot.c.x, -spot.c.y);
  x.drawImage(holeMask(spot, W, H, feather), 0, 0);
  return { canvas: c, x: x0, y: y0 };
}

// ---- mapping a scene (done once per scene, by map.html) ----
export async function mapScene(bg, maxFaces = 16) {
  const W = bg.width, H = bg.height, fl = await getFinder();
  const views = [[0, 0, 1, 1]];
  for (const [w, h] of [[0.6, 0.6], [0.4, 0.45]])
    for (let gy = 0; gy <= 1; gy += 0.5) for (let gx = 0; gx <= 1; gx += 0.5) views.push([gx * (1 - w), gy * (1 - h), w, h]);
  const found = [];
  await fl.setOptions({ numFaces: maxFaces });
  try {
    for (const [vx, vy, vw, vh] of views) {
      const sx = vx * W, sy = vy * H, sw = vw * W, sh = vh * H, z = Math.min(3, 1280 / Math.max(sw, sh));
      const c = mk(Math.round(sw * z), Math.round(sh * z)); c.getContext('2d').drawImage(bg, sx, sy, sw, sh, 0, 0, c.width, c.height);
      (fl.detect(c).faceLandmarks || []).forEach(F => found.push(F.map(q => ({ x: sx + q.x * sw, y: sy + q.y * sh }))));
    }
  } finally { await fl.setOptions({ numFaces: 1 }); }
  const faces = found.map(F => {
    const a = avg(F[33], F[133]), b = avg(F[362], F[263]), d = dist(a, b);
    const frontal = Math.max(0, 1 - Math.abs(dist(F[1], a) - dist(F[1], b)) / d);
    return { F, mid: avg(a, b), d, frontal, score: d * frontal * frontal };
  }).sort((p, q) => q.score - p.score);
  const kept = [];
  faces.forEach(f => { if (!kept.some(k => dist(k.mid, f.mid) < Math.max(k.d, f.d) * 0.8)) kept.push(f); });
  const good = kept.filter(f => f.frontal > 0.5);
  // number the spots row by row (back row first), left to right
  good.sort((p, q) => p.mid.y - q.mid.y);
  const rows = [];
  good.forEach(f => { const r = rows[rows.length - 1]; if (r && f.mid.y - r[0].mid.y < f.d * 2.5) r.push(f); else rows.push([f]); });
  return rows.flatMap(r => r.sort((p, q) => p.mid.x - q.mid.x)).map(g => spotFrom(g.F, bg));
}
function spotFrom(L, bg) {
  const P = i => L[i], target = keyPoints(P);
  const pts = OVAL.map(P), c0 = avg(...pts), brow = Math.min(P(105).y, P(334).y);
  const poly = pts.map(p => {
    const x = c0.x + (p.x - c0.x) * 0.9;
    const y = p.y < brow ? brow - (brow - p.y) * 0.35 : c0.y + (p.y - c0.y) * 0.97;   // keep the hat
    return [Math.round(x * 10) / 10, Math.round(y * 10) / 10];
  });
  const xs = poly.map(p => p[0]), faceW = Math.max(...xs) - Math.min(...xs);
  const r1 = v => Math.round(v * 10) / 10, rp = p => ({ x: r1(p.x), y: r1(p.y) });
  return { poly, target: { eA: rp(target.eA), eB: rp(target.eB), m: rp(target.m) },
    skin: (skinOf(bg, target) || [200, 160, 140]).map(Math.round), c: rp(avg(...poly.map(([x, y]) => ({ x, y })))),
    feather: Math.max(3, Math.min(30, Math.round(faceW * 0.07))) };
}
