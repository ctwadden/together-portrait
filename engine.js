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
  const P = i => ({ x: L[i].x * photo.width, y: L[i].y * photo.height }), t = keyPoints(P);
  // oval: the outline of the face itself, taken a bit higher at the forehead (the hat covers the top)
  const brow = Math.min(P(105).y, P(334).y);
  const oval = OVAL.map(P).map(p => p.y < brow ? { x: p.x, y: brow - (brow - p.y) * 1.3 } : p);
  return { ...t, skin: skinOf(photo, t), fw: dist(P(234), P(454)), oval };   // fw: cheek to cheek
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
  x.save(); x.translate(f.x, f.y); x.rotate(f.r); x.scale(f.s * (f.k || 1), f.s); x.drawImage(img, -img.width / 2, -img.height / 2); x.restore();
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
// With `eyes` (hat mode) only the selfie's own face is used, never the wall or hair beside it: where it is
// narrower than the opening, the scene's cheek stays, and the skin tones are evened out across the seam.
export function cutFace(scene, spot, processed, face, { size = 100, soft = 100, eyes = null } = {}) {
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
  if (eyes && eyes.oval) {
    const soften = Math.max(3, dist(spot.target.eA, spot.target.eB) * 0.16 * soft / 100);
    const m = mk(w, h), mx = m.getContext('2d'), cr = Math.cos(face.r), sr = Math.sin(face.r);
    mx.fillStyle = '#fff'; mx.beginPath();
    eyes.oval.forEach((p, i) => {
      const u = (p.x - processed.width / 2) * face.s * (face.k || 1), v = (p.y - processed.height / 2) * face.s;
      const qx = face.x + u * cr - v * sr - x0, qy = face.y + u * sr + v * cr - y0;
      i ? mx.lineTo(qx, qy) : mx.moveTo(qx, qy);
    });
    mx.closePath(); mx.fill();
    // pull the edge in by the softness, so the fade ends at the face outline and not beyond it
    mx.globalCompositeOperation = 'destination-out'; mx.lineWidth = soften * 1.6; mx.lineJoin = 'round'; mx.stroke();
    x.setTransform(1, 0, 0, 1, 0, 0); x.globalCompositeOperation = 'destination-in';
    x.drawImage(blurAlpha(m, soften), 0, 0);
    const hat = hatEdge(scene, spot, x0, y0, w, h);
    if (hat) { x.globalCompositeOperation = 'destination-out'; x.drawImage(hat, 0, 0); }
    if (spot.beard) ownSkin(c, holeMask(spot, W, H, feather), hat, spot, k, x0, y0);
    else if (scene.bg) evenTone(c, scene.bg, x0, y0, dist(spot.target.eA, spot.target.eB));
  }
  return { canvas: c, x: x0, y: y0 };
}
// Where the scene person's hat is (white, soft edge), so a face never smudges the brim. The hat is what
// differs from the hats-off picture above the eyes, joined to the top of the opening.
function hatEdge(scene, spot, x0, y0, w, h, from = 0.1) {   // from: how far down to look, in eye-distances above the eyes
  if (!scene.bg || !spot.plateImg) return null;
  const a = mk(w, h), ax = a.getContext('2d'); ax.drawImage(scene.bg, -x0, -y0);
  const A = ax.getImageData(0, 0, w, h).data;
  ax.drawImage(spot.plateImg, spot.plate[0] - x0, spot.plate[1] - y0);
  const out = ax.getImageData(0, 0, w, h), B = out.data, n = w * h, hit = new Uint8Array(n), hat = new Float32Array(n), stack = [];
  const { eA, eB, m } = spot.target, mid = avg(eA, eB), ed = dist(eA, eB), L = dist(mid, m), ux = (mid.x - m.x) / L, uy = (mid.y - m.y) / L;
  for (let j = 0; j < n; j++) {
    const i = j * 4, up = (x0 + j % w - mid.x) * ux + (y0 + (j / w | 0) - mid.y) * uy;
    if (up > ed * from && Math.max(Math.abs(A[i] - B[i]), Math.abs(A[i + 1] - B[i + 1]), Math.abs(A[i + 2] - B[i + 2])) > 30) hit[j] = 1;
  }
  for (let j = 0; j < w * 3; j++) if (hit[j]) { hit[j] = 0; hat[j] = 255; stack.push(j); }
  while (stack.length) {
    const j = stack.pop(), X = j % w;
    for (const k of [X ? j - 1 : -1, X < w - 1 ? j + 1 : -1, j - w, j + w]) if (k >= 0 && k < n && hit[k]) { hit[k] = 0; hat[k] = 255; stack.push(k); }
  }
  boxBlur(hat, w, h, 1);
  for (let j = 0; j < n; j++) { B[j * 4] = B[j * 4 + 1] = B[j * 4 + 2] = 255; B[j * 4 + 3] = hat[j]; }
  ax.putImageData(out, 0, 0);
  return a;
}
// The scene person in this spot has a beard: fill the rest of the opening with the selfie's own skin tone
// (spread out from its edge) so the beard doesn't show around the new face.
function ownSkin(piece, hole, hat, spot, k, x0, y0) {
  const w = piece.width, h = piece.height, x = piece.getContext('2d'), p = x.getImageData(0, 0, w, h).data, n = w * h;
  const wt = new Float32Array(n), col = [0, 1, 2].map(() => new Float32Array(n));
  for (let j = 0, i = 0; j < n; j++, i += 4) {
    if (p[i + 3] < 40 || lum(p[i], p[i + 1], p[i + 2]) < 40) continue;
    wt[j] = p[i + 3] / 255; for (let c = 0; c < 3; c++) col[c][j] = p[i + c] * wt[j];
  }
  const r = Math.max(3, Math.round(dist(spot.target.eA, spot.target.eB) * 0.25));
  boxBlur(wt, w, h, r); col.forEach(f => boxBlur(f, w, h, r));
  const f = mk(w, h), fx = f.getContext('2d'), d = fx.createImageData(w, h);
  for (let j = 0, i = 0; j < n; j++, i += 4) if (wt[j] > 1e-4) {
    const g = (Math.random() - 0.5) * 7;   // a little grain, so it doesn't look airbrushed
    for (let c = 0; c < 3; c++) d.data[i + c] = col[c][j] / wt[j] + g; d.data[i + 3] = 255;
  }
  fx.putImageData(d, 0, 0);
  fx.globalCompositeOperation = 'destination-in';
  fx.setTransform(k, 0, 0, k, spot.c.x * (1 - k) - x0, spot.c.y * (1 - k) - y0); fx.drawImage(hole, 0, 0);
  if (hat) { fx.setTransform(1, 0, 0, 1, 0, 0); fx.globalCompositeOperation = 'destination-out'; fx.drawImage(hat, 0, 0); }
  x.globalCompositeOperation = 'destination-over'; x.drawImage(f, 0, 0);
}
function boxBlur(a, w, h, r) {
  const b = new Float32Array(w * h), n = 2 * r + 1, cl = (v, m) => v < 0 ? 0 : v > m ? m : v;
  for (let pass = 0; pass < 3; pass++) {
    for (let y = 0; y < h; y++) { let s = 0; for (let i = -r; i <= r; i++) s += a[y * w + cl(i, w - 1)];
      for (let x = 0; x < w; x++) { b[y * w + x] = s / n; s += a[y * w + cl(x + r + 1, w - 1)] - a[y * w + cl(x - r, w - 1)]; } }
    for (let x = 0; x < w; x++) { let s = 0; for (let i = -r; i <= r; i++) s += b[cl(i, h - 1) * w + x];
      for (let y = 0; y < h; y++) { a[y * w + x] = s / n; s += b[cl(y + r + 1, h - 1) * w + x] - b[cl(y - r, h - 1) * w + x]; } }
  }
  return a;
}
// Shift the face's colours so they meet the scene's skin at the seam; the shift fades towards the middle of the face.
function evenTone(piece, bg, x0, y0, ed) {
  const w = piece.width, h = piece.height, x = piece.getContext('2d'), d = x.getImageData(0, 0, w, h), p = d.data;
  const q = bg.getContext('2d').getImageData(x0, y0, w, h).data, n = w * h;
  const wt = new Float32Array(n), df = [0, 1, 2].map(() => new Float32Array(n));
  const skin = (c, i) => c[i] > 60 && c[i] > c[i + 1] && c[i + 1] > c[i + 2] * 0.85 && lum(c[i], c[i + 1], c[i + 2]) > 45;
  for (let j = 0, i = 0; j < n; j++, i += 4) {
    const a = p[i + 3] / 255; if (a < 0.08 || a > 0.95 || !skin(p, i) || !skin(q, i)) continue;
    const k = 4 * a * (1 - a); wt[j] = k;
    for (let c = 0; c < 3; c++) df[c][j] = k * Math.max(-60, Math.min(60, q[i + c] - p[i + c]));
  }
  const r = Math.max(2, Math.round(ed * 0.22));
  boxBlur(wt, w, h, r); df.forEach(f => boxBlur(f, w, h, r));
  for (let j = 0, i = 0; j < n; j++, i += 4) {
    if (!p[i + 3]) continue;
    for (let c = 0; c < 3; c++) p[i + c] = p[i + c] + 0.85 * df[c][j] / (wt[j] + 0.04);
  }
  x.putImageData(d, 0, 0);
}

// ---- glasses ----
export const GLASSES = {
  black:    { name: 'Black',    shape: 'rect',  w: 0.066, c: ['#26262a', '#0c0c0e'] },
  navy:     { name: 'Navy',     shape: 'rect',  w: 0.066, c: ['#24345a', '#121b33'] },
  tortoise: { name: 'Tortoise', shape: 'soft',  w: 0.07,  c: ['#5a3216', '#2a1408'] },
  gold:     { name: 'Round gold', shape: 'round', w: 0.03,  c: ['#c9a45a', '#80602a'] },
  shades:   { name: 'Shades',   shape: 'soft',  w: 0.07,  c: ['#26262a', '#0a0a0c'], dark: true },
};
// a point in the selfie -> where it lands in the scene
function toScenePt(p, processed, face) {
  const u = (p.x - processed.width / 2) * face.s * (face.k || 1), v = (p.y - processed.height / 2) * face.s;
  return { x: face.x + u * Math.cos(face.r) - v * Math.sin(face.r), y: face.y + u * Math.sin(face.r) + v * Math.cos(face.r) };
}
function grow(scene, piece, x0, y0, x1, y1) {   // a bigger copy of the piece that also covers this box
  const X0 = Math.max(0, Math.floor(Math.min(piece.x, x0))), Y0 = Math.max(0, Math.floor(Math.min(piece.y, y0)));
  const X1 = Math.min(scene.W, Math.ceil(Math.max(piece.x + piece.canvas.width, x1))), Y1 = Math.min(scene.H, Math.ceil(Math.max(piece.y + piece.canvas.height, y1)));
  const c = mk(X1 - X0, Y1 - Y0); c.getContext('2d').drawImage(piece.canvas, piece.x - X0, piece.y - Y0);
  return { canvas: c, x: X0, y: Y0 };
}
// Put a pair of glasses on a finished face or head piece, snapped to the eyes. size in %, up in % of the eye distance.
export function addGlasses(scene, spot, piece, processed, face, eyes, style, { size = 100, up = 0, hatOn = false } = {}) {
  const g = GLASSES[style]; if (!g) return piece;
  const A = eyes ? toScenePt(eyes.eA, processed, face) : spot.target.eA, B = eyes ? toScenePt(eyes.eB, processed, face) : spot.target.eB;
  const mid = avg(A, B), d = dist(A, B) * size / 100, R = d * 1.5, out = grow(scene, piece, mid.x - R, mid.y - R, mid.x + R, mid.y + R);
  const x = out.canvas.getContext('2d'), th = ang(A, B), round = g.shape === 'round';
  const lw = round ? 0.76 : 0.88, lh = round ? 0.76 : g.shape === 'soft' ? 0.68 : 0.6, cx = round ? 0.53 : 0.565;
  const lens = side => { const q = new Path2D();
    if (round) q.ellipse(side * cx, 0, lw / 2, lh / 2, 0, 0, 7);
    else { const r = g.shape === 'soft' ? 0.24 : 0.13, l = side * cx - lw / 2;   // a little rounder at the bottom
      q.roundRect(l, -lh / 2, lw, lh, [r * 0.8, r * 0.8, r * 1.25, r * 1.25]); }
    return q; };
  x.save();
  x.translate(mid.x - out.x, mid.y - out.y); x.rotate(th); x.scale(d, d); x.translate(0, 0.05 - up / 100);
  for (const side of [-1, 1]) {   // the glass
    const L = lens(side); x.save(); x.clip(L);
    x.fillStyle = g.dark ? 'rgba(14,14,18,.86)' : 'rgba(225,235,245,.05)'; x.fillRect(-2, -1, 4, 2);
    const gl = x.createLinearGradient(side * cx - lw / 2, -lh / 2, side * cx + lw / 2, lh / 2);
    gl.addColorStop(0, 'rgba(255,255,255,.17)'); gl.addColorStop(0.28, 'rgba(255,255,255,.05)'); gl.addColorStop(0.3, 'rgba(255,255,255,0)'); gl.addColorStop(1, 'rgba(255,255,255,.05)');
    x.fillStyle = gl; x.fillRect(-2, -1, 4, 2); x.restore();
  }
  const frame = new Path2D(); frame.addPath(lens(-1)); frame.addPath(lens(1));
  const b = cx - lw / 2, by = round ? -0.06 : -lh * 0.2;
  frame.moveTo(-b, by); frame.quadraticCurveTo(0, by - 0.09, b, by);                       // bridge
  const e = cx + lw / 2, hy = round ? -0.06 : -lh * 0.3;
  const col = x.createLinearGradient(0, -lh / 2, 0, lh / 2); col.addColorStop(0, g.c[0]); col.addColorStop(1, g.c[1]);
  // the arms run back along the temples and disappear under the hat
  const w = out.canvas.width, h = out.canvas.height, l = mk(w, h), lx = l.getContext('2d');
  lx.setTransform(x.getTransform()); lx.lineCap = 'butt';
  if (hatOn) for (const sd of [-1, 1]) {   // with their own hair showing, the hair covers the arms
    const f = lx.createLinearGradient(sd * e, 0, sd * (e + 0.3), 0); f.addColorStop(0, g.c[1]); f.addColorStop(0.45, g.c[1]); f.addColorStop(1, g.c[1] + '00');
    lx.fillStyle = f; lx.beginPath(); lx.moveTo(sd * (e - 0.01), hy - g.w * 0.7); lx.lineTo(sd * (e + 0.3), hy - g.w * 0.1); lx.lineTo(sd * (e + 0.3), hy + g.w * 0.5); lx.lineTo(sd * (e - 0.01), hy + g.w * 0.7); lx.fill();
  }
  const hat = hatOn && hatEdge(scene, spot, out.x, out.y, w, h, -1.2);
  if (hat) { lx.setTransform(1, 0, 0, 1, 0, 0); lx.globalCompositeOperation = 'destination-out'; lx.drawImage(hat, 0, 0); }
  x.save(); x.setTransform(1, 0, 0, 1, 0, 0); x.drawImage(l, 0, 0); x.restore();
  x.lineCap = 'round'; x.lineJoin = 'round'; x.strokeStyle = col; x.lineWidth = g.w * 0.85;
  x.shadowColor = 'rgba(30,10,0,.5)'; x.shadowBlur = d * 0.08; x.shadowOffsetY = d * 0.05; x.stroke(frame);
  x.shadowColor = 'transparent';
  x.beginPath(); x.rect(-2, -1, 4, 1 - lh * 0.22); x.clip();                 // heavier along the brow, with a faint shine
  if (!round) { x.lineWidth = g.w * 1.25; x.stroke(frame); }
  x.translate(0, -g.w * 0.25); x.lineWidth = g.w * 0.14; x.strokeStyle = 'rgba(255,255,255,.16)'; x.stroke(frame);
  x.restore();
  return out;
}
// "Keep mine": bring back the whole band of the selfie around the eyes, so real frames aren't faded out at the temples.
export function keepGlasses(scene, spot, piece, processed, face, eyes) {
  if (!eyes || !eyes.oval) return piece;
  const pts = eyes.oval.map(p => toScenePt(p, processed, face)), A = toScenePt(eyes.eA, processed, face), B = toScenePt(eyes.eB, processed, face);
  const mid = avg(A, B), d = dist(A, B), R = d * 1.5, out = grow(scene, piece, mid.x - R, mid.y - R, mid.x + R, mid.y + R);
  const w = out.canvas.width, h = out.canvas.height, l = mk(w, h), x = l.getContext('2d'), m = mk(w, h), mx = m.getContext('2d');
  mx.fillStyle = '#fff'; mx.beginPath(); pts.forEach((p, i) => i ? mx.lineTo(p.x - out.x, p.y - out.y) : mx.moveTo(p.x - out.x, p.y - out.y)); mx.closePath(); mx.fill();
  mx.globalCompositeOperation = 'destination-in'; mx.translate(mid.x - out.x, mid.y - out.y); mx.rotate(ang(A, B));
  mx.beginPath(); mx.roundRect(-d * 1.4, -d * 0.42, d * 2.8, d * 1.0, d * 0.25); mx.fill();
  x.save(); x.translate(-out.x, -out.y); drawPhoto(x, processed, face); x.restore();
  x.globalCompositeOperation = 'destination-in'; x.drawImage(blurAlpha(m, Math.max(2, d * 0.05)), 0, 0);
  const hat = hatEdge(scene, spot, out.x, out.y, w, h, -1.2);
  if (hat) { x.globalCompositeOperation = 'destination-out'; x.drawImage(hat, 0, 0); }
  if (scene.bg && !spot.beard) evenTone(l, scene.bg, out.x, out.y, d);
  out.canvas.getContext('2d').drawImage(l, 0, 0);
  return out;
}

// ---- "my own hair" mode: head + hair cut-out from the selfie ----
const SEG_MODEL = 'https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite';
let segP = null;
export function getSegmenter() {
  if (!segP) segP = (async () => {
    const V = await import(MP + '/vision_bundle.mjs');
    const fs = await V.FilesetResolver.forVisionTasks(MP + '/wasm');
    const opts = d => ({ baseOptions: { modelAssetPath: SEG_MODEL, delegate: d }, runningMode: 'IMAGE', outputCategoryMask: false, outputConfidenceMasks: true });
    try { return await V.ImageSegmenter.createFromOptions(fs, opts('GPU')); }
    catch (e) { return await V.ImageSegmenter.createFromOptions(fs, opts('CPU')); }
  })();
  segP.catch(() => { segP = null; });
  return segP;
}
const smooth = (a, b, v) => { const t = Math.max(0, Math.min(1, (v - a) / (b - a))); return t * t * (3 - 2 * t); };
// Finds hair + face (+ a little neck) in the selfie. Returns { mask, ox, oy }: a soft white-on-transparent
// mask of the head, for the part of the photo starting at (ox, oy). Classes: 0 bg, 1 hair, 2 body skin, 3 face skin, 4 clothes, 5 other.
export async function findHead(photo, eyes) {
  const W = photo.width, H = photo.height;
  let ox = 0, oy = 0, w = W, h = H, ed = W * 0.12, mid = { x: W / 2, y: H * 0.4 }, chin = H * 0.6;
  if (eyes) {
    ed = dist(eyes.eA, eyes.eB); mid = avg(eyes.eA, eyes.eB);
    chin = eyes.m.y + (eyes.m.y - mid.y) * 0.75;
    ox = Math.max(0, Math.round(mid.x - ed * 3.4)); oy = Math.max(0, Math.round(mid.y - ed * 3.2));
    w = Math.min(W, Math.round(mid.x + ed * 3.4)) - ox; h = Math.min(H, Math.round(mid.y + ed * 4.6)) - oy;
  }
  const crop = mk(w, h); crop.getContext('2d').drawImage(photo, ox, oy, w, h, 0, 0, w, h);
  const seg = await getSegmenter(), r = seg.segment(crop), cm = r.confidenceMasks;
  const mw = cm[0].width, mh = cm[0].height;
  const hair = cm[1].getAsFloat32Array(), body = cm[2].getAsFloat32Array(), face = cm[3].getAsFloat32Array();
  const small = mk(mw, mh), sx = small.getContext('2d'), d = sx.createImageData(mw, mh), p = d.data;
  const neck0 = chin - ed * 0.15, neck1 = chin + ed * 0.7, bottom = oy + h, fade0 = bottom - ed * 0.9;
  for (let y = 0; y < mh; y++) {
    const py = oy + (y + 0.5) * h / mh;
    const neckK = 1 - smooth(neck0, neck1, py), bottomK = eyes ? 1 - smooth(fade0, bottom, py) : 1;
    for (let x = 0; x < mw; x++) {
      const i = y * mw + x, px = ox + (x + 0.5) * w / mw;
      const nearNeck = Math.abs(px - mid.x) < ed * 1.1 ? neckK : 0;
      const v = Math.max(hair[i] + face[i], body[i] * nearNeck);
      p[i * 4] = p[i * 4 + 1] = p[i * 4 + 2] = 255; p[i * 4 + 3] = 255 * smooth(0.35, 0.75, v) * bottomK;
    }
  }
  sx.putImageData(d, 0, 0);
  if (r.close) r.close(); else cm.forEach(m => m.close && m.close());
  const big = mk(w, h), bx = big.getContext('2d'); bx.imageSmoothingQuality = 'high'; bx.drawImage(small, 0, 0, w, h);
  return { mask: blurAlpha(big, Math.max(2, ed * 0.05)), ox, oy };
}
// Hair mode: how much wider to draw the selfie so its cheeks cover the scene person's (max 20%; covers their ears too).
export function hairStretch(spot, eyes, face) {
  if (!eyes || !eyes.fw) return 1;
  const xs = spot.poly.map(p => p[0]), want = (Math.max(...xs) - Math.min(...xs)) / 0.9 * 1.1;
  return Math.max(1, Math.min(1.2, want / (eyes.fw * face.s)));
}
// Head + hair piece for a spot: the selfie's head outline joined with the spot's face opening (so the
// scene's face never peeks out), lined up like cutFace. Returns { canvas, x, y } in scene pixels.
export function cutHead(scene, spot, processed, face, head, opts = {}) {
  const { W, H } = scene, oval = cutFace(scene, spot, processed, face, opts);
  const hw = head.mask.width, hh = head.mask.height;
  const img = mk(hw, hh), ix = img.getContext('2d');
  ix.drawImage(processed, head.ox, head.oy, hw, hh, 0, 0, hw, hh);
  ix.globalCompositeOperation = 'destination-in'; ix.drawImage(head.mask, 0, 0);
  // where does the head piece land in the scene?
  const lx = head.ox - processed.width / 2, ly = head.oy - processed.height / 2;
  const pts = [[lx, ly], [lx + hw, ly], [lx, ly + hh], [lx + hw, ly + hh]].map(([a, b]) => {
    const u = a * face.s * (face.k || 1), v = b * face.s;
    return [face.x + u * Math.cos(face.r) - v * Math.sin(face.r), face.y + u * Math.sin(face.r) + v * Math.cos(face.r)];
  });
  const x0 = Math.max(0, Math.floor(Math.min(oval.x, ...pts.map(q => q[0])))), y0 = Math.max(0, Math.floor(Math.min(oval.y, ...pts.map(q => q[1]))));
  const x1 = Math.min(W, Math.ceil(Math.max(oval.x + oval.canvas.width, ...pts.map(q => q[0])))), y1 = Math.min(H, Math.ceil(Math.max(oval.y + oval.canvas.height, ...pts.map(q => q[1]))));
  const c = mk(Math.max(1, x1 - x0), Math.max(1, y1 - y0)), x = c.getContext('2d');
  x.drawImage(oval.canvas, oval.x - x0, oval.y - y0);
  x.save(); x.translate(face.x - x0, face.y - y0); x.rotate(face.r); x.scale(face.s * (face.k || 1), face.s); x.drawImage(img, lx, ly); x.restore();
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
