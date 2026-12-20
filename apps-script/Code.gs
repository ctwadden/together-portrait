/**
 * Together Portrait: backend for the shared family picture.
 *
 * Stores each family's picture in the Drive of the account that deploys this:
 *   "Together Portrait data" / <family id> / meta.json + spot-N.png
 * Only the cut-out face for each spot is stored (never the whole selfie).
 * Everything is deleted automatically after its expiry date (daily clean-up trigger).
 *
 * Deploy as a web app: Execute as "Me", Who has access "Anyone".
 * Run setup() once from the editor to create the folder and the daily clean-up trigger.
 */
const ROOT_NAME = 'Together Portrait data';
const MAX_FACE_BYTES = 1200 * 1024;          // one face cut-out (PNG data URL; hair mode pieces are bigger)
const MAX_SPOTS = 16;
const DEFAULT_EXPIRY = () => {               // Jan 15 after the coming Christmas
  const now = new Date(), y = now.getMonth() >= 1 ? now.getFullYear() + 1 : now.getFullYear();
  return new Date(y, 0, 15).toISOString();
};

function setup() {
  root_();
  ScriptApp.getProjectTriggers().forEach(t => { if (t.getHandlerFunction() === 'cleanUp') ScriptApp.deleteTrigger(t); });
  ScriptApp.newTrigger('cleanUp').timeBased().everyDays(1).atHour(3).create();
}

function doGet(e) {
  return handle_(() => {
    const id = clean_(e.parameter.id);
    if (!id) return { ok: true, service: 'together-portrait' };
    return { ok: true, family: read_(id, e.parameter.faces !== '0') };   // faces=0: names and progress only
  });
}

function doPost(e) {
  return handle_(() => {
    const b = JSON.parse(e.postData.contents || '{}');
    if (b.action === 'create') return create_(b);
    if (b.action === 'put') return put_(b);
    if (b.action === 'clear') return clear_(b);
    if (b.action === 'rename') return rename_(b);
    throw new Error('unknown action');
  });
}

// ---- actions ----
function create_(b) {
  const n = Math.max(1, Math.min(MAX_SPOTS, Number(b.spots) || 0));
  const id = token_(14), key = token_(20);
  const meta = {
    id, scene: String(b.scene || '').slice(0, 40), title: String(b.title || '').slice(0, 80),
    created: new Date().toISOString(), expires: DEFAULT_EXPIRY(), key,
    spots: Array.from({ length: n }, (_, i) => ({ name: String((b.names || [])[i] || '').slice(0, 30), filled: false }))
  };
  const f = root_().createFolder(id);
  f.createFile('meta.json', JSON.stringify(meta), 'application/json');
  return { ok: true, id, key };
}

// add or replace one face. Replacing needs the same device's spot token or the organiser key.
function put_(b) {
  return withLock_(() => {
    const id = clean_(b.id), i = Number(b.spot);
    const { folder, meta } = load_(id);
    const s = meta.spots[i];
    if (!s) throw new Error('no such spot');
    if (typeof b.face !== 'string' || !/^data:image\/png;base64,[A-Za-z0-9+/=]+$/.test(b.face) || b.face.length > MAX_FACE_BYTES)
      throw new Error('bad picture');
    const isOwner = b.key && b.key === meta.key;
    if (s.filled && !isOwner && (!b.token || b.token !== s.token)) throw new Error('taken');
    const token = s.token || token_(16);
    const bytes = Utilities.base64Decode(b.face.split(',')[1]);
    const old = folder.getFilesByName('spot-' + i + '.png'); while (old.hasNext()) old.next().setTrashed(true);
    folder.createFile(Utilities.newBlob(bytes, 'image/png', 'spot-' + i + '.png'));
    Object.assign(s, { filled: true, token, x: Math.round(+b.x || 0), y: Math.round(+b.y || 0), mode: b.mode === 'hair' ? 'hair' : 'hat',
      name: b.name != null ? String(b.name).slice(0, 30) : s.name, at: new Date().toISOString() });
    save_(folder, meta);
    return { ok: true, token };
  });
}

function clear_(b) {
  return withLock_(() => {
    const { folder, meta } = load_(clean_(b.id)), i = Number(b.spot), s = meta.spots[i];
    if (!s) throw new Error('no such spot');
    if (!(b.key && b.key === meta.key) && !(b.token && b.token === s.token)) throw new Error('not allowed');
    const old = folder.getFilesByName('spot-' + i + '.png'); while (old.hasNext()) old.next().setTrashed(true);
    meta.spots[i] = { name: s.name, filled: false };
    save_(folder, meta);
    return { ok: true };
  });
}

function rename_(b) {
  return withLock_(() => {
    const { folder, meta } = load_(clean_(b.id));
    if (!(b.key && b.key === meta.key)) throw new Error('not allowed');
    if (b.title != null) meta.title = String(b.title).slice(0, 80);
    (b.names || []).forEach((n, i) => { if (meta.spots[i] && n != null) meta.spots[i].name = String(n).slice(0, 30); });
    save_(folder, meta);
    return { ok: true };
  });
}

// daily: delete families past their expiry date
function cleanUp() {
  const now = new Date(), it = root_().getFolders();
  while (it.hasNext()) {
    const f = it.next();
    try {
      const m = JSON.parse(f.getFilesByName('meta.json').next().getBlob().getDataAsString());
      if (new Date(m.expires) < now) f.setTrashed(true);
    } catch (e) { if (now - f.getDateCreated() > 60 * 864e5) f.setTrashed(true); }
  }
}

// ---- helpers ----
function read_(id, withFaces) {
  const { folder, meta } = load_(id);
  if (new Date(meta.expires) < new Date()) throw new Error('expired');
  return {
    id: meta.id, scene: meta.scene, title: meta.title, expires: meta.expires,
    spots: meta.spots.map((s, i) => {
      const o = { name: s.name, filled: !!s.filled, x: s.x, y: s.y, at: s.at, mode: s.mode || 'hat' };
      if (withFaces && s.filled) {
        const it = folder.getFilesByName('spot-' + i + '.png');
        if (it.hasNext()) o.face = 'data:image/png;base64,' + Utilities.base64Encode(it.next().getBlob().getBytes());
      }
      return o;
    })
  };
}
function load_(id) {
  if (!id) throw new Error('missing id');
  const it = root_().getFoldersByName(id);
  if (!it.hasNext()) throw new Error('not found');
  const folder = it.next();
  const meta = JSON.parse(folder.getFilesByName('meta.json').next().getBlob().getDataAsString());
  return { folder, meta };
}
function save_(folder, meta) {
  const it = folder.getFilesByName('meta.json');
  if (it.hasNext()) it.next().setContent(JSON.stringify(meta));
  else folder.createFile('meta.json', JSON.stringify(meta), 'application/json');
}
function root_() {
  const p = PropertiesService.getScriptProperties(), id = p.getProperty('ROOT');
  if (id) { try { return DriveApp.getFolderById(id); } catch (e) {} }
  const f = DriveApp.createFolder(ROOT_NAME);
  p.setProperty('ROOT', f.getId());
  return f;
}
function withLock_(fn) {
  const l = LockService.getScriptLock(); l.waitLock(20000);
  try { return fn(); } finally { l.releaseLock(); }
}
function token_(n) {
  const a = 'abcdefghijkmnpqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ23456789';
  let s = ''; for (let i = 0; i < n; i++) s += a[Math.floor(Math.random() * a.length)];
  return s;
}
function clean_(s) { return String(s || '').replace(/[^A-Za-z0-9]/g, '').slice(0, 32); }
function handle_(fn) {
  let out;
  try { out = fn(); } catch (err) { out = { ok: false, error: String(err.message || err) }; }
  return ContentService.createTextOutput(JSON.stringify(out)).setMimeType(ContentService.MimeType.JSON);
}
