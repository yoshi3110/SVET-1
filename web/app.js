// СВЕТ-1 — 推論可視化計算機
// Every lamp and every sound here is driven by values the inference engine
// actually computed. Nothing is decorative animation.
'use strict';

const W = 1920, H = 1080;
const cv = document.getElementById('panel');
const g = cv.getContext('2d');
const $ = id => document.getElementById(id);

const OPS = ['embed', 'attn_norm', 'q', 'k', 'v', 'score', 'mix', 'o', 'ffn_norm', 'gate', 'up', 'act', 'down', 'final_norm', 'head'];
const OP_SHORT = ['EMB', 'NRM', 'Q', 'K', 'V', 'QK', 'MIX', 'O', 'NRM', 'GATE', 'UP', 'ACT', 'DOWN', 'NRM', 'HEAD'];
const OP_GROUP = ['e', 'a', 'a', 'a', 'a', 'a', 'a', 'a', 'f', 'f', 'f', 'f', 'f', 'h', 'h'];
const OP_HEAD = 14, OP_DOWN = 12, OP_EMBED = 0, OP_SCORE = 5, OP_MIX = 6;

const FONT_RU = '"Arial Narrow", "Roboto Condensed", "Helvetica Neue", Arial, sans-serif';
const FONT_JA = '"Yu Gothic UI", "Meiryo", "Hiragino Sans", "Microsoft YaHei", "PingFang SC", "Malgun Gothic", "Noto Sans CJK JP", "Noto Sans", sans-serif';
const FONT_TAPE = '"BIZ UDGothic", "MS Gothic", "Osaka-Mono", "Microsoft YaHei Mono", "Noto Sans Mono CJK JP", monospace';

// ------------------------------------------------------------------ layout
const L = {
  layer: { x: 76, y: 190, pitch: 34, r: 10, cols: 12 },
  ops: { x: 92, y: 298, pitch: 62, r: 10, cols: 8, rowGap: 56 },
  addr: { x: 76, y: 440, pitch: 28, r: 9, n: 17 },
  reg: { x: 76, y: 528, pitch: 29, r: 11 },
  scope: { x: 64, y: 596, w: 492, h: 176 },
  mat: { cols: 70, rows: 64, pitch: 9.6, x: 0, y: 172, r: 3.7 },
  res: { x: 1428, y: 176, cols: 64, rows: 25, px: 7, py: 9.4, r: 2.9 },
  attn: { x: 1412, y: 470, n: 32, pitch: 14.6, r: 5.2 },
  cand: { x: 1400, y: 560, rowH: 28.5 },
  status: { x: 1250, y: 56 },
  punch: { y: 850, h: 82 },
  tape: { y: 944, h: 98 },
  head: 1700,
};
L.mat.x = 600 + (760 - L.mat.cols * L.mat.pitch) / 2;
const MAT_N = L.mat.cols * L.mat.rows;

// geometry that depends on the loaded model (layers, vocabulary size)
const G = { nL: 24, punchBits: 17 };
function bitLen(n) { let b = 1; while ((1 << b) <= n) b++; return b; }
function setGeometry(nLayers, vocab, ffn) {
  nLayers = Math.max(1, Math.min(64, nLayers | 0));
  const addrBits = Math.max(12, bitLen(Math.max(vocab || 0, ffn || 0, 4480) - 1));
  const punchBits = Math.max(12, bitLen((vocab || 102400) - 1));
  if (G.nL === nLayers && L.addr.n === addrBits && G.punchBits === punchBits && SP.layer) return;
  G.nL = nLayers; G.punchBits = punchBits;
  const cols = Math.ceil(nLayers / 2);
  L.layer.cols = cols;
  L.layer.pitch = Math.min(34, 396 / Math.max(1, cols - 1));
  L.layer.r = Math.max(4, Math.min(10, L.layer.pitch * 0.33));
  L.addr.n = addrBits;
  L.addr.pitch = Math.min(28, 478 / (addrBits - 1));
  L.addr.r = Math.max(4, Math.min(9, L.addr.pitch * 0.32));
  L.res.rows = nLayers + 1;
  L.res.py = Math.min(9.4, 236 / nLayers);
  L.res.r = Math.max(1.6, Math.min(2.9, L.res.py * 0.34));
  SP.layer = makeSprites(L.layer.r, AMBER);
  SP.addr = makeSprites(L.addr.r, WARM);
  SP.res = makeSprites(L.res.r, AMBER);
  S.layerB = new Float32Array(nLayers); cnt.layer = new Float32Array(nLayers);
  S.addrB = new Float32Array(addrBits); cnt.addr = new Float32Array(addrBits);
  S.res = Array.from({ length: nLayers + 1 }, () => new Float32Array(64)); S.resFlash = new Float32Array(nLayers + 1);
  bgReady = false;
}

function regX(b) { // b: 15 (sign) .. 0
  const k = 15 - b;
  return L.reg.x + k * L.reg.pitch + (k >= 1 ? 14 : 0) + (k >= 6 ? 14 : 0);
}

// ------------------------------------------------------------------ sprites
function makeSprites(r, rgb, levels = 32) {
  const s = Math.ceil(r * 3.2), size = s * 2;
  const out = [];
  for (let i = 0; i < levels; i++) {
    const a = (i + 1) / levels;
    const c = document.createElement('canvas');
    c.width = c.height = size;
    const x = c.getContext('2d');
    const halo = x.createRadialGradient(s, s, 0, s, s, s);
    halo.addColorStop(0, `rgba(${rgb},${0.55 * a})`);
    halo.addColorStop(0.35, `rgba(${rgb},${0.22 * a})`);
    halo.addColorStop(1, `rgba(${rgb},0)`);
    x.fillStyle = halo; x.fillRect(0, 0, size, size);
    const core = x.createRadialGradient(s - r * 0.25, s - r * 0.25, 0, s, s, r);
    core.addColorStop(0, `rgba(255,250,225,${Math.min(1, a * 1.3)})`);
    core.addColorStop(0.45, `rgba(${rgb},${a})`);
    core.addColorStop(1, `rgba(${rgb},${a * 0.5})`);
    x.fillStyle = core; x.beginPath(); x.arc(s, s, r, 0, Math.PI * 2); x.fill();
    out.push(c);
  }
  out.half = s;
  return out;
}
const AMBER = '255,160,60', WARM = '255,200,120', GREEN = '140,235,110', RED = '255,80,50', BLUE = '120,200,255';
const SP = {
  layer: makeSprites(L.layer.r, AMBER),
  op: makeSprites(L.ops.r, GREEN),
  addr: makeSprites(L.addr.r, WARM),
  reg: makeSprites(L.reg.r, WARM),
  mat: makeSprites(L.mat.r, AMBER),
  res: makeSprites(L.res.r, AMBER),
  attn: makeSprites(L.attn.r, BLUE),
  stG: makeSprites(11, GREEN), stA: makeSprites(11, AMBER), stR: makeSprites(11, RED),
};
function lamp(sp, x, y, b) {
  if (b < 0.015) return;
  const i = Math.min(sp.length - 1, Math.floor(b * sp.length));
  g.drawImage(sp[i], x - sp.half, y - sp.half);
}

// ------------------------------------------------------------------ static background
let bg = null;
function socket(x, c, y, r, glass = '#2b170c') {
  c.fillStyle = '#121310'; c.beginPath(); c.arc(x, y, r + 3, 0, 7); c.fill();
  c.strokeStyle = '#5b6155'; c.lineWidth = 1; c.beginPath(); c.arc(x, y, r + 3, 0, 7); c.stroke();
  const gr = c.createRadialGradient(x - r * .3, y - r * .3, 0, x, y, r);
  gr.addColorStop(0, '#5a3a22'); gr.addColorStop(1, glass);
  c.fillStyle = gr; c.beginPath(); c.arc(x, y, r, 0, 7); c.fill();
}
function label(c, ru, ja, x, y, align = 'left') {
  c.textAlign = align; c.textBaseline = 'alphabetic';
  c.fillStyle = '#ddd5bd'; c.font = `700 17px ${FONT_RU}`;
  if ('letterSpacing' in c) c.letterSpacing = '2px';
  c.fillText(ru, x, y);
  const w = c.measureText(ru).width;
  if ('letterSpacing' in c) c.letterSpacing = '0px';
  if (ja) {
    c.fillStyle = '#9f9883'; c.font = `13px ${FONT_JA}`;
    if (align === 'left') c.fillText(ja, x + w + 12, y);
    else c.fillText(ja, x, y + 17);
  }
}
function frameBox(c, x, y, w, h) {
  c.fillStyle = 'rgba(0,0,0,0.18)'; c.fillRect(x, y, w, h);
  c.strokeStyle = '#151713'; c.lineWidth = 2; c.strokeRect(x + .5, y + .5, w, h);
  c.strokeStyle = '#4c5347'; c.lineWidth = 1; c.strokeRect(x + 2.5, y + 2.5, w - 4, h - 4);
  for (const [sx, sy] of [[x + 10, y + 10], [x + w - 10, y + 10], [x + 10, y + h - 10], [x + w - 10, y + h - 10]]) {
    c.fillStyle = '#6a6f62'; c.beginPath(); c.arc(sx, sy, 4, 0, 7); c.fill();
    c.strokeStyle = '#2a2d27'; c.beginPath(); c.moveTo(sx - 3, sy); c.lineTo(sx + 3, sy); c.stroke();
  }
}
function buildBackground() {
  bg = document.createElement('canvas'); bg.width = W; bg.height = H;
  const c = bg.getContext('2d');
  // enamel paint with noise
  c.fillStyle = '#383e36'; c.fillRect(0, 0, W, H);
  const img = c.getImageData(0, 0, W, H), d = img.data;
  let seed = 7;
  for (let i = 0; i < d.length; i += 4) {
    seed = (seed * 1103515245 + 12345) & 0x7fffffff;
    const n = ((seed >> 16) & 15) - 7;
    d[i] += n; d[i + 1] += n; d[i + 2] += n;
  }
  c.putImageData(img, 0, 0);
  const vg = c.createRadialGradient(W / 2, H / 2, 200, W / 2, H / 2, 1200);
  vg.addColorStop(0, 'rgba(0,0,0,0)'); vg.addColorStop(1, 'rgba(0,0,0,0.45)');
  c.fillStyle = vg; c.fillRect(0, 0, W, H);

  // header
  frameBox(c, 30, 18, 1860, 86);
  c.fillStyle = '#e9e2cf'; c.font = `700 56px ${FONT_RU}`; c.textAlign = 'left';
  if ('letterSpacing' in c) c.letterSpacing = '6px';
  c.fillText('СВЕТ-1', 60, 82);
  if ('letterSpacing' in c) c.letterSpacing = '3px';
  c.font = `700 17px ${FONT_RU}`; c.fillStyle = '#cfc7ae';
  c.fillText('ЭЛЕКТРОННАЯ МАШИНА ВИЗУАЛИЗАЦИИ ВЫВОДА', 300, 58);
  if ('letterSpacing' in c) c.letterSpacing = '0px';
  c.font = `15px ${FONT_JA}`; c.fillStyle = '#a49d88';
  c.fillText(T('c_header'), 300, 84);
  const st = ['ПИТАНИЕ', 'ВВОД', 'ВЫВОД', 'ОСТАНОВ'].map((ru, i) => [ru, T('c_st')[i]]);
  st.forEach(([ru, ja], i) => {
    const x = L.status.x + i * 92;
    socket(x, c, L.status.y - 8, 11);
    c.textAlign = 'center'; c.fillStyle = '#d9d1b9'; c.font = `700 12px ${FONT_RU}`; c.fillText(ru, x, L.status.y + 22);
    c.fillStyle = '#958e7a'; c.font = `11px ${FONT_JA}`; c.fillText(ja, x, L.status.y + 36);
  });
  // nixie housings: TAKT
  c.textAlign = 'left';
  c.fillStyle = '#d9d1b9'; c.font = `700 13px ${FONT_RU}`; c.fillText('ТАКТ', 1640, 40);
  c.fillStyle = '#958e7a'; c.font = `11px ${FONT_JA}`; c.fillText(T('c_takt'), 1680, 40);
  for (let i = 0; i < 4; i++) nixieHousing(c, 1640 + i * 52, 46, 46, 50);

  // left panel
  frameBox(c, 30, 118, 556, 676);
  label(c, 'СЛОЙ', T('c_layer'), 56, 156);
  for (let i = 0; i < G.nL; i++) {
    const [x, y] = layerXY(i); socket(x, c, y, L.layer.r);
    const col = i % L.layer.cols;
    if (col % 4 === 0 || col === L.layer.cols - 1 || i === G.nL - 1) { c.fillStyle = '#8e8875'; c.font = `11px ${FONT_RU}`; c.textAlign = 'center'; c.fillText(String(i + 1), x, y - L.layer.r - 5); }
  }
  for (let i = 0; i < 2; i++) nixieHousing(c, 486 + i * 40, 168, 36, 44);
  label(c, 'ОПЕРАЦИЯ', T('c_ops'), 56, 262);
  for (let i = 0; i < OPS.length; i++) {
    const [x, y] = opXY(i); socket(x, c, y, L.ops.r, '#0f2410');
    c.fillStyle = '#cfc7ae'; c.font = `700 12px ${FONT_RU}`; c.textAlign = 'center'; c.fillText(OP_SHORT[i], x, y + 26);
  }
  label(c, 'АДРЕС', T('c_addr'), 56, 418);
  for (let i = 0; i < L.addr.n; i++) socket(L.addr.x + (L.addr.n - 1 - i) * L.addr.pitch, c, L.addr.y, L.addr.r);
  label(c, 'РЕГИСТР', T('c_reg'), 56, 498);
  for (let b = 15; b >= 0; b--) socket(regX(b), c, L.reg.y, L.reg.r);
  c.fillStyle = '#8e8875'; c.font = `700 11px ${FONT_RU}`; c.textAlign = 'center';
  c.fillText('ЗН', regX(15), L.reg.y + 28);
  c.fillText('ПОРЯДОК', (regX(14) + regX(10)) / 2, L.reg.y + 28);
  c.fillText('МАНТИССА', (regX(9) + regX(0)) / 2, L.reg.y + 28);
  label(c, 'ОСЦИЛЛОГРАФ', T('c_scope'), 56, 586);
  const s = L.scope;
  c.fillStyle = '#0a120b'; roundRect(c, s.x, s.y, s.w, s.h, 14); c.fill();
  c.strokeStyle = '#1c2a1d'; c.lineWidth = 1;
  for (let i = 1; i < 8; i++) { c.beginPath(); c.moveTo(s.x + i * s.w / 8, s.y + 6); c.lineTo(s.x + i * s.w / 8, s.y + s.h - 6); c.stroke(); }
  for (let i = 1; i < 4; i++) { c.beginPath(); c.moveTo(s.x + 6, s.y + i * s.h / 4); c.lineTo(s.x + s.w - 6, s.y + i * s.h / 4); c.stroke(); }
  c.strokeStyle = '#11130f'; c.lineWidth = 4; roundRect(c, s.x, s.y, s.w, s.h, 14); c.stroke();

  // center: memory matrix
  frameBox(c, 596, 118, 768, 676);
  label(c, 'ОЗУ', T('c_mem'), 622, 156);
  c.fillStyle = '#1a120b';
  for (let i = 0; i < MAT_N; i++) {
    const x = L.mat.x + (i % L.mat.cols) * L.mat.pitch + L.mat.pitch / 2;
    const y = L.mat.y + Math.floor(i / L.mat.cols) * L.mat.pitch + L.mat.pitch / 2;
    c.beginPath(); c.arc(x, y, L.mat.r, 0, 7); c.fill();
  }

  // right
  frameBox(c, 1376, 118, 514, 676);
  label(c, 'ПОТОК', T('c_flow'), 1400, 156);
  c.fillStyle = '#1a120b';
  for (let r = 0; r < L.res.rows; r++) {
    c.fillStyle = '#8e8875'; c.font = `10px ${FONT_RU}`; c.textAlign = 'right';
    if (r === 0 || r % 4 === 0 || r === L.res.rows - 1) c.fillText(r === 0 ? 'E' : String(r), L.res.x - 6, L.res.y + r * L.res.py + 4);
    c.fillStyle = '#1a120b';
    for (let k = 0; k < L.res.cols; k++) { c.beginPath(); c.arc(L.res.x + k * L.res.px, L.res.y + r * L.res.py, L.res.r, 0, 7); c.fill(); }
  }
  label(c, 'ВНИМАНИЕ', T('c_attn'), 1400, 446);
  for (let i = 0; i < L.attn.n; i++) socket(L.attn.x + i * L.attn.pitch, c, L.attn.y, L.attn.r, '#0b1a26');
  label(c, 'ПРОГНОЗ', T('c_cand'), 1400, 536);

  // bottom tapes
  frameBox(c, 30, 806, 1860, 256);
  label(c, 'ЛЕНТА', T('c_tape'), 56, 838);
  c.fillStyle = '#cdbd94'; c.fillRect(44, L.punch.y, 1832, L.punch.h);
  c.fillStyle = '#e8dfc6'; c.fillRect(44, L.tape.y, 1832, L.tape.h);
  c.fillStyle = 'rgba(0,0,0,0.25)'; c.fillRect(44, L.punch.y + L.punch.h, 1832, 3); c.fillRect(44, L.tape.y + L.tape.h, 1832, 3);
  bgReady = true;
}
let bgReady = false;
function roundRect(c, x, y, w, h, r) {
  c.beginPath(); c.moveTo(x + r, y); c.arcTo(x + w, y, x + w, y + h, r); c.arcTo(x + w, y + h, x, y + h, r);
  c.arcTo(x, y + h, x, y, r); c.arcTo(x, y, x + w, y, r); c.closePath();
}
function nixieHousing(c, x, y, w, h) {
  const gr = c.createLinearGradient(x, y, x + w, y);
  gr.addColorStop(0, '#0d0a08'); gr.addColorStop(.5, '#221811'); gr.addColorStop(1, '#0d0a08');
  c.fillStyle = gr; roundRect(c, x, y, w, h, 8); c.fill();
  c.strokeStyle = '#555a4e'; c.lineWidth = 1.5; roundRect(c, x, y, w, h, 8); c.stroke();
}
function nixie(x, y, w, h, ch, on = 1) {
  g.save();
  g.font = `400 ${Math.round(h * 0.82)}px "Consolas", "Courier New", monospace`;
  g.textAlign = 'center'; g.textBaseline = 'middle';
  g.fillStyle = 'rgba(120,70,40,0.25)'; g.fillText('8', x + w / 2, y + h / 2 + 2);
  if (on > 0) {
    g.shadowColor = `rgba(255,120,40,${0.9 * on})`; g.shadowBlur = 14;
    g.fillStyle = `rgba(255,${150 + 60 * on | 0},90,${on})`;
    g.fillText(ch, x + w / 2, y + h / 2 + 2);
  }
  g.restore();
}
function layerXY(i) { const c = L.layer.cols; return [L.layer.x + (i % c) * L.layer.pitch, L.layer.y + Math.floor(i / c) * 44]; }
function opXY(i) { const row = i < 8 ? 0 : 1, col = i < 8 ? i : i - 8; return [L.ops.x + col * L.ops.pitch, L.ops.y + row * L.ops.rowGap]; }

// ------------------------------------------------------------------ state
const S = {
  mat: new Float32Array(MAT_N),
  layerB: new Float32Array(24), opB: new Float32Array(15), addrB: new Float32Array(17), regB: new Float32Array(16),
  res: Array.from({ length: 25 }, () => new Float32Array(64)), resFlash: new Float32Array(25),
  attn: new Float32Array(32), attnLabels: [],
  cands: [], candProgress: 0, chosen: -1, chosenFlash: 0,
  status: { power: 0, read: 0, write: 0, halt: 1 },
  takt: 0, layerNow: -1, opNow: -1, headProgress: 0,
  tape: [], punches: [], tapeTarget: 0, tapeScroll: 0,
  posLabels: [],
};
let queue = [];       // scheduled frames
let curFrame = null, lastIdx = 0;
let running = false, genId = null, fetching = false, serverDone = false;
let outText = '';

// float32 -> float16 bits
const f32 = new Float32Array(1), u32 = new Uint32Array(f32.buffer);
function toHalf(v) {
  f32[0] = v; const x = u32[0];
  const s = (x >>> 16) & 0x8000;
  const e8 = (x >>> 23) & 0xff;
  let m = x & 0x7fffff;
  if (e8 === 255) return s | 0x7c00 | (m ? 0x200 : 0);
  let e = e8 - 127 + 15;
  if (e >= 31) return s | 0x7c00;
  if (e <= 0) {
    if (e < -10) return s;
    m = (m | 0x800000) >> (1 - e);
    return s | ((m + 0x1000) >> 13);
  }
  return s | ((e << 10) + ((m + 0x1000) >> 13));
}

// ------------------------------------------------------------------ frames
function parseFrame(buf) {
  const dv = new DataView(buf);
  const jl = dv.getUint32(0, true);
  const meta = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, jl)));
  let off = (4 + jl + 3) & ~3;
  const vals = new Float32Array(buf, off, meta.nVals);
  off += meta.nVals * 4;
  const hidden = new Float32Array(buf, off, meta.hiddenRows * meta.hiddenDim);
  const segs = meta.segs.map(([op, layer, start, len]) => ({ op, layer, start, len, rms: 1 }));
  const segIdx = new Uint16Array(meta.nVals);
  segs.forEach((s, k) => {
    segIdx.fill(k, s.start, s.start + s.len);
    let ss = 0;
    for (let i = s.start; i < s.start + s.len; i++) ss += vals[i] * vals[i];
    s.rms = Math.sqrt(ss / Math.max(1, s.len)) || 1e-6;
  });
  // residual rows: 64 lamps, each = max |h| over a group of dims, scaled by row rms
  const res = [];
  for (let r = 0; r < meta.hiddenRows; r++) {
    const row = hidden.subarray(r * meta.hiddenDim, (r + 1) * meta.hiddenDim);
    let ss = 0; for (const v of row) ss += v * v;
    const rms = Math.sqrt(ss / row.length) || 1e-6;
    const per = Math.ceil(row.length / 64), out = new Float32Array(64);
    for (let k = 0; k < 64; k++) {
      let m = 0;
      for (let i = k * per; i < Math.min(row.length, (k + 1) * per); i++) m = Math.max(m, Math.abs(row[i]));
      out[k] = Math.min(1, m / (rms * 4));
    }
    res.push(out);
  }
  return { meta, vals, segs, segIdx, res };
}

// ------------------------------------------------------------------ audio
let ac = null, nodes = null;
const chip = { p1: 0, p2: 0, tri: 0, lfsr: 1, nz: 0, nzPh: 0, tick: 0 };
function initAudio() {
  if (ac) return;
  ac = new (window.AudioContext || window.webkitAudioContext)();
  const split = ac.createChannelSplitter(3);
  const gains = [ac.createGain(), ac.createGain(), ac.createGain()];
  const master = ac.createGain();
  const hp = ac.createBiquadFilter(); hp.type = 'highpass'; hp.frequency.value = 25;
  const comp = ac.createDynamicsCompressor(); comp.threshold.value = -10; comp.ratio.value = 4;
  gains.forEach((gn, i) => { split.connect(gn, i); gn.connect(master); });
  master.connect(hp); hp.connect(comp); comp.connect(ac.destination);
  const analyser = ac.createAnalyser(); analyser.fftSize = 2048; comp.connect(analyser);
  const recDest = ac.createMediaStreamDestination(); comp.connect(recDest);
  nodes = { split, gains, master, analyser, recDest, scopeBuf: new Float32Array(2048) };
  applyMix();
  updateSpeedInfo();
}
function applyMix() {
  if (!nodes) return;
  nodes.master.gain.value = +$('volMaster').value;
  nodes.gains[0].gain.value = +$('volBit').value;
  nodes.gains[1].gain.value = +$('volPcm').value;
  nodes.gains[2].gain.value = +$('volChip').value;
}
const PENTA = [0, 2, 4, 7, 9];
function noteHz(n) { return 440 * Math.pow(2, (n - 69) / 12); }
function pentaNote(base, deg) { return base + PENTA[((deg % 5) + 5) % 5] + 12 * Math.floor(deg / 5); }

function synth(fr, stride) {
  const sr = ac.sampleRate, n = Math.max(1, Math.ceil(fr.meta.nVals / stride));
  const buf = ac.createBuffer(3, n, sr);
  const cBit = buf.getChannelData(0), cPcm = buf.getChannelData(1), cChip = buf.getChannelData(2);
  const bit = +$('bitSel').value;
  const { vals, segs, segIdx } = fr;
  // channel 0/1: direct
  for (let j = 0; j < n; j++) {
    const i = Math.min(fr.meta.nVals - 1, j * stride);
    const v = vals[i], s = segs[segIdx[i]];
    cBit[j] = ((toHalf(v) >> bit) & 1) ? 0.5 : -0.5;
    cPcm[j] = Math.tanh(v / (3 * s.rms)) * 0.8;
  }
  // channel 2: 4-voice chip, parameters derived per block from the values
  const B = 512;
  let lastSeg = -1;
  for (let j0 = 0; j0 < n; j0 += B) {
    const j1 = Math.min(n, j0 + B);
    const i0 = Math.min(fr.meta.nVals - 1, j0 * stride);
    const sk = segIdx[i0], s = segs[sk];
    let acc = 0, cnt = 0;
    for (let j = j0; j < j1; j++) { const i = Math.min(fr.meta.nVals - 1, j * stride); acc += Math.abs(vals[i]) / segs[segIdx[i]].rms; cnt++; }
    const x = acc / cnt; // ~0.8 for gaussian-like values
    const deg = Math.max(0, Math.min(14, Math.floor(x * 7)));
    const grp = OP_GROUP[s.op];
    const f1 = grp === 'a' || grp === 'e' ? noteHz(pentaNote(57, deg)) : 0;
    const f2 = grp === 'f' || grp === 'e' ? noteHz(pentaNote(64, deg)) : 0;
    const ftri = s.layer >= 0 ? noteHz(pentaNote(33, Math.floor(s.layer * 10 / G.nL))) : 0;
    const noiseOn = grp === 'h';
    const nzPeriod = noiseOn ? Math.max(2, Math.round(40 / (0.3 + x))) : 0;
    if (sk !== lastSeg) { chip.tick = 0.012 * sr; lastSeg = sk; }
    for (let j = j0; j < j1; j++) {
      let o = 0;
      if (f1) { chip.p1 = (chip.p1 + f1 / sr) % 1; o += (chip.p1 < 0.5 ? 1 : -1) * 0.16; }
      if (f2) { chip.p2 = (chip.p2 + f2 / sr) % 1; o += (chip.p2 < 0.25 ? 1 : -1) * 0.13; }
      if (ftri) {
        chip.tri = (chip.tri + ftri / sr) % 1;
        const t = chip.tri < 0.5 ? chip.tri * 2 : 2 - chip.tri * 2;
        o += (Math.round(t * 15) / 15 * 2 - 1) * 0.22;
      }
      if (noiseOn || chip.tick > 0) {
        const per = noiseOn ? nzPeriod : 3;
        if (++chip.nzPh >= per) { chip.nzPh = 0; const b = ((chip.lfsr ^ (chip.lfsr >> 1)) & 1); chip.lfsr = (chip.lfsr >> 1) | (b << 14); }
        const nz = (chip.lfsr & 1) ? 1 : -1;
        if (noiseOn) o += nz * 0.12;
        if (chip.tick > 0) { o += nz * 0.18 * (chip.tick / (0.012 * sr)); chip.tick--; }
      }
      cChip[j] = o;
    }
  }
  // the moment a token is decided: a short bell at the very end
  if (fr.meta.outId >= 0) {
    const len = Math.min(n, Math.floor(0.14 * sr)), st = n - len;
    for (let j = 0; j < len; j++) {
      const env = Math.exp(-j / (0.035 * sr));
      cChip[st + j] += Math.sin(2 * Math.PI * 1318.5 * j / sr) * 0.35 * env;
    }
  }
  return buf;
}

let nextT = 0;
function schedule(fr) {
  const stride = fr.meta.kind === 'prefill' ? +$('speedRead').value : +$('speedGen').value;
  const buf = synth(fr, stride);
  const now = ac.currentTime;
  const start = Math.max(nextT, now + 0.08);
  const src = ac.createBufferSource();
  src.buffer = buf; src.connect(nodes.split); src.start(start);
  fr.src = src; fr.start = start; fr.end = start + buf.length / ac.sampleRate; fr.stride = stride;
  nextT = fr.end;
  queue.push(fr);
}

// ------------------------------------------------------------------ server
async function api(path, body) {
  const r = await fetch(path, body === undefined ? {} : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  if (!r.ok) throw new Error(await r.text());
  return r.json();
}
let lastStatus = null, catalogKey = '';
function esc(t) { return String(t).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]); }
function renderCatalog(st) {
  const key = JSON.stringify([LANG, st.models, st.model, st.loaded, st.loading, st.download.running, st.download.model]);
  if (key === catalogKey) return;
  catalogKey = key;
  const busy = st.loading || st.download.running;
  const isRec = e => (e.recommend || []).includes(LANG);
  const cat = [...(st.catalog || [])].sort((a, b) => isRec(b) - isRec(a));
  const langs = e => e.langs.map(l => T('langNames')[l] || l).join('・');
  let html = '';
  for (const e of cat) {
    const have = st.models.includes(e.id), using = st.model === e.id && st.loaded;
    let btn;
    if (using) btn = `<span class="tag on">${T('in_use')}</span>`;
    else if (have) btn = `<button data-use="${esc(e.id)}" ${busy ? 'disabled' : ''}>${T('use')}</button>`;
    else btn = `<button data-dl="${esc(e.id)}" ${busy ? 'disabled' : ''}>${T('download')} (${e.sizeMB} MB)</button>`;
    html += `<div class="card${isRec(e) ? ' rec' : ''}${using ? ' using' : ''}">
      <div class="cname">${esc(e.name)} ${isRec(e) ? `<span class="tag">${T('rec_mark')}</span>` : ''}</div>
      <div class="small">${T('good_at')}: ${esc(langs(e))} ・ ${esc(e.params)} ・ ${T('license')}: ${esc(e.license)}${have && !using ? ' ・ ' + T('installed') : ''}</div>
      <div class="cbtn">${btn}</div></div>`;
  }
  const extra = st.models.filter(m => !(st.catalog || []).some(e => e.id === m));
  if (extra.length) {
    html += `<div class="small" style="margin-top:8px">${T('others')}</div>`;
    for (const m of extra) {
      const using = st.model === m && st.loaded;
      html += `<div class="card${using ? ' using' : ''}"><div class="cname">${esc(m)}</div><div class="cbtn">${using ? `<span class="tag on">${T('in_use')}</span>` : `<button data-use="${esc(m)}" ${busy ? 'disabled' : ''}>${T('use')}</button>`}</div></div>`;
    }
  }
  $('catalog').innerHTML = html;
}
$('catalog').addEventListener('click', async e => {
  const b = e.target.closest('button'); if (!b) return;
  b.disabled = true;
  try {
    if (b.dataset.dl) await api('/api/download?id=' + encodeURIComponent(b.dataset.dl), {});
    if (b.dataset.use) { await stop(false); await api('/api/load?name=' + encodeURIComponent(b.dataset.use), {}); }
  } catch (err) { console.error(err); }
  catalogKey = ''; pollStatus();
});
async function pollStatus() {
  try {
    const st = await api('/api/status');
    st.models = st.models || [];
    st.download = st.download || {};
    lastStatus = st;
    const el = $('modelStatus');
    el.classList.toggle('err', !!st.loadErr || !!st.download.error);
    $('dlBarBox').hidden = !st.download.running;
    if (st.download.running) {
      const p = st.download.total > 0 ? st.download.done / st.download.total : 0;
      $('dlBar').style.width = (p * 100).toFixed(1) + '%';
      el.textContent = T('downloading', st.download.model, st.download.file, (st.download.done / 1e6).toFixed(0), (st.download.total / 1e6).toFixed(0));
    } else if (st.download.error) el.textContent = T('dl_error', st.download.error);
    else if (st.loaded) el.textContent = T('model_line', st);
    else if (st.loading) el.textContent = T('loading');
    else if (st.loadErr) el.textContent = T('load_failed', st.loadErr);
    else el.textContent = T('no_model');
    renderCatalog(st);
    if (st.loaded) setGeometry(st.layers, st.vocab, st.ffn);
    const ds = st.loaded && st.chat && st.chat.defaultSystem;
    $('sysDefault').textContent = ds ? T('sys_default') + ds : '';
    $('version').textContent = st.version ? `v${st.version} ・ © 2026 ${st.author || ''}` : '';
    S.status.power = st.loaded ? 1 : 0;
    $('startBtn').disabled = !st.loaded;
    updateSpeedInfo();
  } catch (e) {
    console.error(e);
    $('modelStatus').textContent = e instanceof TypeError && /fetch/i.test(e.message) ? T('server_down') : T('ui_error', e.message);
    $('modelStatus').classList.add('err');
    S.status.power = 0;
  }
}
function updateSpeedInfo() {
  if (!lastStatus || !lastStatus.loaded) { $('speedInfo').textContent = ''; return; }
  const vpt = lastStatus.valuesPerToken || 600000;
  const sr = ac ? ac.sampleRate : 48000;
  const sec = vpt / sr / +$('speedGen').value;
  $('speedInfo').textContent = T('speed_info', Math.round(vpt / 1000), sec.toFixed(1), sr);
}

async function start() {
  initAudio();
  await ac.resume();
  await stop(true);
  resetVisual();
  const req = {
    mode: document.querySelector('input[name=mode]:checked').value,
    system: $('system').value, prompt: $('prompt').value,
    maxTokens: +$('maxTokens').value, temperature: +$('temp').value, topP: +$('topP').value,
    repPenalty: +$('rep').value, seed: +$('seed').value,
  };
  try {
    const r = await api('/api/generate', req);
    genId = r.id; running = true; serverDone = false;
    nextT = ac.currentTime + 0.15;
    S.status.halt = 0;
    pumpFetch();
  } catch (e) {
    alert(T('start_failed', e.message));
  }
}
async function stop(silent) {
  running = false; genId = null;
  for (const f of queue) { try { f.src.stop(); } catch (e) { } }
  queue = []; curFrame = null;
  if (!silent) { try { await api('/api/stop', {}); } catch (e) { } }
  S.status.halt = 1; S.status.read = S.status.write = 0;
}
async function pumpFetch() {
  if (fetching) return;
  fetching = true;
  const myId = genId;
  try {
    while (running && genId === myId && !serverDone) {
      const ahead = nextT - ac.currentTime;
      if (ahead > 6 && queue.length >= 2) { await sleep(200); continue; }
      const r = await fetch('/api/next?id=' + myId, { cache: 'no-store' });
      if (genId !== myId) break;
      if (r.status === 204) { serverDone = true; break; }
      const fr = parseFrame(await r.arrayBuffer());
      schedule(fr);
      if (fr.meta.final) { serverDone = true; break; }
    }
  } catch (e) {
    console.error(e);
  }
  fetching = false;
}
const sleep = ms => new Promise(r => setTimeout(r, ms));

function resetVisual() {
  S.mat.fill(0); S.res.forEach(r => r.fill(0)); S.resFlash.fill(0); S.attn.fill(0);
  S.cands = []; S.chosen = -1; S.tape = []; S.punches = []; S.posLabels = [];
  S.tapeScroll = 0; S.takt = 0;
  outText = ''; $('outText').textContent = '';
  lastIdx = 0; curFrame = null;
}

// ------------------------------------------------------------------ frame events
function tapePush(text, kind) {
  if (!text) return;
  g.font = `30px ${FONT_TAPE}`;
  S.tape.push({ text, kind, w: g.measureText(text).width });
  if (S.tape.length > 400) S.tape.splice(0, 100);
}
function labelText(lbl) { return lbl.replace(/␣/g, ' '); }
function onFrameStart(fr) {
  const m = fr.meta;
  S.takt = m.pos;
  S.posLabels[m.pos] = m.inLabel;
  S.punches.push(m.inId);
  if (S.punches.length > 260) S.punches.shift();
  if (m.kind === 'prefill') {
    const special = /^<.*>$/.test(m.inLabel);
    tapePush(special ? m.inLabel : labelText(m.inLabel), special ? 'special' : 'in');
  }
  S.cands = m.topk; S.candProgress = 0; S.chosen = -1;
  S.status.read = m.kind === 'prefill' ? 1 : 0;
  S.status.write = m.kind === 'gen' || (m.kind === 'prefill' && m.outId >= 0) ? 1 : 0;
  lastIdx = 0;
}
function onFrameEnd(fr) {
  const m = fr.meta;
  S.candProgress = 1;
  if (m.outId >= 0) {
    S.chosen = m.outId; S.chosenFlash = 1;
    if (m.emitted) {
      tapePush(m.emitted, 'out');
      outText += m.emitted;
      $('outText').textContent = outText;
      $('outText').scrollTop = 1e9;
    }
  }
  if (m.final) { S.status.halt = 1; S.status.read = S.status.write = 0; }
}

// process values [from, to) of the current frame: lamps integrate what they saw
const cnt = { reg: new Float32Array(16), addr: new Float32Array(17), op: new Float32Array(15), layer: new Float32Array(24), n: 0 };
function advance(fr, from, to) {
  cnt.reg.fill(0); cnt.addr.fill(0); cnt.op.fill(0); cnt.layer.fill(0); cnt.n = 0;
  if (to - from > 400000) from = to - 400000;
  const { vals, segs, segIdx } = fr;
  for (let i = from; i < to; i++) {
    const sk = segIdx[i], s = segs[sk];
    const local = i - s.start, v = vals[i];
    const lampI = s.len <= MAT_N ? local : Math.floor(local * MAT_N / s.len);
    const r = Math.abs(v) / ((s.len > MAT_N ? 4 : 2.6) * s.rms);
    const b = r >= 1 ? 1 : r * r * (3 - 2 * r);
    if (b > S.mat[lampI]) S.mat[lampI] = b;
    const h = toHalf(v);
    for (let k = 0; k < 16; k++) if ((h >> k) & 1) cnt.reg[k]++;
    for (let k = 0; k < cnt.addr.length; k++) if ((local >> k) & 1) cnt.addr[k]++;
    cnt.op[s.op]++;
    if (s.layer >= 0 && s.layer < cnt.layer.length) cnt.layer[s.layer]++;
    cnt.n++;
    if (local === s.len - 1) {
      if (s.op === OP_EMBED) setRes(fr, 0);
      else if (s.op === OP_DOWN) setRes(fr, s.layer + 1);
    }
    if (s.op === OP_SCORE || s.op === OP_MIX) S.layerNow = s.layer;
  }
  const last = segs[segIdx[Math.max(0, to - 1)]];
  S.opNow = last.op; S.layerNow = last.layer;
  S.headProgress = last.op === OP_HEAD ? (to - 1 - last.start) / last.len : (last.op === 13 ? 0 : S.headProgress);
  if (last.op === OP_SCORE || last.op === OP_MIX) {
    const at = fr.meta.attn[last.layer];
    if (at) {
      let mx = 1e-9; for (const a of at) mx = Math.max(mx, a);
      const T = at.length;
      for (let k = 0; k < 32; k++) {
        const p = T - 32 + k;
        const val = p >= 0 ? at[p] / mx : 0;
        S.attn[k] = Math.max(S.attn[k], val);
      }
    }
  }
}
function setRes(fr, row) {
  if (row < fr.res.length && row < S.res.length) { S.res[row].set(fr.res[row]); S.resFlash[row] = 1; }
}

// ------------------------------------------------------------------ render
let lastT = performance.now();
function render(nowMs) {
  const dt = Math.min(0.1, (nowMs - lastT) / 1000); lastT = nowMs;
  const tau = +$('glow').value;
  const decay = Math.exp(-dt / tau), fast = Math.exp(-dt / 0.06);
  if (!bgReady) buildBackground();

  // drive state from the audio clock
  let fresh = false;
  if (ac && queue.length) {
    const t = ac.currentTime;
    while (queue.length && t >= queue[0].end) {
      const f = queue.shift();
      if (curFrame !== f) { onFrameStart(f); curFrame = f; }
      advance(f, lastIdx, f.meta.nVals);
      onFrameEnd(f);
      curFrame = null; lastIdx = 0;
      fresh = true;
    }
    if (queue.length && t >= queue[0].start) {
      const f = queue[0];
      if (curFrame !== f) { onFrameStart(f); curFrame = f; }
      const idx = Math.min(f.meta.nVals, Math.floor((t - f.start) * ac.sampleRate * f.stride));
      if (idx > lastIdx) { advance(f, lastIdx, idx); lastIdx = idx; fresh = true; }
    }
  }
  const tgt = (arr, c) => { for (let k = 0; k < arr.length; k++) { const want = cnt.n ? c[k] / cnt.n : 0; arr[k] = want + (arr[k] - want) * fast; } };
  if (fresh) { tgt(S.regB, cnt.reg); tgt(S.addrB, cnt.addr); tgt(S.opB, cnt.op); tgt(S.layerB, cnt.layer); cnt.n = 0; }
  else { for (const a of [S.regB, S.addrB, S.opB, S.layerB]) for (let k = 0; k < a.length; k++) a[k] *= fast; }
  for (let i = 0; i < MAT_N; i++) S.mat[i] *= decay;
  for (let k = 0; k < 32; k++) S.attn[k] *= Math.exp(-dt / 0.4);
  for (let r = 0; r < S.resFlash.length; r++) S.resFlash[r] *= Math.exp(-dt / 1.2);
  S.chosenFlash *= Math.exp(-dt / 0.8);
  if (curFrame && curFrame.meta.kind) S.candProgress = Math.max(S.candProgress, S.headProgress);

  // ---- draw
  g.globalCompositeOperation = 'source-over';
  g.drawImage(bg, 0, 0);
  g.globalCompositeOperation = 'lighter';
  // status
  const sx = L.status.x, sy = L.status.y - 8;
  lamp(SP.stG, sx, sy, S.status.power);
  lamp(SP.stA, sx + 92, sy, S.status.read * (curFrame ? 1 : 0.4));
  lamp(SP.stA, sx + 184, sy, S.status.write * (curFrame ? 1 : 0.4));
  lamp(SP.stR, sx + 276, sy, S.status.halt * S.status.power);
  for (let i = 0; i < G.nL; i++) { const [x, y] = layerXY(i); lamp(SP.layer, x, y, S.layerB[i]); }
  for (let i = 0; i < 15; i++) { const [x, y] = opXY(i); lamp(SP.op, x, y, Math.min(1, S.opB[i] * 1.2)); }
  for (let k = 0; k < L.addr.n; k++) lamp(SP.addr, L.addr.x + (L.addr.n - 1 - k) * L.addr.pitch, L.addr.y, S.addrB[k]);
  for (let b = 0; b < 16; b++) lamp(SP.reg, regX(b), L.reg.y, S.regB[b]);
  for (let i = 0; i < MAT_N; i++) {
    const b = S.mat[i]; if (b < 0.02) continue;
    lamp(SP.mat, L.mat.x + (i % L.mat.cols) * L.mat.pitch + L.mat.pitch / 2, L.mat.y + Math.floor(i / L.mat.cols) * L.mat.pitch + L.mat.pitch / 2, b);
  }
  for (let r = 0; r < S.res.length; r++) {
    const fl = 0.3 + 0.7 * S.resFlash[r], row = S.res[r];
    for (let k = 0; k < 64; k++) lamp(SP.res, L.res.x + k * L.res.px, L.res.y + r * L.res.py, row[k] * fl);
  }
  for (let k = 0; k < 32; k++) lamp(SP.attn, L.attn.x + k * L.attn.pitch, L.attn.y, S.attn[k]);
  g.globalCompositeOperation = 'source-over';

  // nixies
  const takt = String(S.takt).padStart(4, '0').slice(-4);
  for (let i = 0; i < 4; i++) nixie(1640 + i * 52, 46, 46, 50, takt[i], S.status.power);
  const lay = S.layerNow >= 0 && curFrame ? String(S.layerNow + 1).padStart(2, '0') : '--';
  for (let i = 0; i < 2; i++) nixie(486 + i * 40, 168, 36, 44, lay[i], S.status.power * (curFrame ? 1 : 0.35));

  drawMatrixCaption();
  drawAttnLabels();
  drawCands();
  drawScope();
  drawTapes(dt);
  requestAnimationFrame(render);
}

function drawMatrixCaption() {
  g.textAlign = 'right'; g.textBaseline = 'alphabetic';
  if (curFrame && S.opNow >= 0) {
    const s = curFrame.segs[curFrame.segIdx[Math.max(0, lastIdx - 1)]];
    g.fillStyle = '#ffcf8a'; g.font = `700 16px ${FONT_RU}`;
    const lay = s.layer >= 0 ? `L${s.layer + 1} · ` : '';
    const cap = `${lay}${OP_SHORT[s.op]} · ${s.len.toLocaleString()}`;
    g.fillText(cap, 1342, 156);
    const w = g.measureText(cap).width;
    g.fillStyle = '#c9b48f'; g.font = `13px ${FONT_JA}`;
    g.fillText(T('ops')[s.op] + (s.len > MAT_N ? T('c_compress', Math.ceil(s.len / MAT_N)) : ''), 1342 - w - 12, 156);
  }
}
function drawAttnLabels() {
  const pos = S.takt;
  g.font = `13px ${FONT_JA}`; g.textAlign = 'center'; g.fillStyle = '#b8b09a';
  for (let k = 0; k < 32; k++) {
    const p = pos - 31 + k;
    if (p < 0 || !S.posLabels[p]) continue;
    let t = S.posLabels[p].replace(/^␣/, '');
    if (/^<.*>$/.test(t)) t = '◆';
    g.fillText(Array.from(t)[0] || '·', L.attn.x + k * L.attn.pitch, L.attn.y + 26);
  }
}
function drawCands() {
  const c = L.cand;
  const prog = Math.min(1, S.candProgress);
  for (let i = 0; i < 8; i++) {
    const y = c.y + i * c.rowH;
    const cd = S.cands[i];
    g.fillStyle = '#1a1b17'; g.fillRect(c.x + 160, y - 9, 300, 16);
    if (!cd) continue;
    const isChosen = cd.id === S.chosen;
    let t = cd.label; if (t.length > 9) t = t.slice(0, 8) + '…';
    g.textAlign = 'left'; g.font = `16px ${FONT_TAPE}`;
    g.fillStyle = isChosen ? `rgb(255,${200 + 55 * S.chosenFlash | 0},140)` : `rgba(220,212,190,${0.35 + 0.65 * prog})`;
    g.fillText(t, c.x + 6, y + 5);
    // segmented bar
    const segs = 30, on = Math.round(Math.sqrt(cd.p) * segs * prog);
    for (let k = 0; k < segs; k++) {
      const lit = k < on;
      g.fillStyle = lit ? (isChosen ? '#ffd27a' : (k > 24 ? '#ff7a4a' : '#e8a24a')) : '#2b2a24';
      g.fillRect(c.x + 162 + k * 10, y - 7, 8, 12);
    }
    g.textAlign = 'right'; g.font = `13px ${FONT_RU}`; g.fillStyle = '#a49d88';
    g.fillText((cd.p * 100 * prog).toFixed(1) + '%', 1878, y + 4);
  }
}
function drawScope() {
  const s = L.scope;
  if (!nodes) return;
  const buf = nodes.scopeBuf;
  nodes.analyser.getFloatTimeDomainData(buf);
  g.save();
  roundRect(g, s.x, s.y, s.w, s.h, 14); g.clip();
  g.strokeStyle = 'rgba(120,255,140,0.9)'; g.lineWidth = 1.6;
  g.shadowColor = 'rgba(80,255,120,0.8)'; g.shadowBlur = 8;
  g.beginPath();
  const N = 1024;
  for (let i = 0; i < N; i++) {
    const x = s.x + (i / (N - 1)) * s.w, y = s.y + s.h / 2 - buf[i] * s.h * 0.42;
    i ? g.lineTo(x, y) : g.moveTo(x, y);
  }
  g.stroke();
  g.restore();
}
function drawTapes(dt) {
  // punched tape: one column per token, 17 holes = token id in binary
  const P = L.punch, colW = 9, head = L.head;
  g.save();
  g.beginPath(); g.rect(44, P.y, 1832, P.h); g.clip();
  const n = S.punches.length;
  for (let c = 0; c < n; c++) {
    const x = head - (n - 1 - c) * colW;
    if (x < 40) continue;
    const id = S.punches[c];
    const pb = G.punchBits, ph = (P.h - 16) / (pb - 1);
    for (let b = 0; b < pb; b++) {
      const y = P.y + 6 + (pb - 1 - b) * ph + (b < 8 ? 4 : 0);
      if ((id >> b) & 1) { g.fillStyle = '#1b160e'; g.beginPath(); g.arc(x, y, 1.7, 0, 7); g.fill(); }
    }
    g.fillStyle = 'rgba(40,30,15,0.35)'; g.beginPath(); g.arc(x, P.y + 6 + (pb - 8.5) * ph + 2, 1, 0, 7); g.fill(); // sprocket
  }
  g.restore();
  // text tape
  const T = L.tape;
  let total = 0; for (const it of S.tape) total += it.w;
  S.tapeTarget = total;
  S.tapeScroll += (S.tapeTarget - S.tapeScroll) * Math.min(1, dt * 8);
  g.save();
  g.beginPath(); g.rect(44, T.y, 1832, T.h); g.clip();
  g.font = `30px ${FONT_TAPE}`; g.textBaseline = 'middle'; g.textAlign = 'left';
  let x = head - S.tapeScroll;
  for (const it of S.tape) {
    if (x + it.w > 40 && x < 1880) {
      g.fillStyle = it.kind === 'out' ? '#1d160c' : it.kind === 'special' ? '#a0703a' : '#7b735f';
      if (it.kind === 'special') { g.font = `16px ${FONT_RU}`; g.fillText(it.text, x, T.y + T.h / 2); g.font = `30px ${FONT_TAPE}`; }
      else g.fillText(it.text.replace(/\n/g, '⏎'), x, T.y + T.h / 2);
    }
    x += it.w;
  }
  g.restore();
  // print head marker
  g.fillStyle = 'rgba(180,60,30,0.85)';
  g.fillRect(head + 4, P.y - 6, 3, T.y + T.h - P.y + 12);
  g.beginPath(); g.moveTo(head - 3, P.y - 10); g.lineTo(head + 14, P.y - 10); g.lineTo(head + 5.5, P.y - 1); g.fill();
}

// ------------------------------------------------------------------ recording
let rec = null, recChunks = [];
function toggleRec() {
  initAudio();
  if (rec) { rec.stop(); return; }
  const stream = cv.captureStream(60);
  nodes.recDest.stream.getAudioTracks().forEach(t => stream.addTrack(t));
  const types = ['video/webm;codecs=vp9,opus', 'video/webm;codecs=vp8,opus', 'video/webm'];
  const mime = types.find(t => MediaRecorder.isTypeSupported(t)) || '';
  rec = new MediaRecorder(stream, { mimeType: mime, videoBitsPerSecond: 16e6 });
  recChunks = [];
  rec.ondataavailable = e => { if (e.data.size) recChunks.push(e.data); };
  rec.onstop = () => {
    const blob = new Blob(recChunks, { type: 'video/webm' });
    const a = document.createElement('a');
    const d = new Date(), p = n => String(n).padStart(2, '0');
    a.download = `SVET-1_${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}_${p(d.getHours())}${p(d.getMinutes())}${p(d.getSeconds())}.webm`;
    a.href = URL.createObjectURL(blob); a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 60000);
    rec = null;
    $('recBtn').textContent = T('rec_start'); $('recBtn').classList.remove('rec');
    $('recInfo').textContent = T('rec_saved', (blob.size / 1e6).toFixed(1));
  };
  rec.start(1000);
  $('recBtn').textContent = T('rec_stop'); $('recBtn').classList.add('rec');
  $('recInfo').textContent = T('recording');
}

// ------------------------------------------------------------------ wiring / i18n
for (let b = 15; b >= 0; b--) {
  const o = document.createElement('option');
  o.value = b;
  if (b === 13) o.selected = true;
  $('bitSel').appendChild(o);
}
for (const [code, name] of Object.entries(LANGS)) {
  const o = document.createElement('option'); o.value = code; o.textContent = name; $('langSel').appendChild(o);
}
let promptTouched = false;
$('prompt').addEventListener('input', () => { promptTouched = true; });
function applyI18n() {
  document.documentElement.lang = LANG;
  $('langSel').value = LANG;
  document.querySelectorAll('[data-i18n]').forEach(el => { el.textContent = T(el.dataset.i18n); });
  document.querySelectorAll('[data-i18n-ph]').forEach(el => { el.placeholder = T(el.dataset.i18nPh); });
  document.querySelectorAll('[data-i18n-title]').forEach(el => { el.title = T(el.dataset.i18nTitle); });
  for (const o of $('speedGen').options) o.textContent = o.value === '1' ? T('speed_1') : T('speed_n', o.value);
  for (const o of $('speedRead').options) o.textContent = T('speed_n', o.value);
  for (const o of $('bitSel').options) o.textContent = T('bit_name', +o.value);
  if (!promptTouched) $('prompt').value = T('prompt_default');
  if (rec) $('recBtn').textContent = T('rec_stop');
  catalogKey = ''; bgReady = false;
  if (lastStatus) { pollStatus(); }
}
$('langSel').addEventListener('change', e => {
  LANG = e.target.value;
  try { localStorage.setItem('svet.lang', LANG); } catch (err) { }
  applyI18n();
});
applyI18n();
['volMaster', 'volBit', 'volPcm', 'volChip'].forEach(id => $(id).addEventListener('input', applyMix));
$('speedGen').addEventListener('change', updateSpeedInfo);
$('startBtn').onclick = start;
$('stopBtn').onclick = () => stop(false);
$('recBtn').onclick = toggleRec;
$('fsBtn').onclick = () => $('stage').requestFullscreen();
function toggleDrawer() { const d = $('drawer'); d.hidden = !d.hidden; $('showBtn').hidden = !d.hidden; }
$('hideBtn').onclick = toggleDrawer; $('showBtn').onclick = toggleDrawer;
document.addEventListener('keydown', e => {
  if (/INPUT|TEXTAREA|SELECT/.test(e.target.tagName)) return;
  if (e.key === 'f' || e.key === 'F') { document.fullscreenElement ? document.exitFullscreen() : $('stage').requestFullscreen(); }
  else if (e.key === 'h' || e.key === 'H') toggleDrawer();
  else if (e.key === ' ') { e.preventDefault(); running && !S.status.halt ? stop(false) : start(); }
});
document.fonts && document.fonts.ready.then(() => { bgReady = false; });
setInterval(pollStatus, 1000);
pollStatus();
requestAnimationFrame(render);
