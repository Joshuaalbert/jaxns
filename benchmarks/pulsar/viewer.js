"use strict";
const $ = id => document.getElementById(id),
  rad = Math.PI / 180;
const aqua = '#79ece4',
  gold = '#ffc27b',
  rose = '#f39bbd',
  pale = '#acbcd0',
  grid = '#293e52';
const fmt = (x, d = 2) => x.toLocaleString('en-US', {
  minimumFractionDigits: d,
  maximumFractionDigits: d
});

function ctxOf(id) {
  const el = $(id),
    r = el.getBoundingClientRect(),
    k = Math.min(window.devicePixelRatio || 1, 2, 4000 / Math.max(r.width, r.height));
  if (el.width !== Math.round(k * r.width) || el.height !== Math.round(k * r.height)) {
    el.width = Math.round(k * r.width);
    el.height = Math.round(k * r.height)
  }
  const c = el.getContext('2d');
  c.setTransform(k, 0, 0, k, 0, 0);
  c.clearRect(0, 0, r.width, r.height);
  return [c, r.width, r.height];
}

function path(c, pts, col, width = 1, dash = []) {
  c.beginPath();
  pts.forEach((p, i) => i ? c.lineTo(p[0], p[1]) : c.moveTo(p[0], p[1]));
  c.setLineDash(dash);
  c.lineJoin = 'round';
  c.lineCap = 'round';
  c.strokeStyle = col;
  c.lineWidth = width;
  c.stroke();
  c.setLineDash([]);
}

function dot(c, p, size, col) {
  c.beginPath();
  c.arc(p[0], p[1], size, 0, Math.PI * 2);
  c.fillStyle = col;
  c.fill()
}

function label(c, p, txt, col = pale, size = 12, align = 'left', weight = 400) {
  c.fillStyle = col;
  c.font = weight + ' ' + size + 'px system-ui,sans-serif';
  c.textAlign = align;
  c.textBaseline = 'middle';
  c.fillText(txt, p[0], p[1]);
}

function glow(c, p, r, col) {
  const G = c.createRadialGradient(...p.slice(0, 2), 0, ...p.slice(0, 2), r);
  G.addColorStop(0, col);
  G.addColorStop(1, col.slice(0, 7) + '00');
  dot(c, p, r, G);
}

function arrow(c, p, t, col, w, head) {
  const a = Math.atan2(t[1] - p[1], t[0] - p[0]);
  path(c, [p, t], col, w);
  c.beginPath();
  c.moveTo(t[0], t[1]);
  for (let sign of [-1, 1]) c.lineTo(t[0] - head * Math.cos(a + .42 * sign), t[1] - head * Math.sin(a +
    .42 * sign));
  c.closePath();
  c.fillStyle = col;
  c.fill();
}
const times = [...Array(181)].map((_, i) => i / 180),
  axes = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1]
  ];
let seed = 8356;
const rand = () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296);
const stars = [...Array(495)].map(() => [rand(), rand(), rand(), rand()]);

const P = JSON.parse($('pairData').textContent);
const pc = P.cols,
  violet = '#acbcff',
  pairCanvas = $('pairs');
let T, current3 = 0;
let fields = [2, 14, 15, 16, 27, 0],
  matrix, pairKey = '';
const val = (k, i) => i === -1 ? pc[k][3] : pc[k][2][i];
const pretty = (k, v) => fmt(v, pc[k][4]) + (pc[k][1] ? ' ' + pc[k][1] : '');

function setFields(list) {
  fields = list;
  for (let button of $('filters').children) button.setAttribute('aria-pressed', String(fields.includes(+
    button.dataset.idx)));
  drawPairs();
}
pc.forEach(([title, unit], k) => {
  const button = document.createElement('button');
  button.textContent = title;
  button.title = unit;
  button.dataset.idx = k;
  button.onclick = () => {
    if (fields.length === 2 && fields.includes(k)) {
      $('pairNote').textContent = 'Keep at least two variables. Add one before removing another.';
      return;
    }
    setFields(fields.includes(k) ? fields.filter(v => v !== k) : [...fields, k]);
  };
  $('filters').append(button);
});
$('setSpin').onclick = () => setFields([2, 14, 15, 16, 27, 0]);
$('setOrbit').onclick = () => setFields([3, 4, 5, 6, 7, 8]);
$('setOuter').onclick = () => setFields([2, 9, 10, 11, 12, 13]);
$('setClock').onclick = () => setFields([17, 23, 24, 25, 26, 28]);
$('setAll').onclick = () => setFields(pc.map((_, k) => k));

function bins() {
  const weights = P.w;
  const data = fields.map(k => {
    const v = pc[k][2];
    let lo = Infinity,
      hi = -Infinity,
      mean = 0;
    for (let i = 0; i < v.length; i++) {
      lo = Math.min(lo, v[i]);
      hi = Math.max(hi, v[i]);
      mean += weights[i] * v[i]
    }
    const truth = [pc[k][3]];
    const pad = Math.max(1e-10, (hi - lo) * .035);
    lo = Math.min(lo, ...truth) - pad;
    hi = Math.max(hi, ...truth) + pad;
    const norm = x => (x - lo) / (hi - lo),
      n = 34;
    const hist = new Float64Array(n),
      idx = new Uint8Array(v.length);
    let variance = 0;
    for (let i = 0; i < v.length; i++) {
      idx[i] = Math.min(n - 1, Math.floor(n * norm(v[i])));
      hist[idx[i]] += weights[i];
      variance += weights[i] * (v[i] - mean) ** 2;
    }
    return {
      k,
      lo,
      hi,
      mean,
      v,
      n,
      norm,
      hist,
      idx,
      truth,
      variance
    }
  });
  const cells = data.map((y, i) => data.slice(0, i).map(x => {
    const mass = new Float64Array(x.n * y.n);
    let cov = 0;
    for (let j = 0; j < weights.length; j++) {
      mass[y.idx[j] * x.n + x.idx[j]] += weights[j];
      cov += weights[j] * (x.v[j] - x.mean) * (y.v[j] - y.mean);
    }
    const rho = (x.variance && y.variance) ? cov / Math.sqrt(x.variance * y.variance) : NaN;
    return {
      mass,
      peak: Math.max(...mass),
      rho
    };
  }));
  return {
    data,
    cells
  }
}
let pairGeom;

function drawPairs() {
  const key = JSON.stringify(fields);
  if (pairKey !== key) {
    pairKey = key;
    matrix = bins()
  }
  const n = fields.length,
    L = 93,
    T0 = 32,
    cell = Math.max(124, Math.min(290, Math.floor(($('pairFrame').clientWidth - L - 8) / n)));
  pairCanvas.style.width = (L + n * cell + 6) + 'px';
  pairCanvas.style.height = (T0 + n * cell + 30) + 'px';
  const [c, W, H] = ctxOf('pairs');
  c.fillStyle = '#0d1725';
  c.fillRect(0, 0, W, H);
  const pad = 4,
    sz = cell - 2 * pad;
  pairGeom = {
    L,
    T0,
    cell,
    pad,
    sz
  };
  const {
    data,
    cells
  } = matrix, which = current3 < 0 ? -1 : P.draws[current3].idx;
  c.save();
  data.forEach((y, i) => {
    const top = T0 + i * cell + pad;
    label(c, [L + i * cell + cell / 2, 16], pc[y.k][0], pale, 12, 'center', 550);
    label(c, [L - 9, top + sz * .49], pc[y.k][0], pale, 12, 'right', 550);
    label(c, [L - 9, top + sz * .49 + 18], pc[y.k][1], '#7e96ae', 10, 'right');
    const tick = (d, v) => fmt(v, pc[d.k][4]);
    if (i > 0) {
      label(c, [L - 9, top + 8], tick(y, y.hi), '#85a0b8', 10, 'right');
      label(c, [L - 9, top + sz - 9], tick(y, y.lo), '#85a0b8', 10, 'right');
    }
    data.forEach((x, j) => {
      const left = L + j * cell + pad,
        px = v => left + sz * x.norm(v),
        py = v => top + sz * (1 - y.norm(v));
      const a = px(val(x.k, which)),
        b = py(val(y.k, which));
      c.fillStyle = i === j ? '#15273a' : i > j ? '#0a1421' : '#101c2c';
      c.fillRect(left, top, sz, sz);
      if (i === n - 1) {
        label(c, [left, H - 13], tick(x, x.lo), '#96acc1', sz < 140 ? 9 : 10);
        label(c, [left + sz, H - 13], tick(x, x.hi), '#96acc1', sz < 140 ? 9 : 10, 'right');
      }
      if (i < j) {
        const rho = cells[j][i].rho;
        label(c, [left + sz / 2, top + sz * .5], 'ρ ' + (rho > 0 ? '+' : '') + rho.toFixed(2), Math
          .abs(rho) > .6 ? (rho > 0 ? aqua : '#b7acff') : '#8ca3bd', sz >= 160 ? 16 : 13, 'center'
          );
        if (Math.abs(rho) > .05) {
          const mx = left + sz / 2;
          path(c, [
            [mx, top + sz * .68],
            [mx + rho * sz * .33, top + sz * .68]
          ], rho > 0 ? '#4faaa8' : '#827fcb', 3);
        }
        return;
      }
      if (i === j) {
        let max = Math.max(...x.hist);
        x.hist.forEach((v, k) => {
          const h = sz * .76 * v / max;
          c.fillStyle = '#54bfbe';
          c.fillRect(left + sz * k / x.n, top + sz - h, sz / x.n - .35, h);
        });
        x.truth.forEach(u => path(c, [
          [px(u), top + 17],
          [px(u), top + sz]
        ], rose, 1.1, [3, 3]));
        path(c, [
          [a, top + 17],
          [a, top + sz]
        ], gold, 1.7);
        label(c, [left + sz / 2, top + 12], pretty(x.k, val(x.k, which)), gold, 11, 'center');
      } else {
        const {
          mass,
          peak
        } = cells[i][j];
        mass.forEach((v, idx) => {
          if (!v) return;
          const r = Math.floor(idx / x.n),
            col = idx % x.n,
            f = Math.pow(v / peak, .42);
          c.fillStyle = 'rgb(' + Math.round(20 + 111 * f) + ',' + Math.round(44 + 202 * f) +
            ',' + Math.round(74 + 153 * f) + ')';
          c.fillRect(left + col * sz / x.n, top + sz - (1 + r) * sz / y.n, sz / x.n + .25, sz /
            y.n + .25);
        });
        x.truth.forEach((v, k) => {
          const tx = px(v),
            ty = py(y.truth[k]);
          path(c, [
            [tx - 4.5, ty],
            [tx + 4.5, ty]
          ], rose, 1.7);
          path(c, [
            [tx, ty - 4.5],
            [tx, ty + 4.5]
          ], rose, 1.7);
        });
        dot(c, [a, b], 4.6, '#0d1725');
        dot(c, [a, b], 3.25, gold)
      }
    })
  });
  c.restore();
  $('pairInfo').textContent = fmt(P.w.length, 0) + ' directly integrated draws · 29 parameters · ' + P.draws
    .length + ' displayed orbits';
  $('pairDraw').textContent = current3 < 0 ? 'Injected system' : 'Draw ' + (current3 + 1) + ' / ' + P.draws
    .length + ' · Data row ' + (which + 1);
  $('pairNote').textContent =
    'Gold marks the selection. Rose marks the injected system. Click below the diagonal to select an orbit.';
}

function pairHit(e, selectPoint) {
  const box = pairCanvas.getBoundingClientRect(),
    {
      L,
      T0,
      cell,
      pad,
      sz
    } = pairGeom;
  const u = e.clientX - box.left - L,
    v = e.clientY - box.top - T0,
    j = Math.floor(u / cell),
    i = Math.floor(v / cell);
  if (i < 0 || j < 0 || i >= fields.length || j >= fields.length) return;
  const x = matrix.data[j],
    y = matrix.data[i],
    a = (u - j * cell - pad) / sz,
    b = 1 - (v - i * cell - pad) / sz;
  if (i < j) {
    $('pairNote').textContent = pc[x.k][0] + ' and ' + pc[y.k][0] + ' · weighted correlation ' + matrix
      .cells[j][i].rho.toFixed(4);
    return
  }
  const f = (d, l) => pc[d.k][0] + ' ' + pretty(d.k, d.lo + l * (d.hi - d.lo));
  if (!selectPoint) {
    $('pairNote').textContent = f(x, a) + (i === j ? '' : '   ·   ' + f(y, b)) +
      '   ·   Click to select the closest displayed orbit.';
    return
  }
  let best = Infinity,
    idx = 0;
  P.draws.forEach((d, k) => {
    const dx = x.norm(val(x.k, d.idx)) - a,
      dy = i === j ? 0 : y.norm(val(y.k, d.idx)) - b;
    const dist = dx * dx + dy * dy;
    if (dist < best) {
      best = dist;
      idx = k
    }
  });
  select3(idx)
}
pairCanvas.onclick = e => pairHit(e, true);
pairCanvas.onpointermove = e => pairHit(e, false);
pairCanvas.onkeydown = e => {
  if (['ArrowRight', 'ArrowLeft'].includes(e.key)) {
    e.preventDefault();
    select3((current3 + P.draws.length + (e.key === 'ArrowRight' ? 1 : -1)) % P.draws.length);
  }
};
$('pairOrbit').onclick = () => switchPage('triple');
$('pairFlip').onclick = $('injected3').onclick = () => select3(-1);
$('pairShuffle').onclick = () => select3((current3 + 1 + Math.floor(Math.random() * (P.draws.length - 1))) %
  P.draws.length);
$('next3').onclick = () => select3((current3 + 1) % P.draws.length);
$('pick3').oninput = () => select3(+$('pick3').value - 1);
$('savePair').onclick = () => download(pairCanvas, 'pulsar-posterior.png');

function download(canvas, name) {
  const a = document.createElement('a');
  a.href = canvas.toDataURL('image/png');
  a.download = name;
  a.click()
}
// All distances here are light-seconds. Using the same linear projection for
// the centre and the relative separation keeps both zoom regimes consistent.
const add = (a, b) => a.map((x, i) => x + b[i]),
  scaleV = (v, k) => v.map(x => x * k);
const sub = (a, b) => add(a, scaleV(b, -1)),
  mul = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
const lengthV = v => Math.hypot(...v),
  unitV = v => scaleV(v, 1 / lengthV(v));
const crossV = ([a, b, c], [d, e, f]) => [b * f - c * e, c * d - a * f, a * e - b * d];
const angleV = (a, b) => Math.acos(Math.max(-1, Math.min(1, mul(a, b))));
const N = 6144,
  AU = 149597870700 / 299792458,
  km = 299792.458;
const three = $('tripleScene'),
  starWhite = '#dbe2ff',
  up3 = [0, 0, 1];
let t3 = 420,
  z3 = 1,
  az3 = -.21,
  el3 = -.23,
  run3 = false,
  spin3 = false,
  then3 = 0,
  turn = 0;

function interp(v, k) {
  const i = Math.min(N - 1, Math.floor(k)),
    f = k - i;
  return add(scaleV(v[i], 1 - f), scaleV(v[i + 1], f))
}

function setZoom(value) {
  z3 = Math.min(1000, Math.max(1, value));
  $('zoom3').value = Math.log10(z3);
  paint3();
}

function place3() {
  const a0 = Math.cos(az3),
    a1 = Math.sin(az3),
    b0 = Math.cos(el3),
    b1 = Math.sin(el3);
  return ([x, y, z]) => [x * a0 - y * a1, z * b1 - (x * a1 + y * a0) * b0, z * b0 + (x * a1 + y * a0) * b1]
}

function paint3() {
  const [c, W, H] = ctxOf('tripleScene'), small = W < 510, period = N * T.inner / T.seconds;
  const f = t3 / N,
    mid = interp(T.m, t3),
    hole = interp(T.bh, t3),
    r = interp(T.r, t3);
  const fracN = T.masses[1] / (T.masses[0] + T.masses[1]),
    fracW = fracN - 1;
  const ns = add(mid, scaleV(r, fracN)),
    wd = add(mid, scaleV(r, fracW));
  const j = Math.min(N, Math.round(t3)),
    axesSpin = T.s[j];
  const transform = place3(),
    baseSize = Math.min(W * .429, (H - 96) * .47),
    factor = baseSize * z3 / 472;
  // At large magnification the origin follows the instantaneous inner centre.
  const weight = Math.min(1, Math.max(0, Math.log(z3) / Math.log(2.2)));
  const centre = add(scaleV([-100, -73, -124], 1 - weight), scaleV(mid, weight));
  const proj = p => {
    const v = transform(sub(p, centre));
    return [W * .5 + factor * v[0], H * .505 + factor * v[1]]
  };
  const O = proj(hole),
    A = proj(ns),
    B = proj(wd),
    C = proj(mid);

  function tip(p, v, d) {
    const w = transform(v);
    return [p[0] + w[0] * d, p[1] + w[1] * d]
  }
  const bg = c.createRadialGradient(.5 * W, .46 * H, 0, .5 * W, .45 * H, Math.max(W, H) * .73);
  bg.addColorStop(0, '#12283b');
  bg.addColorStop(1, '#060f1c');
  c.fillStyle = bg;
  c.fillRect(0, 0, W, H);
  for (let [x, y, k, a] of stars) dot(c, [W * x, H * y], k * k * .87 + .14, 'rgba(197,222,247,' + (.06 +
    .46 * a) + ')');
  if (z3 < 70) {
    for (let d of [.25, .5, .75, 1, 1.25])
      if (d * AU * factor < 3 * W) path(c, times.map(u => proj(add(hole, scaleV([Math.cos(2 * Math.PI * u),
        Math.sin(2 * Math.PI * u), 0
      ], d * AU)))), '#617f9c2e', 1, [3, 5]);
    const main = T.m.filter((_, i) => i % 6 === 0).map(proj);
    path(c, main, '#77ddd79c', 1.6);
    path(c, main.slice(Math.max(0, Math.floor(t3 / 6) - 36), Math.floor(t3 / 6) + 1), aqua, 2.8);
    for (let i = 0; i <= N; i += 512) dot(c, proj(T.m[i]), 2.35, '#9de8e5bb');
    for (let i of [600, 3650, 5350]) arrow(c, proj(T.m[i]), proj(T.m[i + 8]), aqua, 1.4, 7);
  }
  if (O[0] > -60 && O[0] < W + 70 && O[1] > -60 && O[1] < H + 60) {
    glow(c, O, 52, '#ff984660');
    dot(c, O, 16, '#ffb475');
    dot(c, O, 14, '#02050b');
    c.beginPath();
    c.ellipse(O[0], O[1], 29, 4, .36, 0, 2 * Math.PI);
    c.strokeStyle = '#ffb274ae';
    c.lineWidth = 1.5;
    c.stroke();
    const st = tip(O, axesSpin[2], 76);
    arrow(c, O, st, gold, 2.6, 7);
    label(c, [st[0] + 4, st[1] - 12], 'BH spin', gold, 12, 'center', 550);
    label(c, [O[0], O[1] + 34], fmt(T.masses[2], 1) + ' M☉', '#f2d4b1', 12, 'center');
  } else {
    const u = unitV(sub(O, C)),
      d = Math.min((W / 2 - 49) / Math.max(1e-6, Math.abs(u[0])), (H / 2 - 82) / Math.max(1e-6, Math.abs(u[
        1])));
    let q = add(C, scaleV(u, d));
    arrow(c, add(q, scaleV(u, -23)), q, gold, 1.7, 6);
    label(c, [q[0], q[1] - 14], 'IMBH', gold, 11, 'center');
  }
  if (z3 < 25) {
    glow(c, C, 28, '#6cebeaa0');
    dot(c, C, 6, aqua);
    dot(c, C, 3, '#fafcff');
    c.beginPath();
    c.arc(...C, 13, 0, Math.PI * 2);
    c.strokeStyle = '#75dfddb5';
    c.lineWidth = 1.3;
    c.stroke();
    const right = C[0] < W * .56;
    const tx = right ? C[0] + 21 : C[0] - 21,
      ty = C[1] < 102 ? C[1] + 22 : C[1] - 30;
    label(c, [tx, ty], 'Inner binary', aqua, 13, right ? 'left' : 'right', 600);
    label(c, [tx, ty + 17], 'Click to zoom', '#99b2ca', 11, right ? 'left' : 'right');
    three.onclick = e => {
      const box = three.getBoundingClientRect();
      if (Math.hypot(e.clientX - box.left - C[0], e.clientY - box.top - C[1]) < 48) setZoom(290)
    };
  } else {
    three.onclick = null;
    let start = Math.floor(Math.min(N - period, Math.max(0, t3 - period / 2)));
    for (let [k, col] of [
        [fracW, violet],
        [fracN, aqua]
      ]) {
      const pts = T.r.slice(start, start + period + 1).map(v => proj(add(mid, scaleV(v, k))));
      path(c, pts, col + 'aa', 1.6);
      for (let i of [30, 96]) arrow(c, pts[i], pts[i + 1], col, 1.1, 5)
    }
    path(c, [A, B], '#bacfee50', 1, [3, 4]);
    dot(c, C, 2.7, '#dceafa');
    const wdR = Math.min(15, 7 + z3 * .018);
    const planet = c.createRadialGradient(B[0] - wdR * .3, B[1] - wdR * .4, 0, ...B, wdR);
    planet.addColorStop(0, '#fff');
    planet.addColorStop(.58, '#dae1ff');
    planet.addColorStop(1, '#788ad6');
    glow(c, B, wdR * 2.4, '#998fff6e');
    dot(c, B, wdR, planet);
    glow(c, A, 23, '#5af5ffaf');
    dot(c, A, 7, '#25c9c9');
    dot(c, A, 4.5, '#ecffff');
    if (z3 > 70) {
      arrow(c, B, tip(B, axesSpin[1], 44), gold, 1.7, 6);
      arrow(c, A, tip(A, axesSpin[0], 60), gold, 2.2, 6);
    }
    if (z3 > 115) {
      const name = (p, q, txt, col) => {
        const dir = p[0] < q[0] ? -1 : 1;
        let x = Math.max(54, Math.min(W - 54, p[0] + dir * (small ? 24 : 39)));
        let y = p[1] + (p[1] < q[1] ? -32 : 34);
        if (y < 60) y = p[1] + 31;
        if (y > H - 64) y = p[1] - 34;
        label(c, [x, y], txt, col, 12, 'center', 550)
      };
      name(A, B, 'Neutron star', aqua);
      name(B, A, 'White dwarf', starWhite)
    }
  }
  const s = unitV(axesSpin[0]),
    e1 = unitV(T.e1[j]),
    e2 = crossV(s, e1),
    v = T.v[j],
    g = 1 / Math.sqrt(1 - mul(v, v));
  const ray = unitV(add(up3, scaleV(v, g * g * v[2] / (1 + g) - g)));
  const alpha = T.alpha,
    beta = angleV(ray, s),
    phi = Math.atan2(mul(ray, e2), mul(ray, e1));
  const beam = a => add(scaleV(s, Math.cos(alpha)), scaleV(add(scaleV(e1, Math.cos(a)), scaleV(e2, Math.sin(
    a))), Math.sin(alpha)));
  if (z3 > 70) {
    const length = small ? 69 : 95;
    path(c, times.map(u => tip(A, beam(u * Math.PI * 2), length)), '#ec94c27a', 1.2, [2, 3]);
    const p = tip(A, beam(phi + turn * 2 * Math.PI), length),
      q = tip(A, ray, length);
    arrow(c, A, p, rose, 2.5, 7);
    glow(c, p, 10, '#ff76c680');
    dot(c, p, 3.2, rose);
    path(c, [A, q], '#f4faffaa', 1, [3, 3]);
    c.beginPath();
    c.arc(q[0], q[1], 5, 0, 2 * Math.PI);
    c.strokeStyle = 'white';
    c.lineWidth = 1.3;
    c.stroke();
    const left = q[0] < W * .45;
    const tag = [q[0] + (left ? -23 : 23), q[1] - 21];
    path(c, [q, tag], '#d5ecf6bb', 1, [3, 3]);
    label(c, [tag[0] + (left ? -4 : 4), tag[1]], 'Earth', '#eeeefb', 11, left ? 'right' : 'left');
  }
  const barKm = [1e4, 2e4, 5e4, 1e5, 2e5, 5e5, 1e6, 2e6, 5e6, 1e7, 2e7, 5e7, 1e8].filter(v => v * factor /
    km < W * .25).pop() || 1e4;
  const bx = W - 22,
    by = H - 65,
    bw = barKm * factor / km;
  path(c, [
    [bx - bw, by - 3],
    [bx - bw, by],
    [bx, by],
    [bx, by - 3]
  ], '#9fb5cd', 1.3);
  label(c, [bx, by - 12], fmt(barKm, 0) + ' km', '#adbed4', 11, 'right');
  const axisP = [46, H - 72];
  axes.forEach((v, i) => {
    const end = tip(axisP, v, 24);
    arrow(c, axisP, end, ['#99b5ec', aqua, violet][i], 1, 4);
    label(c, tip(axisP, v, 33), 'XYZ' [i], pale, 10, 'center')
  });
  $('sep').innerHTML = fmt(lengthV(r) * km, 0) + ' <em>km</em>';
  $('bhDist').innerHTML = fmt(lengthV(sub(mid, hole)) / AU, 3) + ' <em>AU</em>';
  $('impact').textContent = 'Miss angle ' + fmt((beta - alpha) / rad, 2) + '°';
  $('timeLabel').textContent = fmt(f * T.seconds / 3600, 2) + ' h';
  $('time3').value = t3 * 10;
  $('zoomLabel').textContent = fmt(z3, z3 < 10 ? 1 : 0) + '×';
  $('camera').textContent = z3 < 25 ? 'System scale. Select Follow binary to resolve the two stars.' :
    'Following the binary centre. Trails cover one nominal inner period. The pink beam sweeps past the white sightline marker.';
  $('near3').setAttribute('aria-pressed', z3 >= 25);
  $('wide3').setAttribute('aria-pressed', z3 < 25);
  $('sky3').setAttribute('aria-pressed', az3 === 0 && el3 === 0);
  $('spinDrift').textContent = 'Pulsar axis change since the start · ' + fmt(angleV(unitV(T.s[0][0]), s) /
    rad * 3600, 1) + ' arcsec';
  pulseChart(alpha, beta);
}

function pulseChart(alpha, beta) {
  const [c, W, H] = ctxOf('profile'), mid = H - 28;
  const amp = t => Math.exp(-.5 * (Math.acos(Math.min(1, Math.cos(alpha) * Math.cos(beta) + Math.sin(
    alpha) * Math.sin(beta) * Math.cos(2 * Math.PI * t))) / T.width) ** 2);
  const pt = t => [21 + (W - 42) * (.5 + t / .16), mid - (mid - 16) * amp(t)];
  for (let i of [-.08, -.04, 0, .04, .08]) {
    const x = pt(i)[0];
    path(c, [
      [x, 12],
      [x, mid]
    ], grid);
    label(c, [x, H - 13], (i * 1000 / T.freq).toFixed(1) + (i === .08 ? ' ms' : ''), pale, 10, 'center')
  }
  const curve = times.map(u => pt((u - .5) * .16));
  path(c, [
    [21, mid], ...curve, [W - 21, mid]
  ], '#113242');
  c.fillStyle = '#123442';
  c.fill();
  path(c, curve, aqua, 2);
  if (Math.abs(turn) <= .08) {
    const p = pt(turn);
    path(c, [
      [p[0], 8],
      [p[0], mid]
    ], rose, 1.3, [4, 3]);
    dot(c, p, 4, rose)
  }
  label(c, [22, 17], 'Peak ' + fmt(amp(0) * 100, 1) + '%', aqua, 11);
  $('ms3').textContent = fmt(turn * 1000 / T.freq, 2) + ' ms';
  $('turn3').value = turn * 1000;
}

function dispersion() {
  const [c, W, H] = ctxOf('delays'), dm = +$('dm3').value;
  const delay = f => 4.148808 * dm / f ** 2;
  const max = Math.max(1, delay(.8) * 1.13);
  const tx = x => 43 + (W - 68) * x / max,
    fy = f => 16 + (H - 50) * (2 - f) / 1.2;
  for (let f of [.8, 1.2, 1.6, 2]) {
    const y = fy(f);
    label(c, [35, y], f.toFixed(1), pale, 11, 'right');
    path(c, [
      [43, y],
      [W - 25, y]
    ], grid)
  }
  label(c, [34, H - 14], 'GHz', pale, 11, 'right');
  for (let k of [0, .5, 1]) label(c, [tx(k * max), H - 14], fmt(k * max, 0) + (k === 1 ? ' ms' : ''), pale,
    10, 'center');
  const pts = times.map(t => [tx(delay(.8 + 1.2 * t)), fy(.8 + 1.2 * t)]);
  path(c, pts, '#ffc27b29', 9);
  path(c, pts, gold, 2);
  for (let f of [.8, 1.4, 2]) dot(c, [tx(delay(f)), fy(f)], 3.4, gold);
  $('dmLabel').textContent = dm + ' pc cm⁻³';
  $('sweep').textContent = 'At 800 MHz the pulse arrives ' + fmt(delay(.8) - delay(2), 2) +
    ' ms after the 2 GHz pulse. Delays are relative to infinite frequency.';
}

function changeTime(v) {
  t3 = Math.max(0, Math.min(N, v));
  paint3()
}

function play3D(v) {
  run3 = v;
  $('play3').textContent = v ? 'Ⅱ Pause' : '▶ Play';
}
let frameId = 0;

function animate3(time) {
  frameId = 0;
  const dt = Math.min(80, time - (then3 || time)) / 1000;
  then3 = time;
  if (run3) {
    const speed = $('speed3').value === 'auto' ? Math.max(270, 12000 / Math.pow(z3, .68)) : +$('speed3')
      .value;
    t3 = Math.min(N, t3 + dt * speed * N / T.seconds);
    if (t3 === N) play3D(false);
  }
  if (spin3) {
    turn += dt / 5;
    if (turn > .5) turn -= 1
  }
  paint3();
  if (run3 || spin3) frameId = requestAnimationFrame(animate3)
}

function schedule() {
  if (!frameId) {
    then3 = 0;
    frameId = requestAnimationFrame(animate3)
  }
}
$('play3').onclick = () => {
  if (t3 >= N) t3 = 0;
  play3D(!run3);
  if (run3) schedule()
};

function setSweep(value) {
  spin3 = value;
  $('playSpin').textContent = spin3 ? 'Ⅱ Pause' : '▶ Sweep';
  if (value) {
    play3D(false);
    if (z3 < 115) setZoom(290);
    schedule()
  }
}
$('playSpin').onclick = () => setSweep(!spin3);
$('turn3').oninput = e => {
  setSweep(false);
  turn = +e.target.value / 1000;
  if (z3 < 115) setZoom(290);
  else paint3()
};
$('dm3').oninput = dispersion;
$('time3').oninput = e => {
  play3D(false);
  changeTime(+e.target.value / 10)
};
$('earlier3').onclick = () => changeTime(t3 - N / 288);
$('later3').onclick = () => changeTime(t3 + N / 288);
$('zoom3').oninput = e => setZoom(10 ** (+e.target.value));
$('near3').onclick = () => setZoom(290);
$('wide3').onclick = () => setZoom(1);
$('sky3').onclick = () => {
  az3 = el3 = 0;
  paint3()
};
$('less3').onclick = () => setZoom(z3 / 1.6);
$('more3').onclick = () => setZoom(z3 * 1.6);
$('reset3').onclick = () => {
  az3 = -.21;
  el3 = -.23;
  setZoom(z3 >= 25 ? 290 : 1)
};
$('save3').onclick = () => download(three, 'pulsar-triple.png');
let drag3 = false,
  x3, y3;
three.onpointerdown = e => {
  drag3 = true;
  x3 = e.clientX;
  y3 = e.clientY;
  three.setPointerCapture(e.pointerId)
};
three.onpointerup = three.onlostpointercapture = three.onpointercancel = () => drag3 = false;
three.onpointermove = e => {
  if (!drag3) return;
  az3 += (e.clientX - x3) * .009;
  el3 += (e.clientY - y3) * .009;
  x3 = e.clientX;
  y3 = e.clientY;
  paint3()
};
three.onwheel = e => {
  e.preventDefault();
  setZoom(z3 * Math.exp(-.003 * e.deltaY))
};
three.onkeydown = e => {
  if (!['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', '+', '-'].includes(e.key)) return;
  e.preventDefault();
  if (e.key === '+' || e.key === '-') {
    setZoom(z3 * (e.key === '+' ? 1.4 : 1 / 1.4));
    return
  }
  az3 += (e.key === 'ArrowLeft' ? -1 : e.key === 'ArrowRight' ? 1 : 0) * .12;
  el3 += (e.key === 'ArrowUp' ? -1 : e.key === 'ArrowDown' ? 1 : 0) * .12;
  paint3()
};
// The numerical solutions are sampled at 32 points per inner period.
// Cubic interpolation only affects rendering. The timing predictions
// use the direct, double-precision solver at the observing epochs.
function decode3(draw) {
  const a = new Float32Array(Uint8Array.from(atob(draw.orbit), c => c.charCodeAt(0)).buffer);
  const result = {
    ...draw,
    m: [],
    r: [],
    bh: [],
    s: [],
    e1: [],
    v: []
  };
  const last = a.length / 24 - 1;
  for (let j = 0; j <= N; j++) {
    const v = j * last / N,
      i = Math.floor(v),
      u = v - i;
    const read = k => {
      const l = a[Math.max(0, i - 1) * 24 + k],
        o = a[i * 24 + k],
        p = a[Math.min(last, i + 1) * 24 + k],
        r = a[Math.min(last, i + 2) * 24 + k];
      const d1 = i === 0 ? p - o : (p - l) * .5,
        d2 = i + 1 === last ? p - o : (r - o) * .5;
      return o + u * (d1 + u * (3 * (p - o) - 2 * d1 - d2 + u * (2 * (o - p) + d1 + d2)))
    };
    const vec = k => [read(k), read(k + 1), read(k + 2)];
    result.m.push(vec(0));
    result.r.push(vec(3));
    result.bh.push(vec(6));
    result.s.push([unitV(vec(9)), unitV(vec(12)), unitV(vec(15))]);
    result.e1.push(unitV(vec(18)));
    result.v.push(vec(21));
  }
  return result
}

function select3(k) {
  current3 = k;
  T = k < 0 ? reference3 : decode3(P.draws[k]);
  $('pick3').value = k + 1;
  $('index3').textContent = k < 0 ? 'Injected' : (k + 1) + ' / ' + P.draws.length;
  $('state3').textContent = k < 0 ? 'Injected system' : 'Posterior draw ' + (k + 1);
  $('injected3').setAttribute('aria-pressed', k < 0);
  const i = k < 0 ? -1 : P.draws[k].idx;
  $('summary3').textContent = 'BH spin ' + pretty(14, val(14, i)) + ' · tilt ' + pretty(15, val(15, i)) +
    ' · ' + pretty(2, val(2, i));
  $('dm3').value = T.dm;
  const body = $('table3').tBodies[0];
  body.replaceChildren();
  pc.forEach(([title, unit, x, truth, d], j) => {
    const row = body.insertRow(),
      st = P.stats[j];
    const f = v => fmt(v, d);
    for (const txt of [title, unit || '—', f(val(j, i)), f(st[2]), f(st[0]) + ' – ' + f(st[4]), f(
        truth)]) row.insertCell().textContent = txt;
    row.cells[2].style.color = gold;
    if (truth < st[0] || truth > st[4]) row.cells[5].style.color = rose;
  });
  paint3();
  dispersion();
  drawPairs();
}

function forecast3() {
  const rms = Math.sqrt(P.forecast.reduce((s, x) => s + x[2] ** 2, 0) / P.forecast.length);
  $('heldRms').textContent = fmt(rms, 3);
  const [c, W, H] = ctxOf('forecast3'), L = 49, span = (W - L - 8) / 9;
  const bound = Math.max(1.5, ...P.forecast.flatMap(r => [Math.abs(r[3]), Math.abs(r[4])]));
  const step = Math.ceil(bound * 2 / 3) * .5;
  const x = i => L + span * (i + .5),
    y = d => .5 * (H - 25) - d * (H - 55) / (step * 7);
  for (let n of [-3, -2, -1, 0, 1, 2, 3].map(i => i * step)) {
    const yp = y(n);
    path(c, [
      [L, yp],
      [W - 8, yp]
    ], n === 0 ? pale : grid, 1);
    label(c, [L - 9, yp], (n > 0 ? '+' : '') + n + (n === 0 ? ' ms' : ''), pale, 10, 'right')
  }
  P.forecast.forEach(([t, f, mu, lo, hi], i) => {
    const j = i % 3,
      idx = Math.floor(i / 3),
      col = [aqua, gold, rose][j],
      xp = x(idx) + (j - 1) * Math.min(span * .21, 15);
    path(c, [
      [xp, y(lo)],
      [xp, y(hi)]
    ], col + '88', 1.5);
    dot(c, [xp, y(mu)], 3.6, col);
    if (j === 1) label(c, [x(idx), H - 16], W < 540 ? 'V' + (idx + 1) : 'Visit ' + (idx + 1), pale, 11,
      'center');
  });
}

function switchPage(name) {
  history.replaceState(null, '', '#' + name);
  $('goTriple').setAttribute('aria-pressed', name !== 'pairs');
  $('goPairs').setAttribute('aria-pressed', name === 'pairs');
  if (name === 'pairs') $('pairSection').scrollIntoView({
    block: 'start'
  });
  else window.scrollTo(0, 0);
}
$('goTriple').onclick = () => switchPage('triple');
$('goPairs').onclick = () => switchPage('pairs');
window.addEventListener('resize', () => {
  paint3();
  dispersion();
  drawPairs();
  forecast3()
});
const reference3 = decode3(P.reference);
$('pick3').max = P.draws.length;
select3(0);
setFields(fields);
forecast3();
if (location.hash === '#pairs') switchPage('pairs');
if (location.hash === '#binary') setZoom(290);
