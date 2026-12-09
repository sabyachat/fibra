// fibra practice manual: browser versions of fibra's own computations.
// Each function mirrors the named fibra function; check_compute.cjs checks
// them against fibra's results on the practice data (data/manual_data.json).
const FX = (() => {
  "use strict";

  // ---------------------------------------------------------------- numerics
  // erf with |error| < 1.2e-7 (Numerical Recipes erfc, Chebyshev fit)
  function erfc(x) {
    const z = Math.abs(x), t = 1 / (1 + 0.5 * z);
    const r = t * Math.exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 +
      t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
    return x >= 0 ? r : 2 - r;
  }
  const ndtr = (x) => 0.5 * erfc(-x / Math.SQRT2);

  // least squares: minimise |A c - y|, A is m x n (array of rows), Householder QR
  function lstsq(A, y) {
    const m = A.length, n = A[0].length;
    const R = A.map((r) => r.slice()), b = y.slice();
    for (let k = 0; k < n; k++) {
      let norm = 0;
      for (let i = k; i < m; i++) norm += R[i][k] * R[i][k];
      norm = Math.sqrt(norm);
      if (norm === 0) continue;
      const alpha = R[k][k] > 0 ? -norm : norm;
      const v = new Float64Array(m);
      for (let i = k; i < m; i++) v[i] = R[i][k];
      v[k] -= alpha;
      let vv = 0;
      for (let i = k; i < m; i++) vv += v[i] * v[i];
      if (vv === 0) continue;
      for (let j = k; j < n; j++) {
        let s = 0;
        for (let i = k; i < m; i++) s += v[i] * R[i][j];
        s = 2 * s / vv;
        for (let i = k; i < m; i++) R[i][j] -= s * v[i];
      }
      let s = 0;
      for (let i = k; i < m; i++) s += v[i] * b[i];
      s = 2 * s / vv;
      for (let i = k; i < m; i++) b[i] -= s * v[i];
    }
    const c = new Float64Array(n);
    for (let k = n - 1; k >= 0; k--) {
      let s = b[k];
      for (let j = k + 1; j < n; j++) s -= R[k][j] * c[j];
      c[k] = R[k][k] !== 0 ? s / R[k][k] : 0;
    }
    return c;
  }

  // Legendre polynomials P0..Pdeg at t in [-1, 1]
  function legRow(t, deg) {
    const r = new Array(deg + 1);
    r[0] = 1;
    if (deg >= 1) r[1] = t;
    for (let k = 2; k <= deg; k++) r[k] = ((2 * k - 1) * t * r[k - 1] - (k - 1) * r[k - 2]) / k;
    return r;
  }
  // polynomial of degree deg through (x, y) with x mapped from [x0, x1] to [-1, 1];
  // the same least-squares solution as numpy's Legendre/Chebyshev/polyfit of that degree
  function polyFit(x, y, deg, x0, x1) {
    const sc = (v) => (2 * (v - x0)) / (x1 - x0) - 1;
    const A = x.map((v) => legRow(sc(v), deg));
    const c = lstsq(A, y);
    return (v) => { const r = legRow(sc(v), deg); let s = 0; for (let k = 0; k <= deg; k++) s += c[k] * r[k]; return s; };
  }
  const median = (a) => { const s = Float64Array.from(a).sort(); const n = s.length; return n ? (n % 2 ? s[(n - 1) >> 1] : 0.5 * (s[n / 2 - 1] + s[n / 2])) : NaN; };

  // ---------------------------------------------------------------- tracing
  // scipy.signal.find_peaks(x, prominence=p, distance=d) as fibra's detect_column_peaks calls it
  function findPeaks(x, prominence, distance) {
    const n = x.length; let peaks = [];
    let i = 1; const iMax = n - 1;
    while (i < iMax) {                                   // _local_maxima_1d (plateau midpoints)
      if (x[i - 1] < x[i]) {
        let ia = i + 1;
        while (ia < iMax && x[ia] === x[i]) ia++;
        if (x[ia] < x[i]) { peaks.push((i + ia - 1) >> 1); i = ia; }
      }
      i++;
    }
    if (distance && distance > 0) {                      // _select_by_peak_distance
      const d = Math.ceil(Math.max(1, distance));
      const keep = new Array(peaks.length).fill(true);
      const order = peaks.map((_, k) => k).sort((a, b) => x[peaks[a]] - x[peaks[b]] || a - b);
      for (let oi = order.length - 1; oi >= 0; oi--) {
        const j = order[oi];
        if (!keep[j]) continue;
        let k = j - 1;
        while (k >= 0 && peaks[j] - peaks[k] < d) { keep[k] = false; k--; }
        k = j + 1;
        while (k < peaks.length && peaks[k] - peaks[j] < d) { keep[k] = false; k++; }
      }
      peaks = peaks.filter((_, k) => keep[k]);
    }
    if (prominence && prominence > 0) {                  // _peak_prominences, wlen = None
      peaks = peaks.filter((pk) => {
        let lm = x[pk], k = pk;
        while (k >= 0 && x[k] <= x[pk]) { if (x[k] < lm) lm = x[k]; k--; }
        let rm = x[pk]; k = pk;
        while (k <= n - 1 && x[k] <= x[pk]) { if (x[k] < rm) rm = x[k]; k++; }
        return x[pk] - Math.max(lm, rm) >= prominence;
      });
    }
    return peaks;
  }
  // fibra's spacing check: gaps > 1.5x or < 0.6x the median pitch
  function spacing(peaks) {
    const d = []; for (let k = 1; k < peaks.length; k++) d.push(peaks[k] - peaks[k - 1]);
    const med = median(d);
    return { pitch: med, wide: d.filter((v) => v > 1.5 * med).length, close: d.filter((v) => v < 0.6 * med).length };
  }

  // ---------------------------------------------------------------- apertures
  // contamination.fractions(m, lo, hi): returns {C, E} as nfib x ncut arrays
  function fractions(m, lo, hi, coreOnly) {
    const { nfib, ncut, nneigh } = m;
    const C = [], E = [];
    for (let i = 0; i < nfib; i++) {
      const Ci = new Array(ncut), Ei = new Array(ncut);
      for (let k = 0; k < ncut; k++) {
        const mu = m.mu[i][k], sg = m.sigma[i][k], F = m.amp[i][k] * sg * Math.sqrt(2 * Math.PI);
        if (!(isFinite(mu) && isFinite(sg))) { Ci[k] = NaN; Ei[k] = NaN; continue; }
        const own = F * (ndtr(hi / sg) - ndtr(lo / sg));
        const a = mu + lo, b = mu + hi;
        let neigh = 0;
        for (let dd = 1; dd <= nneigh; dd++) for (const s of [-1, 1]) {
          const j = i + s * dd;
          if (j < 0 || j >= nfib) continue;
          const mj = m.mu[j][k], sj = m.sigma[j][k], Fj = m.amp[j][k] * sj * Math.sqrt(2 * Math.PI);
          const part = Fj * (ndtr((b - mj) / sj) - ndtr((a - mj) / sj));
          if (isFinite(part)) neigh += part;
        }
        Ci[k] = neigh / (own + neigh);
        Ei[k] = (coreOnly ? 1 : m.f_core[k]) * (own / F);
      }
      C.push(Ci); E.push(Ei);
    }
    return { C, E };
  }
  // largest half-width with contamination below t for one fiber/cut (grid 1..12 px, step 0.05)
  function widthFor(m, i, k, t) {
    let wLo = 1.0;
    if (contamAt(m, i, k, wLo) >= t) return wLo;
    for (let w = 1.05; w <= 12.0001; w += 0.05) {
      const c = contamAt(m, i, k, w);
      if (!isFinite(c)) return NaN;
      if (c >= t) return wLo;
      wLo = w;
    }
    return 12;
  }
  function contamAt(m, i, k, w) {
    const mu = m.mu[i][k], sg = m.sigma[i][k];
    if (!(isFinite(mu) && isFinite(sg))) return NaN;
    const F = m.amp[i][k] * sg * Math.sqrt(2 * Math.PI);
    const own = F * (ndtr(w / sg) - ndtr(-w / sg));
    let neigh = 0;
    for (let dd = 1; dd <= m.nneigh; dd++) for (const s of [-1, 1]) {
      const j = i + s * dd;
      if (j < 0 || j >= m.nfib) continue;
      const mj = m.mu[j][k], sj = m.sigma[j][k], Fj = m.amp[j][k] * sj * Math.sqrt(2 * Math.PI);
      const part = Fj * (ndtr((mu + w - mj) / sj) - ndtr((mu - w - mj) / sj));
      if (isFinite(part)) neigh += part;
    }
    return neigh / (own + neigh);
  }

  // ---------------------------------------------------------------- flat field
  // flatnorm.fit_row(row, x, method, order, edge_cut, sigma, iters): returns {fit, rejected}
  function fitRow(row, order, edgeCut, sigma, iters) {
    const n = row.length, x = Array.from({ length: n }, (_, k) => k);
    const base = x.map((v) => v >= edgeCut && v < n - edgeCut && isFinite(row[v]));
    let active = base.slice(), fit = new Float64Array(n);
    for (let it = 0; it < iters; it++) {
      const fx = [], fy = [];
      for (let k = 0; k < n; k++) if (active[k]) { fx.push(k); fy.push(row[k]); }
      if (fx.length <= order + 2) break;
      const f = polyFit(fx, fy, order, fx[0], fx[fx.length - 1]);
      for (let k = 0; k < n; k++) fit[k] = f(k);
      const res = []; for (let k = 0; k < n; k++) if (base[k]) res.push(row[k] - fit[k]);
      const med = median(res);
      const s = 1.4826 * median(res.map((v) => Math.abs(v - med))) || 1e-10;
      const nw = base.map((b, k) => b && Math.abs(row[k] - fit[k] - med) <= sigma * s);
      if (nw.every((v, k) => v === active[k])) break;
      active = nw;
    }
    return { fit, rejected: base.map((b, k) => b && !active[k]) };
  }

  // ---------------------------------------------------------------- wavelength
  // wavecal.DispSolution.fit(pix, wave, legendre, order, npix, niterate=3, 3 sigma)
  function dispFit(pix, wav, order, npix, use) {
    const P = [], W = [];
    pix.forEach((p, k) => { if (!use || use[k]) { P.push(p); W.push(wav[k]); } });
    order = Math.max(0, Math.min(order, P.length - 1));
    let mask = P.map(() => true), model = null, rms = NaN;
    for (let it = 0; it <= 3; it++) {
      const p = [], w = [];
      P.forEach((v, k) => { if (mask[k]) { p.push(v); w.push(W[k]); } });
      if (p.length < order + 1) break;
      model = polyFit(p, w, order, 0, npix - 1);
      const res = P.map((v, k) => W[k] - model(v));
      let ss = 0, nn = 0; res.forEach((r, k) => { if (mask[k]) { ss += r * r; nn++; } });
      rms = Math.sqrt(ss / nn);
      if (it < 3 && rms > 0) {
        const keep = mask.map((mk, k) => mk && res[k] > -3 * rms && res[k] < 3 * rms);
        const nk = keep.filter(Boolean).length, nm = mask.filter(Boolean).length;
        if (nk === nm || nk < order + 1) { mask = keep; break; }
        mask = keep;
      }
    }
    return { model, rms, nused: mask.filter(Boolean).length };
  }

  // ---------------------------------------------------------------- sensitivity
  // fluxcal.sensfunc_fit(x, y, legendre, order, low, high, niter): degree order-1
  function sensFit(x, y, order, low, high, niter, userMask) {
    const xmin = Math.min(...x), xmax = Math.max(...x);
    let valid = userMask ? userMask.slice() : x.map(() => true);
    let env = new Float64Array(x.length);
    for (let it = 0; it < niter; it++) {
      const vx = [], vy = [];
      x.forEach((v, k) => { if (valid[k]) { vx.push(v); vy.push(y[k]); } });
      if (vx.length < order) break;
      const f = polyFit(vx, vy, order - 1, xmin, xmax);
      env = x.map((v) => f(v));
      const res = y.map((v, k) => v - env[k]);
      const rv = res.filter((_, k) => valid[k]);
      const mu = rv.reduce((a, b) => a + b, 0) / rv.length;
      const rms = Math.sqrt(rv.reduce((a, b) => a + (b - mu) * (b - mu), 0) / rv.length);
      const nw = res.map((r, k) => (userMask ? userMask[k] : true) && r >= -low * rms && r <= high * rms);
      if (nw.every((v, k) => v === valid[k])) break;
      valid = nw;
    }
    return { env, rejected: valid.map((v) => !v) };
  }

  // ---------------------------------------------------------------- telluric
  // telluric.build_telluric_from_standard(std, bands, fit_order, floor), no sky bridging
  function telluric(w, f, bands, fitOrder, floor, skyRanges) {
    const inBand = w.map((v) => bands.some(([a, b]) => v >= a && v <= b));
    const fx = [], fy = [];
    w.forEach((v, k) => { if (isFinite(f[k]) && f[k] > 0 && !inBand[k]) { fx.push(v); fy.push(f[k]); } });
    const g = polyFit(fx, fy, fitOrder, Math.min(...w), Math.max(...w));
    const cont = w.map((v) => g(v));
    const T = w.map((v, k) => {
      if (!inBand[k]) return 1;
      const r = cont[k] > 0 ? f[k] / cont[k] : 1;
      return isFinite(r) ? Math.min(1, Math.max(floor, r)) : 1;
    });
    if (skyRanges && skyRanges.length) {               // sky_bridge: quadratic through the flanks
      const n = w.length;
      for (const [lo, hi] of skyRanges) {
        const idx = []; for (let k = 0; k < n; k++) if (inBand[k] && w[k] >= lo && w[k] <= hi) idx.push(k);
        if (!idx.length) continue;
        const i0 = idx[0], i1 = idx[idx.length - 1];
        const a0 = Math.max(0, i0 - 4), a1 = Math.min(n, i1 + 5);
        const fl = []; for (let k = a0; k < i0; k++) fl.push(k); for (let k = i1 + 1; k < a1; k++) fl.push(k);
        if (fl.length >= 5) {
          const xs = fl.map((k) => w[k] - w[i0]);
          const q = polyFit(xs, fl.map((k) => T[k]), 2, Math.min(...xs), Math.max(...xs));
          for (let k = i0; k <= i1; k++) T[k] = q(w[k] - w[i0]);
        } else {
          const L = T.slice(a0, i0), R = T.slice(i1 + 1, a1);
          const lv = L.length ? median(L) : 1, rv = R.length ? median(R) : 1, m = i1 - i0 + 1;
          for (let k = 0; k < m; k++) T[i0 + k] = m > 1 ? lv + (rv - lv) * k / (m - 1) : lv;
        }
      }
      for (let k = 0; k < n; k++) T[k] = Math.min(1, Math.max(floor, T[k]));
    }
    return { cont, T, inBand };
  }

  // ---------------------------------------------------------------- cube
  // cube.ifu_to_grid with Gaussian weights for one value per fiber, on a grid of
  // pixel size p (arcsec) starting at (x0, y0); returns {img, nx, ny}
  function cubeMap(fx, fy, val, { pix, sigma, rlim, core, x0, y0, nx, ny }) {
    const sp = sigma / pix, rp = rlim / pix, alpha = 1 / (Math.PI * Math.pow(core / 2 / pix, 2));
    const cx = fx.map((v) => (v - x0) / pix), cy = fy.map((v) => (v - y0) / pix);
    const img = new Float64Array(nx * ny);
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      let sw = 0, swf = 0;
      for (let f = 0; f < cx.length; f++) {
        const dx = i + 0.5 - cx[f], dy = j + 0.5 - cy[f], r2 = dx * dx + dy * dy;
        if (Math.sqrt(r2) > rp) continue;
        const w = Math.exp(-0.5 * r2 / (sp * sp));
        if (!isFinite(val[f])) continue;
        sw += w; swf += w * val[f];
      }
      img[j * nx + i] = sw > 0 ? (swf / sw) * alpha : NaN;
    }
    return { img, nx, ny };
  }

  return { ndtr, lstsq, polyFit, median, findPeaks, spacing, fractions, contamAt, widthFor,
           fitRow, dispFit, sensFit, telluric, cubeMap };
})();
if (typeof module !== "undefined") module.exports = FX;

// fibra practice manual: explorers, exercises and reference (uses FX from compute.js)
(() => {
  "use strict";
  const D = JSON.parse(document.getElementById("manual-data").textContent);
  const EX = D.explorer, PAR = D.params;
  const $ = (s, el = document) => el.querySelector(s);
  const $$ = (s, el = document) => Array.from(el.querySelectorAll(s));
  const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const dec8 = (b) => Uint8Array.from(atob(b), (c) => c.charCodeAt(0));
  const decF32 = (b) => { const u = dec8(b); return Array.from(new Float32Array(u.buffer)); };
  const nn = (a) => a.map((v) => (v === null ? NaN : v));
  const fmt = (v, d = 2) => (isFinite(v) ? Number(v).toFixed(d) : "–");
  const redraws = [];
  const onRedraw = (f) => { redraws.push(f); f(); };

  // ---------------------------------------------------------------- canvas plotting
  function setup(canvas, hRatio) {
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth || canvas.parentElement.clientWidth;
    const h = Math.round(w * hRatio);
    canvas.style.height = h + "px";
    canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
    const g = canvas.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { g, w, h };
  }
  function niceTicks(a, b, n = 5) {
    const span = b - a; if (!(span > 0)) return [a];
    const step0 = span / n, mag = Math.pow(10, Math.floor(Math.log10(step0)));
    const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => span / s <= n + 0.5) || 10 * mag;
    const t = []; for (let v = Math.ceil(a / step) * step; v <= b + 1e-9 * span; v += step) t.push(+v.toFixed(10));
    return t;
  }
  // panels: [{x0,x1,y0,y1, series:[{x,y,kind,color,width,alpha,size}], xlabel, ylabel, h, bands, vlines, hlines, xticks}]
  function plot(canvas, hRatio, panels, opts = {}) {
    const { g, w, h } = setup(canvas, hRatio);
    const ink = css("--ink"), muted = css("--muted"), grid = css("--grid"), bg = css("--plot-bg");
    g.fillStyle = bg; g.fillRect(0, 0, w, h);
    const L = 56, R = 14, T = 10, B = 34, gap = 30;
    const tot = panels.reduce((a, p) => a + (p.h || 1), 0);
    const avail = h - T - B - gap * (panels.length - 1);
    let y = T; const out = [];
    g.font = `11px ${css("--font-mono")}`;
    panels.forEach((p, pi) => {
      const ph = avail * (p.h || 1) / tot, px = L, pw = w - L - R;
      const X = (v) => px + (v - p.x0) / (p.x1 - p.x0) * pw;
      const Y = (v) => y + ph - (v - p.y0) / (p.y1 - p.y0) * ph;
      g.save(); g.beginPath(); g.rect(px, y, pw, ph); g.clip();
      (p.bands || []).forEach(([a, b, c]) => { g.fillStyle = c || css("--band"); g.fillRect(X(a), y, X(b) - X(a), ph); });
      g.strokeStyle = grid; g.lineWidth = 1;
      const yt = niceTicks(p.y0, p.y1, 4), xt = p.xticks || niceTicks(p.x0, p.x1, Math.max(3, Math.floor(pw / 90)));
      yt.forEach((v) => { g.beginPath(); g.moveTo(px, Y(v) + 0.5); g.lineTo(px + pw, Y(v) + 0.5); g.stroke(); });
      (p.hlines || []).forEach(([v, c, dash]) => { g.strokeStyle = c; g.setLineDash(dash || []); g.beginPath(); g.moveTo(px, Y(v)); g.lineTo(px + pw, Y(v)); g.stroke(); g.setLineDash([]); });
      (p.vlines || []).forEach(([v, c, dash]) => { g.strokeStyle = c; g.setLineDash(dash || []); g.beginPath(); g.moveTo(X(v), y); g.lineTo(X(v), y + ph); g.stroke(); g.setLineDash([]); });
      p.series.forEach((s) => {
        g.globalAlpha = s.alpha ?? 1; g.strokeStyle = g.fillStyle = s.color || ink; g.lineWidth = s.width || 1.2;
        if (s.kind === "points" || s.kind === "x") {
          const r = s.size || 2.5;
          for (let k = 0; k < s.x.length; k++) {
            if (!isFinite(s.y[k])) continue;
            const cx = X(s.x[k]), cy = Y(s.y[k]);
            if (s.kind === "x") { g.beginPath(); g.moveTo(cx - r, cy - r); g.lineTo(cx + r, cy + r); g.moveTo(cx - r, cy + r); g.lineTo(cx + r, cy - r); g.stroke(); }
            else { g.beginPath(); g.arc(cx, cy, r, 0, 2 * Math.PI); g.fill(); }
          }
        } else if (s.kind === "ticks") {
          for (let k = 0; k < s.x.length; k++) { g.beginPath(); g.moveTo(X(s.x[k]), Y(s.y0)); g.lineTo(X(s.x[k]), Y(s.y1)); g.stroke(); }
        } else {
          g.beginPath(); let pen = false;
          for (let k = 0; k < s.x.length; k++) {
            const v = s.y[k];
            if (!isFinite(v)) { pen = false; continue; }
            const cx = X(s.x[k]), cy = Y(v);
            if (!pen) { g.moveTo(cx, cy); pen = true; } else g.lineTo(cx, cy);
          }
          g.stroke();
        }
        g.globalAlpha = 1;
      });
      (p.labels || []).forEach(([vx, vy, text, c]) => { g.fillStyle = c || ink; g.textAlign = "center"; g.fillText(text, X(vx), Y(vy)); });
      g.restore();
      g.strokeStyle = muted; g.lineWidth = 1; g.strokeRect(px + 0.5, y + 0.5, pw, ph);
      g.fillStyle = muted; g.textAlign = "right"; g.textBaseline = "middle";
      yt.forEach((v) => g.fillText(fmtTick(v), px - 6, Y(v)));
      g.textAlign = "center"; g.textBaseline = "top";
      if (pi === panels.length - 1 || p.xlabelAlways) {
        xt.forEach((v) => { const cx = X(v); if (cx >= px - 1 && cx <= px + pw + 1) g.fillText(fmtTick(v), cx, y + ph + 4); });
        if (p.xlabel) { g.fillStyle = ink; g.fillText(p.xlabel, px + pw / 2, y + ph + 18); }
      }
      if (p.ylabel) { g.save(); g.translate(12, y + ph / 2); g.rotate(-Math.PI / 2); g.fillStyle = ink; g.textAlign = "center"; g.textBaseline = "middle"; g.fillText(p.ylabel, 0, 0); g.restore(); }
      out.push({ X, Y, px, pw, py: y, ph, p });
      y += ph + gap;
    });
    return out;
  }
  function fmtTick(v) {
    const a = Math.abs(v);
    if (a >= 1e6) return v.toExponential(1);
    if (a >= 1e4) return String(+(v / 1000).toFixed(1)) + "k";
    if (a > 0 && a < 1e-2) return v.toExponential(0);
    return String(+v.toFixed(3));
  }

  // colour maps
  const lerp = (a, b, t) => a + (b - a) * t;
  function lut(stops) {
    return (t) => {
      t = Math.min(1, Math.max(0, t)); const n = stops.length - 1, k = Math.min(n - 1, Math.floor(t * n)), f = t * n - k;
      return [0, 1, 2].map((i) => Math.round(lerp(stops[k][i], stops[k + 1][i], f)));
    };
  }
  const CMAP = {
    viridis: lut([[68, 1, 84], [72, 40, 120], [62, 74, 137], [49, 104, 142], [38, 130, 142], [31, 158, 137], [53, 183, 121], [109, 205, 89], [180, 222, 44], [253, 231, 37]]),
    magma: lut([[0, 0, 4], [28, 16, 68], [79, 18, 123], [129, 37, 129], [181, 54, 122], [229, 80, 100], [251, 135, 97], [254, 194, 135], [252, 253, 191]]),
    div: lut([[33, 102, 172], [103, 169, 207], [209, 229, 240], [247, 247, 247], [253, 219, 199], [239, 138, 98], [178, 24, 43]]),
  };
  function drawImage(canvas, nx, ny, valueAt, colorAt, hRatio, overlay) {
    const { g, w, h } = setup(canvas, hRatio ?? ny / nx);
    const off = document.createElement("canvas"); off.width = nx; off.height = ny;
    const og = off.getContext("2d"), im = og.createImageData(nx, ny);
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const v = valueAt(i, j), q = 4 * (j * nx + i);
      const c = isFinite(v) ? colorAt(v, i, j) : null;
      if (c) { im.data[q] = c[0]; im.data[q + 1] = c[1]; im.data[q + 2] = c[2]; im.data[q + 3] = c[3] ?? 255; }
      else { im.data[q + 3] = 0; }
    }
    og.putImageData(im, 0, 0);
    g.fillStyle = css("--plot-bg"); g.fillRect(0, 0, w, h);
    g.imageSmoothingEnabled = false; g.drawImage(off, 0, 0, w, h);
    if (overlay) overlay(g, w, h);
    return { g, w, h };
  }
  function colorbar(el, cmap, lo, hi, label, mid) {
    el.innerHTML = "";
    const c = document.createElement("canvas"); c.className = "cbar"; el.appendChild(c);
    const { g, w, h } = setup(c, 0.06);
    for (let x = 0; x < w; x++) { const [r, gg, b] = cmap(x / (w - 1)); g.fillStyle = `rgb(${r},${gg},${b})`; g.fillRect(x, 0, 1, h); }
    const s = document.createElement("div"); s.className = "cbar-labels";
    s.innerHTML = `<span>${lo}</span>${mid !== undefined ? `<span>${mid}</span>` : ""}<span>${hi}</span>`;
    el.appendChild(s);
    const l = document.createElement("div"); l.className = "cbar-title"; l.textContent = label; el.appendChild(l);
  }

  // ---------------------------------------------------------------- controls
  function slider(host, id, label, min, max, step, value, fmtv, onInput) {
    const w = document.createElement("label"); w.className = "ctl"; w.htmlFor = id;
    w.innerHTML = `<span class="ctl-label">${label}</span><input type="range" id="${id}" min="${min}" max="${max}" step="${step}" value="${value}"><output for="${id}"></output>`;
    host.appendChild(w);
    const inp = $("input", w), out = $("output", w);
    const upd = () => { out.textContent = fmtv(+inp.value); };
    inp.addEventListener("input", () => { upd(); onInput(+inp.value); });
    upd();
    return { el: inp, set(v) { inp.value = v; upd(); } };
  }
  function segmented(host, id, label, options, value, onPick) {
    const w = document.createElement("div"); w.className = "ctl seg-wrap";
    w.innerHTML = `<span class="ctl-label" id="${id}-l">${label}</span><div class="seg" role="radiogroup" aria-labelledby="${id}-l"></div>`;
    const seg = $(".seg", w);
    options.forEach(([v, t]) => {
      const b = document.createElement("button"); b.type = "button"; b.textContent = t; b.dataset.v = v; b.id = `${id}-${String(v).replace(/[^\w]/g, "_")}`;
      b.setAttribute("role", "radio"); b.setAttribute("aria-checked", String(v) === String(value));
      b.addEventListener("click", () => { $$("button", seg).forEach((x) => x.setAttribute("aria-checked", x === b)); onPick(v); });
      seg.appendChild(b);
    });
    host.appendChild(w);
    return { set(v) { $$("button", seg).forEach((x) => x.setAttribute("aria-checked", x.dataset.v === String(v))); } };
  }
  function check(host, id, label, value, onChange) {
    const w = document.createElement("label"); w.className = "ctl ctl-check"; w.htmlFor = id;
    w.innerHTML = `<input type="checkbox" id="${id}" ${value ? "checked" : ""}><span>${label}</span>`;
    $("input", w).addEventListener("change", (e) => onChange(e.target.checked));
    host.appendChild(w);
  }
  function stat(host, items) {
    host.innerHTML = items.map(([k, v, state]) => `<div class="stat ${state ? "is-" + state : ""}"><span class="stat-k">${k}</span><span class="stat-v">${v}</span></div>`).join("");
  }
  function explorerShell(id) {
    const root = document.getElementById(`ex-${id}`);
    return { root, fig: $(".ex-fig", root), ctl: $(".ex-ctl", root), stats: $(".ex-stats", root) };
  }

  // ---------------------------------------------------------------- 1. frames
  function exFrames() {
    const S = explorerShell("frames"); if (!S.root) return;
    let which = "science", lo = 0, hi = 255;
    S.fig.innerHTML = `<div class="frames-grid"><figure><canvas id="fr-thumb" aria-label="Whole frame"></canvas><figcaption>Whole frame (8 × 8 binned)</figcaption></figure><figure><canvas id="fr-zoom" aria-label="Zoom near H-alpha"></canvas><figcaption id="fr-zcap"></figcaption></figure></div>`;
    segmented(S.ctl, "fr-which", "Frame", [["flat", "Flat"], ["arc", "Arc"], ["science", "Galaxy"], ["standard", "Standard"]], which, (v) => { which = v; draw(); });
    slider(S.ctl, "fr-lo", "Black point", 0, 200, 1, lo, (v) => v, (v) => { lo = v; draw(); });
    slider(S.ctl, "fr-hi", "White point", 40, 255, 1, hi, (v) => v, (v) => { hi = v; draw(); });
    const cache = {};
    function arr(k, key) { const id = k + key; return cache[id] || (cache[id] = dec8(EX.frames[k][key])); }
    function draw() {
      const F = EX.frames[which], th = arr(which, "thumb"), zm = arr(which, "zoom");
      const map = (v) => { const t = Math.min(1, Math.max(0, (v - lo) / Math.max(1, hi - lo))); const c = Math.round(255 * t); return [c, c, c]; };
      drawImage($("#fr-thumb"), F.tw, F.th, (i, j) => th[(F.th - 1 - j) * F.tw + i], map, 1.15, (g, w, h) => {
        const sx = w / F.tw / 8, sy = h / F.th / 8;
        g.strokeStyle = css("--accent"); g.lineWidth = 2;
        g.strokeRect(F.zoom_cols[0] * sx, h - F.zoom_rows[1] * sy, (F.zoom_cols[1] - F.zoom_cols[0]) * sx, (F.zoom_rows[1] - F.zoom_rows[0]) * sy);
      });
      drawImage($("#fr-zoom"), F.zw, F.zh, (i, j) => zm[(F.zh - 1 - j) * F.zw + i], map, 0.5 * 1.15 * 2);
      $("#fr-zcap").textContent = `Zoom: rows ${F.zoom_rows[0]}–${F.zoom_rows[1]}, columns ${F.zoom_cols[0]}–${F.zoom_cols[1]}`;
      stat(S.stats, [["OBJECT", F.object], ["EXPTIME", F.exptime + " s"], ["LAMPID", F.lamp], ["file", F.file]]);
    }
    onRedraw(draw);
  }

  // ---------------------------------------------------------------- 2. cosmic rays
  function exCosmic() {
    const S = explorerShell("cosmic"); if (!S.root) return;
    const C = EX.cosmic, img = dec8(C.img), G = C.grid;
    let s = C.default.sigclip, c = C.default.contrast, gr = C.default.grow, show = true;
    S.fig.innerHTML = `<canvas id="cr-img" aria-label="Galaxy frame cutout with flagged pixels"></canvas>`;
    segmented(S.ctl, "cr-s", "sigclip", G.sigclip.map((v) => [v, String(v)]), s, (v) => { s = +v; draw(); });
    segmented(S.ctl, "cr-c", "contrast", G.contrast.map((v) => [v, String(v)]), c, (v) => { c = +v; draw(); });
    segmented(S.ctl, "cr-g", "grow", G.grow.map((v) => [v, String(v)]), gr, (v) => { gr = +v; draw(); });
    check(S.ctl, "cr-show", "Show flagged pixels", true, (v) => { show = v; draw(); });
    const cache = {};
    function mask(key) { if (cache[key]) return cache[key]; const b = dec8(C.masks[key]); const m = new Uint8Array(C.w * C.h); for (let k = 0; k < m.length; k++) m[k] = (b[k >> 3] >> (7 - (k & 7))) & 1; return (cache[key] = m); }
    function draw() {
      const key = `${s}_${c}_${gr}`, mk = mask(key);
      const red = [220, 40, 40];
      drawImage($("#cr-img"), C.w, C.h, (i, j) => img[(C.h - 1 - j) * C.w + i], (v, i, j) => {
        if (show && mk[(C.h - 1 - j) * C.w + i]) return red;
        return [v, v, v];
      }, C.h / C.w);
      const ref = C.counts[`${C.default.sigclip}_${C.default.contrast}_${C.default.grow}`];
      stat(S.stats, [["hits", C.hits[key]], ["flagged pixels", C.counts[key]], ["delivered settings", ref + " px"],
        ["cutout", `rows ${C.rows[0]}–${C.rows[1]}, cols ${C.cols[0]}–${C.cols[1]}`]]);
    }
    onRedraw(draw);
  }

  // ---------------------------------------------------------------- 3. tracing
  function exTrace() {
    const S = explorerShell("trace"); if (!S.root) return;
    const T = EX.trace, P = {};
    Object.keys(T.profiles).forEach((k) => (P[k] = decF32(T.profiles[k])));
    let ns = String(T.nsum_default), prom = T.prominence_default, dist = T.distance_default, pin = false, r0 = 1700, span = 500;
    S.fig.innerHTML = `<canvas id="tr-plot" aria-label="Cross-dispersion profile with detected peaks"></canvas>`;
    segmented(S.ctl, "tr-ns", "nsum", Object.keys(P).map((k) => [k, k]), ns, (v) => { ns = v; draw(); });
    const lp = slider(S.ctl, "tr-prom", "peak_prominence", 0, 4, 0.01, Math.log10(prom), (v) => Math.round(Math.pow(10, v)), (v) => { prom = Math.pow(10, v); draw(); });
    slider(S.ctl, "tr-dist", "peak_distance (px)", 0, 25, 0.5, dist, (v) => v, (v) => { dist = v; draw(); });
    check(S.ctl, "tr-pin", "n_fibers_target = 244", false, (v) => { pin = v; draw(); });
    slider(S.ctl, "tr-win", "Rows shown from", 0, 3600, 20, r0, (v) => `${v}–${v + span}`, (v) => { r0 = v; draw(); });
    function draw() {
      const prof = P[ns];
      let pk = FX.findPeaks(prof, prom, dist).filter((p) => p >= T.y_low && p <= T.y_high);   // extract.y_low .. y_high
      if (pin && pk.length > T.target) pk = pk.map((p) => [prof[p], p]).sort((a, b) => b[0] - a[0]).slice(0, T.target).map((a) => a[1]).sort((a, b) => a - b);
      const sp = FX.spacing(pk);
      const xs = [], ys = []; for (let r = r0; r < Math.min(T.ny, r0 + span); r++) { xs.push(r); ys.push(prof[r]); }
      const ymax = Math.max(...ys) * 1.08, ymin = Math.min(0, Math.min(...ys));
      const inw = pk.filter((p) => p >= r0 && p < r0 + span);
      plot($("#tr-plot"), 0.42, [{ x0: r0, x1: r0 + span, y0: ymin, y1: ymax, xlabel: "detector row", ylabel: `counts (sum of ${ns} columns)`,
        series: [{ x: xs, y: ys, color: css("--ink"), width: 1.1 },
          { x: inw, y: inw.map((p) => prof[p]), kind: "points", color: css("--accent"), size: 3.2 }] }]);
      const n = pk.length;
      stat(S.stats, [["peaks found", n, n === 244 ? "ok" : "warn"], ["median pitch", fmt(sp.pitch, 1) + " px"],
        ["gaps > 1.5×", sp.wide, sp.wide === 6 ? "ok" : "warn"], ["gaps < 0.6×", sp.close, sp.close === 0 ? "ok" : "warn"]]);
    }
    onRedraw(draw);
  }

  // ---------------------------------------------------------------- 4. apertures and contamination
  function exAper() {
    const S = explorerShell("aper"); if (!S.root) return;
    const A = EX.aper, nf = A.nfib, nc = A.ncut;
    const rs = (a) => Array.from({ length: nf }, (_, i) => nn(a.slice(i * nc, (i + 1) * nc)));
    const m = { nfib: nf, ncut: nc, nneigh: A.nneigh, mu: rs(A.mu), sigma: rs(A.sigma), amp: rs(A.amp), const: rs(A.const), f_core: A.f_core };
    const slit = nn(A.slit), order = slit.map((v, i) => [v, i]).filter((a) => isFinite(a[0])).sort((a, b) => a[0] - b[0]).map((a) => a[1]);
    let mode = "width", W = A.upper, T = 0.05, core = false;
    const k = A.cut.k, r0 = A.cut.r0, prof = nn(A.cut.prof);
    S.fig.innerHTML = `<div class="aper-grid"><figure><canvas id="ap-map" aria-label="Map over slit position and wavelength"></canvas><div id="ap-cbar" class="cbar-wrap"></div><figcaption>Each row is a fiber, ordered by slit position (centre of the slit in the middle); each column is a cut of the 15 along the dispersion (6580 Å left, 7510 Å right).</figcaption></figure><figure><canvas id="ap-cut" aria-label="Flat cross-section with apertures"></canvas><figcaption>The flat across the fibers near row 1950 at column ${A.cut.col}: data (dark), the sum of the fitted Gaussian cores (red) and each fiber's aperture (shaded). The light between the red peaks is the fibers' extended wings and scattered light, which the contamination does not count.</figcaption></figure></div>`;
    segmented(S.ctl, "ap-mode", "You set", [["width", "half-width"], ["contamination", "contamination"]], mode, (v) => { mode = v; draw(); });
    const sw = slider(S.ctl, "ap-w", "half-width (px)", 1, 12, 0.05, W, (v) => v.toFixed(2), (v) => { W = v; mode = "width"; segM.set("width"); draw(); });
    const st = slider(S.ctl, "ap-t", "contamination (%)", 0.5, 20, 0.1, 100 * T, (v) => v.toFixed(1), (v) => { T = v / 100; mode = "contamination"; segM.set("contamination"); draw(); });
    const segM = { set: (v) => $$("#ex-aper .seg button").forEach((b) => b.dataset.v && ["width", "contamination"].includes(b.dataset.v) && b.setAttribute("aria-checked", b.dataset.v === v)) };
    check(S.ctl, "ap-core", "enclosed light of the core only", false, (v) => { core = v; draw(); });
    function draw() {
      // map values
      let Wc = null, C, E;
      if (mode === "width") ({ C, E } = FX.fractions(m, -W, W, core));
      else {
        Wc = m.mu.map((row, i) => row.map((_, kk) => bisectW(i, kk, T)));
        C = Wc.map((row, i) => row.map((w, kk) => (isFinite(w) ? FX.contamAt(m, i, kk, w) : NaN)));
        E = Wc.map((row, i) => row.map((w, kk) => { const sg = m.sigma[i][kk]; return (core ? 1 : m.f_core[kk]) * (FX.ndtr(w / sg) - FX.ndtr(-w / sg)); }));
      }
      // cross-section
      const xs = prof.map((_, q) => r0 + q), fibs = [];
      for (let i = 0; i < nf; i++) if (m.mu[i][k] > r0 && m.mu[i][k] < r0 + prof.length) fibs.push(i);
      const model = xs.map((y) => { let s = 0, cst = 0, nc_ = 0; fibs.forEach((i) => { const sg = m.sigma[i][k]; if (isFinite(sg)) { s += m.amp[i][k] * Math.exp(-0.5 * Math.pow((y - m.mu[i][k]) / sg, 2)); } }); return s; });
      const bands = fibs.map((i, q) => { const w = mode === "width" ? W : Wc[i][k]; return [m.mu[i][k] - w, m.mu[i][k] + w, q % 2 ? css("--band") : css("--band2")]; });
      const ymax = Math.max(...prof.filter(isFinite)) * 1.08;
      plot($("#ap-cut"), 0.34, [{ x0: r0, x1: r0 + prof.length, y0: 0, y1: ymax, xlabel: "detector row", ylabel: "counts", bands,
        series: [{ x: xs, y: prof, color: css("--ink"), width: 1.1 }, { x: xs, y: model, color: css("--accent"), width: 1.2, alpha: 0.85 }] }]);
      // map: fibers by slit position x cuts
      const ny = order.length, nx = nc;
      let val, cm, lo, hi, lab, mid;
      if (mode === "width") { val = (i, j) => 100 * C[order[j]][i]; const t = 100 * T; cm = (v) => CMAP.div(v <= t ? 0.5 * v / t : 0.5 + 0.5 * Math.min(1, (v - t) / (2 * t))); lo = "0%"; mid = `${t.toFixed(1)}%`; hi = `≥ ${(3 * t).toFixed(1)}%`; lab = `contamination at ${W.toFixed(2)} px (white = ${t.toFixed(1)}%, the contamination slider)`; }
      else { val = (i, j) => Wc[order[j]][i]; cm = (v) => CMAP.viridis((v - 4) / 6); lo = "4 px"; hi = "10 px"; lab = `half-width needed for ≤ ${(100 * T).toFixed(1)}% contamination`; }
      drawImage($("#ap-map"), nx, ny, (i, j) => val(i, ny - 1 - j), (v) => cm(v), 0.5);
      colorbar($("#ap-cbar"), mode === "width" ? (t) => cm(t * 3 * 100 * T) : (t) => cm(4 + 6 * t), lo, hi, lab, mid);
      const flat = (a) => a.flat().filter(isFinite);
      const cM = FX.median(flat(C)), eM = FX.median(flat(E));
      stat(S.stats, mode === "width"
        ? [["median contamination", fmt(100 * cM, 2) + " %"], ["median enclosed", fmt(100 * eM, 1) + " %"], ["half-width", W.toFixed(2) + " px"]]
        : [["median half-width", fmt(FX.median(flat(Wc)), 2) + " px"], ["median enclosed", fmt(100 * eM, 1) + " %"], ["limit", (100 * T).toFixed(1) + " %"]]);
    }
    function bisectW(i, kk, t) {
      let a = 1, b = 12;
      const ca = FX.contamAt(m, i, kk, a); if (!isFinite(ca)) return NaN; if (ca >= t) return a;
      if (FX.contamAt(m, i, kk, b) < t) return b;
      for (let it = 0; it < 18; it++) { const c = 0.5 * (a + b); if (FX.contamAt(m, i, kk, c) < t) a = c; else b = c; }
      return a;
    }
    onRedraw(draw);
  }

  // ---------------------------------------------------------------- 5. flat
  function exFlat() {
    const S = explorerShell("flat"); if (!S.root) return;
    const F = EX.flat, rows = F.rows.map(decF32);
    let fi = 2, order = F.order, sigma = F.sigma, ec = F.edge_cut;
    S.fig.innerHTML = `<canvas id="fl-plot" aria-label="Flat spectrum, continuum fit and response"></canvas>`;
    segmented(S.ctl, "fl-fib", "Fiber", F.fibers.map((f, q) => [q, String(f)]), fi, (v) => { fi = +v; draw(); });
    slider(S.ctl, "fl-order", "order", 1, 20, 1, order, (v) => v, (v) => { order = v; draw(); });
    slider(S.ctl, "fl-sigma", "sigma", 1, 6, 0.5, sigma, (v) => v, (v) => { sigma = v; draw(); });
    slider(S.ctl, "fl-edge", "edge_cut (px)", 0, 300, 10, ec, (v) => v, (v) => { ec = v; draw(); });
    function draw() {
      const row = rows[fi], med = FX.median(row.filter(isFinite)), r = row.map((v) => v / med);
      const { fit, rejected } = FX.fitRow(r, order, ec, sigma, F.iters);
      const x = r.map((_, q) => q), resp = r.map((v, q) => v / fit[q]);
      const rx = [], ry = []; rejected.forEach((b, q) => { if (b) { rx.push(q); ry.push(r[q]); } });
      const inner = resp.filter((_, q) => q >= ec && q < r.length - ec && isFinite(resp[q]));
      const rmu = inner.reduce((a, b) => a + b, 0) / inner.length;
      const rms = Math.sqrt(inner.reduce((a, b) => a + (b - rmu) * (b - rmu), 0) / inner.length);
      const lo = Math.min(...r.filter(isFinite)), hi = Math.max(...r.filter(isFinite));
      plot($("#fl-plot"), 0.6, [
        { x0: 0, x1: r.length, y0: lo * 0.95, y1: hi * 1.05, ylabel: "flat / median", h: 1.4,
          bands: [[0, ec, css("--band")], [r.length - ec, r.length, css("--band")]],
          series: [{ x, y: r, color: css("--ink"), width: 1 }, { x: rx, y: ry, kind: "x", color: css("--muted"), size: 2.2 }, { x, y: Array.from(fit), color: css("--accent"), width: 1.8 }] },
        { x0: 0, x1: r.length, y0: 0.9, y1: 1.1, xlabel: "column (pixel)", ylabel: "response", hlines: [[1, css("--muted"), [4, 4]]],
          series: [{ x, y: resp, color: css("--ink"), width: 1 }] }]);
      stat(S.stats, [["fiber", F.fibers[fi]], ["response rms", fmt(100 * rms, 2) + " %"], ["rejected", rx.length + " px"]]);
    }
    onRedraw(draw);
  }

  // ---------------------------------------------------------------- 6. wavelength
  function exWave() {
    const S = explorerShell("wave"); if (!S.root) return;
    const Wv = EX.wave, spec = decF32(Wv.spec), npix = Wv.npix;
    let order = Wv.order; const use = Wv.pix.map(() => true);
    S.fig.innerHTML = `<canvas id="wv-plot" aria-label="Arc spectrum with identified lines and fit residuals"></canvas><p class="hint">Click a red line marker to leave that line out of the fit.</p>`;
    slider(S.ctl, "wv-order", "order", 1, 6, 1, order, (v) => v, (v) => { order = v; draw(); });
    const btn = document.createElement("button"); btn.type = "button"; btn.className = "btn-quiet"; btn.textContent = "Use all lines";
    btn.addEventListener("click", () => { use.fill(true); draw(); }); S.ctl.appendChild(btn);
    let geo = null;
    $("#wv-plot").addEventListener("click", (e) => {
      if (!geo) return; const rect = e.target.getBoundingClientRect(), x = e.clientX - rect.left;
      const P = geo[0]; let best = -1, bd = 12;
      Wv.pix.forEach((p, q) => { const d = Math.abs(P.X(p) - x); if (d < bd) { bd = d; best = q; } });
      if (best >= 0) { use[best] = !use[best]; draw(); }
    });
    function draw() {
      const r = FX.dispFit(Wv.pix, Wv.wav, order, npix, use);
      const x = spec.map((_, q) => q), smax = Math.max(...spec);
      const res = Wv.pix.map((p, q) => Wv.wav[q] - r.model(p));
      let lastX = -1e9, lev = 0;
      const lab = Wv.pix.map((p, q) => { lev = p - lastX < 60 ? (lev + 1) % 3 : 0; lastX = p;
        return [p, smax * (1.21 - 0.08 * lev), Wv.wav[q].toFixed(0), use[q] ? css("--accent") : css("--muted")]; });
      const used = Wv.pix.filter((_, q) => use[q]), unused = Wv.pix.filter((_, q) => !use[q]);
      const rm = Math.max(0.4, ...res.map(Math.abs)) * 1.2;
      geo = plot($("#wv-plot"), 0.62, [
        { x0: 0, x1: npix, y0: 0, y1: smax * 1.27, ylabel: "arc counts", h: 1.3, labels: lab,
          series: [{ x, y: spec, color: css("--ink"), width: 1 }, { x: used, y0: 0, y1: smax * 1.02, kind: "ticks", color: css("--accent"), width: 1.4, alpha: 0.7 },
            { x: unused, y0: 0, y1: smax * 1.02, kind: "ticks", color: css("--muted"), width: 1, alpha: 0.6 }] },
        { x0: 0, x1: npix, y0: -rm, y1: rm, xlabel: "column (pixel) on fiber " + Wv.ref_ap, ylabel: "residual (Å)", hlines: [[0, css("--muted"), [4, 4]]],
          series: [{ x: Wv.pix.filter((_, q) => use[q]), y: res.filter((_, q) => use[q]), kind: "points", color: css("--accent"), size: 3.5 },
            { x: unused, y: res.filter((_, q) => !use[q]), kind: "x", color: css("--muted"), size: 3.5 }] }]);
      const w0 = r.model(0), w1 = r.model(npix - 1);
      stat(S.stats, [["rms", fmt(r.rms, 3) + " Å"], ["lines used", `${r.nused} of ${Wv.pix.length}`], ["range", `${w0.toFixed(0)}–${w1.toFixed(0)} Å`], ["mean dispersion", fmt((w1 - w0) / (npix - 1), 4) + " Å/px"]]);
    }
    onRedraw(draw);
  }

  // ---------------------------------------------------------------- 8. sky
  function exSky() {
    const S = explorerShell("sky"); if (!S.root || !EX.sky) return;
    const K = EX.sky; let nz = K.default.num_zones, so = K.default.skyline_order, before = false;
    S.fig.innerHTML = `<canvas id="sk-img" aria-label="Sky-subtraction residuals"></canvas><div id="sk-cbar" class="cbar-wrap"></div>`;
    segmented(S.ctl, "sk-nz", "num_zones", [1, 2, 4, 8].map((v) => [v, String(v)]), nz, (v) => { nz = +v; draw(); });
    segmented(S.ctl, "sk-so", "skyline_order", [0, 1, 2].map((v) => [v, String(v)]), so, (v) => { so = +v; draw(); });
    check(S.ctl, "sk-before", "Show the spectra before subtraction", false, (v) => { before = v; draw(); });
    const cache = {}; const get = (key) => cache[key] || (cache[key] = dec8(key === "before" ? K.before : K.settings[key].img));
    function draw() {
      const key = `${nz}_${so}`, a = get(before ? "before" : key), st = K.settings[key];
      const nx = K.ncol, ny = K.nfib, w = K.wave;
      const imgH = 0.55;
      drawImage($("#sk-img"), nx, ny, (i, j) => a[(ny - 1 - j) * nx + i], (v, i, j) => {
        const c = CMAP.div(v / 255); const sky = K.is_sky[ny - 1 - j];
        return sky && i < 3 ? (() => { const g = css("--accent"); return [200, 60, 60]; })() : c;
      }, imgH, (g, W_, H) => {
        g.fillStyle = css("--ink"); g.font = `11px ${css("--font-mono")}`;
        [6863.96, 6912.6, 6923.2, 6949.0, 6969.9].forEach((lam) => { const x = (lam - w[0]) / (w[w.length - 1] - w[0]) * W_; g.globalAlpha = 0.5; g.fillRect(x, 0, 1, 6); g.globalAlpha = 1; });
      });
      colorbar($("#sk-cbar"), CMAP.div, before ? "−sky" : "−5σ", before ? "+sky" : "+5σ", before ? "spectra before subtraction (scaled)" : `residual / photon noise, ${w[0].toFixed(0)}–${w[w.length - 1].toFixed(0)} Å; red marks on the left = sky fibers`, "0");
      const sg = (v) => (v > 0 ? "+" : "") + fmt(v, 2) + " σ";
      stat(S.stats, [["zones made", st.zones],
        ["audit: sky fibers, continuum", fmt(st.sky_cont, 2) + " × photon", st.sky_cont < 1.15 ? "ok" : "warn"],
        ["audit: sky fibers, lines", fmt(st.sky_line, 2) + " × photon", st.sky_line < 1.15 ? "ok" : "warn"],
        ["object fibers, sky-line residual", fmt(st.obj_line, 2) + " σ", st.obj_line < 1.3 ? "ok" : "warn"],
        ["far object fibers, x < 0", sg(st.off_left), Math.abs(st.off_left) < 0.6 ? "ok" : "warn"],
        ["far object fibers, x > 0", sg(st.off_right), Math.abs(st.off_right) < 0.6 ? "ok" : "warn"]]);
    }
    onRedraw(draw);
  }

  // ---------------------------------------------------------------- 9. sensitivity
  function exSens() {
    const S = explorerShell("sens"); if (!S.root) return;
    const E = EX.sens, x = nn(E.w), y = nn(E.y);
    let order = E.order, low = E.low, high = E.high;
    S.fig.innerHTML = `<canvas id="se-plot" aria-label="Sensitivity points and fit"></canvas>`;
    slider(S.ctl, "se-order", "order", 2, 20, 1, order, (v) => v, (v) => { order = v; draw(); });
    slider(S.ctl, "se-low", "low_reject (σ)", 1, 5, 0.1, low, (v) => v.toFixed(1), (v) => { low = v; draw(); });
    slider(S.ctl, "se-high", "high_reject (σ)", 1, 5, 0.1, high, (v) => v.toFixed(1), (v) => { high = v; draw(); });
    const bands = EX.tell.bands.map(([a, b]) => [a, b, css("--band")]);
    function draw() {
      const r = FX.sensFit(x, y, order, low, high, E.niter);
      const kx = [], ky = [], rx = [], ry = []; x.forEach((v, q) => (r.rejected[q] ? (rx.push(v), ry.push(y[q])) : (kx.push(v), ky.push(y[q]))));
      const res = y.map((v, q) => v - r.env[q]);
      const keepRes = res.filter((_, q) => !r.rejected[q]);
      const rms = Math.sqrt(keepRes.reduce((a, b) => a + b * b, 0) / keepRes.length);
      const lo = Math.min(...y), hi = Math.max(...y), pad = (hi - lo) * 0.08;
      const absr = keepRes.map(Math.abs).sort((a, b) => a - b), rr = Math.max(0.02, 1.25 * absr[Math.floor(0.98 * (absr.length - 1))]);
      plot($("#se-plot"), 0.62, [
        { x0: x[0], x1: x[x.length - 1], y0: lo - pad, y1: hi + pad, ylabel: "log sensitivity", h: 1.4, bands,
          series: [{ x: kx, y: ky, kind: "points", color: css("--ink"), size: 1.8, alpha: 0.75 }, { x: rx, y: ry, kind: "x", color: css("--muted"), size: 2.4 },
            { x, y: Array.from(r.env), color: css("--accent"), width: 2 }] },
        { x0: x[0], x1: x[x.length - 1], y0: -rr, y1: rr, xlabel: "wavelength (Å)", ylabel: "residual (dex)", bands, hlines: [[0, css("--muted"), [4, 4]]],
          series: [{ x: kx, y: keepRes, kind: "points", color: css("--ink"), size: 1.6, alpha: 0.7 }] }]);
      stat(S.stats, [["points", x.length], ["rejected", rx.length], ["rms of kept points", fmt(rms * 1000, 2) + " mdex"], ["≈ in flux", fmt(100 * (Math.pow(10, rms) - 1), 2) + " %"]]);
    }
    onRedraw(draw);
  }

  // ---------------------------------------------------------------- 10. telluric
  function exTell() {
    const S = explorerShell("tell"); if (!S.root) return;
    const E = EX.tell, w = nn(E.w), f = nn(E.f);
    let fo = E.fit_order, bridge = E.sky_bridge;
    S.fig.innerHTML = `<canvas id="te-plot" aria-label="Standard star continuum and telluric transmission"></canvas>`;
    slider(S.ctl, "te-order", "fit_order", 1, 10, 1, fo, (v) => v, (v) => { fo = v; draw(); });
    check(S.ctl, "te-bridge", "sky_bridge (bridge sky-line residuals)", bridge, (v) => { bridge = v; draw(); });
    let scaled = !!E.airmass_scaling;
    check(S.ctl, "te-scale", `scale to the galaxy's airmass (${fmt(E.x_sci, 3)} from ${fmt(E.x_std, 3)})`, scaled, (v) => { scaled = v; draw(); });
    const bands = E.bands.map(([a, b]) => [a, b, css("--band")]);
    function draw() {
      const r = FX.telluric(w, f, E.bands, fo, E.floor, bridge ? E.sky : null);
      if (scaled) {                   // T_sci = T_std ** ((X_sci / X_std) ** beta), beta per species
        const q = E.x_sci / E.x_std, ex = { O2: Math.pow(q, E.beta_o2), H2O: Math.pow(q, E.beta_h2o) };
        r.T = r.T.map((t, k) => { let e = 1; E.bands.forEach(([a, b], j) => { if (w[k] >= a && w[k] <= b) e = ex[E.species[j]]; });
          return Math.min(1, Math.pow(Math.max(t, E.floor), e)); });
      }
      const med = FX.median(f.filter(isFinite));
      const fn = f.map((v) => v / med), cn = r.cont.map((v) => v / med);
      const hi = Math.max(...fn.filter(isFinite)) * 1.06;
      plot($("#te-plot"), 0.6, [
        { x0: w[0], x1: w[w.length - 1], y0: 0, y1: hi, ylabel: "standard / median", h: 1.4, bands,
          series: [{ x: w, y: fn, color: css("--ink"), width: 1 }, { x: w, y: cn, color: css("--accent"), width: 1.8 }] },
        { x0: w[0], x1: w[w.length - 1], y0: 0, y1: 1.1, xlabel: "wavelength (Å)", ylabel: "transmission", bands, hlines: [[1, css("--muted"), [4, 4]]],
          series: [{ x: w, y: r.T, color: css("--accent"), width: 1.3 }] }]);
      const inB = (a, b) => r.T.filter((_, q) => w[q] >= a && w[q] <= b);
      const md = (a) => FX.median(a);
      stat(S.stats, [["B band, median", fmt(md(inB(6860, 6960)), 2)], ["7160–7340 Å, median", fmt(md(inB(7160, 7340)), 2)],
        ["exponent O₂ / H₂O", scaled ? `${fmt(Math.pow(E.x_sci / E.x_std, E.beta_o2), 3)} / ${fmt(Math.pow(E.x_sci / E.x_std, E.beta_h2o), 3)}` : "1 / 1"],
        ["pixels at the floor", r.T.filter((t) => t <= E.floor + 1e-9).length, r.T.some((t) => t <= E.floor + 1e-9) ? "warn" : "ok"]]);
    }
    onRedraw(draw);
  }

  // ---------------------------------------------------------------- 11. cube
  function exCube() {
    const S = explorerShell("cube"); if (!S.root) return;
    const E = EX.cube, x = nn(E.x), y = nn(E.y), v = nn(E.ha);
    let pix = E.pix, sigma = E.sigma, rlim = E.rlim, autoR = true, dots = false;
    S.fig.innerHTML = `<div class="cube-grid"><canvas id="cu-map" aria-label="Halpha map"></canvas><div id="cu-cbar" class="cbar-wrap"></div></div>`;
    const ss = slider(S.ctl, "cu-sig", "gaussian_sigma (″)", 0.3, 2.0, 0.05, sigma, (q) => q.toFixed(2), (q) => { sigma = q; if (autoR) { rlim = 3 * q; sr.set(rlim); } draw(); });
    const sr = slider(S.ctl, "cu-rlim", "rlim (″)", 0.5, 6, 0.1, rlim, (q) => q.toFixed(1), (q) => { rlim = q; autoR = false; draw(); });
    segmented(S.ctl, "cu-pix", "spaxel (″)", [[0.25, "0.25"], [0.5, "0.5"], [1.0, "1.0"]], pix, (q) => { pix = +q; draw(); });
    check(S.ctl, "cu-dots", "Show fiber centres", false, (q) => { dots = q; draw(); });
    const x0 = Math.min(...x) - 2, x1 = Math.max(...x) + 2, y0 = Math.min(...y) - 2, y1 = Math.max(...y) + 2;
    function draw() {
      const nx = Math.ceil((x1 - x0) / pix), ny = Math.ceil((y1 - y0) / pix);
      const r = FX.cubeMap(x, y, v, { pix, sigma, rlim, core: E.core, x0, y0, nx, ny });
      const vals = Array.from(r.img).filter(isFinite), vmax = Math.max(...vals);
      const scale = (q) => Math.sqrt(Math.max(0, q) / vmax);
      const vmin = Math.min(...vals), neg = (q) => { const t = Math.min(1, -q / Math.max(1e-9, -vmin)); return [Math.round(lerp(60, 70, t)), Math.round(lerp(78, 130, t)), Math.round(lerp(110, 215, t))]; };
      drawImage($("#cu-map"), nx, ny, (i, j) => r.img[(ny - 1 - j) * nx + i], (q) => (q < 0 ? neg(q) : CMAP.magma(scale(q))), ny / nx, (g, W_, H) => {
        if (!dots) return; g.fillStyle = css("--dot");
        x.forEach((xx, q) => { g.beginPath(); g.arc((xx - x0) / (x1 - x0) * W_, H - (y[q] - y0) / (y1 - y0) * H, 1.6, 0, 2 * Math.PI); g.fill(); });
      });
      colorbar($("#cu-cbar"), CMAP.magma, "0", fmt(vmax, 0), `Hα per spaxel, 10⁻¹⁷ erg s⁻¹ cm⁻² (square-root scale); spaxels below zero in blue`);
      const tot = vals.reduce((a, b) => a + b, 0), nneg = vals.filter((q) => q < 0).length;
      stat(S.stats, [["peak spaxel", fmt(vmax, 1)], ["sum over map", fmt(tot, 0)], ["spaxels below zero", `${nneg} of ${vals.length}`, nneg ? "warn" : "ok"], ["grid", `${nx} × ${ny}`]]);
    }
    onRedraw(draw);
  }


  // ---------------------------------------------------------------- trace flexure
  function exTraceflex() {
    const S = explorerShell("traceflex"); if (!S.root || !EX.traceflex) return;
    const E = EX.traceflex, L = E.lines, C = E.curves, sci = E.science;
    let what = "effect";
    S.fig.innerHTML = `<canvas id="tf-plot" aria-label="Trace offset at the sky lines and its expected effect"></canvas>
      <p class="legend"><span><i style="background:var(--ink)"></i>boxcar</span><span><i style="background:var(--s2)"></i>optimal</span><span><i style="background:var(--s3)"></i>joint</span><span><i style="background:var(--accent)"></i>measured offset</span><span><i style="background:var(--s2)"></i>line through the offsets (rotation)</span></p>`;
    segmented(S.ctl, "tf-what", "change shown", [["effect", "largest"], ["nb", "neighbours"], ["own", "own flux"]], what, (v) => { what = v; draw(); });
    function draw() {
      const off = L.offset, err = L.err || 0, xs = L.columns, ys = L.offsets;
      const lo = Math.min(...ys, off - 3 * err) - 0.3, hi = Math.max(...ys, off + 3 * err) + 0.3;
      const g = C.offsets, pick = (m) => C[m][what].map((v) => 100 * (what === "own" ? v : Math.abs(v)));
      const all = ["boxcar", "optimal", "joint"].flatMap(pick);
      const y0 = Math.min(0, ...all), y1 = Math.max(...all) * 1.08 || 1;
      plot($("#tf-plot"), 0.72, [
        { x0: 0, x1: Math.max(...xs) * 1.05 + 20, y0: lo, y1: hi, ylabel: "offset (rows)", xlabel: "sky-line column (pixel)", xlabelAlways: true, h: 1,
          hlines: [[off, css("--accent")], [off - err, css("--muted"), [3, 3]], [off + err, css("--muted"), [3, 3]], [0, css("--grid")]],
          series: [{ x: xs, y: ys, kind: "points", color: css("--ink"), size: 3.5 },
            ...(L.rotation !== undefined ? [{ x: [0, Math.max(...xs) * 1.05 + 20], y: [0, Math.max(...xs) * 1.05 + 20].map((x) => L.offset0 + L.rotation * (x - L.x0)), color: css("--s2"), width: 1.3 }] : [])] },
        { x0: g[0], x1: g[g.length - 1], y0, y1, xlabel: "offset of the traces (rows)", ylabel: "change (% of flux)", h: 1.2,
          vlines: [[off, css("--accent")]], hlines: [[100 * E.threshold, css("--muted"), [4, 4]]],
          series: [{ x: g, y: pick("boxcar"), color: css("--ink"), width: 1.8 }, { x: g, y: pick("optimal"), color: css("--s2"), width: 1.8 },
            { x: g, y: pick("joint"), color: css("--s3"), width: 1.8 }] }]);
      stat(S.stats, [["offset", `${off >= 0 ? "+" : ""}${fmt(off, 3)} ± ${fmt(err, 3)} rows`], ["sky lines", xs.length],
        ...(L.rotation !== undefined ? [["rotation", `${fmt(1e3 * L.rotation, 2)} ± ${fmt(1e3 * L.rotation_err, 2)} rows / 1000 col`, L.significant ? "warn" : "ok"]] : []),
        ["expected change (" + (sci.trreghow ? E.method : "") + ")", fmt(100 * sci.trregxt, 2) + " %", sci.trregxt > E.threshold ? "warn" : "ok"],
        ["threshold", fmt(100 * E.threshold, 2) + " %"], ["decision", sci.trregapp ? "corrected" : "not corrected"]]);
    }
    onRedraw(draw);
  }

  // ---------------------------------------------------------------- profile model
  function exProfile() {
    const S = explorerShell("profile"); if (!S.root || !EX.profile) return;
    const E = EX.profile, n = E.prof.length, rows = Array.from({ length: n }, (_, q) => E.rows[0] + q);
    let show = "both";
    S.fig.innerHTML = `<canvas id="pf-plot" aria-label="Flat cut across fibers with the whole-slit models"></canvas>
      <p class="legend"><span><i style="background:var(--ink)"></i>flat</span><span><i style="background:var(--accent)"></i>flat-topped core</span><span><i style="background:var(--s2)"></i>Gaussian core</span></p>`;
    segmented(S.ctl, "pf-show", "model", [["both", "both"], ["disc", "flat-topped"], ["gaussian", "Gaussian"]], show, (v) => { show = v; draw(); });
    function draw() {
      const pk = E.peak, res = (m) => E.prof.map((v, q) => 100 * (v - m[q]) / pk);
      const ser = [{ x: rows, y: E.prof, kind: "points", color: css("--ink"), size: 1.8 }], rser = [];
      if (show !== "gaussian") { ser.push({ x: rows, y: E.disc.model, color: css("--accent"), width: 1.6 }); rser.push({ x: rows, y: res(E.disc.model), color: css("--accent"), width: 1.3 }); }
      if (show !== "disc") { ser.push({ x: rows, y: E.gaussian.model, color: css("--s2"), width: 1.6 }); rser.push({ x: rows, y: res(E.gaussian.model), color: css("--s2"), width: 1.3 }); }
      const rr = Math.max(1, ...rser.flatMap((s) => s.y.map(Math.abs))) * 1.1;
      plot($("#pf-plot"), 0.66, [
        { x0: rows[0], x1: rows[n - 1], y0: 0, y1: pk * 1.08, ylabel: "flat counts", h: 1.5, vlines: E.centres.map((c) => [c, css("--grid")]), series: ser },
        { x0: rows[0], x1: rows[n - 1], y0: -rr, y1: rr, xlabel: `row at column ${E.col}`, ylabel: "residual (% of peak)", hlines: [[0, css("--muted"), [4, 4]]], series: rser }]);
      const c = E.percut.map((p) => `x=${p.x}: f_l ${fmt(p.fl, 3)}, γ ${fmt(p.gamma, 1)}`).join("; ");
      stat(S.stats, [["residual rms, flat-topped", fmt(100 * E.disc.rms, 2) + " %"], ["residual rms, Gaussian", fmt(100 * E.gaussian.rms, 2) + " %"],
        ["disc radius r_d", fmt(E.disc.rd, 2) + " rows"], ["blur σ", fmt(E.disc.sigma, 2) + " rows"], ["pitch", fmt(E.pitch, 1) + " rows"], ["wing per cut", c]]);
    }
    onRedraw(draw);
  }

  // ---------------------------------------------------------------- exercises
  const STORE = "fibra-practice-checks";
  let done = {};
  try { done = JSON.parse(localStorage.getItem(STORE) || "{}") || {}; } catch (e) { done = {}; }
  function save() { try { localStorage.setItem(STORE, JSON.stringify(done)); } catch (e) { /* storage unavailable */ } }
  function progress() {
    const all = $$(".check"), ok = all.filter((c) => done[c.dataset.id]);
    const el = $("#progress"); if (el) el.textContent = `${ok.length} of ${all.length} checks matched`;
    const bar = $("#progress-bar"); if (bar) bar.style.width = (100 * ok.length / Math.max(1, all.length)) + "%";
  }
  function initChecks() {
    $$(".check").forEach((c) => {
      const inp = $("input, select", c), btn = $("button", c), fb = $(".check-fb", c);
      const ans = c.dataset.answer, tol = parseFloat(c.dataset.tol || "0"), unit = c.dataset.unit || "";
      const judge = () => {
        const raw = inp.value.trim().replace(",", ".");
        let ok;
        if (c.dataset.kind === "choice") ok = raw === ans;
        else { const v = parseFloat(raw); if (!isFinite(v)) { fb.textContent = "Enter a number."; fb.className = "check-fb is-warn"; return; } ok = Math.abs(v - parseFloat(ans)) <= tol + 1e-9; }
        if (ok) { fb.textContent = `Matches fibra on the practice data (${ans}${unit ? " " + unit : ""}).`; fb.className = "check-fb is-ok"; done[c.dataset.id] = true; }
        else { fb.textContent = `fibra gives ${ans}${unit ? " " + unit : ""}${tol ? ` (± ${+tol.toFixed(3)})` : ""}. Check the step above and the output folder you read from.`; fb.className = "check-fb is-warn"; delete done[c.dataset.id]; }
        save(); progress();
      };
      btn.addEventListener("click", judge);
      inp.addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); judge(); } });
      if (done[c.dataset.id]) { fb.textContent = "Matched earlier in this browser."; fb.className = "check-fb is-ok"; }
    });
    $$(".copy").forEach((b) => b.addEventListener("click", () => {
      const pre = b.parentElement.querySelector("code"); const t = pre.textContent;
      const ok = () => { b.textContent = "Copied"; setTimeout(() => (b.textContent = "Copy"), 1400); };
      if (navigator.clipboard) navigator.clipboard.writeText(t).then(ok, () => { const r = document.createRange(); r.selectNodeContents(pre); const s = getSelection(); s.removeAllRanges(); s.addRange(r); b.textContent = "Selected"; });
    }));
    const rs = $("#reset-checks"); if (rs) rs.addEventListener("click", () => { done = {}; save(); $$(".check-fb").forEach((f) => { f.textContent = ""; f.className = "check-fb"; }); progress(); });
    progress();
  }

  // ---------------------------------------------------------------- reference search
  function initReference() {
    const q = $("#ref-search"); if (!q) return;
    q.addEventListener("input", () => {
      const t = q.value.trim().toLowerCase();
      $$("#reference tbody tr").forEach((tr) => { tr.hidden = t && !tr.textContent.toLowerCase().includes(t); });
      $$("#reference .ref-sec").forEach((s) => { s.hidden = t && !$$("tbody tr", s).some((tr) => !tr.hidden); });
    });
  }

  // ---------------------------------------------------------------- nav highlight
  function initNav() {
    const links = $$(".toc a"), secs = links.map((a) => document.getElementById(a.getAttribute("href").slice(1))).filter(Boolean);
    const io = new IntersectionObserver((ents) => {
      ents.forEach((e) => { if (e.isIntersecting) links.forEach((a) => a.classList.toggle("is-here", a.getAttribute("href") === "#" + e.target.id)); });
    }, { rootMargin: "-20% 0px -70% 0px" });
    secs.forEach((s) => io.observe(s));
  }

  [exFrames, exCosmic, exTrace, exTraceflex, exProfile, exAper, exFlat, exWave, exSky, exSens, exTell, exCube].forEach((f) => {
    try { f(); } catch (e) { console.error(f.name, e); }
  });
  initChecks(); initReference(); initNav();
  let rt; const again = () => { clearTimeout(rt); rt = setTimeout(() => redraws.forEach((f) => f()), 120); };
  window.addEventListener("resize", again);
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", again);
  new MutationObserver(again).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
})();
