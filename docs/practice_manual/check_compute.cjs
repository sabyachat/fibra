// Checks the browser ports of fibra's computations (FX, the first part of app.js)
// against fibra's own results on the practice set, as recorded by build_data.py.
// Usage: node docs/practice_manual/check_compute.cjs   (exit code 1 on a mismatch)
const fs = require("fs"), path = require("path");
const here = __dirname;
const src = fs.readFileSync(path.join(here, "app.js"), "utf8");
const m = { exports: {} };
new Function("module", src.slice(0, src.indexOf("// fibra practice manual: explorers")) + ";module.exports = FX;")(m);
const FX = m.exports;
const D = JSON.parse(fs.readFileSync(path.join(here, "data", "manual_data.json"), "utf8")).explorer;
const A = JSON.parse(fs.readFileSync(path.join(here, "data", "answers.json"), "utf8"));
const f32 = (b) => { const u = Buffer.from(b, "base64"); return Array.from(new Float32Array(u.buffer, u.byteOffset, u.length / 4)); };
const nn = (a) => a.map((v) => (v === null ? NaN : v));
const med = (a) => { const s = a.filter(isFinite).sort((x, y) => x - y); const n = s.length; return n % 2 ? s[(n - 1) / 2] : 0.5 * (s[n / 2 - 1] + s[n / 2]); };
let bad = 0;
const check = (name, got, want, tol) => {
  const ok = Math.abs(got - want) <= tol;
  if (!ok) bad++;
  console.log(`${ok ? "ok  " : "FAIL"} ${name}: browser ${got}, fibra ${want}`);
};
// tracing: peaks at the reference column, inside extract.y_low .. y_high
const T = D.trace, prof = f32(T.profiles[String(T.nsum_default)]);
for (const p of [30, 300, 3000]) check(`peaks at prominence ${p}`, FX.findPeaks(prof, p, T.distance_default).filter((q) => q >= T.y_low && q <= T.y_high).length, T.peak_counts[String(p)], 0);
// sensitivity: rejected points for three orders
const S = D.sens;
for (const o of [2, 6, 12]) check(`sensitivity order ${o}: rejected points`, FX.sensFit(nn(S.w), nn(S.y), o, S.low, S.high, S.niter).rejected.filter(Boolean).length, S.nrej[String(o)], 0);
// telluric: band medians of the transmission at the standard's airmass
const E = D.tell, w = nn(E.w), r = FX.telluric(w, nn(E.f), E.bands, E.fit_order, E.floor, E.sky_bridge ? E.sky : null);
const inB = (a, b) => r.T.filter((_, q) => w[q] >= a && w[q] <= b);
check("telluric B-band median", +med(inB(6860, 6960)).toFixed(3), E.b_med, 0.006);
check("telluric 7160-7340 A median", +med(inB(7160, 7340)).toFixed(3), E.w_med, 0.006);
// wavelength: rms of the reference fiber's solution
const W = D.wave;
check("wavelength rms of the reference fiber (A)", +FX.dispFit(W.pix, W.wav, W.order, W.npix).rms.toFixed(4), W.ref_rms, 0.002);
process.exit(bad ? 1 : 0);
