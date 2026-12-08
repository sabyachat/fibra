// fluxcal.raw_sens_points with sample_step = 0, on the standard's extinction-corrected F_nu
// (computed by fibra): one point per catalogue wavelength whose band overlaps the spectrum.
function rawSensPoints(S, bw) {
  const w = S.wave, f = S.fnu, out = { w: [], y: [] };
  for (let k = 0; k < S.cat_w.length; k++) {
    const cw = S.cat_w[k], lo = cw - bw / 2, hi = cw + bw / 2, vals = [];
    for (let q = 0; q < w.length; q++) if (w[q] >= lo && w[q] <= hi && isFinite(f[q])) vals.push(f[q]);
    if (!vals.length) continue;
    vals.sort((a, b) => a - b);
    const n = vals.length, mo = n % 2 ? vals[(n - 1) >> 1] : 0.5 * (vals[n / 2 - 1] + vals[n / 2]);
    if (mo > 0) { out.w.push(cw); out.y.push(Math.log10(S.cat_fnu[k] / mo)); }
  }
  return out;
}
if (typeof module !== "undefined") module.exports = { rawSensPoints };
