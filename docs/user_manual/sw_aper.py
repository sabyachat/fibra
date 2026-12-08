"""Contamination and enclosed fraction against aperture half-width on the practice
flat (fibra.core.contamination), and the flat-profile aperture-loss fractions
(fibra.core.aploss). Writes sw_aper.json."""
from types import SimpleNamespace

import numpy as np

from swc import cfg, spec, quiet, save, r, Image2D
from fibra import pipeline as pl
from fibra.core import extract as cext, contamination as ct, aploss as apl
from fibra.core.aperture import aperture_bounds

C = cfg("science"); S = spec(C); ctx = SimpleNamespace(cfg=C, spec=S)
flat = pl._process_detproc(ctx, Image2D.read(C.extract.trace_flat))
with quiet():
    coeffs = cext.trace_fibres(flat, **cext.trace_params(C.extract))
    bg, desc = ct.background_spec(C.extract, flat.data)
    m = ct.measure(flat.data, coeffs, ncuts=15, plate=float(S.plate_scale), background=bg)
widths = np.round(np.arange(2.0, 12.01, 0.25), 2)
Cg, Eg = ct.width_grid(m, widths)
out = {"widths": widths.tolist(), "C": {}, "E": {}, "sigma_med": r(np.nanmedian(m.sigma), 3),
       "f_core_med": r(np.nanmedian(m.f_core), 4), "pitch_med": r(np.nanmedian(m.pitch), 3), "bg": desc,
       "ncut": int(m.ncut), "flags": {str(k): int((m.flags == k).sum()) for k in (0, 1, 2, 3)} if m.flags is not None else {}}
for q in (10, 50, 90):
    out["C"][str(q)] = [r(v, 5) for v in np.nanpercentile(Cg, q, axis=(0, 1))]
    out["E"][str(q)] = [r(v, 5) for v in np.nanpercentile(Eg, q, axis=(0, 1))]
k = int(np.argmin(np.abs(widths - 6.6)))
out["at6.6"] = dict(C=r(np.nanmedian(Cg[..., k]), 5), E=r(np.nanmedian(Eg[..., k]), 5))
for t in (0.01, 0.02, 0.05):
    W = ct.width_for_target(Cg, widths, t)
    out[f"w_for_{t}"] = dict(med=r(np.nanmedian(W), 3), p10=r(np.nanpercentile(W, 10), 3), p90=r(np.nanpercentile(W, 90), 3))
# aperture-loss fractions from the flat model, at the practice aperture and two others
model = apl.flat_model(m)
nx = flat.data.shape[1]
for w in (4.0, 6.6, 9.0):
    cen, lo, hi = aperture_bounds(coeffs, np.arange(nx), -w, w, clip_neighbours=False)
    frac = apl.flat_fractions(model, coeffs, cen, lo, hi)
    out[f"aploss_{w}"] = dict(med=r(np.nanmedian(frac), 4), p10=r(np.nanpercentile(frac, 10), 4),
                              p90=r(np.nanpercentile(frac, 90), 4))
save("aper", out)
