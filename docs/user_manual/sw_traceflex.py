"""Trace offset of the practice galaxy frame from its flat by an independent
estimate: the cross-correlation of cross-dispersion cuts of the frame
(continuum, median of 41 columns) with the same cuts of the flat, at columns
spread along the dispersion. Writes sw_traceflex.json."""
import numpy as np
from astropy.io import fits
from swc import cfg, save, r, SCI, Image2D


def xcorr_shift(a, b, lo=300, hi=3900, rng=4.0, step=0.1):
    """Shift s (rows) that best matches a(y) to b(y - s), by a parabola through the peak."""
    a = np.nan_to_num(a[lo:hi] - np.nanmedian(a[lo:hi]))
    b = np.nan_to_num(b[lo:hi] - np.nanmedian(b[lo:hi]))
    x = np.arange(a.size, dtype=float)
    sh = np.arange(-rng, rng + step / 2, step)
    c = np.array([np.dot(a, np.interp(x - s, x, b)) / np.sqrt(np.dot(b, b)) for s in sh])
    k = int(np.argmax(c))
    if 0 < k < sh.size - 1:
        c0, c1, c2 = c[k - 1:k + 2]
        return float(sh[k] + 0.5 * (c0 - c2) / (c0 - 2 * c1 + c2) * step)
    return float(sh[k])


C = cfg("science")
sci = Image2D.read(SCI + "_cr.fits").data
flat = fits.getdata(C.extract.trace_flat).astype(float)
cols = list(range(300, sci.shape[1] - 250, 150))
sh = [xcorr_shift(np.nanmedian(sci[:, c - 20:c + 21], axis=1), np.nanmedian(flat[:, c - 20:c + 21], axis=1)) for c in cols]
# the arc, exposed between the galaxy and the flat: its lines (continuum removed) against the flat
from fibra.core import tracereg as tr
arc = fits.getdata(C.wavecal.arc_raw).astype(float)
la = tr.line_image(arc, None)
bright = np.argsort(np.nansum(np.clip(la, 0, None), axis=0))[::-1]
pick = []
for c in bright:
    if 60 < c < arc.shape[1] - 60 and all(abs(c - p) > 20 for p in pick):
        pick.append(int(c))
    if len(pick) == 5:
        break
ash = [xcorr_shift(np.nanmean(la[:, c - 1:c + 2], axis=1), np.nanmedian(flat[:, c - 5:c + 6], axis=1)) for c in pick]
# the difference from the sky-line measurement, and its consequence from the flat model (boxcar curves)
import json, os
from swc import FIBRA_PRACTICE_MANUAL
TF = json.load(open(os.path.join(FIBRA_PRACTICE_MANUAL, "data", "expected.json")))["traceflex"]
diff = float(np.median(sh)) - TF["science"]["trregoff"]
g = np.array(TF["curves"]["offsets"]); eff = np.abs(np.array(TF["curves"]["boxcar"]["effect"]))
# the rotation recorded by the trace-flexure stage (rows per 1000 columns)
rot = {}
for tag, stem in (("sci", SCI), ("std", "out/standard/mbxgpP202604250165")):
    h = fits.getheader(stem + "_tflex.fits", 0)
    rot.update({f"rot_{tag}": r(1e3 * h["TRREGROT"], 4), f"roterr_{tag}": r(1e3 * h["TRREGRER"], 4),
                f"rotsig_{tag}": r(abs(h["TRREGROT"]) / h["TRREGRER"], 2),
                f"rotend_{tag}": r(abs(h["TRREGROT"]) * max(h["TRREGRX0"], sci.shape[1] - 1 - h["TRREGRX0"]), 3),
                f"rotdxs_{tag}": r(h["TRREGDXS"], 3), f"rotsg_{tag}": bool(h["TRREGRSG"])})
save("traceflex", dict(**rot, diff=r(diff, 3), diff_sigma=r(abs(diff) / TF["science"]["trregerr"], 2),
                       diff_effect=r(float(np.interp(abs(diff), g, eff)), 5), arc_columns=pick, arc_shift=r(float(np.median(ash)), 3), columns=cols, ncols=len(cols), xcorr=[r(v, 3) for v in sh], xcorr_median=r(float(np.median(sh)), 3),
                       xcorr_spread=r(float(np.std(sh)), 3)))
print("xcorr median", np.median(sh), "spread", np.std(sh))
