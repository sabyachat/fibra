"""Sweeps on the 2-D frames: cosmic-ray detection, trace detection and fitting,
extraction width / method / background. Writes data/sw_cosrem.json,
sw_trace.json, sw_extract.json."""
import time
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import median_filter, convolve, binary_dilation

from swc import cfg, spec, quiet, save, r, SCI, Image2D, RSS
from fibra import pipeline as pl
from fibra.core import cosrem as ccr, extract as cext

C = cfg("science"); S = spec(C)
ctx = SimpleNamespace(cfg=C, spec=S)
t0 = time.time()

# ---------------------------------------------------------------- cosmic rays
proc = Image2D.read(SCI + "_proc.fits")
arc = pl._process_detproc(ctx, Image2D.read(C.wavecal.arc_raw))


def lacosmic_stages(data, fw, rn, gain=1.0):
    """fibra.core.cosrem.clean_lacosmic steps 1-4 (fibra 0.2.4), kept so the thresholds
    of step 5 can be swept without recomputing the filters (checked against the
    function at the delivered setting)."""
    bg = median_filter(data, size=(fw, 15))
    res = data - bg
    noise = np.sqrt(ccr.poisson_variance(np.maximum(bg, 1e-5), gain, rn))
    lap = np.maximum(convolve(res, ccr._LAP_KERNEL), 0.0)
    m3 = median_filter(res, size=3)
    fine = np.maximum(m3 - median_filter(m3, size=7), 0.01 * noise)
    return lap / (ccr.LAPLACIAN_NOISE_FACTOR * noise), lap / fine


out = {"grid": {}, "fw": {}, "arc": {}, "grow": {}}
sigs, cons = [3, 4, 5, 6, 8, 10], [1, 2, 3, 5, 8]
for name, img in (("sci", proc.data), ("arc", arc.data)):
    snr, ratio = lacosmic_stages(img, C.cosrem.fiber_width, S.read_noise)
    for s in sigs:
        for c in cons:
            n = int(((snr > s) & (ratio > c)).sum())
            (out["grid"] if name == "sci" else out["arc"])[f"{s}_{c}"] = n
    if name == "sci":
        m = (snr > C.cosrem.sigclip) & (ratio > C.cosrem.contrast)
        for g in (0, 1, 2, 3, 5, 8):
            out["grow"][str(g)] = int((binary_dilation(m, iterations=g) if g else m).sum())
# check against the function at the delivered setting
with quiet() as b:
    cl = ccr.clean_lacosmic(proc, gain=S.gain, read_noise=S.read_noise, sigclip=C.cosrem.sigclip,
                            fiber_width=C.cosrem.fiber_width, contrast=C.cosrem.contrast, grow=C.cosrem.grow)
hist = "".join(str(h) for h in cl.header["HISTORY"])
n_fn = int(hist.split("n_cr=")[-1].split()[0].rstrip(";,"))
assert n_fn == out["grow"][str(C.cosrem.grow)], (n_fn, out["grow"])
for fw in (3, 5, 8, 12, 20):
    snr, ratio = lacosmic_stages(proc.data, fw, S.read_noise)
    out["fw"][str(fw)] = int(((snr > C.cosrem.sigclip) & (ratio > C.cosrem.contrast)).sum())
out["delivered"] = dict(sigclip=C.cosrem.sigclip, contrast=C.cosrem.contrast, fiber_width=C.cosrem.fiber_width,
                        grow=C.cosrem.grow, n_cr=n_fn, npix=int(proc.data.size))
save("cosrem", out); print("cosrem %.0f s" % (time.time() - t0))

# ---------------------------------------------------------------- tracing
flat = pl._process_detproc(ctx, Image2D.read(C.extract.trace_flat))
p = C.extract
tr = {"count": {}, "order": {}}
c0 = flat.data.shape[1] // 2
for nsum in (1, 5, 11, 41):
    prof = cext._summed_column(flat.data, c0, nsum)
    for prom in (0, 30, 100, 300, 1000, 3000, 10000):
        for dist in (0, 13):
            pk = cext.detect_column_peaks(prof, target=0, y_low=p.y_low, y_high=p.y_high,
                                          prominence=prom, distance=dist)
            tr["count"][f"{nsum}_{prom}_{dist}"] = int(pk.size)
rec = []
orig = cext._fit_trace


def spy(x, y, order, **kw):
    c = orig(x, y, order, **kw)
    rec.append(np.asarray(y, float) - np.polyval(c, np.asarray(x, float)))
    return c


cext._fit_trace = spy
for order in (1, 2, 3, 4, 5, 6):
    rec.clear()
    kw = cext.trace_params(p); kw["poly_order"] = order
    with quiet():
        coeffs = cext.trace_fibres(flat, **kw)
    rms = np.array([np.sqrt(np.mean(v ** 2)) for v in rec])
    tr["order"][str(order)] = dict(n=int(len(coeffs)), med=r(np.median(rms)), p90=r(np.percentile(rms, 90)),
                                   max=r(rms.max()))
cext._fit_trace = orig
with quiet():
    coeffs = cext.trace_fibres(flat, **cext.trace_params(p))
cen = np.array([np.polyval(cf, c0) for cf in coeffs])
tr["pitch"] = r(np.median(np.diff(np.sort(cen))), 3)
tr["delivered"] = dict(nsum=p.nsum, prominence=p.peak_prominence, distance=p.peak_distance, order=p.trace_order)
save("trace", tr); print("trace %.0f s" % (time.time() - t0))

# ---------------------------------------------------------------- extraction
sci = Image2D.read(SCI + "_cr.fits")
ex = {"width": {}, "method": {}, "bg": {}, "clip": {}}
ny, nx = sci.data.shape
cols = slice(300, nx - 300)


def stats(rss):
    f = rss.flux[:, cols]; v = rss.var[:, cols]
    return np.nanmedian(f, 1), np.nanmedian(f / np.sqrt(np.clip(v, 1e-30, None)), 1)


ref_f = ref_sn = None
for w in (6.6, 2, 3, 4, 5, 8, 10, 13):
    with quiet():
        rs = cext.extract_boxcar(sci, coeffs, lower=-w, upper=w, clip_neighbours=False)
        rf = cext.extract_boxcar(flat, coeffs, lower=-w, upper=w, clip_neighbours=False)
    f, sn = stats(rs); ff, _ = stats(rf)
    if ref_f is None:
        ref_f, ref_sn, ref_ff = f, sn, ff
    ex["width"][str(w)] = dict(flux=r(np.nanmedian(f / ref_f)), sn=r(np.nanmedian(sn / ref_sn)),
                               flat=r(np.nanmedian(ff / ref_ff)))
with quiet():
    rclip = cext.extract_boxcar(sci, coeffs, lower=-6.6, upper=6.6, clip_neighbours=True)
f, sn = stats(rclip)
ex["clip"] = dict(flux=r(np.nanmedian(f / ref_f)), sn=r(np.nanmedian(sn / ref_sn)))
for bgs in ("-12:-9,9:12", "-10:-8,8:10"):
    with quiet():
        rb = cext.extract_boxcar(sci, coeffs, lower=-6.6, upper=6.6, clip_neighbours=False, background="fit",
                                 b_sample=bgs, b_order=1)
        rfb = cext.extract_boxcar(flat, coeffs, lower=-6.6, upper=6.6, clip_neighbours=False, background="fit",
                                  b_sample=bgs, b_order=1)
    f, sn = stats(rb); ff, _ = stats(rfb)
    ex["bg"][bgs] = dict(flux=r(np.nanmedian(f / ref_f)), sn=r(np.nanmedian(sn / ref_sn)),
                         flat=r(np.nanmedian(ff / ref_ff)))
print("boxcar %.0f s" % (time.time() - t0))
for meth, kw in (("optimal 3.0", dict(method="optimal", fwhm=3.0)), ("optimal 8.2", dict(method="optimal", fwhm=8.2)),
                 ("optimal 12", dict(method="optimal", fwhm=12.0)), ("joint 8.2", dict(method="joint", fwhm=8.2))):
    with quiet():
        ro = cext.extract_fibres(sci, coeffs, lower=-6.6, upper=6.6, clip_neighbours=False,
                                 gain=S.gain, read_noise=S.read_noise, **kw)
    f, sn = stats(ro)
    ex["method"][meth] = dict(flux=r(np.nanmedian(f / ref_f)), sn=r(np.nanmedian(sn / ref_sn)))
    print(meth, ex["method"][meth], "%.0f s" % (time.time() - t0))
save("extract", ex)
