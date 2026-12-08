"""Sweeps on extracted spectra: flat normalisation and illumination, wavelength
calibration and resampling, flexure. Writes sw_flat.json, sw_wave.json, sw_flex.json."""
import re
import time

import numpy as np
from scipy.ndimage import median_filter

from swc import cfg, spec, quiet, save, r, SCI, RSS, FiberMap
from fibra.core import flatnorm as fln, illum as cil, wavecal as wcl, flexure as cfx

C = cfg("science"); S = spec(C)
t0 = time.time()
fm = FiberMap.from_csv(C.paths.fibermap)
sky = np.asarray(fm.sky_mask(), bool); xs = np.asarray(fm.sky_x, float); tid = np.asarray(fm.trace, int) - 1

# ---------------------------------------------------------------- flat field
raw = RSS.read("out/science/flat_rss.fits")
flat = RSS(flux=raw.flux, var=raw.var, mask=raw.mask, wavelength=raw.wavelength, fibermap=fm, header=raw.header)
nfib, ncol = flat.flux.shape
x = np.arange(ncol)
fo = {"order": {}, "method": {}, "edge": {}, "ref": {}, "illum": {}}
inner = slice(150, ncol - 150)


def resid_metrics(F, fits):
    N = F / fits
    small = N - median_filter(N, size=(1, 31))
    large = median_filter(N, size=(1, 101)) - 1.0
    return dict(p2p=r(np.nanmedian(np.nanstd(small[:, inner], 1)), 5),
                large=r(np.nanmedian(np.sqrt(np.nanmean(large[:, inner] ** 2, 1))), 5),
                edge=r(np.nanmedian(np.abs(np.nanmedian(N[:, 5:60], 1) - 1)), 5))


def fits_for(method, order, edge):
    return np.array([fln.fit_row(flat.flux[i], x, method=method, order=order, edge_cut=edge,
                                 sigma=C.flatnorm.sigma, iters=C.flatnorm.iters) for i in range(nfib)])


for order in (2, 3, 4, 6, 8, 10, 12, 16):
    fo["order"][str(order)] = resid_metrics(flat.flux, fits_for("chebyshev", order, C.flatnorm.edge_cut))
for meth in ("legendre", "polynomial", "cubicspline"):
    fo["method"][meth] = resid_metrics(flat.flux, fits_for(meth, C.flatnorm.order, C.flatnorm.edge_cut))
for edge in (0, 50, 100, 200):
    fo["edge"][str(edge)] = resid_metrics(flat.flux, fits_for("chebyshev", C.flatnorm.order, edge))
print("flat fits %.0f s" % (time.time() - t0))
for ref in ("median", "mean", "max"):
    with quiet():
        m = fln.normalise_flat(flat, method="chebyshev", order=C.flatnorm.order, edge_cut=C.flatnorm.edge_cut,
                               throughput_reference=ref)
    prof = np.nanmedian(m.flux, 1)
    fo["ref"][ref] = dict(ffscale=r(1.0 / np.nanmedian(prof)), lo=r(np.nanmin(prof)), hi=r(np.nanmax(prof)))
for src in ("none", "fibermap"):
    with quiet():
        f2 = cil.apply_illumination(flat, source=src, column=C.illum.csv_column)
        m = fln.normalise_flat(f2, method="chebyshev", order=C.flatnorm.order, edge_cut=C.flatnorm.edge_cut)
    prof = np.nanmedian(m.flux, 1)
    fo["illum"][src] = {k: r(np.median(prof[tid[msk]])) for k, msk in
                        (("skyL", sky & (xs < 0)), ("skyR", sky & (xs > 0)),
                         ("objL", (~sky) & (xs < 0)), ("objR", (~sky) & (xs > 0)))}
fac = np.asarray(fm.extra[C.illum.csv_column], float)
fo["illum"]["factors"] = dict(min=r(np.nanmin(fac)), max=r(np.nanmax(fac)), median=r(np.nanmedian(fac)))
fo["delivered"] = dict(order=C.flatnorm.order, method=C.flatnorm.method, edge_cut=C.flatnorm.edge_cut)
save("flat", fo)

# ---------------------------------------------------------------- wavelength
arc = RSS.read("out/science/arc_rss.fits")
ff = RSS.read(SCI + "_ff.fits")
p = C.wavecal
base = dict(linelist=p.linelist, kind=p.kind, order=p.order, cdelt=p.cdelt, cdsearch=p.cdsearch, min_snr=p.min_snr,
            fwhm=p.fwhm, reidentify_mode=p.reidentify_mode, reidentify_window=p.reidentify_window,
            reidentify_max_shift=p.reidentify_max_shift, reidentify_nlost=p.reidentify_nlost,
            reidentify_trace=p.reidentify_trace, flux_conserve=p.flux_conserve, interp=p.interp,
            output_sampling=p.output_sampling, wmin=p.wmin, wmax=p.wmax, identify_method=p.identify_method,
            ref_ap=int(p.ref_ap), nsinc=p.nsinc)
pat = re.compile(r"RMS median ([0-9.]+) A, max ([0-9.]+) A \| incremental shift ([-0-9.]+)\.\.([-0-9.]+) px \| (\d+) flagged")


def cal(**kw):
    a = dict(base); a.update(kw)
    with quiet() as b:
        out = wcl.calibrate(arc, ff, **a)
    m = pat.search(b.getvalue())
    ref = re.search(r"ref_rms=([0-9.]+)A", "".join(str(h) for h in out.header["HISTORY"]))
    return out, dict(med=r(float(m.group(1))), max=r(float(m.group(2))), flagged=int(m.group(5)),
                     ref=r(float(ref.group(1))) if ref else None)


wv = {"order": {}, "kind": {}, "ident": {}, "reid": {}, "resample": {}}
for order in (1, 2, 3, 4, 5, 6, 7):
    wv["order"][str(order)] = cal(order=order)[1]
for kind, order in (("chebyshev", 3), ("spline3", 3), ("spline3", 5)):
    wv["kind"][f"{kind} {order}"] = cal(kind=kind, order=order)[1]
for meth in ("rascal", "spacing"):
    wv["ident"][meth] = cal(identify_method=meth)[1]
for mode, trace in (("refit", True), ("shift", True), ("refit", False)):
    wv["reid"][f"{mode} {'traced' if trace else 'direct'}"] = cal(reidentify_mode=mode, reidentify_trace=trace)[1]
print("wavecal %.0f s" % (time.time() - t0))
# resampling: line flux and noise of the rectified science
refout = None
for lab, kw in (("flux-conserving", dict(flux_conserve=True)), ("linear", dict(flux_conserve=False, interp="linear")),
                ("spline3", dict(flux_conserve=False, interp="spline3")), ("sinc", dict(flux_conserve=False, interp="sinc"))):
    out, _ = cal(**kw)
    w = out.wave_axis(); F = out.flux
    skyrows = tid[sky]
    band = (w > 6919) & (w < 6927)                     # OH 6923.2
    side = ((w > 6905) & (w < 6911)) | ((w > 6935) & (w < 6941))
    lf = np.nansum(F[np.ix_(skyrows, band)], 1) - band.sum() * np.nanmedian(F[np.ix_(skyrows, side)], 1)
    cont = (w > 6700) & (w < 6820)
    hp = F[:, cont] - median_filter(F[:, cont], size=(1, 15))
    noise = np.nanstd(hp, 1) / np.sqrt(np.nanmedian(out.var[:, cont], 1))
    rec = dict(line=float(np.nanmedian(lf)), noise=r(np.nanmedian(noise[tid[~sky]])),
               dw=r(float(np.median(np.diff(w))), 5), n=int(w.size))
    if refout is None:
        refout = rec["line"]
    rec["line_rel"] = r(rec["line"] / refout); rec["line"] = r(rec["line"], 1)
    wv["resample"][lab] = rec
wv["delivered"] = dict(kind=p.kind, order=p.order, identify=p.identify_method, mode=p.reidentify_mode,
                       cdelt=p.cdelt, wmin=p.wmin, wmax=p.wmax)
save("wave", wv); print("wave %.0f s" % (time.time() - t0))

# ---------------------------------------------------------------- flexure
wc = RSS.read(SCI + "_wcal.fits")
w = wc.wave_axis(); skyspec = np.nanmedian(wc.flux[tid[sky]], 0)
fx = {"search": {}, "lines": {}, "per_line": []}
lines = list(C.flexure.sky_lines)
for s in (1, 2, 3, 4, 6, 8):
    sh, n = cfx.measure_flexure(wc, sky_lines=lines, is_sky=fm.sky_mask(),
                                max_shift=C.flexure.max_shift, search=s)
    fx["search"][str(s)] = dict(shift=r(sh), n=n)
sh, n = cfx.measure_flexure(wc, sky_lines=cfx.DEFAULT_SKY_LINES, is_sky=fm.sky_mask(),
                            max_shift=C.flexure.max_shift, search=C.flexure.search)
fx["lines"]["default list"] = dict(shift=r(sh), n=n)
for ln in lines:
    o = cfx._nearest_peak_wavelength(w, skyspec, ln, C.flexure.search)
    fx["per_line"].append(dict(line=ln, d=r(o - ln) if o is not None else None))
fx["delivered"] = dict(search=C.flexure.search, max_shift=C.flexure.max_shift, use_sky_only=C.flexure.use_sky_only)
save("flex", fx); print("done %.0f s" % (time.time() - t0))
