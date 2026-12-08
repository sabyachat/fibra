"""Refined sweeps: (1) standard-star extraction with a robust per-pixel noise,
(2) wavelength calibration with per-fiber line counts and refit fractions,
(3) point-source reconstruction averaged over source positions.
Overwrites the 'std' and 'cube' psf parts and adds sw_wave2.json."""
import json
import os

import numpy as np
from scipy.ndimage import median_filter

from swc import cfg, spec, quiet, save, r, SCI, STD, RSS, DATA
from fibra.core import stdcor as cstd, wavecal as wcl, cube as ccube

C = cfg("science"); CS = cfg("standard"); S = spec(C)

# ---------------------------------------------------------------- (1) standard
srss = RSS.read(STD + "_ss.fits"); w = srss.wave_axis(); band = (w > 6600) & (w < 6850)


def robust(f):
    hp = f - median_filter(f, 9)
    return float(np.nanmedian(f[band])), float(1.4826 * np.nanmedian(np.abs(hp[band] - np.nanmedian(hp[band]))))


def std(**kw):
    a = dict(n_bins=CS.stdcor.n_bins, fix_fwhm=CS.stdcor.fix_fwhm, flux_estimator=CS.stdcor.flux_estimator,
             alpha_multiple=CS.stdcor.alpha_multiple, moffat_beta=getattr(CS.stdcor, "moffat_beta", 2.0))
    a.update(kw)
    with quiet():
        sp, d = cstd.extract_standard(srss, fibermap=srss.fibermap, return_diagnostics=True, **a)
    m, s = robust(sp.flux)
    return m, dict(fwhm=r(sp.header["PSFFWHM"], 3), nstar=int(d["star"].size), radius=r(d["clip_radius"], 3),
                   noise=r(s / m, 4), apcor=r(sp.header.get("APCORMED", np.nan), 3))


st = {"alpha": {}, "est": {}, "fix": {}, "bins": {}, "beta": {}, "sum": {}}
ref, info = std()
st["delivered"] = dict(alpha_multiple=CS.stdcor.alpha_multiple, fix_fwhm=CS.stdcor.fix_fwhm,
                       estimator=CS.stdcor.flux_estimator, n_bins=CS.stdcor.n_bins, **info)
for am in (1.5, 3.0, 5.0, 8.2, 12.0, 16.0):
    v, i = std(alpha_multiple=am); st["alpha"][str(am)] = dict(rel=r(v / ref), **i)
for est in ("aperture", "model"):
    v, i = std(flux_estimator=est); st["est"][est] = dict(rel=r(v / ref), **i)
for fx in (True, False):
    v, i = std(fix_fwhm=fx); st["fix"][str(fx)] = dict(rel=r(v / ref), **i)
for nb in (10, 31, 60):
    v, i = std(n_bins=nb); st["bins"][str(nb)] = dict(rel=r(v / ref), **i)
for be in (2.0, 2.5, 3.5):
    v, i = std(moffat_beta=be); st["beta"][str(be)] = dict(rel=r(v / ref), **i)
with quiet():
    sp, d = cstd.extract_standard(srss, fibermap=srss.fibermap, return_diagnostics=True, n_bins=CS.stdcor.n_bins,
                                  alpha_multiple=CS.stdcor.alpha_multiple)
cx, cy = np.median(d["cx"]), np.median(d["cy"]); rr = np.hypot(d["x_map"] - cx, d["y_map"] - cy)
for R in (1.0, 2.0, 3.0):
    sel = np.isfinite(d["x_map"]) & (rr <= R * d["pitch"])
    m, s = robust(np.nansum(srss.flux[sel], 0))
    st["sum"][str(R)] = dict(n=int(sel.sum()), rel=r(m / ref), noise=r(s / m, 4),
                             prop=r(float(np.sqrt(np.nanmedian(np.nansum(srss.var[sel], 0)[band]))) / m, 4))
st["pitch"] = r(d["pitch"], 3); st["alpha_arcsec"] = r(float(np.median(d["alpha"])), 3)
save("std", st)

# ---------------------------------------------------------------- (2) wavelength
arc = RSS.read("out/science/arc_rss.fits").flux
p = C.wavecal
waves, intens = wcl.read_linelist_weighted(p.linelist)
nfib, npix = arc.shape
ref_ap = int(p.ref_ap)


def ident(method, kind, order):
    with quiet():
        if method == "rascal":
            return wcl.rascal_identify(arc[ref_ap], waves, cdelt=p.cdelt, cdsearch=p.cdsearch, intens=intens,
                                       wmin=p.wmin or None, wmax=p.wmax or None, kind=kind, degree=order,
                                       min_snr=p.min_snr, verbose=False)
        return wcl.autoidentify(arc[ref_ap], waves, cdelt=p.cdelt, cdsearch=p.cdsearch, kind=kind, order=order,
                                fwhm=p.fwhm, min_snr=p.min_snr, intens=intens, wmin=p.wmin or None,
                                wmax=p.wmax or None, verbose=False)


def run(method="rascal", kind="legendre", order=3, mode="refit", trace=True):
    try:
        sol, (mp, mw) = ident(method, kind, order)
    except Exception as e:
        return dict(err=str(e)[:80])
    with quiet():
        sols, qa = wcl.reidentify(arc, ref_ap, sol, mp, mw, kind=kind, order=order, mode=mode,
                                  window=p.reidentify_window, max_shift=p.reidentify_max_shift, trace=trace,
                                  nlost=None if p.reidentify_nlost < 0 else p.reidentify_nlost, verbose=True,
                                  min_snr=p.min_snr)
    nl = np.array([q["nlines"] for q in qa]); rms = np.array([q["rms_A"] for q in qa])
    refit = np.array([s.nused > 0 and abs(s.rms) > 0 for s in sols.values()])
    dof = nl - (order + 1)
    good = (rms > 0) & (dof > 0)
    return dict(ref_lines=int(mp.size), ref_rms=r(sol.rms), lines_med=int(np.median(nl)), lines_min=int(nl.min()),
                rms_med=r(np.median(rms[good])) if good.any() else None, n_fit=int(good.sum()),
                n_exact=int(((rms == 0) | (dof <= 0)).sum()), flagged=int(sum(q["flag"] == "high-loss" for q in qa)),
                rms_dof=r(np.median(rms[good] * np.sqrt(nl[good] / np.maximum(dof[good], 1)))) if good.any() else None)


wv = {"order": {}, "kind": {}, "ident": {}, "reid": {}}
for order in (1, 2, 3, 4, 5, 6, 7):
    wv["order"][str(order)] = run(order=order); print("order", order, wv["order"][str(order)])
for kind, order in (("chebyshev", 3), ("spline3", 2), ("spline3", 3)):
    wv["kind"][f"{kind} {order}"] = run(kind=kind, order=order); print(kind, order, wv["kind"][f"{kind} {order}"])
for meth in ("rascal", "spacing"):
    wv["ident"][meth] = run(method=meth); print(meth, wv["ident"][meth])
for mode, trace in (("refit", True), ("shift", True), ("refit", False)):
    k = f"{mode} {'traced' if trace else 'direct'}"; wv["reid"][k] = run(mode=mode, trace=trace); print(k, wv["reid"][k])
save("wave2", wv)

# ---------------------------------------------------------------- (3) point source
tel = RSS.read(SCI + "_tell.fits"); pc = C.cube
xs, ys = ccube.rss_aligned_xy(tel.fibermap, tel.flux.shape[0])
skym = ccube.aligned_sky_mask(tel.fibermap, tel.flux.shape[0])
ox, oy = xs[~skym], ys[~skym]
dm = np.hypot(ox[:, None] - ox[None, :], oy[:, None] - oy[None, :]); np.fill_diagonal(dm, np.inf)
pitch = float(np.median(dm.min(1)))
k0 = int(np.argmin(np.hypot(ox - np.median(ox), oy - np.median(oy)))); cx0, cy0 = ox[k0], oy[k0]
POS = [(a * pitch, b * pitch) for a in (0.0, 0.25, 0.5) for b in (0.0, 0.29, 0.58)]


def point_source(fwhm, dx, dy, core=pc.core_diameter_arcsec):
    s2 = (fwhm / 2.3548) ** 2 + (core / 2) ** 2 / 4
    area = np.pi * (core / 2) ** 2
    f = area * np.exp(-0.5 * ((xs - cx0 - dx) ** 2 + (ys - cy0 - dy) ** 2) / s2) / (2 * np.pi * s2)
    f[skym] = 0.0
    return f


def fwhm_of(img, scale):
    yy, xx = np.indices(img.shape); im = np.clip(img, 0, None); t = im.sum()
    mx, my = (im * xx).sum() / t, (im * yy).sum() / t
    return 2.3548 * np.sqrt(0.5 * ((im * (xx - mx) ** 2).sum() + (im * (yy - my) ** 2).sum()) / t) * scale


def cube_img(fl, **kw):
    a = dict(out_arcsec_per_pixel=pc.out_arcsec_per_pixel, core_diameter_arcsec=pc.core_diameter_arcsec,
             method=pc.method, gaussian_sigma_arcsec=pc.gaussian_sigma_arcsec, rlim_arcsec=pc.rlim_arcsec)
    a.update(kw)
    F = np.repeat(fl[:, None], 3, 1)
    rr_ = RSS(flux=F, var=np.ones_like(F), wavelength=np.linspace(7000, 7002, 3), fibermap=tel.fibermap,
              header=tel.header.copy())
    with quiet():
        cb = ccube.rss_to_cube(rr_, tel.fibermap, plate_scale=S.plate_scale, **a)
    return cb.flux[1], a["out_arcsec_per_pixel"]


def psf(seeing, **kw):
    fw, tot = [], []
    for dx, dy in POS:
        im, sc = cube_img(point_source(seeing, dx, dy), **kw)
        fw.append(fwhm_of(im, sc)); tot.append(im.sum())
    return dict(fwhm=r(np.mean(fw), 3), fwhm_min=r(np.min(fw), 3), fwhm_max=r(np.max(fw), 3),
                total=r(np.mean(tot), 3), total_min=r(np.min(tot), 3), total_max=r(np.max(tot), 3))


cu = json.load(open(os.path.join(DATA, "sw_cube.json")))
cu["sigma"], cu["scale"], cu["rlim"], cu["method"] = {}, {}, {}, {}
for seeing in (0.8, 1.2, 1.8):
    for s_ in (0.4, 0.5, 0.7, 1.0, 1.2):
        cu["sigma"][f"{seeing}_{s_}"] = psf(seeing, gaussian_sigma_arcsec=s_)
for sc_ in (0.25, 0.5, 0.75, 1.0):
    cu["scale"][str(sc_)] = psf(1.2, out_arcsec_per_pixel=sc_)
for rl in (1.0, 1.6, 2.1, 3.0):
    cu["rlim"][str(rl)] = psf(1.2, rlim_arcsec=rl)
for meth in ("gaussian", "drizzle"):
    cu["method"][meth] = psf(1.2, method=meth)
cu["pitch"] = r(pitch, 3)
cu["fill"] = r(np.pi * (pc.core_diameter_arcsec / 2) ** 2 / (pitch ** 2 * np.sqrt(3) / 2), 3)
save("cube", cu)
