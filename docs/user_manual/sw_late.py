"""Sweeps of the later stages: sky-subtraction thresholds, standard-star extraction,
sensitivity fit, telluric transmission, cube reconstruction. Writes sw_sky.json,
sw_std.json, sw_sens.json, sw_tell.json, sw_cube.json."""
import contextlib
import io
import time

import numpy as np
from scipy.ndimage import median_filter

from swc import cfg, spec, quiet, save, r, SCI, STD, RSS, Spectrum, FiberMap
from fibra.core import skysub as csky, stdcor as cstd, fluxcal as cfl, telluric as ctel, cube as ccube
from fibra.cli import _read_std

t0 = time.time()
C = cfg("science"); S = spec(C)

# ---------------------------------------------------------------- sky extras
rss = RSS.read(SCI + "_flex.fits"); fm = rss.fibermap; p = C.skysub
w = rss.wave_axis(); sky = np.asarray(fm.is_sky, bool)
skymed = np.nanmedian(rss.flux[sky], 0); dev = skymed - median_filter(skymed, 51)
mad = 1.4826 * np.nanmedian(np.abs(dev - np.nanmedian(dev)))
line = (dev > 5 * mad) & ((w < 6890) | (w > 6950)); cont = (np.abs(dev) < mad) & ((w < 6890) | (w > 6950))
sig = np.sqrt(np.clip(rss.var, 1e-30, None))


def run_sky(**kw):
    a = dict(zoning=p.zoning, num_zones=p.num_zones, continuum_order=p.continuum_order,
             continuum_type=p.continuum_type, continuum_sigma=p.continuum_sigma, skyline_order=p.skyline_order,
             skyline_use_all=p.skyline_use_all, master_iterations=p.master_iterations, master_sigma=p.master_sigma,
             min_sky_per_zone=p.min_sky_per_zone, split_nt_sign=p.split_nt_sign, subtract_model=p.subtract_model,
             line_high_sigma=p.line_high_sigma, line_low_sigma=p.line_low_sigma, line_clip_iter=p.line_clip_iter,
             ivar_weight=p.ivar_weight, continuum_iters=p.continuum_iters,
             subtract_sky_continuum=p.subtract_sky_continuum, line_threshold=p.line_threshold,
             line_grow=p.line_grow, nt_per_arcsec=(p.nt_per_arcsec or None), use_sky_fibers=p.use_sky_fibers,
             n_sky_groups=p.n_sky_groups, wave_mask=csky.parse_wave_mask(p.mask))
    a.update(kw)
    with quiet() as b:
        out = csky.subtract_sky(rss, fibermap=fm, spectrograph=S, **a)
    log = b.getvalue()
    import re
    aud = [(float(x), float(y)) for x, y in re.findall(r"continuum residual ([0-9.]+)x photon, sky-line residual ([0-9.]+)x", log)]
    ncols = [int(v) for v in re.findall(r"\((\d+) line cols", log)]
    fo = out.flux[~sky]; loc = median_filter(np.nan_to_num(fo), size=(1, 41))
    zl = (fo - loc) / sig[~sky]
    return dict(obj_line=r(np.nanmedian(np.sqrt(np.nanmean(zl[:, line] ** 2, 1))), 3),
                obj_cont=r(np.nanmedian(np.sqrt(np.nanmean(zl[:, cont] ** 2, 1))), 3),
                sky_cont=r(np.mean([x for x, y in aud]), 3) if aud else None,
                sky_line=r(np.mean([y for x, y in aud]), 3) if aud else None,
                line_cols=int(np.max(ncols)) if ncols else 0)


sk = {"threshold": {}, "cont_order": {}, "subtract_model": {}, "ivar": {}, "delivered": {}}
sk["delivered"] = dict(num_zones=p.num_zones, skyline_order=p.skyline_order, continuum_order=p.continuum_order,
                       line_threshold=p.line_threshold, line_grow=p.line_grow, skyline_use_all=p.skyline_use_all,
                       min_sky_per_zone=p.min_sky_per_zone, split_nt_sign=p.split_nt_sign,
                       subtract_model=p.subtract_model, zoning=p.zoning)
for th in (1.5, 2.5, 4.0, 6.0, 10.0):
    sk["threshold"][str(th)] = run_sky(num_zones=1, line_threshold=th)
for co in (1, 3, 5, 7):
    sk["cont_order"][str(co)] = run_sky(num_zones=1, continuum_order=co)
sk["subtract_model"]["false"] = run_sky(num_zones=1, subtract_model=False)
sk["subtract_model"]["true"] = run_sky(num_zones=1, subtract_model=True)
sk["ivar"]["false"] = run_sky(num_zones=1, ivar_weight=False)
save("sky", sk); print("sky %.0f s" % (time.time() - t0))

# ---------------------------------------------------------------- standard star
CS = cfg("standard")
srss = RSS.read(STD + "_ss.fits")
st = {"alpha": {}, "est": {}, "fix": {}, "bins": {}, "beta": {}}
sw_ = srss.wave_axis(); band = (sw_ > 6650) & (sw_ < 6800)


def std(**kw):
    a = dict(n_bins=CS.stdcor.n_bins, fix_fwhm=CS.stdcor.fix_fwhm, flux_estimator=CS.stdcor.flux_estimator,
             alpha_multiple=CS.stdcor.alpha_multiple, moffat_beta=getattr(CS.stdcor, "moffat_beta", 2.0))
    a.update(kw)
    with quiet():
        sp, d = cstd.extract_standard(srss, fibermap=srss.fibermap, return_diagnostics=True, **a)
    return float(np.nanmedian(sp.flux[band])), dict(fwhm=r(sp.header["PSFFWHM"], 3), nstar=int(d["star"].size),
                                                     radius=r(d["clip_radius"], 3),
                                                     scatter=r(np.nanstd(np.diff(sp.flux[band])) / np.nanmedian(sp.flux[band]) / np.sqrt(2), 5))


ref, info = std()
st["delivered"] = dict(alpha_multiple=CS.stdcor.alpha_multiple, fix_fwhm=CS.stdcor.fix_fwhm,
                       estimator=CS.stdcor.flux_estimator, n_bins=CS.stdcor.n_bins, **info)
for am in (1.5, 3.0, 5.0, 8.2, 12.0, 16.0):
    v, i = std(alpha_multiple=am); st["alpha"][str(am)] = dict(rel=r(v / ref), **i)
for est in ("aperture", "model"):
    v, i = std(flux_estimator=est); st["est"][est] = dict(rel=r(v / ref), **i)
for fx in (True, False):
    v, i = std(fix_fwhm=fx); st["fix"][str(fx)] = dict(rel=r(v / ref), **i)
for nb in (10, 30, 60):
    v, i = std(n_bins=nb); st["bins"][str(nb)] = dict(rel=r(v / ref), **i)
for be in (2.0, 2.5, 3.5):
    v, i = std(moffat_beta=be); st["beta"][str(be)] = dict(rel=r(v / ref), **i)
save("std", st); print("std %.0f s" % (time.time() - t0))

# ---------------------------------------------------------------- sensitivity
P = C.fluxcal
sp1 = Spectrum(**_read_std(P.standard))
with quiet():
    sw, ls, wave, info = cfl.raw_sens_points(sp1, catalog=P.catalog, extinction=P.extinction,
                                             telescope_diameter_m=P.telescope_diameter_m, band_width=P.band_width,
                                             catalog_scale=P.catalog_scale, catalog_units=P.catalog_units,
                                             sample_step=P.sample_step, sample_exclude=P.sample_exclude)
se = {"fit": {}, "band": {}, "points": dict(w=[r(v, 2) for v in sw], ls=[r(v, 5) for v in ls])}
for fn in ("legendre", "chebyshev", "spline3"):
    for order in (2, 3, 4, 6, 8, 12, 16):
        try:
            env, rej = cfl.sensfunc_fit(sw, ls, function=fn, order=order, low_reject=P.low_reject,
                                        high_reject=P.high_reject, niter=P.niter)
        except Exception as e:
            se["fit"][f"{fn} {order}"] = dict(err=str(e)[:60]); continue
        res = (ls - env)[~rej]
        se["fit"][f"{fn} {order}"] = dict(rms_mag=r(2.5 * np.std(res), 4), nrej=int(rej.sum()), n=int(rej.size),
                                          env=[r(v, 5) for v in env])
for bw in (10.0, 20.0, 30.0, 50.0):
    with quiet():
        a, b, _, _ = cfl.raw_sens_points(sp1, catalog=P.catalog, extinction=P.extinction,
                                         telescope_diameter_m=P.telescope_diameter_m, band_width=bw,
                                         catalog_scale=P.catalog_scale, catalog_units=P.catalog_units)
    env, rej = cfl.sensfunc_fit(a, b, function=P.function, order=P.order, low_reject=P.low_reject,
                                high_reject=P.high_reject, niter=P.niter)
    se["band"][str(bw)] = dict(n=int(a.size), rms_mag=r(2.5 * np.std((b - env)[~rej]), 4), nrej=int(rej.sum()))
se["delivered"] = dict(function=P.function, order=P.order, band_width=P.band_width, low=P.low_reject,
                       high=P.high_reject, airmass=r(info["airmass"]), exptime=r(info["exptime"]))
save("sens", se)

# ---------------------------------------------------------------- telluric
T = C.telluric
card = str(sp1.header.get("SKYLINES", "") or "")
rng = csky.parse_wave_mask(card) if card.strip() else None
tl = {"order": {}, "bridge": {}, "floor": {}}
bands = [tuple(b) for b in T.bands] if getattr(T, "bands", None) else list(ctel.DEFAULT_BANDS)
B = (6860, 6960); H = (7160, 7340)


def tstat(tw, tt):
    def m(lo, hi):
        s = (tw >= lo) & (tw <= hi)
        return r(np.median(tt[s]), 4), r(np.min(tt[s]), 4)
    return dict(B=m(*B), H2O=m(*H))


for fo_ in (2, 3, 5, 8, 12):
    tw, tt = ctel.build_telluric_from_standard(sp1, bands=bands, fit_order=fo_, floor=T.floor, sky_ranges=rng)
    tl["order"][str(fo_)] = tstat(tw, tt)
for br in (True, False):
    tw, tt = ctel.build_telluric_from_standard(sp1, bands=bands, fit_order=T.fit_order, floor=T.floor,
                                               sky_ranges=rng if br else None)
    tl["bridge"][str(br)] = tstat(tw, tt)
    tl["bridge"][str(br)]["curve"] = [[r(a, 2), r(b, 4)] for a, b in zip(tw[(tw > 6840) & (tw < 7360)],
                                                                          tt[(tw > 6840) & (tw < 7360)])]
tl["delivered"] = dict(fit_order=T.fit_order, floor=T.floor, sky_bridge=T.sky_bridge, n_ranges=len(rng or []),
                       bands=[list(b) for b in bands])
save("tell", tl); print("tell %.0f s" % (time.time() - t0))

# ---------------------------------------------------------------- cube
tel = RSS.read(SCI + "_tell.fits")
pc = C.cube
xs, ys = ccube.rss_aligned_xy(tel.fibermap, tel.flux.shape[0])
skym = ccube.aligned_sky_mask(tel.fibermap, tel.flux.shape[0])
ox, oy = xs[~skym], ys[~skym]
d = np.hypot(ox[:, None] - ox[None, :], oy[:, None] - oy[None, :]); np.fill_diagonal(d, np.inf)
pitch = float(np.median(d.min(1)))
cx0, cy0 = float(np.median(ox)), float(np.median(oy))


def point_source(fwhm, dx=0.0, dy=0.0, core=pc.core_diameter_arcsec):
    """Synthetic point source: each fiber records the flux of a Gaussian PSF over its
    core, approximated as a Gaussian of variance sigma_psf^2 + R^2/4 per axis."""
    s2 = (fwhm / 2.3548) ** 2 + (core / 2) ** 2 / 4
    area = np.pi * (core / 2) ** 2
    f = area * np.exp(-0.5 * ((xs - cx0 - dx) ** 2 + (ys - cy0 - dy) ** 2) / s2) / (2 * np.pi * s2)
    f[skym] = 0.0
    return f


def image_fwhm(img, scale):
    yy, xx = np.indices(img.shape)
    im = np.clip(img, 0, None); t = im.sum()
    mx, my = (im * xx).sum() / t, (im * yy).sum() / t
    vx = (im * (xx - mx) ** 2).sum() / t; vy = (im * (yy - my) ** 2).sum() / t
    return 2.3548 * np.sqrt(0.5 * (vx + vy)) * scale


def cube_of(fl, nch=3, **kw):
    a = dict(out_arcsec_per_pixel=pc.out_arcsec_per_pixel, core_diameter_arcsec=pc.core_diameter_arcsec,
             method=pc.method, gaussian_sigma_arcsec=pc.gaussian_sigma_arcsec, rlim_arcsec=pc.rlim_arcsec)
    a.update(kw)
    F = np.repeat(fl[:, None], nch, 1)
    rr = RSS(flux=F, var=np.ones_like(F), wavelength=np.linspace(7000, 7002, nch), fibermap=tel.fibermap,
             header=tel.header.copy())
    with quiet():
        cb = ccube.rss_to_cube(rr, tel.fibermap, plate_scale=S.plate_scale, **a)
    return cb.flux[1], a["out_arcsec_per_pixel"]


cu = {"sigma": {}, "scale": {}, "rlim": {}, "method": {}, "covar": {}, "pitch": r(pitch, 3), "dar": {}}
for seeing in (0.8, 1.5):
    for s_ in (0.4, 0.5, 0.7, 1.0, 1.2):
        out_ = []
        for dx, dy in ((0, 0), (pitch / 2, 0), (pitch / 4, pitch / 3)):
            im, sc = cube_of(point_source(seeing, dx, dy), gaussian_sigma_arcsec=s_)
            out_.append((image_fwhm(im, sc), im.sum() * sc ** 2 / 1.0))
        cu["sigma"][f"{seeing}_{s_}"] = dict(fwhm=r(np.mean([o[0] for o in out_]), 3),
                                             fwhm_spread=r(np.ptp([o[0] for o in out_]), 3),
                                             total=r(np.mean([o[1] for o in out_]), 4))
for sc_ in (0.25, 0.5, 0.75, 1.0):
    im, sc = cube_of(point_source(1.0), out_arcsec_per_pixel=sc_)
    cu["scale"][str(sc_)] = dict(fwhm=r(image_fwhm(im, sc), 3), total=r(im.sum(), 4), shape=list(im.shape))
for rl in (1.0, 1.6, 2.1, 3.0):
    im, sc = cube_of(point_source(1.0), rlim_arcsec=rl)
    cu["rlim"][str(rl)] = dict(fwhm=r(image_fwhm(im, sc), 3), total=r(im.sum(), 4))
for meth in ("gaussian", "drizzle"):
    im, sc = cube_of(point_source(1.0), method=meth)
    cu["method"][meth] = dict(fwhm=r(image_fwhm(im, sc), 3), total=r(im.sum(), 4))
print("cube psf %.0f s" % (time.time() - t0))
k = np.argmin(np.abs(tel.wave_axis() - 6750.0)); sl = slice(k, k + 4)
sub = RSS(flux=tel.flux[:, sl], var=tel.var[:, sl], wavelength=tel.wave_axis()[sl], fibermap=tel.fibermap,
          header=tel.header.copy())
for s_ in (0.5, 0.7, 1.0, 1.2):
    with quiet():
        cb = ccube.rss_to_cube(sub, tel.fibermap, plate_scale=S.plate_scale, covariance=True,
                               out_arcsec_per_pixel=pc.out_arcsec_per_pixel,
                               core_diameter_arcsec=pc.core_diameter_arcsec, method="gaussian",
                               gaussian_sigma_arcsec=s_, rlim_arcsec=pc.rlim_arcsec)
    cu["covar"][str(s_)] = r(cb.header["COVARMED"], 3)
air = float(tel.header.get("AIRMASS", 1.0)); wv = tel.wave_axis()
dx, dy = ccube.compute_dar_offsets(wv, air, parallactic_angle=pc.parallactic_angle)
cu["dar"] = dict(airmass=r(air), total_shift=r(float(np.hypot(dx[0] - dx[-1], dy[0] - dy[-1])), 4))
for air_ in (1.1, 1.24, 1.5, 2.0):
    a_, b_ = ccube.compute_dar_offsets(np.array([4000.0, 5000.0, 6580.0, 7510.0, 9000.0]), air_)
    cu["dar"][str(air_)] = dict(blue=r(float(np.hypot(a_[0] - a_[3], b_[0] - b_[3])), 3),
                                practice=r(float(np.hypot(a_[2] - a_[3], b_[2] - b_[3])), 3))
cu["delivered"] = dict(scale=pc.out_arcsec_per_pixel, sigma=pc.gaussian_sigma_arcsec, rlim=pc.rlim_arcsec,
                       core=pc.core_diameter_arcsec, method=pc.method)
save("cube", cu); print("done %.0f s" % (time.time() - t0))
