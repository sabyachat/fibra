"""
fibra.core.stdcor
--------------------
Standard-star extraction by 2D Moffat-over-fibers PSF fitting, ported from
``std_corr_moffat.py``.  The star is sampled by the fiber field; in wavelength
bins a 2D Moffat (power index q=2) is fit for centroid + width, the tracks are
splined across wavelength (capturing ADR and seeing), and per channel the
amplitude is fit with centre/width fixed and integrated analytically
(F = pi * A * alpha^2 / fiber_area) to a 1-D spectrum.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.optimize import curve_fit
from scipy.spatial.distance import pdist, squareform
from scipy.interpolate import UnivariateSpline

from ..containers import RSS, Spectrum, FiberMap

MOFFAT_FWHM = 2.0 * np.sqrt(np.sqrt(2.0) - 1.0)   # alpha -> FWHM at beta=2 (back-compat)


def _moffat_fwhm_factor(beta):
    """alpha -> FWHM multiplier for a Moffat of power index ``beta``."""
    return 2.0 * np.sqrt(2.0 ** (1.0 / float(beta)) - 1.0)

# Bootstrap aperture (in median fiber pitches) for the white-light PSF fit only --
# generous so the fit has plenty of fibers; the FINAL fiber set is alpha-based.
_INIT_PITCH_FACTOR = 5.0

# Minimum fibers the final set must hold for a stable per-column amplitude fit. If
# alpha_multiple*alpha catches fewer (an undersampled PSF, alpha < pitch), the radius
# grows to the Nth-nearest fiber -- a monotonic floor, not a jump to the bootstrap.
_MIN_STAR_FIBERS = 12


def _moffat2d(coords, A, x0, y0, alpha, bg, beta=2.0):
    x, y = coords
    r2 = (x - x0) ** 2 + (y - y0) ** 2
    return A * (1.0 + r2 / alpha ** 2) ** (-float(beta)) + bg


def _moffat2d_fixed(coords, A, bg, x0, y0, alpha, beta=2.0):
    x, y = coords
    r2 = (x - x0) ** 2 + (y - y0) ** 2
    return A * (1.0 + r2 / alpha ** 2) ** (-float(beta)) + bg


def extract_standard(rss: RSS, fibermap: Optional[FiberMap] = None, *,
                     n_bins: int = 30, alpha_multiple: float = 5.0,
                     moffat_beta: float = 2.0, fix_fwhm: bool = False,
                     flux_estimator: str = "aperture",
                     return_diagnostics: bool = False):
    """Reconstruct the 1-D standard-star spectrum from its IFU fiber sampling.

    With ``return_diagnostics=True`` also returns a dict of the intermediate
    tracks the extraction used (per-channel centroid x/y, Moffat alpha and FWHM,
    the per-bin fitted points, the star-fiber selection and geometry) so a tuner
    can draw exactly what the core computed -- the spectrum itself is unchanged.

    ``fix_fwhm=True`` freezes the Moffat width across wavelength: the per-bin
    fits solve only amplitude/centre/background around the white-light alpha,
    so the seeing FWHM is one number for the whole spectrum (the ADR centroid
    track is still fitted per bin). ``False`` (default) keeps the width free
    per bin, following any wavelength-dependent seeing.
    """
    fm = fibermap or rss.fibermap
    if fm is None:
        raise ValueError("extract_standard needs a fiber map (sky_x, sky_y).")

    beta = float(moffat_beta)
    fwhm_factor = _moffat_fwhm_factor(beta)      # alpha -> FWHM for this Moffat index

    data = rss.flux
    nfib, nwave = data.shape
    x_map = np.full(nfib, np.nan)
    y_map = np.full(nfib, np.nan)
    for t, sx, sy in zip(fm.trace, fm.sky_x, fm.sky_y):
        i = int(t) - 1
        if 0 <= i < nfib:
            x_map[i], y_map[i] = sx, sy

    valid = ~np.isnan(x_map) & ~np.isnan(y_map)
    white = np.nanmedian(data, axis=1)
    white[~valid] = -np.inf
    peak = int(np.nanargmax(white))
    gx, gy = x_map[peak], y_map[peak]

    pts = np.column_stack((x_map[valid], y_map[valid]))
    dm = squareform(pdist(pts))
    np.fill_diagonal(dm, np.inf)
    pitch = np.median(np.min(dm, axis=1))
    fiber_area = np.pi * (pitch / 2.0) ** 2
    rlim = pitch * _INIT_PITCH_FACTOR               # generous bootstrap aperture (white-light fit)
    alpha_lo_bound, alpha_hi_bound = pitch * 0.5, pitch * 5.0

    # Initial (generous) star selection, then a white-light 2D Moffat fit to set the
    # centroid and PSF width.
    dist = np.sqrt((x_map - gx) ** 2 + (y_map - gy) ** 2)
    star0 = np.where(valid & (dist <= rlim))[0]
    white_flux = white.copy(); white_flux[~valid] = np.nan          # median over wavelength
    c0 = (x_map[star0], y_map[star0]); wf = white_flux[star0]
    wp0 = [np.nanmax(wf), gx, gy, pitch, np.nanmedian(wf)]
    wbnd = ([0, gx - rlim, gy - rlim, alpha_lo_bound, -np.inf],
            [np.inf, gx + rlim, gy + rlim, alpha_hi_bound, np.inf])
    try:
        wA, wcx, wcy, walpha, wbg = (float(v) for v in
                                     curve_fit(lambda c, A, x0, y0, alpha, bg: _moffat2d(c, A, x0, y0, alpha, bg, beta),
                                               c0, wf, p0=wp0, bounds=wbnd)[0])
    except (RuntimeError, ValueError):
        wA, wcx, wcy, walpha, wbg = float(np.nanmax(wf)), float(gx), float(gy), float(pitch), 0.0

    # FINAL star set: every valid OBJECT fiber within `alpha_multiple` Moffat scale-
    # lengths of the fitted centroid. A generous multiple keeps the star core PLUS a
    # surrounding ring of low-signal fibers, which constrains the background and makes
    # the per-column fixed-position amplitude fit stable -- this is what Tier-0's wide
    # aperture does, and why its reconstruction is smooth. (Distant sky fibers sit far
    # outside any sane multiple, so they are excluded by distance, not by a flag.)
    radius = float(alpha_multiple) * walpha
    dist_fit = np.sqrt((x_map - wcx) ** 2 + (y_map - wcy) ** 2)
    star = np.where(valid & (dist_fit <= radius))[0]
    if star.size < _MIN_STAR_FIBERS:
        # Undersampled PSF (alpha < pitch): alpha_multiple*alpha catches too few fibers
        # for a stable per-column fit. GROW the radius to the _MIN_STAR_FIBERS-th nearest
        # valid fiber -- a single monotonic floor, so increasing alpha_multiple never
        # decreases the fiber count -- rather than snapping to the (much wider) bootstrap
        # aperture (which is what made a tiny multiple look like a huge "1.0 alpha").
        dsort = np.sort(dist_fit[valid])
        k = min(_MIN_STAR_FIBERS, dsort.size)
        radius = max(radius, float(dsort[k - 1]))
        star = np.where(valid & (dist_fit <= radius))[0]
    coords = (x_map[star], y_map[star])

    edges = np.linspace(0, nwave, n_bins + 1, dtype=int)
    centers = (edges[:-1] + edges[1:]) / 2.0
    fx0, fy0, fal, vbin = [], [], [], []        # every SUCCESSFUL per-bin Moffat fit
    for i in range(n_bins):
        chunk = np.nanmedian(data[star, edges[i]:edges[i + 1]], axis=1)
        if fix_fwhm:
            # width frozen to the white-light alpha: fit A, centre, bg only
            p0 = [np.nanmax(chunk), wcx, wcy, np.nanmedian(chunk)]
            bounds = ([0, wcx - rlim, wcy - rlim, -np.inf],
                      [np.inf, wcx + rlim, wcy + rlim, np.inf])
            try:
                popt, _ = curve_fit(lambda c, A, x0, y0, bg: _moffat2d(c, A, x0, y0, walpha, bg, beta),
                                    coords, chunk, p0=p0, bounds=bounds)
                fx0.append(popt[1]); fy0.append(popt[2]); fal.append(walpha)
                vbin.append(centers[i])
            except (RuntimeError, ValueError):
                continue
        else:
            p0 = [np.nanmax(chunk), wcx, wcy, walpha, np.nanmedian(chunk)]
            bounds = ([0, wcx - rlim, wcy - rlim, alpha_lo_bound, -np.inf],
                      [np.inf, wcx + rlim, wcy + rlim, alpha_hi_bound, np.inf])
            try:
                popt, _ = curve_fit(lambda c, A, x0, y0, alpha, bg: _moffat2d(c, A, x0, y0, alpha, bg, beta),
                                    coords, chunk, p0=p0, bounds=bounds)
                fx0.append(popt[1]); fy0.append(popt[2]); fal.append(popt[3])
                vbin.append(centers[i])
            except (RuntimeError, ValueError):
                continue
    if len(vbin) < 4:
        raise RuntimeError("standard-star Moffat fit failed in too many bins")
    fx0 = np.asarray(fx0, float); fy0 = np.asarray(fy0, float)
    fal = np.asarray(fal, float); vbin = np.asarray(vbin, float)

    # Spline the per-bin tracks across wavelength. NO bins are thrown away: with a
    # proper extraction every bin is a usable measurement (matches Tier-0). ADR and
    # seeing are smooth, so a light smoothing spline (s=2) captures them.
    grid = np.arange(nwave)
    sx0 = UnivariateSpline(vbin, fx0, s=2)(grid)
    sy0 = UnivariateSpline(vbin, fy0, s=2)(grid)
    sal = (np.full(nwave, walpha) if fix_fwhm
           else UnivariateSpline(vbin, fal, s=2)(grid))

    flux = np.zeros(nwave)
    apcors = []
    for w in range(nwave):
        col = data[star, w]
        if np.all(np.isnan(col)):
            continue                         # Tier-0: leave 0 for an all-NaN column
        xc, yc, al = sx0[w], sy0[w], sal[w]
        try:
            popt, _ = curve_fit(lambda c, A, bg: _moffat2d_fixed(c, A, bg, xc, yc, al, beta),
                                coords, col, p0=[np.nanmax(col), 0.0])
            if flux_estimator == "model":
                # analytic Moffat integral to infinity: pi*A*a^2/(b-1);
                # exact under the model but its error is UNBOUNDED in A*alpha^2
                # when the fitted width drifts (halo, fiber-aperture smearing,
                # A/bg degeneracy) — keep as an option only
                flux[w] = (np.pi * popt[0] * al ** 2) / ((beta - 1.0) * fiber_area)
            else:
                # aperture estimator: SUM THE DATA (background removed) and
                # apply a model-based aperture correction. The width enters
                # only through the correction's few-percent tail term, so an
                # alpha error moves the flux by percent, not factors. The
                # background comes from the OUTER RING of star fibers (with a
                # first-order star-light correction), NOT from the (A, bg)
                # fit: under a mis-fitted width that fit drives bg negative
                # and would poison the sum by N * delta_bg.
                r_i = np.sqrt((x_map[star] - xc) ** 2 + (y_map[star] - yc) ** 2)
                f_i = (1.0 + (r_i / al) ** 2) ** (-beta)
                good = np.isfinite(col)
                ring = good & (r_i >= 0.8 * np.nanmax(r_i))
                if ring.sum() >= 5:
                    bg = float(np.nanmedian(col[ring])
                               - popt[0] * np.nanmedian(f_i[ring]))
                else:
                    bg = float(popt[1])
                ssum = float(np.nansum(col[good] - bg))
                model_sum = float(np.sum(f_i[good]))
                if model_sum <= 0:
                    flux[w] = np.nan
                    continue
                apc = (np.pi * al ** 2 / ((beta - 1.0) * fiber_area)) / model_sum
                apcors.append(apc)
                flux[w] = ssum * apc
        except (RuntimeError, ValueError):
            flux[w] = np.nan

    smask = None
    if rss.mask is not None:          # a channel masked in most fibers (e.g. a chip gap)
        smask = np.asarray(rss.mask, bool).mean(axis=0) > 0.5
        smask |= ~np.isfinite(flux)
    sp = Spectrum(flux=flux, wavelength=rss.wave_axis(), header=rss.header.copy(), mask=smask)
    sp.header["STARFIB"] = (int(peak + 1), "brightest (star) fiber trace id")
    sp.header["PSFFWHM"] = (float(fwhm_factor * np.nanmedian(sal)), "median Moffat FWHM")
    sp.header["FWHMFIX"] = (bool(fix_fwhm), "Moffat width fixed across wavelength?")
    sp.header["FLUXEST"] = (str(flux_estimator), "aperture (data sum + apcorr) | model (pi A a^2)")
    if apcors:
        sp.header["APCORMED"] = (float(np.median(apcors)),
                                 "median model aperture correction applied")
    print(f"[stdcor] estimator={flux_estimator}, white alpha={walpha:.2f}, "
          f"per-bin alpha median={float(np.median(fal)):.2f} "
          f"(ratio {float(np.median(fal))/max(walpha,1e-9):.2f})"
          + (f", median apcorr={float(np.median(apcors)):.3f}" if apcors else ""))
    sp = sp.log(f"stdcor moffat n_star={star.size} bins={n_bins}")
    if return_diagnostics:
        sky_arr = None
        fm_sky = fm.sky_mask() if fm is not None else None   # so the tuner can hide sky fibers
        if fm_sky is not None and fm_sky.any():
            sky_arr = np.zeros(nfib, bool)
            for t, s in zip(fm.trace, fm_sky):
                i = int(t) - 1
                if 0 <= i < nfib:
                    sky_arr[i] = bool(s)
        diag = {"x_map": x_map, "y_map": y_map, "valid": valid, "white": white_flux,
                "is_sky": sky_arr, "star": star, "peak": int(peak),
                "gx": float(gx), "gy": float(gy), "pitch": float(pitch),
                "fiber_area": float(fiber_area), "rlim": float(rlim),
                "clip_radius": float(radius),                      # ACTUAL selection radius (>= alpha_multiple*alpha)
                "alpha_multiple": float(alpha_multiple),
                "cx": sx0, "cy": sy0, "alpha": sal, "fwhm": fwhm_factor * sal,
                "vbin": vbin, "fx0": fx0, "fy0": fy0, "fal": fal,   # all bins (none thrown away)
                "rad_r": dist_fit, "rad_f": white_flux,            # radial profile (per fiber)
                "white_fit": {"A": wA, "cx": wcx, "cy": wcy,       # white-light Moffat fit
                              "alpha": walpha, "bg": wbg}}
        return sp, diag
    return sp
