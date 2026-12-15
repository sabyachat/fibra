"""
fibra.core.illum
-------------------
Illumination / fiber-throughput correction, ported from ``illumcorr.py`` and
generalised so nothing is hard-coded to one instrument.

The per-fiber correction factor can come from one of several **sources**:

* ``"fibermap"`` -- a named column carried in the fiber map (SMI's precomputed
  ``illum_correction_factor``; the column name is configurable);
* ``"flat"``     -- derived on the fly from a dome/twilight flat RSS as the
  per-fiber mean throughput, normalised to its maximum (no external table
  needed; works for any instrument);
* ``"external"`` -- an explicit ``factors`` array passed by the caller;
* ``"none"``     -- a no-op pass-through (the correction is switched off).

Variance is scaled by 1/factor^2 so the error model stays consistent.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from numpy.polynomial import chebyshev

from ..containers import RSS


def factors_from_fibermap(rss: RSS, column: str) -> np.ndarray:
    """Per-fiber factors from a fiber-map column, aligned by 1-based trace id."""
    if rss.fibermap is None or column not in getattr(rss.fibermap, "extra", {}):
        raise ValueError(f"illum source='fibermap' but no {column!r} column in the "
                         f"fiber map. Set illum.csv_column, or switch illum.source to "
                         f"'flat'/'none'.")
    fac = np.ones(rss.n_fiber)
    col = np.asarray(rss.fibermap.extra[column], float)
    for t, f in zip(rss.fibermap.trace, col):
        idx = int(t) - 1
        if 0 <= idx < rss.n_fiber and np.isfinite(f) and f > 0:
            fac[idx] = f
    return fac


def factors_from_flat(flat_rss: RSS) -> np.ndarray:
    """Per-fiber throughput derived from a flat: mean flux per fiber, normalised
    to the brightest fiber (ceiling 1.0). Instrument-independent."""
    mean = np.nanmean(flat_rss.flux, axis=1)
    gmax = np.nanmax(mean) or 1.0
    fac = mean / gmax
    fac[~np.isfinite(fac) | (fac <= 0)] = 1.0
    return fac


def factors_from_flat_sky(flat_rss: RSS, sky_rss: RSS) -> np.ndarray:
    """Per-fiber Flat/Sky illumination correction (Tier-0 ``illumcorr_def`` math).

    The relative fiber throughput is the master-flat intensity at the central
    dispersion column; the relative sky illumination is the sky-emission frame
    sampled at its brightest airglow line (the column of peak summed flux). Each
    is normalised to its maximum and the per-fiber factor is their quotient
    ``relative_flat / relative_sky`` (sky floored at 1e-5), rounded to 4 dp --
    identical to the original derivation.
    """
    flat = flat_rss.flux
    sky = sky_rss.flux
    central_wave_index = flat.shape[1] // 2
    flat_central = flat[:, central_wave_index]
    sky_spectrum_1d = np.sum(sky, axis=0)
    brightest_sky_wave_index = int(np.argmax(sky_spectrum_1d))
    sky_emission = sky[:, brightest_sky_wave_index]

    relative_flat = flat_central / np.max(flat_central)
    relative_sky = sky_emission / np.max(sky_emission)
    safe_sky = np.where(relative_sky <= 1e-5, 1e-5, relative_sky)
    return np.round(relative_flat / safe_sky, 4)


def smooth_throughput_model(flat_rss: RSS, *, order_fiber: int = 3,
                            order_wave: int = 3, sigma: float = 3.0,
                            iters: int = 4, slit_pos: Optional[np.ndarray] = None):
    """Fit a smooth, factorised throughput model to a flat RSS:

        t_f(x) ~ a_f * g(x) * V(s_f, x)

    a_f  per-fiber gray factor (robust mean over the dispersion axis),
    g    shared spectral shape (median over fibers),
    V    low-order 2-D Chebyshev surface in (slit position, dispersion) fitted
         to the log-residual with sigma clipping.

    Because every component averages thousands of pixels (a_f, g) or is a
    low-order surface (V), the *measurement* noise of the correction collapses
    while the true centre-to-edge gradient is preserved — this is what removes
    the sigma_t / t term that pointwise division injects into edge fibers.

    Returns dict(model=(nfib,npix) t-hat normalised to max 1, sigma_rel=(nfib,)
    per-fiber relative scatter of the measured flat about the model, a, g, V).
    """
    F = np.asarray(flat_rss.flux, float)
    nfib, npix = F.shape
    good = np.isfinite(F) & (F > 0)
    Fm = np.where(good, F, np.nan)

    a = np.nanmedian(Fm, axis=1)                       # per-fiber gray
    a = np.where(np.isfinite(a) & (a > 0), a, np.nanmedian(a))
    g = np.nanmedian(Fm / a[:, None], axis=0)          # shared spectral shape
    g = np.where(np.isfinite(g) & (g > 0), g, np.nanmedian(g))

    R = Fm / (a[:, None] * g[None, :])                 # residual illumination
    s = (np.asarray(slit_pos, float) if slit_pos is not None
         else np.arange(nfib, dtype=float))
    su = (2.0 * (s - s.min()) / max(s.max() - s.min(), 1.0)) - 1.0
    xu = np.linspace(-1.0, 1.0, npix)
    S2, X2 = np.meshgrid(su, xu, indexing="ij")

    logR = np.log(np.where(np.isfinite(R) & (R > 0), R, 1.0))
    keep = good.copy()
    A = chebyshev.chebvander2d(S2.ravel(), X2.ravel(),
                               [int(order_fiber), int(order_wave)])
    coef = None
    for _ in range(max(1, int(iters))):
        w = keep.ravel()
        if w.sum() <= A.shape[1]:
            break
        coef, *_ = np.linalg.lstsq(A[w], logR.ravel()[w], rcond=None)
        fitl = (A @ coef).reshape(nfib, npix)
        resid = logR - fitl
        sd = np.nanstd(resid[keep]) or 1.0
        keep = good & (np.abs(resid) < sigma * sd)
    V = np.exp((A @ coef).reshape(nfib, npix)) if coef is not None else np.ones_like(F)

    t = a[:, None] * g[None, :] * V
    t /= np.nanmax(t) or 1.0
    ratio = np.where(good & (t > 0), Fm / t, np.nan)
    scale = np.nanmedian(ratio)
    sigma_rel = np.nanstd(ratio / scale - 1.0, axis=1)
    sigma_rel = np.where(np.isfinite(sigma_rel), sigma_rel, np.nanmedian(sigma_rel))
    return dict(model=t, sigma_rel=sigma_rel, a=a, g=g, V=V)


def gray_from_skylines(rss: RSS, *, is_sky: Optional[np.ndarray] = None,
                       nlines: int = 5, window: int = 5, return_lines: bool = False):
    """Per-fiber gray throughput factors from the brightest sky emission lines
    in a science frame (every fiber sees the same sky, so line-flux ratios give
    fiber-to-fiber throughput with no extra calibration exposure). Median over
    ``nlines`` lines; background = median of two flanking windows; factors are
    normalised to median 1. Fibers without a positive measurement get 1.0.
    The frame must be on a common wavelength grid (after wavelength
    calibration), so a line sits at the same column in every fiber.
    ``return_lines``: also return the line columns used."""
    F = np.asarray(rss.flux, float)
    nfib, npix = F.shape
    rows = (np.where(np.asarray(is_sky, bool))[0]
            if is_sky is not None and np.any(is_sky) else np.arange(nfib))
    med = np.nanmedian(F[rows], axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    order = np.argsort(med)[::-1]
    peaks, w = [], int(window)
    for c in order:
        if len(peaks) >= int(nlines):
            break
        if c < 3 * w or c > npix - 3 * w - 1:
            continue
        if c != int(c) or med[c] < np.median(med):
            continue
        if all(abs(c - p) > 4 * w for p in peaks):
            if med[c] >= med[max(0, c - 1)] and med[c] >= med[min(npix - 1, c + 1)]:
                peaks.append(int(c))
    if not peaks:
        return (np.ones(nfib), []) if return_lines else np.ones(nfib)
    per_line = []
    for c in peaks:
        sig = F[:, c - w:c + w + 1].sum(axis=1)
        with np.errstate(all="ignore"):
            bg = np.nanmedian(np.concatenate(
                [F[:, c - 3 * w:c - 2 * w], F[:, c + 2 * w:c + 3 * w]], axis=1), axis=1)
        lf = sig - bg * (2 * w + 1)
        m = np.nanmedian(lf[rows][lf[rows] > 0]) if np.any(lf[rows] > 0) else 1.0
        per_line.append(lf / (m or 1.0))
    with np.errstate(all="ignore"):
        fac = np.nanmedian(np.vstack(per_line), axis=0)
    fac = np.where(np.isfinite(fac) & (fac > 0), fac, 1.0)
    fac /= np.median(fac) or 1.0
    return (fac, peaks) if return_lines else fac


def apply_sky_gray(rss: RSS, factors: np.ndarray) -> RSS:
    """Divide every fiber of a science frame by its sky-line gray factor
    (flux / g, variance / g^2); a non-positive or non-finite factor is 1."""
    import copy
    g = np.asarray(factors, float)
    if g.size != rss.n_fiber:
        raise ValueError(f"gray factors length {g.size} != n_fiber {rss.n_fiber}")
    g = np.where(np.isfinite(g) & (g > 0), g, 1.0)
    out = copy.copy(rss)
    out.flux = np.asarray(rss.flux, float) / g[:, None]
    out.var = None if rss.var is None else np.asarray(rss.var, float) / g[:, None] ** 2
    out.mask = None if rss.mask is None else rss.mask.copy()
    out.header = rss.header.copy()
    return out


def apply_illumination(rss: RSS, *, source: str = "fibermap",
                       column: str = "illum_correction_factor",
                       flat_rss: Optional[RSS] = None,
                       sky_rss: Optional[RSS] = None,
                       factors: Optional[np.ndarray] = None,
                       model: str = "pointwise",
                       surface_order_fiber: int = 3, surface_order_wave: int = 3,
                       surface_sigma: float = 3.0,
                       min_throughput: float = 0.0,
                       shrinkage: bool = False,
                       gray_factors: Optional[np.ndarray] = None) -> RSS:
    """Apply an illumination correction according to ``source``.

    ``model='pointwise'`` is the legacy per-fiber scalar divide. ``model='smooth'``
    fits :func:`smooth_throughput_model` to ``flat_rss`` and divides by the smooth
    (nfib, npix) surface instead, so the correction's own measurement noise no
    longer amplifies edge fibers; the per-fiber residual scatter ``sigma_rel`` is
    propagated into the variance (var += flux_out^2 * sigma_rel^2).

    ``min_throughput`` (relative to the peak fiber): fibers below it are FLAGGED
    (masked) rather than boosted. ``shrinkage=True`` replaces 1/t by the Wiener
    form t/(t^2 + sigma_t^2), which matches 1/t where the model is well measured
    and rolls off where it is not (small, book-kept flux bias in exchange for
    bounded variance). ``gray_factors`` (e.g. from :func:`gray_from_skylines`)
    multiplies the per-fiber gray term of either model.

    Returns the input unchanged (a logged no-op) when ``source='none'``.
    """
    if source == "none":
        return rss.log("illum skipped (source=none)")

    sigma_rel = None
    if model == "smooth":
        if flat_rss is None:
            raise ValueError("illum model='smooth' requires a flat RSS "
                             "(set illum.flat_path).")
        sm = smooth_throughput_model(flat_rss, order_fiber=surface_order_fiber,
                                     order_wave=surface_order_wave,
                                     sigma=surface_sigma)
        t2d = sm["model"]
        sigma_rel = sm["sigma_rel"]
        if t2d.shape != rss.flux.shape:
            raise ValueError(f"illum smooth model shape {t2d.shape} != "
                             f"science {rss.flux.shape} (same trace/extraction?)")
    elif model != "pointwise":
        raise ValueError(f"unknown illum model {model!r} (pointwise | smooth)")
    else:
        if source == "external":
            if factors is None:
                raise ValueError("illum source='external' requires factors=...")
        elif source == "fibermap":
            factors = factors_from_fibermap(rss, column)
        elif source == "flat":
            if flat_rss is None:
                raise ValueError("illum source='flat' requires a flat RSS.")
            factors = factors_from_flat(flat_rss)
        elif source == "flat_sky":
            if flat_rss is None or sky_rss is None:
                raise ValueError("illum source='flat_sky' requires both a flat and a sky RSS.")
            factors = factors_from_flat_sky(flat_rss, sky_rss)
        else:
            raise ValueError(f"unknown illum source {source!r} "
                             f"(fibermap | flat | flat_sky | external | none)")
        factors = np.asarray(factors, float)
        if factors.size != rss.n_fiber:
            raise ValueError(f"illum factors length {factors.size} != n_fiber {rss.n_fiber}")
        t2d = np.repeat(factors[:, None], rss.flux.shape[1], axis=1)

    if gray_factors is not None:
        gf = np.asarray(gray_factors, float)
        if gf.size != rss.n_fiber:
            raise ValueError(f"gray_factors length {gf.size} != n_fiber {rss.n_fiber}")
        t2d = t2d * np.where(np.isfinite(gf) & (gf > 0), gf, 1.0)[:, None]

    flux = rss.flux.copy()
    var = None if rss.var is None else rss.var.copy()
    mask = (rss.mask.copy() if rss.mask is not None
            else np.zeros(rss.flux.shape, bool))
    good2 = (t2d > 0) & np.isfinite(t2d)

    tmed = np.nanmedian(np.where(good2, t2d, np.nan), axis=1)
    tmax = np.nanmax(tmed) or 1.0
    flagged = np.zeros(rss.n_fiber, bool)
    if min_throughput and min_throughput > 0:
        flagged = ~(tmed / tmax >= float(min_throughput))
        mask[flagged, :] = True                    # flag, don't boost

    if shrinkage and sigma_rel is not None:
        s_abs = (sigma_rel[:, None] * t2d)
        k = np.where(good2, t2d / (t2d ** 2 + s_abs ** 2), 1.0)
    else:
        k = np.where(good2, 1.0 / np.where(good2, t2d, 1.0), 1.0)
    k[flagged, :] = 1.0

    flux = flux * k
    if var is not None:
        var = var * k ** 2
        if sigma_rel is not None:
            var = var + (flux ** 2) * (sigma_rel[:, None] ** 2)

    out_mask = mask if (rss.mask is not None or flagged.any()) else None
    out = RSS(flux=flux, var=var, mask=out_mask, wavelength=rss.wavelength,
              fibermap=rss.fibermap, header=rss.header.copy())
    src = column if source == "fibermap" else source
    extra = ""
    if model == "smooth":
        extra = (f", smooth surface ({surface_order_fiber}x{surface_order_wave}), "
                 f"median sigma_rel={np.nanmedian(sigma_rel):.4f}"
                 + (", shrinkage" if shrinkage else ""))
    if flagged.any():
        extra += f", {int(flagged.sum())} fiber(s) below min_throughput flagged"
    if gray_factors is not None:
        extra += ", sky-line gray factors"
    return out.log(f"illum correction applied (source={source}, {src}, "
                   f"model={model}{extra})")
