"""
fibra.core.flatnorm
----------------------
Per-fiber spectral-response normalisation (IRAF apnorm), ported from
``flatnorm_alltrace.py``.  Each fiber row is divided by its fitted continuum
(polynomial / Chebyshev / Legendre / cubic spline with iterative MAD clipping,
guarding ``edge_cut`` pixels at each end).  An optional "max-of-means" spatial
throughput is then re-imposed so relative fiber throughput is preserved (ceiling
strictly 1.0).  Variance is divided by fit^2 to stay consistent.
"""

from __future__ import annotations

import numpy as np
from numpy.polynomial import Chebyshev, Legendre
from scipy.interpolate import CubicSpline

from ..containers import RSS


def fit_row(row, x, method="chebyshev", order=5, edge_cut=100, sigma=3.0, iters=5,
            return_rejected=False, mask=None):
    """Robust iterative continuum fit of one fiber row. Returns the fitted model
    (or ``(model, rejected_mask)`` when ``return_rejected`` is set, where the mask
    is True for interior points clipped as outliers -- as Tier-0's fit_single_row).
    ``mask`` (True = bad, e.g. chip-gap columns) keeps pixels out of the fit."""
    ncol = row.size
    base = (x >= edge_cut) & (x < ncol - edge_cut)
    if mask is not None:
        base &= ~np.asarray(mask, bool)
    base &= np.isfinite(row)
    active = base.copy()
    fit = np.zeros(ncol)
    for _ in range(iters):
        fx, fy = x[active], row[active]
        if len(fx) <= order + 2:
            break
        if method == "polynomial":
            fit = np.polyval(np.polyfit(fx, fy, order), x)
        elif method == "chebyshev":
            fit = Chebyshev.fit(fx, fy, order)(x)
        elif method == "legendre":
            fit = Legendre.fit(fx, fy, order)(x)
        elif method == "cubicspline":
            knots = np.linspace(fx[0], fx[-1], int(order) + 2)
            kv = np.interp(knots, fx, fy)          # knot values from the fitted pixels
            fit = CubicSpline(knots, kv, bc_type="not-a-knot")(x)
        else:
            raise ValueError(f"unknown method '{method}'")
        resid = row - fit
        interior = resid[base]
        med = np.median(interior)
        mad = np.median(np.abs(interior - med))
        s = 1.4826 * mad or 1e-10
        new = base & (np.abs(resid - med) <= sigma * s)
        if np.array_equal(new, active):
            break
        active = new
    if return_rejected:
        return fit, (~active & base)
    return fit


def normalise_flat(rss: RSS, *, method="chebyshev", order=5, sigma=3.0, iters=5,
                   edge_cut=100, apply_throughput=True,
                   throughput_reference="median") -> RSS:
    """Normalise every fiber by its continuum; optionally re-impose throughput.

    ``throughput_reference`` sets what the re-imposed per-fiber profile is
    normalised BY: ``median`` (default) anchors on the typical fiber, so the
    flat-fielded counts keep roughly the original scale and one hot fiber cannot
    shift the whole frame; ``max`` is the legacy ceiling-1.0 behaviour, which
    anchors on a single (possibly outlying) fiber and inflates every count by
    1/median(profile); ``mean`` is the arithmetic middle ground."""
    data = rss.flux
    nfib, ncol = data.shape
    x = np.arange(ncol)

    fits_arr = np.zeros_like(data)
    bad = None if rss.mask is None else np.asarray(rss.mask, bool)
    for y in range(nfib):
        f = fit_row(data[y], x, method=method, order=order, edge_cut=edge_cut,
                    sigma=sigma, iters=iters, mask=None if bad is None else bad[y])
        f[f == 0.0] = 1e-10
        fits_arr[y] = f

    normalized = data / fits_arr
    var = None
    if rss.var is not None:
        var = rss.var / (fits_arr ** 2)

    if apply_throughput:
        mean_flux = np.mean(fits_arr, axis=1)
        good = np.isfinite(mean_flux) & (mean_flux > 0)
        if throughput_reference == "max":
            # legacy: a SINGLE fiber sets the scale for the whole frame, so one
            # hot fiber shifts every science count and the correction is
            # anchored to an outlier
            ref = np.max(mean_flux[good]) if good.any() else 1e-10
        elif throughput_reference == "median":
            ref = np.median(mean_flux[good]) if good.any() else 1e-10
        elif throughput_reference == "mean":
            ref = np.mean(mean_flux[good]) if good.any() else 1e-10
        else:
            raise ValueError(f"unknown throughput_reference {throughput_reference!r} "
                             f"(max | median | mean)")
        profile = mean_flux / (ref or 1e-10)
        normalized = normalized * profile[:, None]
        if var is not None:
            var = var * (profile[:, None] ** 2)

    out = RSS(flux=normalized, var=var, mask=rss.mask, wavelength=rss.wavelength,
              fibermap=rss.fibermap, header=rss.header.copy())
    return out.log(f"flatnorm method={method} order={order} "
                   f"throughput={apply_throughput} ref={throughput_reference}")


def divide_by_flat(science: RSS, master_flat: RSS, *, floor: float = 1e-6,
                   propagate_flat_var: bool = True) -> RSS:
    """Flat-field the science by dividing it by a master flat (the normalised,
    illumination-corrected flat). ``flux /= flat`` and ``var /= flat**2``.

    Both must share the fiber order and pixel/wavelength axis (i.e. flat-fielding
    runs in pixel space, *before* wavecal rectifies the science). Where the flat is
    below ``floor`` (bad/dead pixels) the science is left untouched so a near-zero
    flat can't blow up the result.
    """
    sci = np.asarray(science.flux, float)
    m = np.asarray(master_flat.flux, float)
    if sci.shape != m.shape:
        raise ValueError(
            f"flat-field shape mismatch: science {sci.shape} vs flat {m.shape}. "
            f"Flat-fielding must run in pixel space BEFORE wavecal (so both share "
            f"the detector grid); reorder 'flatnorm'/'illum' before 'wavecal'.")
    bad = ~np.isfinite(m) | (np.abs(m) < floor)
    safe = np.where(bad, 1.0, m)
    flux = np.where(bad, sci, sci / safe)
    var = None
    if science.var is not None:
        var = np.where(bad, science.var, science.var / (safe ** 2))
        if propagate_flat_var and master_flat.var is not None:
            # the flat is a measurement too: F = S/f  ->  add S^2 var_f / f^4,
            # so edge fibers carry honest (inflated) errors instead of silently
            # injecting the flat's noise into downstream weighting
            vf = np.asarray(master_flat.var, float)
            var = np.where(bad, var, var + (sci ** 2) * vf / (safe ** 4))
    mk = None
    if science.mask is not None or master_flat.mask is not None:
        mk = np.zeros(sci.shape, bool)
        if science.mask is not None:
            mk |= np.asarray(science.mask, bool)
        if master_flat.mask is not None:
            mk |= np.asarray(master_flat.mask, bool)
    out = RSS(flux=flux, var=var, mask=mk, wavelength=science.wavelength,
              fibermap=science.fibermap, header=science.header.copy())
    # carry the master flat's own history into the science product: without this
    # the illumination correction and the normalisation settings live only on
    # master_flat.fits and the _ff file gives no way to tell what was applied.
    prov = [str(c) for c in master_flat.header.get("HISTORY", [])]
    for line in prov:
        if any(k in line for k in ("illum", "flatnorm")):
            out.header.add_history(f"fibra:   [master flat] {line.replace('fibra: ', '')}")
    if not any("illum" in l for l in prov):
        out.header.add_history("fibra:   [master flat] NO illumination correction applied")
    prof = np.nanmedian(np.asarray(master_flat.flux, float), axis=1)
    prof = prof[np.isfinite(prof) & (prof > 0)]
    if prof.size:
        out.header["FFPROFHI"] = (float(np.nanmax(prof) / np.nanmin(prof)),
                                  "master flat per-fiber throughput max/min")
        out.header["FFSCALE"] = (float(1.0 / np.nanmedian(prof)),
                                 "median count scaling applied by the flat")
    return out.log(f"flat-fielded: science / master flat ({int(bad.sum())} px guarded)")
