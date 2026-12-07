"""
fibra.core.aploss
-----------------
Aperture-loss correction for extracted spectra.

A boxcar aperture of ``(lower, upper)`` pixels around the trace collects only the
part of the fiber's cross-dispersion profile inside it. The fraction depends on
the profile shape, which varies along the slit and with wavelength, and on the
aperture, which may differ per fiber and per wavelength. This module measures the
profile from a pinhole exposure (isolated traces, so the wings are unblended --
the same model :mod:`fibra.core.crosstalk` builds), defines the *total* light as
the central ``ee`` (default 98 %) of the profile's integral, and divides every
extracted spectrum by the fraction of that total that its aperture enclosed.

The correction is applied to every product extracted with a given aperture set
(science, standard, flat and arc), so the products stay mutually consistent:
flat-fielding then divides out fiber throughput only, and the sensitivity
function compares a standard and a science frame that were both corrected.

Inputs: ``profile`` is either a saved model (``.npz`` written by
:func:`fibra.core.crosstalk.save_model`: the ``P`` matrix of normalised profiles
per slit zone and dispersion bin) or a raw pinhole frame (FITS), from which the
model is built. Fiber positions and slit zones come from the trace coefficients.

A second source needs no pinhole frame: the flat measurement of
:mod:`fibra.core.contamination` (``contamination_fits.npz``), i.e. every fiber's
Gaussian centre and width in a number of cross-cuts. The fraction is then the
part of that fiber's Gaussian core inside its aperture, evaluated at every
column from the bounds the extraction used (per-fiber table, wavelength knots
and neighbour clipping included), with the core centre taken relative to the
trace. Its total light is the Gaussian core rather than an enclosed-energy
fraction of a measured profile; the standard star corrected the same way
absorbs that difference in the sensitivity function, so the source must be the
same for the science and the standard (it is recorded in APLOSDEF).
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np

from ..containers import RSS, Image2D
from . import crosstalk as cxt


# ---------------------------------------------------------------------------
# profile model
# ---------------------------------------------------------------------------
def is_flat_model(model) -> bool:
    return isinstance(model, dict) and model.get("kind") == "flat"


def flat_model(m, *, source: str = "") -> dict:
    """Aperture-loss model from a :class:`fibra.core.contamination.Measurement`."""
    return dict(kind="flat", cols=np.asarray(m.cols, float), mu=np.asarray(m.mu, float),
                sigma=np.asarray(m.sigma, float),
                y_trace=None if m.y_trace is None else np.asarray(m.y_trace, float),
                nfib=int(m.nfib), bg_mode=str(getattr(m, "bg_mode", "none")), source=str(source))


def _npz_is_measurement(path: str) -> bool:
    with np.load(path, allow_pickle=False) as z:
        return {"mu", "sigma", "cols", "f_core"} <= set(z.files) and "P" not in z.files


def load_profile_model(path: str, *, ext: int = 0, n_traces: int = 7,
                       halfwidth: int = 25, nxbins: int = 8,
                       preprocess=None, isolation: float = 0.0,
                       isolation_ratio: float = 0.02) -> dict:
    """An aperture-loss profile model: a pinhole model (saved ``.npz`` or a raw
    pinhole frame) or a flat measurement (``contamination_fits.npz``).

    ``preprocess`` (optional callable Image2D -> Image2D) applies the same
    detector processing to a raw frame that the science receives, so the
    profile is measured on the same pixel grid and orientation."""
    path = str(path).strip()
    if not path or not os.path.exists(path):
        raise FileNotFoundError(f"aperture-loss profile not found: {path!r}")
    if path.lower().endswith(".npz") and _npz_is_measurement(path):
        from .contamination import load_measurement
        return flat_model(load_measurement(path), source=path)
    if path.lower().endswith(".npz"):
        model = cxt.load_model(path)
        for k in ("dy", "P", "xbin_centers", "pin_coeffs"):
            if k not in model:
                raise ValueError(f"{path}: not a pinhole profile model (missing {k!r})")
        return model
    img = Image2D.read(path, ext=ext)
    if preprocess is not None:
        img = preprocess(img)
    return cxt.build_model(np.asarray(img.data, float), n_traces=n_traces,
                           halfwidth=halfwidth, nxbins=nxbins, isolation=isolation,
                           isolation_ratio=isolation_ratio)


# ---------------------------------------------------------------------------
# enclosed fractions
# ---------------------------------------------------------------------------
def _cumulative(P_row: np.ndarray, dy: np.ndarray) -> np.ndarray:
    """Running integral of ``P_row`` over ``dy`` (trapezoid), starting at 0."""
    P_row = np.clip(np.asarray(P_row, float), 0.0, None)
    return np.concatenate([[0.0], np.cumsum(0.5 * (P_row[1:] + P_row[:-1]) * np.diff(dy))])


def total_extent(P_row: np.ndarray, dy: np.ndarray, ee: float = 0.98):
    """``(a, b, F)``: the central interval holding the fraction ``ee`` of the
    profile's integral (equal tails of ``(1-ee)/2`` on each side) and the
    integral ``F`` inside it, which defines the fiber's total light."""
    dy = np.asarray(dy, float)
    cum = _cumulative(P_row, dy)
    tot = float(cum[-1])
    if tot <= 0:
        raise ValueError("aperture-loss: empty pinhole profile")
    tail = 0.5 * (1.0 - float(ee)) * tot
    a = float(np.interp(tail, cum, dy))
    b = float(np.interp(tot - tail, cum, dy))
    return a, b, tot - 2.0 * tail


def enclosed_fraction(P_row: np.ndarray, dy: np.ndarray, lo: float, hi: float,
                      ee: float = 0.98) -> float:
    """Fraction of the fiber's total light (the central ``ee`` of the profile)
    that falls inside the aperture ``[lo, hi]`` (offsets from the profile centre)."""
    a, b, F = total_extent(P_row, dy, ee)
    cum = _cumulative(P_row, dy)
    lo_c = max(float(lo), a); hi_c = min(float(hi), b)
    if hi_c <= lo_c:
        return 0.0
    inside = float(np.interp(hi_c, dy, cum) - np.interp(lo_c, dy, cum))
    return float(np.clip(inside / F, 0.0, 1.0))


def aperture_fractions(model: dict, coeffs: np.ndarray, lo: np.ndarray, hi: np.ndarray,
                       *, ee: float = 0.98, per_wavelength: str = "auto",
                       varies: Optional[np.ndarray] = None) -> np.ndarray:
    """Enclosed fraction per fiber and column, shape ``lo.shape == (nfib, ncol)``.

    The profile of a fiber is its slit zone's (nearest pinhole trace in y, as in
    the cross-talk correction). ``per_wavelength``:

    * ``'always'`` -- the zone profile of each dispersion bin, interpolated along
      dispersion, with the per-column bounds;
    * ``'never'``  -- one fraction per fiber from the bin-averaged profile and the
      bounds at the central column;
    * ``'auto'``   -- per wavelength for the fibers whose aperture varies with
      wavelength (``varies[i]`` True), one value for the rest.
    """
    dy = np.asarray(model["dy"], float)
    P = np.asarray(model["P"], float)                    # (ntr, nb, ndy)
    pin_cf = np.asarray(model["pin_coeffs"], float)
    xb = np.asarray(model["xbin_centers"], float)
    ntr, nb, _ = P.shape
    lo = np.asarray(lo, float); hi = np.asarray(hi, float)
    nfib, ncol = lo.shape
    if len(coeffs) != nfib:
        raise ValueError(f"aperture-loss: {len(coeffs)} traces != {nfib} apertures")
    mode = str(per_wavelength).lower()
    if mode not in ("auto", "always", "never"):
        raise ValueError("per_wavelength must be auto | always | never")
    if varies is None:
        varies = np.zeros(nfib, bool)
    varies = np.asarray(varies, bool)
    xs = np.arange(ncol, dtype=float)
    ybin = np.array([np.polyval(c, xb) for c in coeffs])          # (nfib, nb)
    pinb = np.array([np.polyval(c, xb) for c in pin_cf])          # (ntr, nb)
    zone = np.argmin(np.abs(ybin[:, None, :] - pinb[None, :, :]), axis=1)   # (nfib, nb)
    Pmean = P.mean(axis=1)                                        # (ntr, ndy) bin-averaged

    # bounds change only where knots are, so evaluate the fraction on a sparse
    # set of columns (the bin centres plus a regular grid) and interpolate
    grid = np.unique(np.concatenate([xb, np.linspace(0, ncol - 1, 33)]).round()).astype(int)
    grid = grid[(grid >= 0) & (grid < ncol)]
    frac = np.ones((nfib, ncol))
    for i in range(nfib):
        per = (mode == "always") or (mode == "auto" and bool(varies[i]))
        if not per:
            c0 = ncol // 2
            frac[i] = enclosed_fraction(Pmean[zone[i, nb // 2]], dy, lo[i, c0], hi[i, c0], ee)
            continue
        vals = np.empty(grid.size)
        for g, col in enumerate(grid):
            # zone profile of the bins bracketing this column, interpolated
            w = int(np.clip(np.searchsorted(xb, col) - 1, 0, max(nb - 2, 0)))
            if nb == 1:
                prof = P[zone[i, 0], 0]
            else:
                fw = float(np.clip((col - xb[w]) / max(xb[w + 1] - xb[w], 1.0), 0.0, 1.0))
                prof = (1.0 - fw) * P[zone[i, w], w] + fw * P[zone[i, w + 1], w + 1]
            vals[g] = enclosed_fraction(prof, dy, lo[i, col], hi[i, col], ee)
        frac[i] = np.interp(xs, grid.astype(float), vals)
    return frac


def flat_core_tracks(model: dict, coeffs: np.ndarray, ncol: int):
    """Per fiber and column, the width ``sigma`` and the offset ``dmu`` of the
    fiber's Gaussian core from its trace, interpolated along dispersion between
    the flat's cuts (held beyond the first and last); fibers without a fit get
    the cut medians and no offset. Returns two (nfib, ncol) arrays."""
    nfib = len(coeffs)
    if int(model["nfib"]) != nfib:
        raise ValueError(f"the flat profile has {model['nfib']} fibers, the trace {nfib}: "
                         f"measure the flat again with these traces")
    mc = np.asarray(model["cols"], float)
    mu = np.asarray(model["mu"], float); sig = np.asarray(model["sigma"], float)
    ytr = model.get("y_trace")
    if ytr is None:
        ytr = np.array([np.polyval(c, mc) for c in coeffs])
    dmu = mu - np.asarray(ytr, float)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sig_cut = np.nanmedian(sig, axis=0)
    xs = np.arange(ncol, dtype=float)
    okc = np.isfinite(sig_cut)
    S = np.empty((nfib, ncol)); M = np.zeros((nfib, ncol))
    for i in range(nfib):
        ok = np.isfinite(sig[i]) & np.isfinite(dmu[i]) & (sig[i] > 0)
        if ok.sum() >= 1:
            S[i] = np.interp(xs, mc[ok], sig[i, ok]); M[i] = np.interp(xs, mc[ok], dmu[i, ok])
        else:
            S[i] = np.interp(xs, mc[okc], sig_cut[okc])
    return S, M


def flat_fractions(model: dict, coeffs: np.ndarray, cen: np.ndarray, lo: np.ndarray,
                   hi: np.ndarray) -> np.ndarray:
    """Enclosed fraction of every fiber's Gaussian core, per column, from a flat
    model: the core centre is the trace plus the measured offset of the fitted
    centre from the trace, its width the fitted sigma, both interpolated along
    dispersion between the cuts (held beyond the first and last). ``cen`` is the
    aperture centre in rows (trace + centre offset) and ``lo``/``hi`` the bounds
    relative to it, as the extraction used them; all ``(nfib, ncol)``."""
    from scipy.special import ndtr
    lo = np.asarray(lo, float); hi = np.asarray(hi, float); cen = np.asarray(cen, float)
    nfib, ncol = lo.shape
    if int(model["nfib"]) != nfib or len(coeffs) != nfib:
        raise ValueError(f"aperture-loss: the flat profile has {model['nfib']} fibers, "
                         f"the extraction {nfib}: measure the flat again with these traces")
    mc = np.asarray(model["cols"], float)
    mu = np.asarray(model["mu"], float); sig = np.asarray(model["sigma"], float)
    ytr = model.get("y_trace")
    if ytr is None:
        ytr = np.array([np.polyval(c, mc) for c in coeffs])
    dmu = mu - np.asarray(ytr, float)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            sig_cut = np.nanmedian(sig, axis=0)
    xs = np.arange(ncol, dtype=float)
    frac = np.empty((nfib, ncol))
    okc = np.isfinite(sig_cut)
    for i in range(nfib):
        ok = np.isfinite(sig[i]) & np.isfinite(dmu[i]) & (sig[i] > 0)
        if ok.sum() >= 1:
            s_i = np.interp(xs, mc[ok], sig[i, ok]); d_i = np.interp(xs, mc[ok], dmu[i, ok])
        else:                                        # no fit for this fiber: the cut medians
            s_i = np.interp(xs, mc[okc], sig_cut[okc]); d_i = np.zeros(ncol)
        tr = np.polyval(coeffs[i], xs)
        off = cen[i] - tr - d_i                      # aperture centre relative to the core
        frac[i] = ndtr((off + hi[i]) / s_i) - ndtr((off + lo[i]) / s_i)
    return frac


def apply_aperture_loss(rss: RSS, frac: np.ndarray, *, ee: float = 0.98,
                        per_wavelength: str = "auto", source: str = "",
                        definition: str = "") -> RSS:
    """Divide flux (and scale variance) by the enclosed fraction; stamp the header."""
    frac = np.asarray(frac, float)
    if frac.shape != rss.flux.shape:
        raise ValueError(f"aperture-loss: fraction shape {frac.shape} != flux {rss.flux.shape}")
    good = np.isfinite(frac) & (frac > 0.05)
    f = np.where(good, frac, 1.0)
    flux = np.asarray(rss.flux, float) / f
    var = None if rss.var is None else np.asarray(rss.var, float) / f ** 2
    mask = rss.mask
    if (~good).any():
        mask = (np.zeros(flux.shape, bool) if mask is None else np.asarray(mask, bool)) | ~good
    out = RSS(flux=flux, var=var, mask=mask, wavelength=rss.wavelength,
              fibermap=rss.fibermap, header=rss.header.copy())
    med, lo_, hi_ = (float(np.nanmedian(frac[good])), float(np.nanmin(frac[good])),
                     float(np.nanmax(frac[good]))) if good.any() else (1.0, 1.0, 1.0)
    out.header["APLOSS"] = (True, "aperture-loss correction applied at extraction")
    out.header["APLOSSEE"] = (float(ee), "enclosed-energy fraction defining the total")
    out.header["APLOSMED"] = (med, "median enclosed fraction (flux divided by it)")
    out.header["APLOSMIN"] = (lo_, "minimum enclosed fraction")
    out.header["APLOSMAX"] = (hi_, "maximum enclosed fraction")
    out.header["APLOSWAV"] = (str(per_wavelength), "per-wavelength fractions: auto|always|never")
    definition = definition or f"pinhole profile, central {100 * float(ee):g}% of its light"
    out.header["APLOSDEF"] = (definition[:60], "total light the fractions refer to")
    if source:
        out.header["APLOSSRC"] = (os.path.basename(str(source))[:60], "aperture-loss profile source")
    return out.log(f"aperture-loss corrected ({definition}): enclosed fraction median {med:.4f} "
                   f"(range {lo_:.4f}-{hi_:.4f}), {int((~good).sum())} px masked")


def correct_rss(rss: RSS, model: dict, coeffs: np.ndarray, lo: np.ndarray, hi: np.ndarray,
                *, ee: float = 0.98, per_wavelength: str = "auto",
                varies: Optional[np.ndarray] = None, source: str = "",
                cen: Optional[np.ndarray] = None):
    """Convenience: fractions + application. Returns ``(rss, frac)``. ``cen``
    (aperture centres in rows) is needed for a flat model; without it the
    centres are the traces."""
    if is_flat_model(model):
        if cen is None:
            cen = np.array([np.polyval(c, np.arange(lo.shape[1], dtype=float)) for c in coeffs])
        frac = flat_fractions(model, coeffs, cen, lo, hi)
        bg = model.get("bg_mode", "none")
        definition = "flat Gaussian core" + ("" if bg in ("", "none") else f" (after {bg} background)")
        return apply_aperture_loss(rss, frac, ee=1.0, per_wavelength="always",
                                   source=source or model.get("source", ""),
                                   definition=definition), frac
    frac = aperture_fractions(model, coeffs, lo, hi, ee=ee, per_wavelength=per_wavelength,
                              varies=varies)
    return apply_aperture_loss(rss, frac, ee=ee, per_wavelength=per_wavelength,
                               source=source), frac
