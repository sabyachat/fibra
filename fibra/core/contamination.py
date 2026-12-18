"""
fibra.core.contamination
------------------------
Fiber-to-fiber contamination of the extraction aperture, measured on the flat.

Two fits of the flat are offered (``measure(fit=...)``):

* ``fit="ee"`` (default), the 100% EE fit: per cut, with ``p`` the median gap
  of the trace polynomials there, the background is taken from the rows that
  hold no fibre light (farther than ``free_dist``, default 0.8 p, from every
  trace centre: block gaps, and up to 3 p beyond the outer traces), a median
  per segment joined by a shape-preserving cubic (PCHIP), held at or above
  zero (:func:`free_background`), and subtracted from the cut; a Gaussian
  (no constant) is fitted to the core of every trace, within +- p/4 of its
  centre, so no neighbour data enter; all Gaussians of a block (split at
  gaps over 1.5 p) are refitted together on the background-subtracted cut
  (noise-weighted, centre within +- p/4, width 0.3 to p), so the light
  between fibres is shared by the neighbours' own models. A trace is
  accepted where |log10(data/model)| (model = Gaussians + background) stays
  below ``accept`` in every row within +- p/2 (flag 4 otherwise). The
  Gaussian area is then the fibre's 100% EE, and the contamination below
  uses these Gaussians. Known misfit: a flat-topped fibre image leaves a
  ripple of a few percent at each fibre.
* ``fit="window"``, the SMI Paper II extraction-width analysis, steps 1-4
  below:

1. ``ncuts`` cross-cuts are taken along the dispersion, each the median of
   ``2*half + 1`` columns. A cut whose summed signal is below ``min_signal`` of
   the brightest cut, or in which fewer than ``min_fit`` of the traces could be
   fitted, is dropped.
2. Every trace is fitted in each cut with a Gaussian plus a constant inside a
   window of +-pitch/2, pitch being the median distance between adjacent traces
   in that cut. The seed centre is the extraction trace at the cut column. The
   constant is the inter-fiber background that the extraction subtracts.
3. For an aperture ``[lo, hi]`` around a fiber's fitted centre, the
   *contamination* is the Gaussian flux of the ``nneigh`` neighbours on each
   side that falls inside the aperture, divided by all Gaussian flux inside it.
   The neighbours' extended (Lorentzian) wings are not modelled, so the value
   is a lower bound.
   With ``deblend > 0`` the fits are repeated that many times on the cut minus
   the neighbours' Gaussians from the previous pass, so light from the
   neighbours' cores no longer goes into the constant or narrows the fitted
   width; ``deblend = 0`` is the Paper II measurement.
   A fit wider than ``refit_ratio`` times the cut's median width has usually
   met a sloped background (a fiber at the edge of a gap or at a slit end,
   where one side of its window holds no neighbour); it is refitted with a
   Gaussian plus a straight line (flag 1). If that fit is still wider than
   ``max_sigma_ratio`` times the median, its width is limited to that value
   (flag 2), and if no fit converges the fiber is dropped in that cut (flag 3).
   Without this step one such fit can put tens of percent of false
   contamination on the fibers next to it.
   With a ``background`` (the extraction's own background subtraction) the
   fits are made on the flat after that subtraction: a 2D surface is removed
   from the frame, and an apall fit is evaluated per fiber from its sample
   rows and removed inside that fiber's window, as the extraction does.
4. The *enclosed fraction* is ``f_core * [Phi(hi/sigma) - Phi(lo/sigma)]``, with
   ``f_core`` the summed Gaussian flux of the cut over all the flux in the cut
   (the light in the wings); ``core_only`` sets ``f_core = 1``.

:func:`measure` does steps 1-2 once; :func:`fractions` evaluates steps 3-4 for
any aperture, and :func:`width_grid` for a grid of symmetric half-widths, so a
map can be redrawn instantly while the aperture is edited. :func:`width_for_target`
inverts the grid: the largest half-width that keeps the contamination below a
chosen value. :func:`sections`,
:func:`auto_widths` and :func:`apply_to_apertures` work on a grid of slit and
wavelength sections, and the ``write_*`` functions save the products.
"""
from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.optimize import curve_fit
from scipy.special import ndtr

KNOT_INSET_PX = 4.0          # section knots sit this far inside a wavelength section's edges
MAX_LAMBDA_SECTIONS = 25     # two knots per wavelength section, within the 50-knot limit


@dataclass
class Measurement:
    """Gaussian + constant fits of every trace in every kept cut.

    Arrays are (nfib, ncut); NaN marks a fit that failed. ``cols`` are the cut
    columns, ``f_core`` the per-cut core fraction, ``slit`` the slit position
    in arcsec from the slit centre."""
    cols: np.ndarray
    amp: np.ndarray
    mu: np.ndarray
    sigma: np.ndarray
    const: np.ndarray
    f_core: np.ndarray
    pitch: np.ndarray
    slit: np.ndarray
    plate: float
    nneigh: int
    nx: int
    dropped: list
    flags: Optional[np.ndarray] = None   # (nfib, ncut): 0 fit, 1 sloped-background refit, 2 width limited, 3 dropped
    bg_mode: str = "none"                # background removed before the fits: none | surface | fit
    y_trace: Optional[np.ndarray] = None # (nfib, ncut) trace row at each cut (fit centre - trace = profile offset)
    fit: str = "window"                  # ee: fibre-free background + core + joint Gaussians | window: Gaussian + constant in +-pitch/2
    logres: Optional[np.ndarray] = None  # (nfib, ncut) ee: max |log10(data/model)| within +-pitch/2 of the trace
    nseg: Optional[np.ndarray] = None    # (ncut,) ee: fibre-free segments that set the background
    g_frac: Optional[np.ndarray] = None  # (ncut,) ee: Gaussian light / all light of the cut
    bg_frac: Optional[np.ndarray] = None # (ncut,) ee: background light / all light of the cut
    accept: float = float("nan")         # ee: acceptance limit on logres

    @property
    def nfib(self) -> int:
        return self.mu.shape[0]

    @property
    def ncut(self) -> int:
        return self.mu.shape[1]

    @property
    def flux(self) -> np.ndarray:
        """Gaussian flux of every fit, (nfib, ncut)."""
        return self.amp * self.sigma * np.sqrt(2.0 * np.pi)

    def fiber_slit(self) -> np.ndarray:
        """Median slit position of every fiber over the kept cuts (arcsec)."""
        with np.errstate(all="ignore"):
            return np.nanmedian(self.slit, axis=1)


def _gauss_const(y, a, mu, s, b):
    return a * np.exp(-0.5 * ((y - mu) / s) ** 2) + b


def _gauss_line(y, a, mu, s, b, t):
    return a * np.exp(-0.5 * ((y - mu) / s) ** 2) + b + t * (y - mu)


def _fit_one(prof, y0, half_win, ny, s_max=None, linear=False):
    """Gaussian + constant (or + straight line) fit around ``y0``; returns
    ``(amp, mu, sigma, background at mu)`` or None."""
    lo = int(max(0, np.floor(y0 - half_win)))
    hi = int(min(ny, np.ceil(y0 + half_win) + 1))
    if hi - lo < 5:
        return None
    yy = np.arange(lo, hi, dtype=float)
    vv = prof[lo:hi]
    if not np.all(np.isfinite(vv)):
        ok = np.isfinite(vv)
        if ok.sum() < 5:
            return None
        yy, vv = yy[ok], vv[ok]
    b0 = float(np.min(vv))
    a0 = float(np.max(vv) - b0)
    if a0 <= 0:
        return None
    s_hi = 2.0 * half_win if s_max is None else max(0.4, min(2.0 * half_win, float(s_max)))
    s0 = min(max(0.6, half_win / 3.0), 0.9 * s_hi)
    lo_b = [0.0, y0 - half_win / 2.0, 0.3, -np.inf]
    hi_b = [np.inf, y0 + half_win / 2.0, s_hi, np.inf]
    try:
        if linear:
            p, _ = curve_fit(_gauss_line, yy, vv, p0=(a0, y0, s0, b0, 0.0),
                             bounds=(lo_b + [-np.inf], hi_b + [np.inf]), maxfev=800)
            p = p[:4]
        else:
            p, _ = curve_fit(_gauss_const, yy, vv, p0=(a0, y0, s0, b0),
                             bounds=(lo_b, hi_b), maxfev=400)
    except Exception:
        return None
    if not np.all(np.isfinite(p)) or p[0] <= 0:
        return None
    return p


def fit_kwargs(p) -> dict:
    """The fit options of :func:`measure` from an ``extract`` config block."""
    fd = float(getattr(p, "contam_free_dist", 0.0) or 0.0)
    return dict(fit=str(getattr(p, "contam_fit", "ee") or "ee"),
                accept=float(getattr(p, "contam_accept", 0.1)),
                free_dist=(fd if fd > 0 else None))


def describe_fit(m) -> str:
    """A line on the 100% EE fit of a measurement (empty for 'window')."""
    if getattr(m, "fit", "window") != "ee" or m.logres is None:
        return ""
    with np.errstate(all="ignore"):
        nfail = int((m.flags == 4).sum()) if m.flags is not None else 0
        return (f"100% EE fit: background from {int(np.median(m.nseg))} fibre-free segments per cut; "
                f"Gaussians {100 * np.nanmin(m.g_frac):.0f}-{100 * np.nanmax(m.g_frac):.0f}% of the "
                f"light, Gaussians + background {100 * np.nanmin(m.g_frac + m.bg_frac):.1f}-"
                f"{100 * np.nanmax(m.g_frac + m.bg_frac):.1f}%; largest |log10(data/model)| within "
                f"+-pitch/2 {np.nanmax(m.logres):.3f} (median {np.nanmedian(m.logres):.3f}); "
                f"{nfail} trace-cut(s) above the acceptance limit {m.accept:g}")


def background_spec(p, data):
    """The extraction's background subtraction as a ``measure(background=)``
    argument, from an ``extract`` config block ``p`` and the flat ``data``.
    Returns ``(spec or None, description)``."""
    mode = str(getattr(p, "background", "none") or "none").lower()
    if mode == "surface":
        from .background import build_surface, parse_anchors
        anch = parse_anchors(getattr(p, "bg2d_anchors", ""))
        if not anch:
            return None, ("extract.background is 'surface' but no anchors are stored; "
                          "measured without background subtraction")
        surf = build_surface(np.asarray(data, float), anch, nsum=int(p.bg2d_nsum),
                             method=str(p.bg2d_slit_method), order=int(p.bg2d_slit_order))
        return ({"mode": "surface", "image": surf},
                f"after the 2D background surface (anchors at {len(anch)} wavelengths, "
                f"median {np.median(surf):.1f} counts)")
    if mode == "fit":
        from .extract import _parse_sample
        off = [int(v) for v in _parse_sample(p.b_sample)]
        if not off:
            return None, "extract.b_sample is empty; measured without background subtraction"
        return ({"mode": "fit", "offsets": off, "order": int(p.b_order),
                 "function": str(p.b_function), "niterate": int(p.b_niterate),
                 "low": float(p.b_low_reject), "high": float(p.b_high_reject)},
                f"after the apall background (sample {p.b_sample}, {p.b_function} "
                f"order {p.b_order}) under every fiber")
    return None, "no background subtraction (extract.background = none)"


def _apall_rows(prof, y0, rows, spec):
    """apall background of the fiber at ``y0`` evaluated at ``rows`` of a cut
    profile, fitted on the sample offsets exactly as the extraction does."""
    from .extract import _background_coeffs, _bg_basis
    off = np.asarray(spec["offsets"], int)
    jc = np.array([int(round(y0))])
    valid = np.isfinite(prof)[:, None]
    coef = _background_coeffs(np.where(valid, prof[:, None], 0.0), valid, jc, np.array([0]),
                              off, spec["order"], prof.size, spec["niterate"], spec["low"],
                              spec["high"], function=spec["function"])
    A = _bg_basis(np.asarray(rows, float) - jc[0], coef.shape[0] - 1, spec["function"],
                  span=(float(off.min()), float(off.max())))
    return A @ coef[:, 0]


# ---------------------------------------------------------------------------
# 100% EE fit (fit="ee"): fibre-free background, core Gaussians, joint refit
# ---------------------------------------------------------------------------
def free_background(prof, centres, pitch, *, free_dist=None, reach=None, min_rows=3):
    """Background of a cut from the rows that hold no fibre light.

    Rows farther than ``free_dist`` (default 0.8 pitch) from every trace
    centre, and within ``reach`` (default 3 pitch) of the outer traces, form
    the fibre-free segments (block gaps and the rows beyond the slit ends);
    the median of every segment of at least ``min_rows`` rows, placed at the
    segment's centre, is joined by a shape-preserving cubic (PCHIP), held flat
    beyond the outer segments and at or above zero. Returns ``(bg, nseg)``,
    ``bg`` over all rows of the cut."""
    from scipy.interpolate import PchipInterpolator
    prof = np.asarray(prof, float)
    ny = prof.size
    rows = np.arange(ny, dtype=float)
    c = np.sort(np.asarray(centres, float))
    c = c[np.isfinite(c)]
    fd = 0.8 * pitch if free_dist is None else float(free_dist)
    rc = 3.0 * pitch if reach is None else float(reach)
    if c.size == 0:
        return np.zeros(ny), 0
    dist = np.min(np.abs(rows[:, None] - c[None, :]), axis=1)
    free = (dist > fd) & (rows >= c[0] - rc) & (rows <= c[-1] + rc) & np.isfinite(prof)
    idx = np.where(free)[0]
    xs, vs = [], []
    if idx.size:
        runs = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
        for r in runs:
            if r.size >= min_rows:
                xs.append(float(r.mean())); vs.append(float(np.median(prof[r])))
    nseg = len(xs)
    if nseg == 0:
        return np.zeros(ny), 0
    if nseg == 1:
        return np.full(ny, max(vs[0], 0.0)), 1
    f = PchipInterpolator(np.array(xs), np.array(vs), extrapolate=False)
    bg = f(rows)
    bg = np.where(rows < xs[0], vs[0], bg)
    bg = np.where(rows > xs[-1], vs[-1], bg)
    return np.clip(bg, 0.0, None), nseg


def _gauss(y, a, mu, s):
    return a * np.exp(-0.5 * ((y - mu) / s) ** 2)


def _fit_core(prof, y0, pitch, ny):
    """Gaussian (no constant) fitted to the core of a trace: rows within
    +- pitch/4 of ``y0``. Returns (amp, mu, sigma) or None."""
    hw = 0.25 * pitch
    lo, hi = int(max(0, np.ceil(y0 - hw))), int(min(ny - 1, np.floor(y0 + hw)))
    yy = np.arange(lo, hi + 1, dtype=float)
    vv = prof[lo:hi + 1]
    ok = np.isfinite(vv)
    if ok.sum() < 3:
        return None
    yy, vv = yy[ok], vv[ok]
    a0 = float(np.max(vv))
    if a0 <= 0:
        return None
    try:
        p, _ = curve_fit(_gauss, yy, vv, p0=(a0, y0, 0.25 * pitch),
                         bounds=([0.0, y0 - hw, 0.3], [np.inf, y0 + hw, pitch]), maxfev=600)
    except Exception:
        return None
    return p if np.all(np.isfinite(p)) and p[0] > 0 else None


def _fit_group(prof, rows, a0, mu0, s0, seeds, pitch, w):
    """All Gaussians of a group fitted together on ``prof[rows]``
    (noise-weighted by ``w``), centres within +- pitch/4 of the seeds, widths
    0.3 to pitch."""
    from scipy.optimize import least_squares
    n = a0.size
    y = rows.astype(float)
    z = prof[rows]
    ok = np.isfinite(z)
    y, z, ww = y[ok], z[ok], w[rows][ok]

    def model_terms(p):
        a, m, s = p[:n], p[n:2 * n], p[2 * n:]
        u = (y[:, None] - m[None, :]) / s[None, :]
        e = np.exp(-0.5 * u ** 2)
        return a, m, s, u, e

    def resid(p):
        a, m, s, u, e = model_terms(p)
        return ww * (z - e @ a)

    def jac(p):
        a, m, s, u, e = model_terms(p)
        J = np.hstack([e, e * a[None, :] * u / s[None, :], e * a[None, :] * u ** 2 / s[None, :]])
        return -ww[:, None] * J

    hw = 0.25 * pitch
    lb = np.r_[np.zeros(n), seeds - hw, np.full(n, 0.3)]
    ub = np.r_[np.full(n, np.inf), seeds + hw, np.full(n, pitch)]
    x0 = np.clip(np.r_[a0, mu0, s0], lb + 1e-9, np.where(np.isfinite(ub), ub - 1e-9, ub))
    sol = least_squares(resid, x0, jac=jac, bounds=(lb, ub), x_scale="jac", max_nfev=200)
    return sol.x[:n], sol.x[n:2 * n], sol.x[2 * n:]


def _measure_cut_ee(prof, seeds, ny, *, free_dist=None, reach=None, accept=0.1,
                    gap_ratio=1.5):
    """The 100% EE fit of a cut (module notes, ``fit='ee'``). ``seeds`` the
    trace centres at the cut (any order). Returns dict of per-trace arrays in
    the order of ``seeds`` (amp, mu, sigma, bg_at_mu, logres, flag) and the
    cut's pitch, background, segment count and Gaussian fraction."""
    nfib = seeds.size
    order = np.argsort(seeds)
    s_sorted = seeds[order]
    inside = (s_sorted >= 0) & (s_sorted < ny)
    p = float(np.median(np.diff(s_sorted)))
    bg, nseg = free_background(prof, s_sorted[inside], p, free_dist=free_dist, reach=reach)
    d = prof - bg
    A = np.full(nfib, np.nan); M = A.copy(); S = A.copy(); flag = np.zeros(nfib, np.int8)
    for i in order:
        if not (0 <= seeds[i] < ny):
            continue
        r = _fit_core(d, seeds[i], p, ny)
        if r is None:
            flag[i] = 3
        else:
            A[i], M[i], S[i] = r
    w = 1.0 / np.sqrt(np.clip(np.nan_to_num(prof), 0.0, None) + 1.0)
    # groups split at the block gaps
    srt = [i for i in order if np.isfinite(A[i])]
    if srt:
        sv = seeds[srt]
        cuts_at = np.where(np.diff(sv) > gap_ratio * p)[0] + 1
        for grp in np.split(np.array(srt), cuts_at):
            sg = seeds[grp]
            r0 = int(max(0, np.floor(sg.min() - p))); r1 = int(min(ny - 1, np.ceil(sg.max() + p)))
            try:
                a_, m_, s_ = _fit_group(d, np.arange(r0, r1 + 1), A[grp], M[grp], S[grp], sg, p, w)
                A[grp], M[grp], S[grp] = a_, m_, s_
            except Exception:
                pass
    rows = np.arange(ny, dtype=float)
    ok = np.isfinite(A)
    model = np.zeros(ny)
    for i in np.where(ok)[0]:
        model += _gauss(rows, A[i], M[i], S[i])
    # acceptance on the cut as measured: data against Gaussians + background
    full = model + bg
    logres = np.full(nfib, np.nan)
    for i in np.where(ok)[0]:
        sel = (np.abs(rows - M[i]) <= 0.5 * p) & np.isfinite(prof) & (prof > 0) & (full > 0)
        if sel.sum() >= 3:
            logres[i] = float(np.max(np.abs(np.log10(prof[sel] / full[sel]))))
    flag[ok & np.isfinite(logres) & (logres >= accept)] = 4
    lo_r = int(max(0, np.nanmin(s_sorted[inside]) - p)) if inside.any() else 0
    hi_r = int(min(ny, np.nanmax(s_sorted[inside]) + p + 1)) if inside.any() else ny
    tot = float(np.nansum(d[lo_r:hi_r]))
    gsum = float(np.nansum(A[ok] * S[ok]) * np.sqrt(2 * np.pi))
    bg_mu = np.full(nfib, np.nan)
    bg_mu[ok] = np.interp(M[ok], rows, bg)
    return dict(amp=A, mu=M, sigma=S, bg_mu=bg_mu, logres=logres, flag=flag, pitch=p,
                bg=bg, nseg=nseg, f_core=(np.clip(gsum / tot, 0.0, 1.0) if tot > 0 else np.nan),
                signal=float(np.nansum(prof[lo_r:hi_r])),
                light=float(np.nansum(prof[lo_r:hi_r])),
                bg_light=float(np.nansum(bg[lo_r:hi_r])), g_light=gsum)


def measure(data, coeffs, *, ncuts: int = 15, half: int = 20, nneigh: int = 3,
            min_signal: float = 0.05, min_fit: float = 0.95, plate: float = 1.0,
            col_range: Optional[tuple] = None, deblend: int = 0,
            refit_ratio: Optional[float] = 1.4, max_sigma_ratio: float = 1.8,
            background: Optional[dict] = None, progress=None, fit: str = "ee",
            free_dist: Optional[float] = None, reach: Optional[float] = None,
            accept: float = 0.1) -> Measurement:
    """Fit every trace in ``ncuts`` cross-cuts of ``data`` (a flat).

    ``coeffs`` are the extraction trace polynomials (np.polyval convention, one
    row per fiber, ordered along the slit). ``plate`` converts detector rows to
    arcsec along the slit. ``refit_ratio`` (None to switch off) and
    ``max_sigma_ratio`` control the refit of wide fits (module notes, step 2).
    ``background`` is the extraction's background subtraction, from
    :func:`background_spec` (None: the flat as it is).
    ``progress(k, n)`` is called after each cut.

    ``fit`` = ``"ee"`` (default): the 100% EE fit (module notes): background
    from the fibre-free rows (:func:`free_background`, ``free_dist`` and
    ``reach``), a Gaussian per trace on its core (+- pitch/4), all Gaussians of
    a block refitted together, acceptance ``|log10(data/model)| < accept``
    within +- pitch/2 of every trace (flag 4 where not met). An apall
    ``background`` is not used with this fit (the fibre-free background takes
    its place); a surface is subtracted first. ``deblend``, ``refit_ratio``
    and ``max_sigma_ratio`` act on ``fit="window"`` alone, the Gaussian +
    constant in +- pitch/2 of SMI Paper II."""
    fit = str(fit or "ee").lower()
    if fit not in ("ee", "window"):
        raise ValueError(f"fit must be 'ee' or 'window', not {fit!r}")
    if fit == "ee":
        return _measure_ee(data, coeffs, ncuts=ncuts, half=half, nneigh=nneigh,
                           min_signal=min_signal, min_fit=min_fit, plate=plate,
                           col_range=col_range, background=background, progress=progress,
                           free_dist=free_dist, reach=reach, accept=accept)
    d = np.asarray(data, float)
    bg_mode = str((background or {}).get("mode", "none"))
    if bg_mode == "surface":
        d = d - np.asarray(background["image"], float)
    ny, nx = d.shape
    coeffs = np.asarray(coeffs, float)
    nfib = len(coeffs)
    if nfib < 2:
        raise ValueError("contamination needs at least two traced fibers")
    a, b = col_range if col_range else (half, nx - half - 1)
    cols_all = np.unique(np.linspace(a, b, int(ncuts)).round().astype(int))
    amp = np.full((nfib, cols_all.size), np.nan)
    mu, sig, cst = amp.copy(), amp.copy(), amp.copy()
    fcore = np.full(cols_all.size, np.nan)
    pitch = np.full(cols_all.size, np.nan)
    signal = np.zeros(cols_all.size)
    flags = np.zeros((nfib, cols_all.size), np.int8)
    ytr = np.full((nfib, cols_all.size), np.nan)
    for k, c in enumerate(cols_all):
        c0, c1 = max(0, c - half), min(nx, c + half + 1)
        prof = np.nanmedian(d[:, c0:c1], axis=1)
        seeds = np.array([np.polyval(cc, c) for cc in coeffs])
        ytr[:, k] = seeds
        order = np.argsort(seeds)
        p_med = float(np.median(np.diff(seeds[order])))
        pitch[k] = p_med
        bgw = {}                                     # apall: fiber -> (row0, background rows)
        if bg_mode == "fit":
            for i in range(nfib):
                if 0 <= seeds[i] < ny:
                    r0 = int(max(0, np.floor(seeds[i] - p_med)))
                    r1 = int(min(ny, np.ceil(seeds[i] + p_med) + 1))
                    bgw[i] = (r0, _apall_rows(prof, seeds[i], np.arange(r0, r1), background))

        def prof_of(i, base=prof, bgw=bgw):
            if i not in bgw:
                return base
            r0, b = bgw[i]
            out = base.copy(); out[r0:r0 + b.size] -= b
            return out

        for i in range(nfib):
            if not (0 <= seeds[i] < ny):
                continue
            p = _fit_one(prof_of(i), seeds[i], 0.5 * p_med, ny)
            if p is not None:
                amp[i, k], mu[i, k], sig[i, k], cst[i, k] = p
        yy = np.arange(ny, dtype=float)
        s_max = None
        if refit_ratio and np.isfinite(sig[:, k]).sum() >= 3:
            s_med = float(np.nanmedian(sig[:, k]))
            s_max = float(max_sigma_ratio) * s_med
            for i in np.where(sig[:, k] > float(refit_ratio) * s_med)[0]:   # sloped background
                p = _fit_one(prof_of(i), seeds[i], 0.5 * p_med, ny, linear=True)
                flags[i, k] = 1
                if p is None or p[2] > s_max:
                    p = _fit_one(prof_of(i), seeds[i], 0.5 * p_med, ny, s_max=s_max, linear=True)
                    flags[i, k] = 2
                if p is not None:
                    amp[i, k], mu[i, k], sig[i, k], cst[i, k] = p
                else:
                    amp[i, k] = mu[i, k] = sig[i, k] = cst[i, k] = np.nan; flags[i, k] = 3
        for _ in range(max(0, int(deblend))):        # refit on the cut minus the neighbours' cores
            ok = np.isfinite(mu[:, k])
            prev = (amp[:, k].copy(), mu[:, k].copy(), sig[:, k].copy())
            for i in range(nfib):
                if not ok[i]:
                    continue
                lo_w = int(max(0, np.floor(prev[1][i] - p_med)))
                hi_w = int(min(ny, np.ceil(prev[1][i] + p_med) + 1))
                model = np.zeros(hi_w - lo_w)
                for j in range(max(0, i - nneigh), min(nfib, i + nneigh + 1)):
                    if j != i and ok[j]:
                        model += prev[0][j] * np.exp(-0.5 * ((yy[lo_w:hi_w] - prev[1][j]) / prev[2][j]) ** 2)
                clean = prof_of(i).copy()
                clean[lo_w:hi_w] = clean[lo_w:hi_w] - model
                p = _fit_one(clean, prev[1][i], 0.5 * p_med, ny, s_max=s_max,
                             linear=bool(flags[i, k]))
                if p is not None:
                    amp[i, k], mu[i, k], sig[i, k], cst[i, k] = p
        good = np.isfinite(mu[:, k])
        if good.any():
            ylo = int(max(0, np.nanmin(mu[good, k]) - p_med))
            yhi = int(min(ny, np.nanmax(mu[good, k]) + p_med + 1))
            seg = prof[ylo:yhi]
            if bg_mode == "fit":                     # each fiber's share of the cut, minus its background
                gi = np.where(good)[0]
                mus = mu[gi, k]; srt = np.argsort(mus); gi, mus = gi[srt], mus[srt]
                mid = 0.5 * (mus[1:] + mus[:-1])
                lo_e = np.maximum(np.concatenate([[mus[0] - 0.5 * p_med], mid]), mus - 0.5 * p_med)
                hi_e = np.minimum(np.concatenate([mid, [mus[-1] + 0.5 * p_med]]), mus + 0.5 * p_med)
                total = 0.0
                for i, a_, b_ in zip(gi, lo_e, hi_e):
                    r0, r1 = int(max(0, np.ceil(a_))), int(min(ny, np.ceil(b_)))
                    total += float(np.nansum(prof_of(i)[r0:r1]))
            else:
                total = float(np.nansum(seg))        # all the light in the cut (after a surface, if any)
            core = float(np.nansum(amp[good, k] * sig[good, k]) * np.sqrt(2 * np.pi))
            fcore[k] = np.clip(core / total, 0.0, 1.0) if total > 0 else np.nan
            signal[k] = float(np.nansum(seg))
        if progress is not None:
            progress(k + 1, cols_all.size)
    keep = np.ones(cols_all.size, bool)
    dropped = []
    smax = signal.max() if signal.size else 0.0
    for k, c in enumerate(cols_all):
        frac_fit = float(np.isfinite(mu[:, k]).mean())
        if smax <= 0 or signal[k] < min_signal * smax:
            keep[k] = False; dropped.append((int(c), "low signal"))
        elif frac_fit < min_fit:
            keep[k] = False; dropped.append((int(c), f"only {100 * frac_fit:.0f}% of traces fitted"))
    if not keep.any():
        raise ValueError("contamination: no usable cross-cut (all below the signal "
                         "or fit-fraction limits)")
    mu_k = mu[:, keep]
    with np.errstate(all="ignore"):
        y_ref = 0.5 * (np.nanmin(np.nanmedian(mu_k, axis=1)) + np.nanmax(np.nanmedian(mu_k, axis=1)))
    return Measurement(cols=cols_all[keep], amp=amp[:, keep], mu=mu_k, sigma=sig[:, keep],
                       const=cst[:, keep], f_core=fcore[keep], pitch=pitch[keep],
                       slit=(mu_k - y_ref) * float(plate), plate=float(plate),
                       nneigh=int(nneigh), nx=int(nx), dropped=dropped, flags=flags[:, keep],
                       bg_mode=bg_mode, y_trace=ytr[:, keep])


def _measure_ee(data, coeffs, *, ncuts, half, nneigh, min_signal, min_fit, plate,
                col_range, background, progress, free_dist, reach, accept) -> Measurement:
    d = np.asarray(data, float)
    bg_mode = "free"
    if str((background or {}).get("mode", "none")) == "surface":
        d = d - np.asarray(background["image"], float)
        bg_mode = "surface+free"
    ny, nx = d.shape
    coeffs = np.asarray(coeffs, float)
    nfib = len(coeffs)
    if nfib < 2:
        raise ValueError("contamination needs at least two traced fibers")
    a, b = col_range if col_range else (half, nx - half - 1)
    cols_all = np.unique(np.linspace(a, b, int(ncuts)).round().astype(int))
    nc = cols_all.size
    amp = np.full((nfib, nc), np.nan)
    mu, sig, cst, lres = amp.copy(), amp.copy(), amp.copy(), amp.copy()
    flags = np.zeros((nfib, nc), np.int8)
    ytr = np.full((nfib, nc), np.nan)
    fcore = np.full(nc, np.nan); pitch = np.full(nc, np.nan); signal = np.zeros(nc)
    nseg = np.zeros(nc, int); gfr = np.full(nc, np.nan); bfr = np.full(nc, np.nan)
    for k, c in enumerate(cols_all):
        c0, c1 = max(0, c - half), min(nx, c + half + 1)
        prof = np.nanmedian(d[:, c0:c1], axis=1)
        seeds = np.array([np.polyval(cc, c) for cc in coeffs])
        ytr[:, k] = seeds
        r = _measure_cut_ee(prof, seeds, ny, free_dist=free_dist, reach=reach, accept=accept)
        amp[:, k], mu[:, k], sig[:, k], cst[:, k] = r["amp"], r["mu"], r["sigma"], r["bg_mu"]
        lres[:, k] = r["logres"]; flags[:, k] = r["flag"]
        pitch[k] = r["pitch"]; fcore[k] = r["f_core"]; signal[k] = r["signal"]; nseg[k] = r["nseg"]
        if r["light"] > 0:
            gfr[k] = r["g_light"] / r["light"]; bfr[k] = r["bg_light"] / r["light"]
        if progress is not None:
            progress(k + 1, nc)
    keep = np.ones(nc, bool)
    dropped = []
    smax = signal.max() if signal.size else 0.0
    for k, c in enumerate(cols_all):
        frac_fit = float(np.isfinite(mu[:, k]).mean())
        if smax <= 0 or signal[k] < min_signal * smax:
            keep[k] = False; dropped.append((int(c), "low signal"))
        elif frac_fit < min_fit:
            keep[k] = False; dropped.append((int(c), f"only {100 * frac_fit:.0f}% of traces fitted"))
    if not keep.any():
        raise ValueError("contamination: no usable cross-cut (all below the signal "
                         "or fit-fraction limits)")
    mu_k = mu[:, keep]
    with np.errstate(all="ignore"):
        y_ref = 0.5 * (np.nanmin(np.nanmedian(mu_k, axis=1)) + np.nanmax(np.nanmedian(mu_k, axis=1)))
    return Measurement(cols=cols_all[keep], amp=amp[:, keep], mu=mu_k, sigma=sig[:, keep],
                       const=cst[:, keep], f_core=fcore[keep], pitch=pitch[keep],
                       slit=(mu_k - y_ref) * float(plate), plate=float(plate),
                       nneigh=int(nneigh), nx=int(nx), dropped=dropped, flags=flags[:, keep],
                       bg_mode=bg_mode, y_trace=ytr[:, keep], fit="ee", logres=lres[:, keep],
                       nseg=nseg[keep], g_frac=gfr[keep], bg_frac=bfr[keep], accept=float(accept))


def fractions(m: Measurement, lo, hi, *, core_only: bool = False):
    """``(contamination, enclosed)`` for apertures ``[mu + lo, mu + hi]``.

    ``lo`` and ``hi`` broadcast to (nfib, ncut) (offsets from the fitted centre,
    lo < 0 < hi). Both results are (nfib, ncut) fractions; NaN where the fiber
    was not fitted in that cut."""
    lo = np.broadcast_to(np.asarray(lo, float), m.mu.shape)
    hi = np.broadcast_to(np.asarray(hi, float), m.mu.shape)
    F = m.flux
    own = F * (ndtr(hi / m.sigma) - ndtr(lo / m.sigma))
    a_abs, b_abs = m.mu + lo, m.mu + hi
    neigh = np.zeros_like(own)
    n = m.nfib
    for d in range(1, m.nneigh + 1):
        for sgn in (-1, 1):
            j0, j1 = (d, n) if sgn < 0 else (0, n - d)        # rows i that have neighbour i+sgn*d
            i_idx = np.arange(j0, j1)
            j_idx = i_idx + sgn * d
            Fj, mj, sj = F[j_idx], m.mu[j_idx], m.sigma[j_idx]
            part = Fj * (ndtr((b_abs[i_idx] - mj) / sj) - ndtr((a_abs[i_idx] - mj) / sj))
            neigh[i_idx] += np.where(np.isfinite(part), part, 0.0)
    with np.errstate(all="ignore"):
        cont = neigh / (own + neigh)
        fcore = np.ones(m.ncut) if core_only else m.f_core
        encl = fcore[None, :] * (own / F)
    bad = ~np.isfinite(m.mu)
    cont[bad] = np.nan; encl[bad] = np.nan
    return cont, encl


def width_grid(m: Measurement, widths, *, core_only: bool = False):
    """Contamination and enclosed fraction for symmetric half-widths ``widths``:
    two arrays (nfib, ncut, nw)."""
    widths = np.asarray(widths, float)
    C = np.empty(m.mu.shape + (widths.size,))
    E = np.empty_like(C)
    for k, w in enumerate(widths):
        C[..., k], E[..., k] = fractions(m, -w, w, core_only=core_only)
    return C, E


def at_widths(grid, widths, W):
    """Interpolate a (nfib, ncut, nw) grid at per-(fiber, cut) half-widths ``W``."""
    widths = np.asarray(widths, float)
    W = np.clip(np.broadcast_to(np.asarray(W, float), grid.shape[:2]), widths[0], widths[-1])
    t = (W - widths[0]) / (widths[1] - widths[0])
    i0 = np.clip(np.floor(t).astype(int), 0, widths.size - 2)
    f = t - i0
    g0 = np.take_along_axis(grid, i0[..., None], axis=2)[..., 0]
    g1 = np.take_along_axis(grid, (i0 + 1)[..., None], axis=2)[..., 0]
    return g0 * (1 - f) + g1 * f


def _crossing(curve, widths, t):
    """Largest half-width at which a rising ``curve`` (last axis over ``widths``)
    is still below ``t``, interpolated between grid widths. ``t`` broadcasts
    to ``curve.shape[:-1]``. NaN where the curve has no data; the smallest
    width where even that is above ``t``; the largest where nothing is."""
    widths = np.asarray(widths, float)
    curve = np.asarray(curve, float)
    t = np.broadcast_to(np.asarray(t, float), curve.shape[:-1])
    ok = np.all(np.isfinite(curve), axis=-1) & np.isfinite(t)
    cv = np.where(np.isfinite(curve), curve, np.inf)
    above = cv >= t[..., None]
    k = np.argmax(above, axis=-1)                       # first width at or above t
    none_above = ~np.any(above, axis=-1)
    km1 = np.clip(k - 1, 0, widths.size - 1)
    c0 = np.take_along_axis(cv, km1[..., None], -1)[..., 0]
    c1 = np.take_along_axis(cv, k[..., None], -1)[..., 0]
    with np.errstate(all="ignore"):
        f = np.clip((t - c0) / (c1 - c0), 0.0, 1.0)
    w = widths[km1] + np.where(np.isfinite(f), f, 0.0) * (widths[k] - widths[km1])
    w = np.where(k == 0, widths[0], w)
    w = np.where(none_above, widths[-1], w)
    return np.where(ok, w, np.nan)


def width_for_target(C, widths, target):
    """Per (fiber, cut), the largest symmetric half-width whose contamination
    stays below ``target`` (a fraction, scalar or (nfib, ncut)), from a
    :func:`width_grid` result ``C``."""
    return _crossing(C, widths, target)


def fiber_widths(C, widths, cut_zone, n_lambda, target):
    """Per fiber and wavelength section, the largest half-width whose median
    contamination over that fiber's cuts in the section stays below
    ``target`` ((nfib, n_lambda) or scalar). Returns (nfib, n_lambda)."""
    nfib = C.shape[0]
    T = np.broadcast_to(np.asarray(target, float), (nfib, n_lambda))
    out = np.full((nfib, n_lambda), np.nan)
    for zl in range(n_lambda):
        ci = np.where(cut_zone == zl)[0]
        if not ci.size:
            continue
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                med = np.nanmedian(C[:, ci, :], axis=1)
        out[:, zl] = _crossing(med, widths, T[:, zl])
    return out


def section_contamination(C, widths, W_sec, fib_zone, cut_zone):
    """Median contamination of every section at its half-width."""
    widths = np.asarray(widths, float)
    n_slit, n_lambda = W_sec.shape
    out = np.full((n_slit, n_lambda), np.nan)
    for zs in range(n_slit):
        for zl in range(n_lambda):
            v = section_stats(C, fib_zone, cut_zone, zs, zl).reshape(-1, widths.size)
            v = v[np.all(np.isfinite(v), axis=1)]
            if v.size:
                out[zs, zl] = float(np.interp(W_sec[zs, zl], widths, np.median(v, axis=0)))
    return out


# ---------------------------------------------------------------------------
# sections of the slit x wavelength plane
# ---------------------------------------------------------------------------
def sections(m: Measurement, n_slit: int, n_lambda: int, *, fold: bool = True):
    """Assign fibers to slit sections and cuts to wavelength sections.

    Slit sections have equal width in slit position, or in its absolute value
    when ``fold`` (both halves pooled, section 1 at the slit centre). Wavelength
    sections split the detector columns into ``n_lambda`` equal parts. Returns
    ``(fib_zone (nfib,), cut_zone (ncut,), slit_edges, col_edges)``."""
    n_slit = max(1, int(n_slit)); n_lambda = max(1, min(MAX_LAMBDA_SECTIONS, int(n_lambda)))
    s = m.fiber_slit()
    v = np.abs(s) if fold else s
    vmin = 0.0 if fold else np.nanmin(v)
    vmax = np.nanmax(v)
    slit_edges = np.linspace(vmin, vmax, n_slit + 1)
    fz = np.clip(np.searchsorted(slit_edges, v, side="right") - 1, 0, n_slit - 1)
    fz = np.where(np.isfinite(v), fz, -1)
    col_edges = np.linspace(0, m.nx, n_lambda + 1)
    cz = np.clip(np.searchsorted(col_edges, m.cols, side="right") - 1, 0, n_lambda - 1)
    return fz.astype(int), cz.astype(int), slit_edges, col_edges


def section_width_map(W_sec, fib_zone, cut_zone, default):
    """Per-(fiber, cut) half-width from a (n_slit, n_lambda) section table."""
    W = np.full((fib_zone.size, cut_zone.size), float(default))
    ok = fib_zone >= 0
    W[ok] = W_sec[fib_zone[ok]][:, cut_zone]
    return W


def section_stats(values, fib_zone, cut_zone, zs, zl):
    """Finite values of a (nfib, ncut[, nw]) array inside one section."""
    fi = np.where(fib_zone == zs)[0]
    ci = np.where(cut_zone == zl)[0]
    if not fi.size or not ci.size:
        return values[:0, :0]
    return values[np.ix_(fi, ci)]


def auto_widths(C, widths, fib_zone, cut_zone, n_slit, n_lambda, threshold, *,
                stat: str = "median"):
    """Per section, the largest half-width whose contamination statistic over
    the section's fibers and cuts stays below ``threshold`` (a fraction, scalar
    or one per section), interpolated between grid widths and rounded down to
    0.05 px. ``stat`` is ``median`` or a percentile such as ``p84``. Sections
    with no data keep NaN; a section above the threshold at every width gets
    the smallest width."""
    widths = np.asarray(widths, float)
    T = np.broadcast_to(np.asarray(threshold, float), (n_slit, n_lambda))
    out = np.full((n_slit, n_lambda), np.nan)
    for zs in range(n_slit):
        for zl in range(n_lambda):
            v = section_stats(C, fib_zone, cut_zone, zs, zl).reshape(-1, widths.size)
            v = v[np.all(np.isfinite(v), axis=1)]
            if not v.size:
                continue
            q = np.median(v, axis=0) if stat == "median" else np.percentile(v, float(stat.lstrip("p")), axis=0)
            w = float(_crossing(q, widths, T[zs, zl]))
            out[zs, zl] = max(widths[0], np.floor(w * 20.0 + 1e-6) / 20.0)
    return out


def apply_to_apertures(apset, W_sec, fib_zone, col_edges, *, keep_centre: bool = True,
                       W_fib=None):
    """Write a section table of half-widths into an :class:`ApertureSet`.

    A fiber gets its slit section's widths: with one wavelength section, the
    same symmetric aperture at every wavelength; otherwise two knots inside each
    wavelength section (``KNOT_INSET_PX`` from its edges), so the width is
    constant inside a section and ramps over a few pixels between sections.
    The fiber's current centre offset is kept. ``W_fib`` ((nfib, n_lambda),
    optional) gives fibers their own widths instead of their section's.
    Returns the number of fibers set."""
    n_slit, n_lambda = W_sec.shape
    n = 0
    for i in range(apset.nfib):
        z = int(fib_zone[i]) if i < fib_zone.size else -1
        if W_fib is not None and i < len(W_fib) and np.all(np.isfinite(W_fib[i])):
            row = np.asarray(W_fib[i], float)
        elif z >= 0 and np.all(np.isfinite(W_sec[z])):
            row = np.asarray(W_sec[z], float)
        else:
            continue
        if keep_centre:
            cols_c = 0.5 * (col_edges[:-1] + col_edges[1:])
            centres = [apset.at(i, c)[0] for c in cols_c]
        else:
            centres = [0.0] * n_lambda
        if n_lambda == 1:
            w = float(row[0])
            apset.set_uniform(i, centres[0], -w, w)
        else:
            apset.reset(i)
            for zl in range(n_lambda):
                w = float(row[zl])
                a = col_edges[zl] + KNOT_INSET_PX
                b = col_edges[zl + 1] - KNOT_INSET_PX
                apset.set_knot(i, a, centres[zl], -w, w)
                apset.set_knot(i, b, centres[zl], -w, w)
        n += 1
    return n


# ---------------------------------------------------------------------------
# products
# ---------------------------------------------------------------------------
def save_measurement(m: Measurement, path: str) -> str:
    np.savez(path, cols=m.cols, amp=m.amp, mu=m.mu, sigma=m.sigma, const=m.const,
             f_core=m.f_core, pitch=m.pitch, slit=m.slit, plate=m.plate,
             nneigh=m.nneigh, nx=m.nx,
             flags=m.flags if m.flags is not None else np.zeros(m.mu.shape, np.int8),
             bg_mode=m.bg_mode,
             y_trace=m.y_trace if m.y_trace is not None else np.full(m.mu.shape, np.nan),
             fit=m.fit, accept=m.accept,
             **({} if m.logres is None else dict(logres=m.logres, nseg=m.nseg,
                                                  g_frac=m.g_frac, bg_frac=m.bg_frac)))
    return path


def load_measurement(path: str) -> Measurement:
    z = np.load(path)
    return Measurement(cols=z["cols"], amp=z["amp"], mu=z["mu"], sigma=z["sigma"],
                       const=z["const"], f_core=z["f_core"], pitch=z["pitch"],
                       slit=z["slit"], plate=float(z["plate"]), nneigh=int(z["nneigh"]),
                       nx=int(z["nx"]), dropped=[],
                       flags=z["flags"] if "flags" in z.files else np.zeros(z["mu"].shape, np.int8),
                       bg_mode=str(z["bg_mode"]) if "bg_mode" in z.files else "none",
                       y_trace=(z["y_trace"] if "y_trace" in z.files and np.isfinite(z["y_trace"]).any()
                                else None),
                       fit=str(z["fit"]) if "fit" in z.files else "window",
                       logres=z["logres"] if "logres" in z.files else None,
                       nseg=z["nseg"] if "nseg" in z.files else None,
                       g_frac=z["g_frac"] if "g_frac" in z.files else None,
                       bg_frac=z["bg_frac"] if "bg_frac" in z.files else None,
                       accept=float(z["accept"]) if "accept" in z.files else float("nan"))


def write_table(m: Measurement, cont, encl, W, path: str) -> str:
    """One row per fiber and cut: position, fit, aperture half-width, contamination
    and enclosed fraction (fibers numbered from 1)."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["fiber", "column", "slit_arcsec", "centre_px", "sigma_px", "gauss_flux",
                    "background", "half_width_px", "contamination", "enclosed", "fit_flag"])
        F = m.flux
        fl = m.flags if m.flags is not None else np.zeros(m.mu.shape, np.int8)
        for i in range(m.nfib):
            for k in range(m.ncut):
                if not np.isfinite(m.mu[i, k]):
                    continue
                w.writerow([i + 1, int(m.cols[k]), f"{m.slit[i, k]:.3f}", f"{m.mu[i, k]:.3f}",
                            f"{m.sigma[i, k]:.3f}", f"{F[i, k]:.6g}", f"{m.const[i, k]:.6g}",
                            f"{float(W[i, k]):.3f}", f"{cont[i, k]:.5f}", f"{encl[i, k]:.5f}",
                            int(fl[i, k])])
    return path


def write_cumulative(C, E, widths, path: str) -> str:
    """Median and 5-16-84-95 percentiles of contamination and enclosed fraction
    against half-width, over every fiber and cut (as in extractionwidth.py)."""
    widths = np.asarray(widths, float)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["half_width_px", "cont_median", "cont_p5", "cont_p16", "cont_p84", "cont_p95",
                    "encl_median", "encl_p5", "encl_p16", "encl_p84", "encl_p95"])
        for k, hw in enumerate(widths):
            c = C[..., k][np.isfinite(C[..., k])]
            e = E[..., k][np.isfinite(E[..., k])]
            pc = np.percentile(c, [50, 5, 16, 84, 95]) if c.size else [np.nan] * 5
            pe = np.percentile(e, [50, 5, 16, 84, 95]) if e.size else [np.nan] * 5
            w.writerow([f"{hw:.3f}"] + [f"{v:.5f}" for v in pc] + [f"{v:.5f}" for v in pe])
    return path


def write_sections(W_sec, C_now, E_now, fib_zone, cut_zone, slit_edges, col_edges, path: str,
                   *, fold: bool = True) -> str:
    """One row per section: its slit and column range, half-width, and the median
    and 84th-percentile contamination and median enclosed fraction there."""
    n_slit, n_lambda = W_sec.shape
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["slit_section", "lambda_section", "slit_from_arcsec", "slit_to_arcsec",
                    "slit_folded", "col_from", "col_to", "half_width_px", "n_fibers",
                    "cont_median", "cont_p84", "encl_median"])
        for zs in range(n_slit):
            for zl in range(n_lambda):
                c = section_stats(C_now, fib_zone, cut_zone, zs, zl)
                e = section_stats(E_now, fib_zone, cut_zone, zs, zl)
                c = c[np.isfinite(c)]; e = e[np.isfinite(e)]
                w.writerow([zs + 1, zl + 1, f"{slit_edges[zs]:.2f}", f"{slit_edges[zs + 1]:.2f}",
                            int(bool(fold)), int(round(col_edges[zl])), int(round(col_edges[zl + 1])),
                            f"{W_sec[zs, zl]:.3f}", int((fib_zone == zs).sum()),
                            f"{np.median(c):.5f}" if c.size else "", f"{np.percentile(c, 84):.5f}" if c.size else "",
                            f"{np.median(e):.5f}" if e.size else ""])
    return path


def default_paths(out_dir: str, stem: str = "contamination"):
    return {k: os.path.join(out_dir, f"{stem}{suffix}") for k, suffix in (
        ("npz", "_fits.npz"), ("table", "_table.csv"), ("cumulative", "_cumulative.csv"),
        ("sections", "_sections.csv"), ("png", "_map.png"))}
