"""
fibra.core.background
---------------------
Global 2D scattered-light background, built from anchor points picked in the
fiber gaps at a handful of wavelengths.

Why a surface rather than the per-aperture ``apall`` background: on a densely
packed fiber slit the gaps between traces are only a few pixels wide, so a
per-aperture fit sees almost no clean background and is easily contaminated by
the wings of a bright neighbour. Sampling the true inter-fiber floor at chosen
locations -- and only at locations a human has confirmed sit in a gap -- gives a
far more stable estimate, and scattered light varies slowly enough with both
slit position and wavelength that interpolating between a few sampled columns
reproduces it.

The model is separable in practice, not in principle: at each sampled column a
smooth curve is fitted through that column's anchors (the slit direction), and
those curves are then interpolated across dispersion row by row. Anchors are
picked per column, so a gap that closes at one wavelength can simply be dropped
there.
"""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np


def sample_columns(nx: int, ncol: int = 5, frac_lo: float = 0.1,
                   frac_hi: float = 0.9) -> np.ndarray:
    """``ncol`` evenly spaced dispersion columns across the useful detector width."""
    ncol = int(max(2, ncol))
    return np.round(np.linspace(frac_lo, frac_hi, ncol) * (nx - 1)).astype(int)


def column_profile(data: np.ndarray, col: int, nsum: int = 11) -> np.ndarray:
    """Spatial profile at ``col``, summed over ``nsum`` columns (median-combined)."""
    nx = data.shape[1]
    h = max(0, int(nsum) // 2)
    lo, hi = max(0, int(col) - h), min(nx, int(col) + h + 1)
    return np.nanmedian(data[:, lo:hi], axis=1)


def snap_to_minimum(prof: np.ndarray, y: float, snap: int = 10) -> int:
    """Nearest local minimum of ``prof`` within +/- ``snap`` rows of ``y``.

    Picking by eye lands near a gap, not in it; snapping puts every anchor on
    the actual inter-fiber floor so the surface is not biased upward by a click
    that fell on a trace wing.
    """
    n = prof.size
    s = max(1, int(snap))
    c = int(round(float(y)))
    lo, hi = max(0, c - s), min(n, c + s + 1)
    if hi <= lo:
        return int(np.clip(c, 0, n - 1))
    return int(lo + np.nanargmin(prof[lo:hi]))


def auto_anchors(prof: np.ndarray, n_want: int = 24, snap: int = 6,
                 edge: int = 5) -> np.ndarray:
    """Seed anchors at the deepest inter-fiber minima, evenly spread along the slit.

    Only a starting point for the interactive pick: it favours depth but forces
    coverage, so no long stretch of the slit is left without an anchor.
    """
    n = prof.size
    n_want = int(max(2, n_want))
    edges = np.linspace(edge, n - edge, n_want + 1).astype(int)
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        if b - a < 2:
            continue
        seg = prof[a:b]
        if not np.isfinite(seg).any():
            continue
        out.append(a + int(np.nanargmin(seg)))
    return np.unique(np.asarray(out, int))


def fit_slit_curve(prof: np.ndarray, anchors: Sequence[int], *,
                   method: str = "spline3", order: int = 4) -> np.ndarray:
    """Smooth background curve along the slit through ``anchors``.

    ``spline3`` follows structure between widely spaced anchors; the polynomial
    families are steadier when the anchors are noisy or sparse.
    """
    n = prof.size
    y = np.arange(n, dtype=float)
    a = np.unique(np.asarray(list(anchors), int))
    a = a[(a >= 0) & (a < n)]
    if a.size == 0:
        return np.zeros(n)
    if a.size == 1:
        return np.full(n, float(prof[a[0]]))
    va = np.asarray(prof[a], float)
    m = str(method).lower()
    if m.startswith("spline"):
        from scipy.interpolate import CubicSpline
        if a.size < 4:                       # too few knots for a cubic
            return np.interp(y, a.astype(float), va)
        cs = CubicSpline(a.astype(float), va, extrapolate=True)
        return np.asarray(cs(y), float)
    if m.startswith("linear"):
        return np.interp(y, a.astype(float), va)
    k = int(min(max(0, order), a.size - 1))
    t = 2 * (y - a.min()) / max(a.max() - a.min(), 1) - 1
    ta = 2 * (a.astype(float) - a.min()) / max(a.max() - a.min(), 1) - 1
    if m.startswith("cheb"):
        from numpy.polynomial import chebyshev as P
        return P.chebval(t, P.chebfit(ta, va, k))
    if m.startswith("leg"):
        from numpy.polynomial import legendre as P
        return P.legval(t, P.legfit(ta, va, k))
    return np.polyval(np.polyfit(ta, va, k), t)


def build_surface(data: np.ndarray, anchors: Dict[int, Sequence[int]], *,
                  nsum: int = 11, method: str = "spline3", order: int = 4,
                  disp_kind: str = "linear") -> np.ndarray:
    """2D background over the whole frame from per-column anchor sets.

    ``anchors`` maps a dispersion column to the anchor rows picked there. Each
    column's curve is built with :func:`fit_slit_curve`, then the curves are
    interpolated across dispersion row by row (``linear``, or ``spline`` when
    there are enough sampled columns). Outside the sampled range the nearest
    curve is held, which is safer than extrapolating a fit into the corners.
    """
    data = np.asarray(data, float)
    ny, nx = data.shape
    cols = sorted(int(c) for c in anchors if len(list(anchors[c])) > 0)
    if not cols:
        raise ValueError("build_surface needs at least one column with anchors")
    curves = np.zeros((len(cols), ny))
    for i, c in enumerate(cols):
        prof = column_profile(data, c, nsum=nsum)
        curves[i] = fit_slit_curve(prof, anchors[c], method=method, order=order)
    if len(cols) == 1:
        return np.repeat(curves[0][:, None], nx, axis=1)
    x = np.arange(nx, dtype=float)
    cx = np.asarray(cols, float)
    if str(disp_kind).lower().startswith("spline") and len(cols) >= 4:
        from scipy.interpolate import CubicSpline
        cs = CubicSpline(cx, curves, axis=0, extrapolate=False)
        out = np.asarray(cs(np.clip(x, cx.min(), cx.max())), float).T
    else:
        out = np.empty((ny, nx))
        for j in range(ny):
            out[j] = np.interp(x, cx, curves[:, j])
    return out


def parse_anchors(text: str) -> Dict[int, np.ndarray]:
    """``"3000:12,40,71;4200:15,44"`` -> {3000: [12,40,71], 4200: [15,44]}."""
    out: Dict[int, np.ndarray] = {}
    for chunk in str(text or "").split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        head, _, rows = chunk.partition(":")
        try:
            col = int(float(head))
        except ValueError:
            continue
        vals = [int(float(v)) for v in rows.split(",") if v.strip()]
        if vals:
            out[col] = np.unique(np.asarray(vals, int))
    return out


def format_anchors(anchors: Dict[int, Sequence[int]]) -> str:
    """Inverse of :func:`parse_anchors`, stable across a save/load round trip."""
    parts = []
    for c in sorted(int(k) for k in anchors):
        rows = np.unique(np.asarray(list(anchors[c]), int))
        if rows.size:
            parts.append(f"{int(c)}:" + ",".join(str(int(v)) for v in rows))
    return ";".join(parts)
