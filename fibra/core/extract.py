"""
fibra.core.extract
----------------------
Fiber tracing and sub-pixel boxcar extraction, ported from ``apextract.py`` /
``apextract_gui.py`` into pure functions.

Tier-1 changes:
* extraction propagates **variance** (var_out = sum w^2 var_pix) and **mask**;
* output is an :class:`~fibra.containers.RSS` container, not a bare array;
* aperture-overlap clipping (neighbour midpoint) preserved from the GUI.

The extraction reproduces IRAF ``apall`` boxcar weighting (no background, no
optimal weighting) with the pixel-centre convention (pixel j covers
[j-0.5, j+0.5]).
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.signal import find_peaks

from ..containers import Image2D, RSS, FiberMap
from .aperture import ApertureSet, aperture_bounds



# ---------------------------------------------------------------------------
# Tracing
# ---------------------------------------------------------------------------
def _centroid(profile, peak_index, window=2):
    y = np.arange(peak_index - window, peak_index + window + 1)
    y = y[(y >= 0) & (y < len(profile))]
    w = np.maximum(profile[y] - np.nanmin(profile[y]), 0)
    if np.sum(w) == 0:
        return float(peak_index)
    return float(np.sum(y * w) / np.sum(w))


def _fit_trace(x, y, order, *, basis="polynomial", niterate=0,
               low=3.0, high=3.0):
    """Fit a trace polynomial with an optional basis (IRAF ``t_function``) and
    iterative sigma rejection (``t_niterate`` / ``t_low_reject`` / ``t_high_reject``).
    legendre/chebyshev are fitted in their well-conditioned mapped domain and then
    re-expressed as a power series, so the returned coeffs stay drop-in for
    ``np.polyval`` everywhere downstream."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    Cls = {"chebyshev": np.polynomial.Chebyshev,
           "legendre": np.polynomial.Legendre}.get(str(basis).lower())
    keep = np.isfinite(x) & np.isfinite(y)
    order = int(min(order, max(1, keep.sum() - 1)))
    if Cls is None:                                  # plain power series (np.polyfit)
        for _ in range(int(max(0, niterate)) + 1):
            c = np.polyfit(x[keep], y[keep], order)
            if niterate <= 0:
                return c
            resid = y - np.polyval(c, x)
            s = np.std(resid[keep]) or np.inf
            new = keep & (resid >= -low * s) & (resid <= high * s)
            if new.sum() == keep.sum() or new.sum() <= order + 1:
                return np.polyfit(x[new if new.sum() > order + 1 else keep], 
                                  y[new if new.sum() > order + 1 else keep], order)
            keep = new
        return np.polyfit(x[keep], y[keep], order)
    for _ in range(int(max(0, niterate)) + 1):       # mapped legendre/chebyshev
        series = Cls.fit(x[keep], y[keep], order)
        if niterate <= 0:
            break
        resid = y - series(x)
        s = np.std(resid[keep]) or np.inf
        new = keep & (resid >= -low * s) & (resid <= high * s)
        if new.sum() == keep.sum() or new.sum() <= order + 1:
            break
        keep = new
    series = Cls.fit(x[keep], y[keep], order)
    xx = np.linspace(float(x[keep].min()), float(x[keep].max()), 4 * (order + 1))
    return np.polyfit(xx, series(xx), order)          # -> power series, high->low


def _parse_sample(s):
    """IRAF ``b_sample`` string -> sorted unique integer row offsets.
    e.g. ``'-12:-8,8:12'`` -> [-12,-11,-10,-9,-8,8,9,10,11,12]."""
    offs = []
    for part in str(s).split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            a, b = (int(round(float(v))) for v in part.split(":", 1))
            offs.extend(range(min(a, b), max(a, b) + 1))
        else:
            offs.append(int(round(float(part))))
    return sorted(set(offs))


def _bg_basis(o, order, function, span=None):
    """Design matrix over the background offsets for the chosen polynomial family.

    The families are equivalent in exact arithmetic; the orthogonal ones are far
    better conditioned once the order climbs or the sample windows sit
    asymmetrically about the trace, which is exactly when a plain power series
    starts to swing between the windows."""
    fn = str(function).lower()
    if fn.startswith(("poly", "power")):
        return np.vander(o, order + 1, increasing=True)
    if span is None:
        lo, hi = float(np.min(o)), float(np.max(o))
    else:
        lo, hi = float(span[0]), float(span[1])
    t = np.zeros_like(o) if hi <= lo else 2 * (o - lo) / (hi - lo) - 1.0
    if fn.startswith("cheb"):
        from numpy.polynomial.chebyshev import chebvander
        return chebvander(t, order)
    if fn.startswith("leg"):
        from numpy.polynomial.legendre import legvander
        return legvander(t, order)
    raise ValueError(f"unknown extract.b_function {function!r} "
                     f"(chebyshev | legendre | polynomial)")


def _background_coeffs(data, valid, jc, cols, offsets, order, ny,
                       niterate, low, high, function="polynomial"):
    """Per-column polynomial background fitted across ``offsets`` (rows = jc+offset),
    with per-offset sigma rejection. Returns power coeffs (order+1, ncols) in the
    offset variable (low->high); columns with too few valid rows get zeros."""
    nx = cols.size
    order = int(min(order, max(0, len(offsets) - 1)))
    o = np.asarray(offsets, float)
    A = _bg_basis(o, order, function, span=(float(o.min()), float(o.max())))
    rows = jc[None, :] + np.asarray(offsets, int)[:, None]    # (no, nx)
    inb = (rows >= 0) & (rows < ny)
    rr = np.clip(rows, 0, ny - 1)
    Y = data[rr, cols[None, :]]
    W = (inb & valid[rr, cols[None, :]]).astype(float)        # 0/1 weights
    Y = np.where(W > 0, Y, 0.0)
    coef = np.zeros((order + 1, nx))
    ridge = 1e-9 * np.eye(order + 1)[:, :, None]
    for _ in range(int(max(0, niterate)) + 1):
        AtA = np.einsum('op,oq,oc->pqc', A, A, W) + ridge
        Atb = np.einsum('op,oc,oc->pc', A, W, Y)
        try:
            sol = np.linalg.solve(AtA.transpose(2, 0, 1), Atb.T[:, :, None])
            coef = sol[:, :, 0].T
        except np.linalg.LinAlgError:
            coef = np.zeros((order + 1, nx))
            break
        if niterate <= 0:
            break
        resid = (Y - A @ coef) * (W > 0)
        denom = np.maximum((W > 0).sum(0), 1)
        s = np.sqrt(np.maximum((resid ** 2).sum(0) / denom, 0.0)); s[s == 0] = np.inf
        keep = (resid >= -low * s) & (resid <= high * s)
        Wn = W * keep
        if np.array_equal(Wn > 0, W > 0):
            break
        W = Wn; Y = np.where(W > 0, Y, 0.0)
    coef[:, (W > 0).sum(0) < (order + 1)] = 0.0
    return coef


# ---------------------------------------------------------------------------
# Column stacking + peak detection (shared by the reference column and every
# tracking step, so the window and the selectors are IDENTICAL everywhere)
# ---------------------------------------------------------------------------
def _summed_column(data, c, nsum):
    """Sum ``nsum`` columns centred on dispersion column ``c`` -> 1-D
    cross-dispersion profile.  For ``nsum`` columns the window is
    ``[c - nsum//2, c - nsum//2 + nsum)``.  A **sum** (not a median) so the flux
    scale and the detection S/N are preserved, and the SAME width is used at the
    reference column and while tracking (a single, consistent window)."""
    ny, nx = data.shape
    nsum = int(max(1, nsum))
    hlo = nsum // 2
    lo = int(np.clip(c - hlo, 0, nx))
    hi = int(np.clip(c + (nsum - hlo), 0, nx))
    if hi <= lo:
        lo = int(np.clip(c, 0, nx - 1)); hi = lo + 1
    return data[:, lo:hi].sum(axis=1)


def _resolve_y_range(y_low, y_high, ny):
    """Spatial (cross-dispersion) search window in rows.  0/None (or a
    backwards/empty range) -> the full column ``[0, ny]``; otherwise the user's
    ``[y_low, y_high]`` clamped to the frame.  find_peaks never searches rows
    outside this window, so fiber-free detector edges are ignored."""
    lo = int(y_low) if (y_low and int(y_low) > 0) else None
    hi = int(y_high) if (y_high and int(y_high) > 0) else None
    if lo is None and hi is None:
        lo, hi = 0, ny
    else:
        lo = 0 if lo is None else lo
        hi = ny if hi is None else hi
    lo = max(0, min(lo, ny - 1))
    hi = max(lo + 1, min(hi, ny))
    return lo, hi


def _select_target(peaks, prof, target):
    """Pin the fiber count to ``target``: if more peaks than target were found,
    keep the ``target`` brightest (by profile value) and restore positional
    order; fewer than target -> keep them all (peaks cannot be invented);
    ``target <= 0`` keeps every detected peak (no fixed count)."""
    peaks = np.asarray(peaks, int)
    if target and int(target) > 0 and peaks.size > int(target):
        keep = np.argsort(prof[peaks])[::-1][:int(target)]      # brightest N
        peaks = np.sort(peaks[keep])
    return peaks


def detect_column_peaks(prof, *, target=0, y_low=0, y_high=0,
                        prominence=None, distance=None):
    """Run ``scipy.signal.find_peaks`` on a raw (summed) cross-dispersion profile.
    Two selectors are exposed: ``prominence`` (how far a peak stands out from the
    surrounding baseline -- the primary fiber-vs-noise discriminator) and
    ``distance`` (the **minimum distance** / separation between fibers in pixels,
    floored to >= 1 as scipy requires).  Each is None/0 => off.  The search is
    confined to the spatial rows ``[y_low, y_high]`` (0/0 => the whole column), and
    the fiber count is optionally pinned to ``target``.  Returns sorted peak row
    indices in full-profile coordinates.

    This is the single detection primitive: ``trace_fibres`` uses it for the
    reference column and every tracking step, and the interactive tuner uses it to
    mark peaks live -- so what you see and what gets traced are identical."""
    def _pos(v):
        try:
            v = float(v)
        except (TypeError, ValueError):
            return None
        return v if v > 0 else None
    d = _pos(distance)
    if d is not None and d < 1:
        d = 1.0
    ylo, yhi = _resolve_y_range(y_low, y_high, len(prof))
    sub = prof[ylo:yhi]                        # search ONLY inside the row window
    peaks, _props = find_peaks(sub, prominence=_pos(prominence), distance=d)
    peaks = np.asarray(peaks, int) + ylo       # back to full-profile row indices
    return _select_target(peaks, prof, target)


def _check_map(fibermap, n_rows):
    """Warn when the fiber map does not describe the extracted rows.

    Attaching a longer map (a configured CSV listing every fiber, against an
    extraction that found fewer traces) makes the product internally
    inconsistent: nothing records WHICH fibers are missing, so combine and the
    cube cannot match coordinates to rows. Flagging it here points at the real
    problem -- undetected traces -- instead of surfacing much later.
    """
    if fibermap is None:
        return None
    n_map = int(np.atleast_1d(fibermap.trace).size)
    if n_map != n_rows:
        print(f"[extract] WARNING: the fiber map describes {n_map} fibers but "
              f"{n_rows} traces were extracted. The product will be internally "
              f"inconsistent (combine and cube need one map row per data row). "
              f"Check the trace detection -- set extract.n_fiber={n_map} or lower "
              f"the detection threshold so every fiber is found.")
    return fibermap


def spacing_report(centres, prof=None, *, label="", lo=0.6, hi=1.5, quiet=False):
    """Flag fiber detections whose spacing breaks the regular pitch.

    A fiber slit has a near-constant pitch, so the spacing between detected
    peaks is a strong self-check that needs no fiber map. A gap well BELOW the
    median pitch means one fiber was detected twice (or noise between two
    fibers passed); a gap well ABOVE it means a fiber was missed. Pinning the
    count with n_fibers_target hides both, because one missed fiber plus one
    spurious peak still totals the right number while every fiber between them
    carries the wrong identity -- the failure that scrambles a cube. Returns
    (too_close, too_wide) as lists of 1-based fiber indices.
    """
    c = np.sort(np.asarray(centres, float))
    if c.size < 4:
        return [], []
    d = np.diff(c)
    pitch = float(np.median(d))
    close = [int(i) + 1 for i in np.where(d < lo * pitch)[0]]
    wide = [int(i) + 1 for i in np.where(d > hi * pitch)[0]]
    if not quiet:
        head = f"[extract] spacing check{(' at ' + label) if label else ''}: "
        head += f"median pitch {pitch:.2f} px"
        if not close and not wide:
            print(head + " -- regular, no suspect detections")
        else:
            print(head + f" -- {len(close)} too close (<{lo:g}x, a fiber detected "
                  f"twice or noise accepted), {len(wide)} too wide (>{hi:g}x, a "
                  f"fiber missed)")
            if close:
                print("    too close after fiber(s): "
                      + ", ".join(f"{k} (row {c[k - 1]:.0f}, gap {d[k - 1]:.1f})"
                                  for k in close[:12]))
            if wide:
                print("    too wide after fiber(s):  "
                      + ", ".join(f"{k} (row {c[k - 1]:.0f}, gap {d[k - 1]:.1f})"
                                  for k in wide[:12]))
            print("    fix at detection: peak_distance ~0.7x the pitch stops one "
                  "fiber splitting into two peaks; raise peak_prominence (it is "
                  "in counts of the nsum-summed profile, so scale it with nsum) "
                  "to reject noise between fibers; set n_fibers_target only once "
                  "detection alone finds the right count")
    return close, wide


def trace_fibres(image: Image2D, *, poly_order: int = 3, nsum: int = 5,
                 n_steps: int = 40, trace_step: int = 0,
                 ref_column: Optional[int] = None,
                 y_shift: float = 0.0, trace_function: str = "polynomial",
                 trace_niterate: int = 0, trace_low_reject: float = 3.0,
                 trace_high_reject: float = 3.0, n_fibers_target: int = 0,
                 y_low: int = 0, y_high: int = 0, peak_prominence=None,
                 peak_distance=None, match_radius: float = 8.0,
                 verbose: bool = False) -> np.ndarray:
    """Detect fibers in a **summed** cross-dispersion column and track them
    outward; fit a polynomial trace per fiber.

    Detection scheme (raw profile, fully exposed find_peaks, fixed count):

    * the cross-dispersion profile is the **sum** of ``nsum`` columns, using the
      *same* window at the reference column and at every tracking step;
    * **no pre-detection smoothing** -- ``find_peaks`` runs on the raw summed
      profile with two selectors exposed: ``peak_prominence`` (how far a peak
      stands out from the local baseline -- the primary fiber/noise discriminator)
      and ``peak_distance`` (the **minimum distance** between fibers, px); each
      None/0 => that selector is off;
    * detection is repeated while tracking at columns spaced ``trace_step`` px
      apart; ``trace_step = 0`` falls back to ``n_steps`` evenly-spaced columns;
    * the fiber **count is pinned** to ``n_fibers_target`` when > 0 (keep the
      brightest N found at the reference column); every target fiber is then kept
      for the whole frame (there is no lost-fiber drop);
    * each accepted peak -- reference *and* tracked -- is refined to a **sub-pixel
      flux-weighted centroid**, and only *after* it has been detected;
    * detection is confined to the spatial rows ``[y_low, y_high]``; find_peaks
      never searches outside that cross-dispersion window, so fiber-free detector
      edges cannot seed spurious traces (``0/0`` => the whole column).

    ``ref_column`` seeds the initial detection (default: frame centre);
    ``y_shift`` rigidly offsets every fitted trace spatially.  Trace-fit control
    (``trace_function`` / ``trace_niterate`` / ``trace_low_reject`` /
    ``trace_high_reject``) is unchanged.  Nearest-peak matching within
    ``match_radius`` px (the spurious-peak / identity gate) is unchanged.

    Returns an (n_fiber, poly_order+1) array of trace coefficients.
    """
    data = image.data
    ny, nx = data.shape
    margin = min(50, max(1, nx // 4))                 # untracked edge columns (as before)
    cseed = (nx // 2 if ref_column is None
             else int(np.clip(ref_column, margin, nx - margin - 1)))
    sel = dict(y_low=y_low, y_high=y_high,
               prominence=peak_prominence, distance=peak_distance)

    # --- reference detection: raw summed profile, fixed count, sub-pixel ---
    prof0 = _summed_column(data, cseed, nsum)
    ref_peaks = detect_column_peaks(prof0, target=n_fibers_target, **sel)
    ref_centres = np.array([_centroid(prof0, int(p), window=2) for p in ref_peaks],
                           dtype=float)
    n = ref_centres.size
    if verbose:
        _ylo, _yhi = _resolve_y_range(y_low, y_high, ny)
        print(f"  reference fibers at x={cseed}: {n} "
              f"(target {n_fibers_target or 'off'}, rows {_ylo}..{_yhi})")
    spacing_report(ref_centres, prof0, label=f"reference column x={cseed}")
    if n == 0:
        return np.zeros((0, poly_order + 1))

    trace = {i: {"x": [cseed], "y": [float(ref_centres[i])]} for i in range(n)}
    lo_x, hi_x = margin, nx - margin - 1
    if trace_step and int(trace_step) > 0:          # detect every `trace_step` columns
        x_locs = np.arange(lo_x, hi_x + 1, int(trace_step))
        if x_locs.size < 2:                         # step too large -> keep both ends
            x_locs = np.array([lo_x, hi_x])
    else:                                           # 0 => auto: n_steps evenly-spaced cols
        x_locs = np.linspace(lo_x, hi_x, int(max(2, n_steps)))
    x_locs = np.unique(x_locs.astype(int))

    for direction in (1, -1):
        cur = ref_centres.copy()
        rel = x_locs[x_locs > cseed] if direction == 1 else x_locs[x_locs < cseed][::-1]
        for x in rel:
            prof = _summed_column(data, int(x), nsum)          # raw, same window
            peaks = detect_column_peaks(prof, target=0, **sel)  # identity via matching
            if peaks.size == 0:
                continue
            for i in range(n):
                d = np.abs(peaks - cur[i])
                k = int(np.argmin(d))
                if d[k] < match_radius:                         # spurious/identity gate
                    sub_y = _centroid(prof, int(peaks[k]), window=2)  # sub-pixel AFTER detect
                    trace[i]["x"].append(int(x)); trace[i]["y"].append(sub_y)
                    cur[i] = sub_y
                # else: missed here; fiber is kept (fixed count), try the next column

    coeffs = []
    for i in range(n):
        xs = np.asarray(trace[i]["x"]); ys = np.asarray(trace[i]["y"])
        if len(xs) > poly_order + 2:
            coeffs.append(_fit_trace(xs, ys, poly_order, basis=trace_function,
                                     niterate=trace_niterate, low=trace_low_reject,
                                     high=trace_high_reject))
    coeffs = np.asarray(coeffs)
    if y_shift and coeffs.size:
        coeffs[:, -1] += float(y_shift)     # shift all aperture centres spatially
    return coeffs


def trace_params(p) -> dict:
    """Collect every fiber-tracing kwarg from an ``ExtractParams``-like object so
    all callers (pipeline / CLI / GUIs) stay in lock-step as knobs are added or
    removed.  New fields are read defensively (``getattr`` defaults) so it also
    works with an older config object."""
    return dict(
        poly_order=int(p.trace_order), nsum=int(p.nsum),
        ref_column=p.ref_column, y_shift=float(p.y_shift),
        trace_function=p.trace_function, trace_niterate=int(p.trace_niterate),
        trace_low_reject=float(p.trace_low_reject),
        trace_high_reject=float(p.trace_high_reject),
        n_fibers_target=int(getattr(p, "n_fibers_target", 0)),
        y_low=int(getattr(p, "y_low", 0)),
        y_high=int(getattr(p, "y_high", 0)),
        trace_step=int(getattr(p, "trace_step", 0)),
        peak_prominence=getattr(p, "peak_prominence", 0.0),
        peak_distance=getattr(p, "peak_distance", 0.0),
        match_radius=float(getattr(p, "match_radius", 8.0)),
    )


# ---------------------------------------------------------------------------
# Aperture geometry
# ---------------------------------------------------------------------------
def aperture_offsets(coeffs, ref_col, lower, upper, clip_neighbours=True,
                     apertures: Optional[ApertureSet] = None):
    """Per-aperture (lo, hi) offsets at one column, optionally clipped at the
    neighbour midpoints (thin wrapper on :func:`aperture_bounds`)."""
    _, lo, hi = aperture_bounds(coeffs, np.array([float(ref_col)]), lower, upper,
                                clip_neighbours=clip_neighbours, apertures=apertures)
    return lo[:, 0], hi[:, 0]


def aperture_geometry_at(coeffs, col, lower, upper, clip_neighbours=True,
                         apertures: Optional[ApertureSet] = None):
    """``(centre, lo, hi)`` of every aperture at one column; the centre is the
    trace plus the per-fiber centre offset (detector rows)."""
    cen, lo, hi = aperture_bounds(coeffs, np.array([float(col)]), lower, upper,
                                  clip_neighbours=clip_neighbours, apertures=apertures)
    return cen[:, 0], lo[:, 0], hi[:, 0]


def _loss_kwargs(aploss):
    """Normalise the ``aploss`` argument of the extractors: None (off) or a dict
    with ``model`` (pinhole profile model), ``ee``, ``per_wavelength``, ``source``."""
    if not aploss or aploss.get("model") is None:
        return None
    return dict(model=aploss["model"], ee=float(aploss.get("ee", 0.98)),
                per_wavelength=str(aploss.get("per_wavelength", "auto")),
                source=str(aploss.get("source", "")))


def _apply_loss(rss, coeffs, lo, hi, apertures, aploss, cen=None):
    """Aperture-loss correction on a freshly extracted RSS (no-op when off).
    The last fractions are kept on ``rss.header`` summary keys and returned on
    the RSS as the attribute ``aperture_fraction`` for diagnostics. ``cen`` are
    the aperture centres in rows (needed by the flat-profile source)."""
    kw = _loss_kwargs(aploss)
    if kw is None:
        return rss
    from . import aploss as apl
    nfib = len(coeffs)
    varies = np.array([apertures.varies_with_wavelength(i) if apertures is not None else False
                       for i in range(nfib)], bool)
    out, frac = apl.correct_rss(rss, kw["model"], coeffs, lo, hi, ee=kw["ee"],
                                per_wavelength=kw["per_wavelength"], varies=varies,
                                source=kw["source"], cen=cen)
    out.aperture_fraction = frac
    out.aperture_bounds = getattr(rss, "aperture_bounds", None)
    return out


# ---------------------------------------------------------------------------
# Extraction (variance-propagating boxcar)
# ---------------------------------------------------------------------------
def extract_boxcar(image: Image2D, coeffs: np.ndarray, *, lower: float = -5.0,
                   upper: float = 5.0, clip_neighbours: bool = True,
                   background: str = "none", b_sample: str = "-12:-8,8:12",
                   b_order: int = 1, b_function: str = "chebyshev",
                   bg2d_anchors: str = "", bg2d_nsum: int = 11,
                   bg2d_slit_method: str = "spline3",
                   bg2d_slit_order: int = 4,
                   b_niterate: int = 0,
                   b_low_reject: float = 3.0, b_high_reject: float = 3.0,
                   saturation: float = 0.0,
                   fibermap: Optional[FiberMap] = None,
                   apertures: Optional[ApertureSet] = None,
                   aploss: Optional[dict] = None) -> RSS:
    """Sub-pixel fractional boxcar extraction with variance propagation.

    ``apertures`` (an :class:`~fibra.core.aperture.ApertureSet`) gives fibers
    their own centre offset and asymmetric bounds, optionally varying along
    dispersion; fibers without an entry use ``lower``/``upper``. ``aploss``
    (``dict(model=..., ee=0.98, per_wavelength='auto')``) divides the result by
    the fraction of each fiber's light the aperture enclosed, from a pinhole
    profile model (see :mod:`fibra.core.aploss`).

    flux_i(x)  = sum_j  w_ij  * (data[j, x] - bg_i(j, x))
    var_i(x)   = sum_j  w_ij^2 * (var[j, x] + bg_var_i(x))

    IRAF ``apall`` background: with ``background='fit'`` a polynomial of order
    ``b_order`` is fitted per column across the rows in ``b_sample`` (offsets from
    the trace), sigma-clipped by ``b_niterate``/``b_low_reject``/``b_high_reject``,
    and subtracted under the aperture. ``saturation`` (>0) masks pixels above that
    level out of the sum.
    """
    data = image.data
    var = image.var if image.var is not None else np.zeros_like(data)
    bad0 = image.mask if image.mask is not None else np.zeros(data.shape, bool)
    ny, nx = data.shape
    cols = np.arange(nx)
    ref_col = nx // 2
    sat = (data >= float(saturation)) if (saturation and saturation > 0) else None
    valid_px = ~(bad0 | sat) if sat is not None else ~bad0
    mode = str(background).lower()
    do_bg = mode == "fit"
    if mode == "surface":
        # a global scattered-light surface: subtract it from the frame once,
        # then extract normally. Unlike the per-aperture fit this needs no
        # clean gap under every aperture, which is what fails on a densely
        # packed slit.
        from .background import build_surface, parse_anchors
        anch = parse_anchors(bg2d_anchors)
        if not anch:
            print("[extract] background=surface but no anchors are stored "
                  "(extract.bg2d_anchors is empty); skipping the subtraction. "
                  "Pick them in the background surface window.")
        else:
            surf = build_surface(data, anch, nsum=int(bg2d_nsum),
                                 method=str(bg2d_slit_method),
                                 order=int(bg2d_slit_order))
            data = data - surf
            print(f"[extract] subtracted a 2D background surface: median "
                  f"{np.median(surf):.2f} counts from "
                  f"{sum(len(v) for v in anch.values())} anchors over "
                  f"{len(anch)} wavelengths")
    offsets = _parse_sample(b_sample) if do_bg else []
    _bg_span = (float(min(offsets)), float(max(offsets))) if offsets else None

    cen_all, lo_all, hi_all = aperture_bounds(coeffs, cols, lower, upper,
                                              clip_neighbours=clip_neighbours,
                                              apertures=apertures)

    nfib = len(coeffs)
    flux = np.zeros((nfib, nx))
    fvar = np.zeros((nfib, nx))
    fmask = np.zeros((nfib, nx), dtype=bool)

    for i in range(nfib):
        yc = cen_all[i]                                   # trace + centre offset
        y_low, y_high = yc + lo_all[i], yc + hi_all[i]
        span = int(np.ceil(max(np.max(np.abs(lo_all[i])), np.max(np.abs(hi_all[i]))))) + 1
        jc = np.round(yc).astype(int)
        bg_coef = None; bg_var = None
        if do_bg and offsets:
            bg_coef = _background_coeffs(data, valid_px, jc, cols, offsets, b_order,
                                         ny, b_niterate, b_low_reject, b_high_reject,
                                         function=b_function)
            srows = np.clip(jc[None, :] + np.asarray(offsets, int)[:, None], 0, ny - 1)
            nvalid = np.maximum(valid_px[srows, cols[None, :]].sum(0), 1)
            bg_var = var[srows, cols[None, :]].mean(0) / nvalid    # background-estimate var
        acc = np.zeros(nx)
        accv = np.zeros(nx)
        accbad = np.zeros(nx, dtype=bool)
        for d in range(-span, span + 1):
            rows = jc + d
            valid = (rows >= 0) & (rows < ny)
            centres = rows.astype(float)
            lo = np.maximum(y_low, centres - 0.5)
            hi = np.minimum(y_high, centres + 0.5)
            w = np.clip(hi - lo, 0.0, 1.0)
            m = valid & (w > 0.0)
            r = rows[m]
            c = cols[m]
            px = data[r, c].astype(float)
            if bg_coef is not None:                          # subtract fitted background
                # evaluate in the SAME basis, over the SAME offset span, that
                # the coefficients were fitted in
                powers = _bg_basis(np.array([float(d)]), bg_coef.shape[0] - 1,
                                   b_function, span=_bg_span)[0]
                px = px - (powers @ bg_coef)[m]
            wm = w[m]
            if sat is not None:                              # drop saturated pixels from the sum
                wm = wm * (~sat[r, c])
            acc[m] += px * wm
            accv[m] += (wm ** 2) * var[r, c]
            if bg_var is not None:
                accv[m] += (wm ** 2) * bg_var[m]
            accbad[m] |= bad0[r, c] & (w[m] > 0)             # pre-existing mask: summed + flagged
            if sat is not None:
                accbad[m] |= sat[r, c] & (w[m] > 0)
        flux[i] = acc
        fvar[i] = accv
        fmask[i] = accbad

    rss = RSS(flux=flux,
              var=fvar if image.var is not None else None,
              mask=fmask if image.mask is not None else None,
              fibermap=_check_map(fibermap, flux.shape[0]), header=image.header.copy())
    apdesc = ("" if apertures is None or apertures.is_uniform()
              else f" apertures={apertures.summary()}")
    rss = rss.log(f"extract boxcar lower={lower} upper={upper} "
                  f"clip_neighbours={clip_neighbours} background={background} "
                  f"saturation={saturation} n_fiber={nfib}{apdesc}")
    rss.aperture_bounds = (cen_all, lo_all, hi_all)
    return _apply_loss(rss, coeffs, lo_all, hi_all, apertures, aploss, cen=cen_all)


# ---------------------------------------------------------------------------
# Profile model (shared by optimal + joint)
# ---------------------------------------------------------------------------
def _ccd_var(model, gain, read_noise):
    """CCD variance of model counts in the frame's units: (max(M,0) g + RN^2)/g^2,
    RN in electrons, ``gain`` converting the frame to electrons (1 if it already is)."""
    g = float(gain or 1.0)
    return (np.maximum(model, 0.0) * g + float(read_noise) ** 2) / g ** 2


def _profile_shape(r, sigma, eta=0.0, gamma=1.0):
    """Cross-dispersion profile at offset ``r`` from the fiber centre: a Gaussian
    core of width ``sigma`` plus, when ``eta`` > 0, a Lorentzian wing of half
    width ``gamma`` whose peak is the fraction ``eta`` of the total peak."""
    core = np.exp(-0.5 * (r / sigma) ** 2)
    if not eta:
        return core
    return (1.0 - eta) * core + eta / (1.0 + (r / gamma) ** 2)


def _fiber_profile(rows, centre, sigma, eta=0.0, gamma=1.0):
    """Normalised spatial profile over integer ``rows``."""
    p = _profile_shape(rows - centre, sigma, eta, gamma)
    s = p.sum()
    return p / s if s > 0 else p


def _profile_params(profile_model, i, nx, sigma0):
    """(sigma (nx,), centre offset (nx,), eta, gamma) of fiber ``i``: the fixed
    Gaussian of ``fwhm`` when no profile model is given; otherwise the model's
    per-column core width and offset from the trace, and its wing."""
    if profile_model is None:
        return np.full(nx, sigma0), np.zeros(nx), 0.0, 1.0
    s = np.asarray(profile_model["sigma"][i], float)
    d = np.asarray(profile_model["dmu"][i], float)
    eta = float(np.asarray(profile_model.get("eta", np.zeros(len(profile_model["sigma"]))))[i])
    gam = float(np.asarray(profile_model.get("gamma", np.ones(len(profile_model["sigma"]))))[i])
    return s, d, eta, gam


# ---------------------------------------------------------------------------
# Optimal extraction (Horne 1986)
# ---------------------------------------------------------------------------
def extract_optimal(image: Image2D, coeffs: np.ndarray, *, fwhm: float = 3.0,
                    lower: float = -5.0, upper: float = 5.0,
                    clip_neighbours: bool = True, gain: float = 1.0,
                    read_noise: float = 3.5, saturation: float = 0.0,
                    clean: bool = False, lsigma: float = 4.0, usigma: float = 4.0,
                    fibermap: Optional[FiberMap] = None,
                    apertures: Optional[ApertureSet] = None,
                    aploss: Optional[dict] = None,
                    profile_model: Optional[dict] = None) -> RSS:
    """Profile-weighted (Horne 1986) optimal extraction.

    The profile is a Gaussian of FWHM ``fwhm`` centred on the aperture centre,
    or, with ``profile_model`` (see :func:`fibra.pipeline.profile_model_for`),
    each fiber's own Gaussian core per column (``sigma``, offset ``dmu`` from the
    trace, from the flat).

    For each fiber/column with profile P (normalised to sum 1 over the aperture)
    and pixel variance V:  flux = sum(P*D/V) / sum(P^2/V),  var = 1 / sum(P^2/V).

    **The variance must be smooth**, otherwise the per-pixel noise realisation
    leaks into the weights and the result is noisier than a plain boxcar. We
    therefore build V from a *model*: a boxcar first pass gives the per-column
    flux f0, the model counts are ``M = f0 * P``, and ``V = (max(M,0) gain +
    RN^2) / gain^2`` (the CCD noise model in the frame's units; ``gain`` = 1 for a
    frame in electrons, RN in electrons). Pixels flagged in ``image.mask`` (e.g.
    cosmic rays) are excluded from both passes. The Gaussian profile is clipped
    to the aperture so neighbour rows never enter the sum.

    IRAF ``apall`` cleaning: ``clean=True`` rejects pixels whose normalised
    residual from the profile model exceeds ``usigma`` (or falls below
    ``-lsigma``) and re-extracts; ``saturation`` (>0) drops pixels above that level.
    """
    data = image.data
    ny, nx = data.shape
    cols = np.arange(nx)
    ref_col = nx // 2
    sigma = float(fwhm) / 2.3548
    cen_all, lo_all, hi_all = aperture_bounds(coeffs, cols, lower, upper,
                                              clip_neighbours=clip_neighbours,
                                              apertures=apertures)
    badmask = image.mask if image.mask is not None else np.zeros(data.shape, bool)
    if saturation and saturation > 0:
        badmask = badmask | (data >= float(saturation))

    nfib = len(coeffs)
    flux = np.zeros((nfib, nx))
    fvar = np.zeros((nfib, nx))
    omask = np.zeros((nfib, nx), bool)
    for i in range(nfib):
        yc = cen_all[i]                                   # trace + centre offset
        y_low, y_high = yc + lo_all[i], yc + hi_all[i]
        span = int(np.ceil(max(np.max(np.abs(lo_all[i])), np.max(np.abs(hi_all[i]))))) + 1
        jc = np.round(yc).astype(int)
        ds = range(-span, span + 1)
        s_i, d_i, eta_i, gam_i = _profile_params(profile_model, i, nx, sigma)
        pc = yc + d_i if profile_model is not None else yc   # profile centre

        # gather aperture rows, the (un-normalised) Gaussian profile, and a
        # good-pixel flag per (column, d); clip strictly to [y_low, y_high].
        rows_l, in_l, rp_l, good_l = [], [], [], []
        norm = np.zeros(nx)
        for d in ds:
            rows = jc + d
            inap = ((rows >= 0) & (rows < ny) &
                    (rows >= y_low - 0.5) & (rows <= y_high + 0.5))
            rp = np.zeros(nx)
            rp[inap] = _profile_shape(rows[inap] - pc[inap], s_i[inap], eta_i, gam_i)
            good = np.zeros(nx, bool)
            r = rows[inap]
            good[inap] = ~badmask[r, cols[inap]]
            rp = rp * good                       # drop masked pixels from the profile
            rows_l.append(rows); in_l.append(inap); rp_l.append(rp); good_l.append(good)
            norm += rp
        norm[norm == 0] = 1.0

        # pass 1: boxcar first-guess flux f0 (good pixels only)
        f0 = np.zeros(nx)
        for rows, inap, good in zip(rows_l, in_l, good_l):
            sel = inap & good
            f0[sel] += data[rows[sel], cols[sel]]

        # pass 2: Horne optimal sum with a SMOOTH model variance, optionally
        # iterated with profile-residual rejection (IRAF clean / lsigma / usigma).
        good_l = [g.copy() for g in good_l]
        for _it in range(3 if clean else 1):
            num = np.zeros(nx); den = np.zeros(nx)
            for rows, inap, rp, good in zip(rows_l, in_l, rp_l, good_l):
                sel = inap & good
                if not sel.any():
                    continue
                c = cols[sel]; r = rows[sel]
                P = (rp / norm)[sel]
                model = np.maximum(f0[sel] * P, 0.0)
                V = _ccd_var(model, gain, read_noise)       # smooth, model-based
                num[sel] += P * data[r, c] / V
                den[sel] += P * P / V
            fi = np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)
            if not clean:
                break
            rejected = False                                # flag deviant pixels
            for gi, (rows, inap, rp, good) in enumerate(zip(rows_l, in_l, rp_l, good_l)):
                sel = inap & good
                if not sel.any():
                    continue
                c = cols[sel]; r = rows[sel]
                P = (rp / norm)[sel]
                model = fi[sel] * P
                V = _ccd_var(model, gain, read_noise)
                res = (data[r, c] - model) / np.sqrt(V)
                drop = (res > usigma) | (res < -lsigma)
                if drop.any():
                    idx = np.where(sel)[0][drop]
                    good_l[gi][idx] = False; rejected = True
            if not rejected:
                break
        flux[i] = fi
        fvar[i] = np.where(den > 0, 1.0 / np.where(den > 0, den, 1.0), 0.0)
        omask[i] = den <= 0                     # no unmasked pixel (e.g. a chip gap)

    rss = RSS(flux=flux, var=fvar, fibermap=_check_map(fibermap, flux.shape[0]),
              header=image.header.copy(), mask=omask if image.mask is not None else None)
    pdesc = (f"fwhm={fwhm}" if profile_model is None
             else f"profile={profile_model.get('kind', 'model')}")
    rss = rss.log(f"extract optimal {pdesc} clean={clean} "
                  f"saturation={saturation} n_fiber={nfib}")
    if _loss_kwargs(aploss) is not None:
        # the profile weighting already scales each fiber by its profile; the
        # fraction of light inside a boxcar does not describe this extraction
        print("[extract] aperture-loss correction skipped: it applies to boxcar extraction only")
        rss = rss.log("aperture-loss correction not applied (optimal extraction; boxcar only)")
    return rss


# ---------------------------------------------------------------------------
# Joint cross-talk-deconvolving extraction
# ---------------------------------------------------------------------------
def _banded_inv_diag(ab: np.ndarray) -> np.ndarray:
    """Diagonal of the inverse of a symmetric positive-definite banded matrix
    given in ``solveh_banded`` upper form (``ab[bw + i - j, j] = N[i, j]``).

    The variance of an amplitude solved jointly with its neighbours is
    ``(N^-1)_ii``, not ``1 / N_ii``: the second ignores the uncertainty in the
    neighbours' amplitudes. With the banded Cholesky factor ``N = U^T U`` the
    band of ``Z = N^-1`` follows from the Takahashi recursion, from the last row
    up, ``Z_ij = (delta_ij / U_ii - sum_{k>i} U_ik Z_kj) / U_ii``, in
    O(n b^2) operations. Falls back to ``1 / N_ii`` if the factorisation fails."""
    from scipy.linalg import cholesky_banded
    bw = ab.shape[0] - 1
    n = ab.shape[1]
    try:
        U = cholesky_banded(ab, lower=False)
    except Exception:
        d = ab[bw]
        return np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0)
    Z = np.zeros((bw + 1, n))                 # Z[bw + i - j, j], i <= j <= i + bw

    def z(i, j):
        if i > j:
            i, j = j, i
        return Z[bw + i - j, j] if j - i <= bw else 0.0

    for i in range(n - 1, -1, -1):
        kmax = min(n - 1, i + bw)
        uii = U[bw, i]
        for j in range(kmax, i, -1):
            acc = 0.0
            for k in range(i + 1, kmax + 1):
                acc += U[bw + i - k, k] * z(k, j)
            Z[bw + i - j, j] = -acc / uii
        acc = 0.0
        for k in range(i + 1, kmax + 1):
            acc += U[bw + i - k, k] * Z[bw + i - k, k]
        Z[bw, i] = (1.0 / uii - acc) / uii
    return Z[bw]


def extract_joint(image: Image2D, coeffs: np.ndarray, *, fwhm: float = 3.0,
                  neighbours: int = 3, gain: float = 1.0, read_noise: float = 3.5,
                  ridge: float = 1e-3, fibermap: Optional[FiberMap] = None,
                  profile_model: Optional[dict] = None) -> RSS:
    """Simultaneous per-column profile fit that deconvolves adjacent-fiber overlap.

    Per column the spatial pixels are modelled as a sum of fiber profiles and the
    amplitudes are solved by inverse-variance weighted least squares over a
    **banded** normal-equation system (each fiber couples only to +/-
    ``neighbours``):  ``f = (A^T W A)^-1 A^T W D``.

    Two safeguards keep it from amplifying noise (the classic failure of naive
    deconvolution): the weights use a **smooth model variance** from a profile
    first pass (not the per-pixel data) -- one weight per pixel, from all traces
    together -- and a small Tikhonov ``ridge`` is added to the diagonal to
    stabilise the inversion when fibers overlap heavily.
    Masked pixels (cosmic rays) are dropped from the fit.

    The variance is the diagonal of the inverse normal matrix (see
    :func:`_banded_inv_diag`), so it includes the uncertainty of the
    neighbours' amplitudes. Couplings beyond ``neighbours`` are left out of the
    normal matrix: with SMI's Lorentzian wings the third neighbour still
    matters, hence the default of 3. This is the legacy joint
    (``extract.joint_model: legacy``); the Gaussian + Lorentzian fit of SMI
    Paper II is :func:`fibra.core.glcomb.extract_joint_gl`.
    """
    from scipy.linalg import solveh_banded

    data = image.data
    ny, nx = data.shape
    cols = np.arange(nx)
    sigma = float(fwhm) / 2.3548
    badmask = image.mask if image.mask is not None else np.zeros(data.shape, bool)
    nfib = len(coeffs)
    centres = np.array([np.polyval(c, cols) for c in coeffs])  # (nfib, nx)
    order = np.argsort(centres[:, nx // 2])                    # spatial order

    bw = int(neighbours)
    pars = [_profile_params(profile_model, i, nx, sigma) for i in range(nfib)]
    smax = max(float(np.max(p_[0])) for p_ in pars) if pars else sigma
    gmax = max((p_[3] for p_ in pars if p_[2] > 0), default=0.0)
    span = int(min(40, np.ceil(max(4 * smax, 4 * gmax)))) + 1
    flux = np.zeros((nfib, nx)); fvar = np.zeros((nfib, nx))
    jmask = np.zeros((nfib, nx), bool)

    for x in cols:
        cen = centres[order, x] + np.array([pars[k][1][x] for k in order])   # ascending spatial centres
        ab = np.zeros((bw + 1, nfib))
        rhs = np.zeros(nfib)
        rows_i, P_i = [], []
        mcol = np.zeros(ny)                     # first-guess model of the whole column
        for s in range(nfib):
            r0 = int(np.floor(cen[s])) - span
            r1 = int(np.ceil(cen[s])) + span
            rr = np.arange(max(0, r0), min(ny, r1 + 1))
            if rr.size == 0:                    # trace extrapolated off-frame at this
                # column (untracked edge): clamp to the nearest in-frame pixel so the
                # band solver stays well-formed; the off-frame model contributes ~0.
                rr = np.array([int(np.clip(round(float(cen[s])), 0, ny - 1))])
            ps = pars[order[s]]
            P = _fiber_profile(rr.astype(float), cen[s], ps[0][x], ps[2], ps[3])
            good = (~badmask[rr, x]).astype(float)
            denom = np.sum(P * P * good)
            amp0 = np.sum(P * data[rr, x] * good) / denom if denom > 0 else 0.0
            mcol[rr] += max(amp0, 0.0) * P
            rows_i.append(rr); P_i.append(P)
        # one smooth, model-based weight per PIXEL from all traces together: a
        # weight from each fiber's own model alone over-weights its wing pixels,
        # where the neighbour's light dominates the noise, and makes the normal
        # matrix inconsistent (each off-diagonal term used one fiber's weights)
        wcol = (~badmask[:, x]).astype(float) / _ccd_var(mcol, gain, read_noise)
        for s in range(nfib):
            rr, P = rows_i[s], P_i[s]
            W = wcol[rr]
            rhs[s] = np.sum(P * W * data[rr, x])
            ab[bw, s] = np.sum(P * P * W)             # diagonal
        jmask[order, x] = ab[bw] <= 0                # no unmasked pixel (e.g. a chip gap)
        # Tikhonov ridge for a stable (non-noise-amplifying) inversion
        diag = ab[bw].copy(); diag[diag == 0] = 1.0
        ab[bw] = ab[bw] + ridge * diag
        # off-diagonals within the band (overlapping neighbours only)
        for s in range(nfib):
            for k in range(1, bw + 1):
                t = s + k
                if t >= nfib:
                    break
                ra, rb = rows_i[s], rows_i[t]
                lo = max(ra[0], rb[0]); hi = min(ra[-1], rb[-1])
                if hi < lo:
                    continue
                ia = slice(lo - ra[0], hi - ra[0] + 1)
                ib = slice(lo - rb[0], hi - rb[0] + 1)
                val = np.sum(P_i[s][ia] * P_i[t][ib] * wcol[lo:hi + 1])
                ab[bw - k, t] = val                    # upper diagonal entry
        try:
            amp = solveh_banded(ab, rhs, lower=False)
            v = _banded_inv_diag(ab)            # (N^-1)_ii: includes the neighbours' uncertainty
        except Exception:
            amp = np.where(ab[bw] > 0, rhs / ab[bw], 0.0)
            v = np.where(ab[bw] > 0, 1.0 / ab[bw], 0.0)
        flux[order, x] = amp
        fvar[order, x] = v

    rss = RSS(flux=flux, var=fvar, fibermap=_check_map(fibermap, flux.shape[0]),
              header=image.header.copy(),
              mask=jmask if image.mask is not None else None)
    pdesc = (f"fwhm={fwhm}" if profile_model is None
             else f"profile={profile_model.get('kind', 'model')}")
    return rss.log(f"extract joint {pdesc} neighbours={neighbours} n_fiber={nfib}")


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------
def extract_arc(image: Image2D, coeffs: np.ndarray, *, lower: float = -5.0,
                upper: float = 5.0, fibermap: Optional[FiberMap] = None,
                apertures: Optional[ApertureSet] = None,
                aploss: Optional[dict] = None) -> RSS:
    """Extract an arc with **boxcar** summation using a trace from a continuum source.

    Arcs are emission-line frames with no continuum, so they cannot be self-traced
    and must not be profile-weighted (optimal/joint would distort line flux and
    centroids). The caller supplies ``coeffs`` traced from a flat or the science
    frame; this always sums over the aperture (no neighbour clipping, so blended
    arc lines from adjacent fibers are not suppressed).
    """
    return extract_boxcar(image, coeffs, lower=lower, upper=upper,
                          clip_neighbours=False, fibermap=fibermap,
                          apertures=apertures, aploss=aploss)


def extract_fibres(image: Image2D, coeffs: np.ndarray, *, method: str = "boxcar",
                   lower: float = -5.0, upper: float = 5.0,
                   clip_neighbours: bool = True, fwhm: float = 3.0,
                   neighbours: int = 3, gain: float = 1.0, read_noise: float = 3.5,
                   background: str = "none", b_sample: str = "-12:-8,8:12",
                   b_order: int = 1, b_function: str = "chebyshev",
                   bg2d_anchors: str = "", bg2d_nsum: int = 11,
                   bg2d_slit_method: str = "spline3",
                   bg2d_slit_order: int = 4,
                   b_niterate: int = 0,
                   b_low_reject: float = 3.0, b_high_reject: float = 3.0,
                   saturation: float = 0.0, clean: bool = False,
                   lsigma: float = 4.0, usigma: float = 4.0,
                   fibermap: Optional[FiberMap] = None,
                   apertures: Optional[ApertureSet] = None,
                   aploss: Optional[dict] = None,
                   profile_model: Optional[dict] = None,
                   gl_model=None, joint_opts: Optional[dict] = None) -> RSS:
    """Extract by the named method: ``boxcar`` | ``optimal`` | ``joint``.

    ``joint`` with ``gl_model`` (a :class:`fibra.core.glcomb.GLModel`) is the
    Gaussian + Lorentzian joint fit of SMI Paper II
    (:func:`fibra.core.glcomb.extract_joint_gl`), with ``joint_opts`` its
    keyword options (background, bg_iter, reach, shift, shift_range, clip);
    without it, the 0.2.6 joint (fixed ``fwhm`` or ``profile_model``).

    ``profile_model`` replaces the fixed-``fwhm`` Gaussian of the optimal and
    joint methods by measured profiles (ignored by the boxcar).

    background / b_* apply to ``boxcar``; clean / lsigma / usigma apply to
    ``optimal``; ``saturation`` applies to both boxcar and optimal; ``apertures``
    and ``aploss`` (per-fiber apertures, aperture-loss correction) apply to
    boxcar and optimal -- ``joint`` fits profiles without an aperture."""
    if method == "boxcar":
        return extract_boxcar(image, coeffs, lower=lower, upper=upper,
                              clip_neighbours=clip_neighbours, background=background,
                              b_sample=b_sample, b_order=b_order, b_function=b_function,
                              bg2d_anchors=bg2d_anchors, bg2d_nsum=bg2d_nsum,
                              bg2d_slit_method=bg2d_slit_method,
                              bg2d_slit_order=bg2d_slit_order,
                              b_niterate=b_niterate,
                              b_low_reject=b_low_reject, b_high_reject=b_high_reject,
                              saturation=saturation, fibermap=fibermap,
                              apertures=apertures, aploss=aploss)
    if method == "optimal":
        return extract_optimal(image, coeffs, fwhm=fwhm, lower=lower, upper=upper,
                               clip_neighbours=clip_neighbours, gain=gain,
                               read_noise=read_noise, saturation=saturation,
                               clean=clean, lsigma=lsigma, usigma=usigma,
                               fibermap=fibermap, apertures=apertures, aploss=aploss,
                               profile_model=profile_model)
    if method == "joint" and gl_model is not None:
        from . import glcomb
        opts = dict(joint_opts or {})
        if str(opts.get("background", "gaps")).lower() == "surface" and opts.get("surface") is None:
            from .background import build_surface, parse_anchors
            anch = parse_anchors(bg2d_anchors)
            if anch:
                opts["surface"] = build_surface(np.asarray(image.data, float), anch,
                                                nsum=int(bg2d_nsum), method=str(bg2d_slit_method),
                                                order=int(bg2d_slit_order))
            else:
                print("[extract] joint background 'surface' but extract.bg2d_anchors is empty; "
                      "no background subtracted")
        return glcomb.extract_joint_gl(image, coeffs, gl_model, gain=gain,
                                       read_noise=read_noise, saturation=saturation,
                                       fibermap=_check_map(fibermap, len(coeffs)), **opts)
    if method == "joint":
        return extract_joint(image, coeffs, fwhm=fwhm, neighbours=neighbours,
                             gain=gain, read_noise=read_noise, fibermap=fibermap,
                             profile_model=profile_model)
    raise ValueError(f"unknown extraction method {method!r} "
                     f"(boxcar | optimal | joint)")
