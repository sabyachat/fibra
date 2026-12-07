"""Wing-contamination (fiber cross-talk) correction from pinhole data.

Aperture extraction credits fiber i with everything inside its window, which
includes the PSF wings of its neighbours; symmetrically, part of fiber i's own
flux lands outside its window. A pinhole mask exposure gives ISOLATED traces,
so their cross-dispersion profiles measure the true wing shape free of blending.

The model here follows the six-step recipe:

1. the ``n_traces`` pinhole traces are detected and traced; each defines a slit
   ZONE, assigned by nearest pinhole in y -- i.e. symmetric about each pinhole's
   y coordinate -- and its wing profile is recorded per zone in ``nxbins``
   dispersion bins (the wing shape varies along the slit and along dispersion);
2. fiber LOCATIONS come from the flat-derived trace coefficients (the same
   ``coeffs`` the extraction uses);
3. the contamination fraction c_ij = (flux of source j landing in aperture i)
   / (flux of j inside its own aperture) follows from integrating the zone
   profile over the two windows;
4. the correction reaches every neighbour within ``max_dist`` pixels of a trace
   centre; ``max_dist = 0`` derives the distance automatically as the extent
   where the measured wings stay above ``wing_floor`` of the peak;
5. the modelled contribution of fiber j into fiber i is c_ij(x) * F_j(x):
   a function of their distance (through the measured profile) and of the
   source's peak amplitude (linearity of light);
6. fractions are evaluated with the zone profile of the source fiber, so each
   of the ``n_traces`` slit zones applies its own wing shape.

``apply_crosstalk`` then solves the banded system (I + C_off) F_true = F_meas
per dispersion column (or a single-pass subtraction with ``mode='subtract'``).
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.signal import find_peaks
from scipy.linalg import solve_banded

from ..containers import RSS


# ------------------------------------------------------------- pinholes
def isolated_peaks(prof: np.ndarray, peaks: np.ndarray, heights: np.ndarray,
                   isolation: float, ratio: float) -> np.ndarray:
    """Boolean per peak: True when no other part of the profile between
    ``isolation/2`` and ``isolation`` rows from it exceeds ``ratio`` times its
    height, i.e. no neighbouring trace of that strength lies within
    ``isolation`` rows. The inner half is the peak's own core and is skipped."""
    ok = np.ones(peaks.size, bool)
    if not isolation or isolation <= 0:
        return ok
    n = prof.size
    for k, (p, h) in enumerate(zip(peaks, heights)):
        lo, hi = int(max(0, p - isolation)), int(min(n, p + isolation + 1))
        idx = np.arange(lo, hi)
        ring = np.abs(idx - p) > 0.5 * isolation
        if ring.any() and np.nanmax(prof[idx[ring]]) > ratio * h:
            ok[k] = False
    return ok


def detect_pinhole_traces(data: np.ndarray, *, n_traces: int = 7,
                          nsum: int = 15, order: int = 2,
                          n_steps: int = 25, window: int = 7,
                          isolation: float = 0.0, isolation_ratio: float = 0.02) -> np.ndarray:
    """Detect and trace isolated traces; returns (n_traces, order+1) polynomial
    coefficients (np.polyval convention), sorted by y.

    The frame can be a pinhole-mask exposure or any frame in which some traces
    are isolated, for example a bright star that lights a few fibers whose
    neighbours on the slit are dark. With ``isolation`` > 0 only peaks with no
    other trace brighter than ``isolation_ratio`` of their height within
    ``isolation`` rows are kept, and the ``n_traces`` brightest of those are used."""
    d = np.asarray(data, float)
    ny, nx = d.shape
    c0 = nx // 2
    prof = np.nansum(d[:, c0 - nsum // 2:c0 + nsum // 2 + 1], axis=1)
    prof = prof - np.median(prof)
    pk, props = find_peaks(prof, distance=6, height=0.05 * np.nanmax(prof))
    hts = props["peak_heights"]
    iso = isolated_peaks(prof, pk, hts, isolation, isolation_ratio)
    if iso.sum() < n_traces:
        raise ValueError(f"crosstalk: found {pk.size} traces, {int(iso.sum())} of them isolated "
                         f"(no neighbour above {isolation_ratio:g} of the peak within "
                         f"{isolation:g} rows); {n_traces} needed — check crosstalk.pinhole "
                         f"(profile frame), crosstalk.n_traces and crosstalk.isolation")
    pk, hts = pk[iso], hts[iso]
    top = pk[np.argsort(hts)[::-1][:n_traces]]
    ys0 = np.sort(top.astype(float))

    cols = np.linspace(nsum, nx - nsum - 1, n_steps).astype(int)
    coeffs = []
    for y0 in ys0:
        yprev, xs, ys = y0, [], []
        for c in cols:
            col = np.nansum(d[:, c - nsum // 2:c + nsum // 2 + 1], axis=1)
            lo = int(max(0, round(yprev) - window))
            hi = int(min(ny, round(yprev) + window + 1))
            seg = col[lo:hi] - np.min(col[lo:hi])
            tot = seg.sum()
            if tot <= 0:
                continue
            yc = lo + float(np.sum(np.arange(hi - lo) * seg) / tot)
            xs.append(c); ys.append(yc); yprev = yc
        if len(xs) <= order:
            raise ValueError("crosstalk: pinhole trace lost while tracking")
        coeffs.append(np.polyfit(xs, ys, order))
    return np.array(sorted(coeffs, key=lambda c: np.polyval(c, c0)))


def measure_wing_profiles(data: np.ndarray, pin_coeffs: np.ndarray, *,
                          halfwidth: int = 25, nxbins: int = 8):
    """Record each pinhole's cross-dispersion profile per dispersion bin.

    Returns dict(dy, P (ntr, nxbins, ndy) peak-normalised profiles,
    xbin_centers, pin_coeffs, halfwidth). Profiles are floor-subtracted using
    the outer 15% of the window and clipped at zero.
    """
    d = np.asarray(data, float)
    ny, nx = d.shape
    ntr = len(pin_coeffs)
    dy = np.arange(-halfwidth, halfwidth + 1, dtype=float)
    edges = np.linspace(0, nx, nxbins + 1).astype(int)
    centers = 0.5 * (edges[:-1] + edges[1:])
    P = np.zeros((ntr, nxbins, dy.size))
    yy = np.arange(ny, dtype=float)
    # frame background per column from rows FAR from every pinhole trace, so
    # true wing signal at the recording edge is not mistaken for background
    # (a flat-floor subtraction there systematically under-measures the wings)
    ymat = np.array([np.polyval(c, np.arange(nx)) for c in pin_coeffs])  # (ntr, nx)
    for t, cf in enumerate(pin_coeffs):
        for b in range(nxbins):
            cols = np.arange(edges[b], edges[b + 1], 2)
            acc = []
            for c in cols:
                yc = float(np.polyval(cf, c))
                if yc < halfwidth + 1 or yc > ny - halfwidth - 2:
                    continue
                far = np.min(np.abs(yy[:, None] - ymat[:, c][None, :]),
                             axis=1) > halfwidth + 8
                bg = float(np.median(d[far, c])) if far.any() else None
                samp = np.interp(yc + dy, yy, d[:, c])
                if bg is not None:
                    samp = samp - bg
                acc.append(samp)
            if not acc:
                raise ValueError("crosstalk: pinhole too close to the detector "
                                 "edge for the requested halfwidth")
            prof = np.median(np.array(acc), axis=0)
            outer = np.abs(dy) > 0.95 * halfwidth
            prof = prof - min(0.0, float(np.median(prof[outer])))  # residual only if negative
            if not np.isfinite(prof).all() or prof.max() <= 0:
                raise ValueError("crosstalk: empty pinhole profile")
            far_any = (np.min(np.abs(yy[:, None]
                                     - ymat[:, cols[0]][None, :]), axis=1)
                       > halfwidth + 8).any()
            if not far_any:                       # no empty rows: fall back to tail
                prof = prof - np.median(prof[np.abs(dy) > 0.85 * halfwidth])
            prof = np.clip(prof, 0.0, None)
            pk = prof.max() or 1.0
            P[t, b] = prof / pk
    return dict(dy=dy, P=P, xbin_centers=centers,
                pin_coeffs=np.asarray(pin_coeffs, float),
                halfwidth=int(halfwidth))


def build_model(pinhole_image: np.ndarray, *, n_traces: int = 7,
                halfwidth: int = 25, nxbins: int = 8,
                trace_order: int = 2, isolation: float = 0.0,
                isolation_ratio: float = 0.02) -> dict:
    """Steps 1 of the recipe: detect+trace the isolated traces and record the
    per-zone wing profiles. The result is the persistent calibration product.
    ``isolation`` (rows; 0 = ``halfwidth``) selects isolated traces, so the frame
    need not be a pinhole exposure."""
    iso = float(isolation) if isolation and isolation > 0 else float(halfwidth)
    cf = detect_pinhole_traces(pinhole_image, n_traces=n_traces,
                               order=trace_order, isolation=iso,
                               isolation_ratio=isolation_ratio)
    return measure_wing_profiles(pinhole_image, cf, halfwidth=halfwidth,
                                 nxbins=nxbins)


def save_model(model: dict, path: str) -> None:
    np.savez(path, **{k: np.asarray(v) for k, v in model.items()})


def load_model(path: str) -> dict:
    z = np.load(path)
    return {k: z[k] for k in z.files}


# ------------------------------------------------------------- fractions
def _cdf(P_row: np.ndarray, dy: np.ndarray) -> np.ndarray:
    c = np.concatenate([[0.0], np.cumsum(0.5 * (P_row[1:] + P_row[:-1])
                                         * np.diff(dy))])
    return c


def _integral(cdf: np.ndarray, dy: np.ndarray, a: float, b: float) -> float:
    lo, hi = (a, b) if a <= b else (b, a)
    lo = float(np.clip(lo, dy[0], dy[-1]))
    hi = float(np.clip(hi, dy[0], dy[-1]))
    return float(np.interp(hi, dy, cdf) - np.interp(lo, dy, cdf))


def crosstalk_fraction(P_row: np.ndarray, dy: np.ndarray, delta: float,
                       lower: float, upper: float) -> float:
    """c = flux of the source landing in an aperture offset by ``delta`` from
    the source centre, divided by the flux inside the source's own aperture —
    so subtracting c * F_meas(source) removes exactly what extraction credited
    the neighbour with (step 3, evaluated at distance ``delta``: step 5)."""
    cdf = _cdf(P_row, dy)
    own = _integral(cdf, dy, lower, upper)
    if own <= 0:
        return 0.0
    return _integral(cdf, dy, delta + lower, delta + upper) / own


def _gl(dy, s, eta, gam):
    return (1.0 - eta) * np.exp(-0.5 * (dy / s) ** 2) + eta / (1.0 + (dy / gam) ** 2)


def fit_wings(model: dict) -> dict:
    """Gaussian-plus-Lorentzian fit of every zone's bin-averaged, peak-normalised
    profile: ``P(dy) = (1-eta) exp(-dy^2/2 sigma^2) + eta / (1 + dy^2/gamma^2)``.
    Returns arrays ``sigma``, ``eta``, ``gamma`` (one per zone) and the zone
    centres ``y`` at the middle dispersion bin. ``eta`` is the wing's share of
    the peak and ``gamma`` its half width at half maximum (rows)."""
    from scipy.optimize import curve_fit
    dy = np.asarray(model["dy"], float)
    P = np.asarray(model["P"], float).mean(axis=1)                 # (ntr, ndy)
    xb = np.asarray(model["xbin_centers"], float)
    yz = np.array([np.polyval(c, xb[xb.size // 2]) for c in np.asarray(model["pin_coeffs"], float)])
    out = {"sigma": [], "eta": [], "gamma": [], "y": yz}
    for prof in P:
        prof = prof / (prof.max() or 1.0)
        s0 = max(0.5, float(np.sqrt(np.sum(prof * dy ** 2) / max(np.sum(prof), 1e-9))) / 2.0)
        try:
            p, _ = curve_fit(_gl, dy, prof, p0=[s0, 0.02, 2.0 * s0],
                             bounds=([0.3, 0.0, 0.5], [float(dy.max()), 0.5, 4.0 * float(dy.max())]),
                             maxfev=20000)
        except Exception:
            p = (s0, 0.0, 2.0 * s0)
        for k, v in zip(("sigma", "eta", "gamma"), p):
            out[k].append(float(v))
    return {k: np.asarray(v, float) for k, v in out.items()}


def auto_max_dist(model: dict, wing_floor: float) -> float:
    """Step 4 (automatic variant): the distance where the strongest measured
    wing falls below ``wing_floor`` of the peak."""
    dy = np.asarray(model["dy"], float)
    P = np.asarray(model["P"], float)
    envelope = P.max(axis=(0, 1))
    above = np.where(envelope >= float(wing_floor))[0]
    if above.size == 0:
        return float(np.max(np.abs(dy)))
    return float(np.max(np.abs(dy[above])))


def _fractions_from_bounds(model, ybin_unused, fiber_coeffs, zone, xb, offs, D, bounds, npix):
    """c[i, m, x] for the actual apertures: per-fiber, per-column bounds
    ``bounds = (cen, lo, hi)`` (rows; bounds relative to cen), each (nfib, npix).
    Source j's light inside aperture i over its light inside its own aperture,
    both from j's zone profile centred on j's trace. Evaluated on a column grid
    (the model bins plus 65 regular columns) and interpolated between."""
    dy = np.asarray(model["dy"], float)
    P = np.asarray(model["P"], float)
    ntr, nb, _ = P.shape
    cdf = np.array([[_cdf(P[t, b], dy) for b in range(nb)] for t in range(ntr)])   # (ntr, nb, ndy)
    cen, lo, hi = (np.asarray(a, float) for a in bounds)
    nfib = cen.shape[0]
    grid = np.unique(np.concatenate([xb, np.linspace(0, npix - 1, 65)]).round()).astype(int)
    grid = grid[(grid >= 0) & (grid < npix)]
    xs = np.arange(npix, dtype=float)
    trace = np.array([np.polyval(c, xs) for c in fiber_coeffs])                    # (nfib, npix)
    off = cen - trace
    cg = np.zeros((nfib, len(offs), grid.size))

    def integ(cdf_row, a, b):
        a = np.clip(a, dy[0], dy[-1]); b = np.clip(b, dy[0], dy[-1])
        return np.interp(b, dy, cdf_row) - np.interp(a, dy, cdf_row)

    for g, x in enumerate(grid):
        if nb == 1:
            w, fw = 0, 0.0
        else:
            w = int(np.clip(np.searchsorted(xb, x) - 1, 0, nb - 2))
            fw = float(np.clip((x - xb[w]) / max(xb[w + 1] - xb[w], 1.0), 0.0, 1.0))
        wb = w if (nb == 1 or fw < 0.5) else w + 1
        zj_all = zone[:, wb]
        cdf_g = cdf[:, w] if nb == 1 else (1.0 - fw) * cdf[:, w] + fw * cdf[:, min(w + 1, nb - 1)]
        own = np.empty(nfib)
        for z in np.unique(zj_all):
            jj = np.where(zj_all == z)[0]
            own[jj] = integ(cdf_g[z], off[jj, x] + lo[jj, x], off[jj, x] + hi[jj, x])
        for m, k in enumerate(offs):
            i = np.arange(nfib); j = i + k
            ok = (j >= 0) & (j < nfib)
            i, j = i[ok], j[ok]
            delta = trace[i, x] - trace[j, x]
            near = np.abs(delta) <= D
            i, j, delta = i[near], j[near], delta[near]
            for z in np.unique(zj_all[j]):
                sel = zj_all[j] == z
                ii, jj, dd = i[sel], j[sel], delta[sel]
                a = dd + off[ii, x] + lo[ii, x]; b = dd + off[ii, x] + hi[ii, x]
                with np.errstate(all="ignore"):
                    cg[ii, m, g] = np.where(own[jj] > 0, integ(cdf_g[z], a, b) / own[jj], 0.0)
    return cg, grid


# ------------------------------------------------------------- application
def apply_crosstalk(rss: RSS, model: dict, fiber_coeffs: np.ndarray, *,
                    lower: float = -5.0, upper: float = 5.0,
                    max_dist: float = 0.0, wing_floor: float = 1e-3,
                    mode: str = "solve", bounds=None) -> RSS:
    """Remove neighbour-wing contamination from an extracted RSS.

    Fractions are evaluated with the SOURCE fiber's zone profile (nearest
    pinhole in y — symmetric zones, step 6), interpolated along dispersion
    between the model's x bins, and scale linearly with the measured source
    flux (step 5). ``mode='solve'`` solves (I + C_off) F_true = F_meas per
    column with a banded solver; ``mode='subtract'`` is the single-pass
    first-order subtraction. Variance gains the first-order term
    sum_j c_ij^2 var_j.

    ``bounds = (cen, lo, hi)`` (each (nfib, npix), as the extraction used
    them: per-fiber table, wavelength knots and neighbour clipping) replaces
    the uniform ``lower``/``upper``. The fluxes must be the extracted ones,
    before any aperture-loss division: c is relative to the source's own
    aperture flux.
    """
    F = np.asarray(rss.flux, float)
    nfib, npix = F.shape
    dy = np.asarray(model["dy"], float)
    P = np.asarray(model["P"], float)
    pin_cf = np.asarray(model["pin_coeffs"], float)
    xb = np.asarray(model["xbin_centers"], float)
    ntr, nb, _ = P.shape

    D = float(max_dist) if max_dist and max_dist > 0 else auto_max_dist(model, wing_floor)

    xs = np.arange(npix, dtype=float)
    ypos = np.array([np.polyval(c, xs) for c in fiber_coeffs])      # (nfib, npix)
    if ypos.shape[0] != nfib:
        raise ValueError(f"crosstalk: {ypos.shape[0]} traces != {nfib} fibers")

    ybin = np.array([np.polyval(c, xb) for c in fiber_coeffs])      # (nfib, nb)
    pinb = np.array([np.polyval(c, xb) for c in pin_cf])            # (ntr, nb)
    zone = np.argmin(np.abs(ybin[:, None, :] - pinb[None, :, :]), axis=1)  # (nfib, nb)

    spacing = np.diff(np.sort(ybin[:, nb // 2]))
    K = int(np.ceil(D / max(spacing.min(), 1.0))) if spacing.size else 1
    K = max(1, min(K, nfib - 1))

    # c[b, i, k] for neighbour offset k in [-K..K]\{0}
    offs = [k for k in range(-K, K + 1) if k != 0]
    cgrid = None
    if bounds is not None:
        cgrid, grid = _fractions_from_bounds(model, ybin, fiber_coeffs, zone, xb, offs, D,
                                             bounds, npix)
        gpos = np.searchsorted(grid, xs)
    cbin = np.zeros((nb, nfib, len(offs)))
    for b in (range(nb) if cgrid is None else []):
        for i in range(nfib):
            for m, k in enumerate(offs):
                j = i + k
                if j < 0 or j >= nfib:
                    continue
                delta = ybin[i, b] - ybin[j, b]                     # aperture i vs source j
                if abs(delta) > D:
                    continue
                cbin[b, i, m] = crosstalk_fraction(P[zone[j, b], b], dy,
                                                   delta, lower, upper)

    # interpolate along dispersion
    w = np.clip(np.searchsorted(xb, xs) - 1, 0, nb - 2)
    frac = (xs - xb[w]) / np.maximum(xb[w + 1] - xb[w], 1.0)
    frac = np.clip(frac, 0.0, 1.0)

    flux = F.copy()
    var = None if rss.var is None else np.asarray(rss.var, float).copy()
    max_c, tot_moved = 0.0, 0.0
    for xcol in range(npix):
        if cgrid is not None:
            g1 = int(np.clip(gpos[xcol], 1, grid.size - 1)); g0 = g1 - 1
            t = float(np.clip((xcol - grid[g0]) / max(grid[g1] - grid[g0], 1), 0.0, 1.0))
            C = (1.0 - t) * cgrid[:, :, g0] + t * cgrid[:, :, g1]
        else:
            b0 = int(w[xcol]); fw = float(frac[xcol])
            C = (1.0 - fw) * cbin[b0] + fw * cbin[b0 + 1]           # (nfib, len(offs))
        max_c = max(max_c, float(C.max(initial=0.0)))
        if mode == "subtract":
            contrib = np.zeros(nfib)
            for m, k in enumerate(offs):
                j = np.arange(nfib) + k
                ok = (j >= 0) & (j < nfib)
                contrib[ok] += C[ok, m] * F[j[ok], xcol]
            flux[:, xcol] = F[:, xcol] - contrib
            tot_moved += float(np.abs(contrib).sum())
        else:
            ab = np.zeros((2 * K + 1, nfib))
            ab[K] = 1.0
            for m, k in enumerate(offs):
                j = np.arange(nfib) + k
                ok = (j >= 0) & (j < nfib)
                ab[K - k, j[ok]] = C[ok, m]
            sol = solve_banded((K, K), ab, F[:, xcol])
            tot_moved += float(np.abs(F[:, xcol] - sol).sum())
            flux[:, xcol] = sol
        if var is not None:
            addv = np.zeros(nfib)
            for m, k in enumerate(offs):
                j = np.arange(nfib) + k
                ok = (j >= 0) & (j < nfib)
                addv[ok] += (C[ok, m] ** 2) * var[j[ok], xcol]
            var[:, xcol] = var[:, xcol] + addv

    out = RSS(flux=flux, var=var, mask=rss.mask, wavelength=rss.wavelength,
              fibermap=rss.fibermap, header=rss.header.copy())
    out.header["XTALK"] = (True, "neighbour cross-talk removed (fibra.core.crosstalk)")
    out.header["XTALKAP"] = ("table" if bounds is not None else "uniform",
                             "apertures the fractions used")
    return out.log(f"crosstalk corrected ({mode}, {'per-fiber apertures' if bounds is not None else f'aperture {lower:g}..{upper:g}'}): {ntr} zones, reach {D:.1f} px, "
                   f"max c={max_c:.4f}, moved {tot_moved / max(np.abs(F).sum(), 1):.4%} "
                   f"of total flux")
