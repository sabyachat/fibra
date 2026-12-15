"""
fibra.core.register
-------------------
Dither offsets measured on the cubes of the individual exposures.

Each exposure's cube is collapsed into a map -- white light (the mean over all
wavelengths, or over chosen bands) or an emission-line map (the line window
minus the continuum beside it). The maps are then registered in either of two
ways:

``xcorr``     the map is matched to a template by least squares,
              M_k(x) = a_k T(x + d_k) + b_k, after a coarse cross-correlation
              search. Suited to extended objects (galaxies, nebulae).
``centroid``  the light-weighted centroid around the brightest peak, iterated
              within ``radius`` arcsec. Suited to compact objects (stars).

The template is the reference map when one is given -- an image of the known
object (white light, or an emission map such as a MaNGA or narrow-band map) on
any pixel scale -- and otherwise the first exposure's map. With a reference
the offsets place every exposure on the reference's frame; without it they are
relative to the first exposure (whose offset is then exactly zero).

Sign convention: the same as ``combine``. An exposure's fibers are placed at
``sky_x + x_offset``, ``sky_y + y_offset``; a feature seen at p_k in exposure
k and at p_ref in the template gives offset = p_ref - p_k. ``flux_scale`` is
the factor that brings exposure k to the flux level of the first exposure
(``a_0 / a_k``), as ``combine`` multiplies by it.

Coordinates are those of the fiber map (arcsec): a fibra cube's pixel (i, j)
is centred at x = CUBEXORG + (i + 0.5) * CUBESCAL, y = CUBEYORG + (j + 0.5) *
CUBESCAL (CUBEXORG/CUBEYORG are the grid's lower-left corner).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np

MAP_KINDS = ("white", "line")
METHODS = ("xcorr", "centroid")


@dataclass
class SkyMap:
    """A 2-D map on a regular arcsec grid. ``data[j, i]`` is at
    x = x0 + i * scale, y = y0 + j * scale. ``valid`` marks usable pixels."""
    data: np.ndarray
    x0: float
    y0: float
    scale: float
    valid: np.ndarray
    label: str = ""
    path: str = ""

    def xy(self):
        ny, nx = self.data.shape
        return (self.x0 + np.arange(nx) * self.scale,
                self.y0 + np.arange(ny) * self.scale)

    def sampler(self):
        """f(x, y) -> map value at arcsec positions (cubic; NaN outside)."""
        from scipy.ndimage import map_coordinates
        d = np.where(self.valid, self.data, 0.0)

        def f(x, y):
            i = (np.asarray(x, float) - self.x0) / self.scale
            j = (np.asarray(y, float) - self.y0) / self.scale
            out = map_coordinates(d, [j.ravel(), i.ravel()], order=3, mode="constant",
                                  cval=np.nan).reshape(np.shape(i))
            ny, nx = d.shape
            inside = (i >= 0) & (i <= nx - 1) & (j >= 0) & (j <= ny - 1)
            return np.where(inside, out, np.nan)
        return f


@dataclass
class OffsetResult:
    x_offset: float
    y_offset: float
    flux_scale: float = 1.0
    err_x: float = float("nan")
    err_y: float = float("nan")
    quality: float = float("nan")   # xcorr: correlation of map and fitted template; centroid: peak S/N
    note: str = ""
    path: str = ""


def parse_ranges(spec) -> List[List[float]]:
    """"lo:hi[,lo:hi]" (Angstrom) -> [[lo, hi], ...]; blank -> []."""
    out = []
    for tok in str(spec or "").replace(";", ",").split(","):
        tok = tok.strip()
        if not tok:
            continue
        try:
            a, b = (float(v) for v in tok.replace(" ", "").split(":"))
        except (TypeError, ValueError):
            raise ValueError(f"wavelength range {tok!r} must be lo:hi in Angstrom")
        out.append([min(a, b), max(a, b)])
    return out


def _wave_axis(header, nw):
    for c, d, p in (("CRVAL3", "CD3_3", "CRPIX3"), ("CRVAL3", "CDELT3", "CRPIX3")):
        if c in header and (d in header):
            return float(header[c]) + (np.arange(nw) + 1 - float(header.get(p, 1.0))) * float(header[d])
    return None


def _grid_from_header(h, nx, ny):
    """(x0, y0, scale) of a fibra cube/map; else None."""
    if str(h.get("PIXSHAPE", "rectangle")).strip().lower().startswith("hex"):
        raise ValueError("hexagonal-spaxel cubes are staggered row by row; build the "
                         "per-exposure cubes with cube.pixel_shape: rectangle to measure offsets")
    if "CUBESCAL" in h and "CUBEXORG" in h and "CUBEYORG" in h:
        # CUBEXORG/CUBEYORG are the grid's lower-left CORNER: pixel i spans
        # [org + i*s, org + (i+1)*s], so its centre is org + (i + 0.5)*s
        s = float(h["CUBESCAL"])
        return float(h["CUBEXORG"]) + 0.5 * s, float(h["CUBEYORG"]) + 0.5 * s, s
    if "CDELT1A" in h and "CRPIX1A" in h and "CRVAL1A" in h:      # fibra's offset WCS
        s = float(h["CDELT1A"])
        return (float(h["CRVAL1A"]) - (float(h["CRPIX1A"]) - 1.0) * s,
                float(h["CRVAL2A"]) - (float(h["CRPIX2A"]) - 1.0) * float(h.get("CDELT2A", s)), s)
    return None


def _collapse(cube, w, ranges, ivar=None, block=256):
    """Mean over the channels inside ``ranges`` (all channels when empty),
    ignoring NaN; block by block so a large cube is never fully in memory."""
    nw = cube.shape[0]
    keep = np.ones(nw, bool)
    if ranges:
        if w is None:
            raise ValueError("this cube has no wavelength axis, so wavelength ranges cannot be used")
        keep[:] = False
        for lo, hi in ranges:
            keep |= (w >= lo) & (w <= hi)
        if not keep.any():
            raise ValueError(f"no channel of the cube lies in {ranges} "
                             f"(cube covers {w[0]:.1f}-{w[-1]:.1f} A)")
    idx = np.where(keep)[0]
    s = np.zeros(cube.shape[1:]); n = np.zeros(cube.shape[1:])
    for a in range(0, idx.size, block):
        sl = idx[a:a + block]
        d = np.asarray(cube[sl[0]:sl[-1] + 1], float)[sl - sl[0]]
        ok = np.isfinite(d)
        if ivar is not None:
            iv = np.asarray(ivar[sl[0]:sl[-1] + 1], float)[sl - sl[0]]
            ok &= np.isfinite(iv) & (iv > 0)
        s += np.where(ok, d, 0.0).sum(0)
        n += ok.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = s / n
    return m, n, idx.size


def cube_map(path, kind="white", band="", line="", cont="", ext=0, label=None) -> SkyMap:
    """Collapse a fibra cube into a :class:`SkyMap`.

    kind 'white': mean over ``band`` (blank = all wavelengths).
    kind 'line' : (mean in ``line``) - (mean in ``cont``), times the number of
                  line channels; ``cont`` blank = two windows as wide as the
                  line window on either side of it."""
    from astropy.io import fits
    kind = str(kind or "white").strip().lower()
    if kind not in MAP_KINDS:
        raise ValueError(f"map kind must be one of {MAP_KINDS}, not {kind!r}")
    with fits.open(path, memmap=True) as hd:
        h = hd[ext].header
        cube = hd[ext].data
        if cube is None or cube.ndim != 3:
            raise ValueError(f"{os.path.basename(path)}: HDU {ext} is not a 3-D cube")
        nw, ny, nx = cube.shape
        g = _grid_from_header(h, nx, ny)
        if g is None:
            raise ValueError(f"{os.path.basename(path)}: no fibra spatial grid "
                             f"(CUBEXORG/CUBEYORG/CUBESCAL) in the header")
        w = _wave_axis(h, nw)
        ivar = hd["IVAR"].data if "IVAR" in hd and hd["IVAR"].data is not None \
            and hd["IVAR"].data.shape == cube.shape else None
        if kind == "white":
            m, n, nch = _collapse(cube, w, parse_ranges(band), ivar)
            valid = n >= 0.5 * nch
            lab = f"white light {band}" if band else "white light (all wavelengths)"
        else:
            lr = parse_ranges(line)
            if len(lr) != 1:
                raise ValueError("an emission map needs a single line window, lo:hi in Angstrom")
            lo, hi = lr[0]
            cr = parse_ranges(cont) or [[lo - (hi - lo) - 2.0, lo - 2.0],
                                        [hi + 2.0, hi + (hi - lo) + 2.0]]
            ml, nl, nchl = _collapse(cube, w, lr, ivar)
            mc, nc, nchc = _collapse(cube, w, cr, ivar)
            m = (ml - mc) * nchl
            valid = (nl >= 0.5 * nchl) & (nc >= 0.5 * nchc)
            lab = f"emission {lo:g}-{hi:g} A minus continuum"
    m = np.where(valid & np.isfinite(m), m, np.nan)
    return SkyMap(m, g[0], g[1], g[2], np.isfinite(m), label or lab, path)


def read_reference(path, ext=None, plane=None, scale=None, origin=None, rotation=0.0,
                   flip_x=False, kind="white", band="", line="", cont="",
                   smooth_fwhm=0.0) -> SkyMap:
    """A reference map of the known object, as a :class:`SkyMap` in the
    fiber-map frame (arcsec).

    A 2-D image is used as it is (``plane`` picks a plane of a 3-D stack of
    maps, e.g. a MaNGA DAP extension); a fibra cube is collapsed like the
    exposures. ``scale`` (arcsec/pixel) comes from the header when blank:
    CUBESCAL, else the CD/CDELT matrix (degrees), else PIXSCALE/SECPIX.
    ``origin`` = "i,j" pixel (0-based) at x = y = 0; blank = the fibra grid
    when present, else the image centre. ``flip_x`` mirrors the image left to
    right first; ``rotation`` (deg) then turns it counter-clockwise onto the
    fiber-map x, y axes. ``smooth_fwhm`` (arcsec) blurs a sharp image to the
    resolution of the cubes (about the seeing combined with the fiber size)."""
    from astropy.io import fits
    with fits.open(path) as hd:
        if ext in (None, ""):
            ext = next((k for k, u in enumerate(hd)
                        if u.data is not None and getattr(u.data, "ndim", 0) >= 2), None)
            if ext is None:
                raise ValueError(f"{os.path.basename(path)} holds no image")
        else:
            try:
                ext = int(ext)
            except (TypeError, ValueError):
                ext = str(ext)
        u = hd[ext]
        h = u.header
        d = np.asarray(u.data, float)
    if d.ndim == 3 and plane in (None, "") and _grid_from_header(h, d.shape[2], d.shape[1]) is not None:
        ref = cube_map(path, kind=kind, band=band, line=line, cont=cont,
                       ext=ext if isinstance(ext, int) else 0, label="reference cube")
        d, g = ref.data, (ref.x0, ref.y0, ref.scale)
        if rotation or flip_x:
            raise ValueError("rotation/flip apply to reference images, not to a fibra cube "
                             "(it is already in the fiber-map frame)")
        return SkyMap(d, *g, np.isfinite(d), f"reference {os.path.basename(path)} ({ref.label})", path)
    if d.ndim == 3:
        k = int(plane or 0)
        if not 0 <= k < d.shape[0]:
            raise ValueError(f"reference plane {k} outside 0..{d.shape[0] - 1}")
        d = d[k]
    if d.ndim != 2:
        raise ValueError(f"reference HDU {ext} is {d.ndim}-D; need a 2-D map")
    ny, nx = d.shape
    g = _grid_from_header(h, nx, ny)
    if scale in (None, "", 0, 0.0):
        if g is not None:
            scale = g[2]
        elif "CD1_1" in h or "CDELT1" in h:
            cd11 = float(h.get("CD1_1", h.get("CDELT1", 0.0)))
            cd21 = float(h.get("CD2_1", 0.0))
            scale = 3600.0 * float(np.hypot(cd11, cd21))
        else:
            scale = next((float(h[k]) for k in ("PIXSCALE", "SECPIX", "PIXSCAL") if k in h), None)
        if not scale:
            raise ValueError(f"{os.path.basename(path)}: pixel scale not in the header; "
                             f"give the reference scale in arcsec per pixel")
    scale = float(scale)
    if origin not in (None, ""):
        oi, oj = (float(v) for v in str(origin).replace(";", ",").split(","))
    elif g is not None:
        oi, oj = -g[0] / g[2], -g[1] / g[2]
    else:
        oi, oj = (nx - 1) / 2.0, (ny - 1) / 2.0
    if flip_x:
        d = d[:, ::-1]
        oi = nx - 1 - oi
    rot = float(rotation or 0.0) % 360.0
    if rot:
        # resample onto an un-rotated grid of the same scale about the origin
        from scipy.ndimage import map_coordinates
        r = np.hypot(max(oi, nx - 1 - oi), max(oj, ny - 1 - oj))
        n = int(np.ceil(r)) * 2 + 1
        c = n // 2
        jj, ii = np.mgrid[0:n, 0:n].astype(float)
        th = np.deg2rad(rot)
        # an output pixel at (ii - c, jj - c) comes from the input rotated back
        xi = np.cos(th) * (ii - c) + np.sin(th) * (jj - c) + oi
        yj = -np.sin(th) * (ii - c) + np.cos(th) * (jj - c) + oj
        dd = np.where(np.isfinite(d), d, 0.0)
        out = map_coordinates(dd, [yj.ravel(), xi.ravel()], order=3, mode="constant",
                              cval=np.nan).reshape(n, n)
        okm = map_coordinates(np.isfinite(d).astype(float), [yj.ravel(), xi.ravel()],
                              order=1, mode="constant", cval=0.0).reshape(n, n) > 0.99
        d = np.where(okm, out, np.nan)
        oi = oj = float(c)
    x0, y0 = -oi * scale, -oj * scale
    if smooth_fwhm and float(smooth_fwhm) > 0:
        # bring a sharp image to the resolution of the cubes (seeing, fiber
        # size and the cube kernel) so the template matches their light profile
        from scipy.ndimage import gaussian_filter
        sig = float(smooth_fwhm) / 2.3548 / scale
        ok = np.isfinite(d)
        num = gaussian_filter(np.where(ok, d, 0.0), sig)
        den = gaussian_filter(ok.astype(float), sig)
        with np.errstate(invalid="ignore", divide="ignore"):
            d = np.where(ok & (den > 0.5), num / den, np.nan)
    return SkyMap(d, x0, y0, scale, np.isfinite(d), f"reference {os.path.basename(path)}", path)


# ---------------------------------------------------------------------------
def _background(m):
    v = m.data[m.valid]
    return float(np.nanmedian(v)) if v.size else 0.0


def centroid(m: SkyMap, radius=2.0, iters=5, start=None):
    """Light-weighted centroid (arcsec) within ``radius`` of the brightest
    smoothed peak (or of ``start``), recentred ``iters`` times; returns
    (x, y, flux in the aperture, peak S/N)."""
    from scipy.ndimage import gaussian_filter
    d = np.where(m.valid, m.data, np.nan)
    bg = _background(m)
    w = np.where(m.valid, d - bg, 0.0)
    xs, ys = m.xy()
    X, Y = np.meshgrid(xs, ys)
    if start is None:
        sm = gaussian_filter(np.where(m.valid, w, 0.0), 1.0)
        j, i = np.unravel_index(int(np.nanargmax(sm)), sm.shape)
        cx, cy = float(xs[i]), float(ys[j])
    else:
        cx, cy = map(float, start)
    for _ in range(int(iters)):
        ap = m.valid & (np.hypot(X - cx, Y - cy) <= radius)
        ww = np.clip(np.where(ap, w, 0.0), 0.0, None)
        t = ww.sum()
        if t <= 0:
            raise ValueError(f"{os.path.basename(m.path) or 'map'}: no light above the "
                             f"background within {radius} arcsec of the peak")
        nx_, ny_ = float((ww * X).sum() / t), float((ww * Y).sum() / t)
        if np.hypot(nx_ - cx, ny_ - cy) < 1e-4 * m.scale:
            cx, cy = nx_, ny_
            break
        cx, cy = nx_, ny_
    ap = m.valid & (np.hypot(X - cx, Y - cy) <= radius)
    flux = float(np.where(ap, w, 0.0).sum())
    noise = 1.4826 * float(np.nanmedian(np.abs(w[m.valid & ~ap] - np.nanmedian(w[m.valid & ~ap])))) \
        if (m.valid & ~ap).any() else np.nan
    snr = float(np.nanmax(np.where(ap, w, np.nan)) / noise) if noise and np.isfinite(noise) else np.nan
    return cx, cy, flux, snr


def _map_scale(v):
    """Robust amplitude of a map's values (90th percentile of the absolute
    deviation from the median); 1 when undefined."""
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return 1.0
    sc = float(np.percentile(np.abs(v - np.median(v)), 90))
    if not np.isfinite(sc) or sc <= 0:
        sc = float(np.max(np.abs(v))) if np.any(v) else 1.0
    return sc if np.isfinite(sc) and sc > 0 else 1.0


def fit_shift(m: SkyMap, template, max_shift=3.0, step=None):
    """Least-squares shift of map ``m`` onto ``template`` (a SkyMap):
    m(x) = a * T(x + d) + b. Returns (dx, dy, a, b, err_dx, err_dy, corr).

    The map and the template are each divided by their robust amplitude
    before the fit and ``a``, ``b`` are scaled back afterwards: maps in
    physical flux units (about 1e-17 erg/s/cm2/A) otherwise give residuals so
    small that the optimiser stops at the coarse search grid, with zero errors
    and a meaningless amplitude."""
    from scipy.optimize import least_squares
    f_raw = template.sampler()
    st = _map_scale(template.data[template.valid & np.isfinite(template.data)])
    xs, ys = m.xy()
    X, Y = np.meshgrid(xs, ys)
    ok = m.valid & np.isfinite(m.data)
    x, y, z = X[ok], Y[ok], m.data[ok]
    sz = _map_scale(z)
    z = z / sz

    def f(xx, yy):
        return f_raw(xx, yy) / st
    step = float(step or m.scale / 2.0)
    best = None
    grid = np.arange(-max_shift, max_shift + 1e-9, step)
    for dx in grid:
        for dy in grid:
            t = f(x + dx, y + dy)
            g = np.isfinite(t)
            if g.sum() < max(10, 0.3 * z.size):
                continue
            tt, zz = t[g] - t[g].mean(), z[g] - z[g].mean()
            den = np.sqrt((tt ** 2).sum() * (zz ** 2).sum())
            if den <= 0:
                continue
            c = float((tt * zz).sum() / den)
            if best is None or c > best[0]:
                best = (c, dx, dy)
    if best is None:
        raise ValueError(f"{os.path.basename(m.path) or 'map'}: the map and the template "
                         f"do not overlap within {max_shift} arcsec")

    def resid(p):
        t = f(x + p[0], y + p[1])
        r = z - (p[2] * t + p[3])
        return np.where(np.isfinite(r), r, 0.0)

    t0 = f(x + best[1], y + best[2]); g = np.isfinite(t0)
    A = np.vstack([t0[g], np.ones(g.sum())]).T
    a0, b0 = np.linalg.lstsq(A, z[g], rcond=None)[0]
    sol = least_squares(resid, [best[1], best[2], a0, b0], x_scale=[m.scale, m.scale,
                                                                       abs(a0) or 1.0, 1.0])
    p = sol.x
    r = resid(p)
    dof = max(1, r.size - 4)
    s2 = float((r ** 2).sum() / dof)
    try:
        cov = np.linalg.inv(sol.jac.T @ sol.jac) * s2
        ex, ey = float(np.sqrt(cov[0, 0])), float(np.sqrt(cov[1, 1]))
    except np.linalg.LinAlgError:
        ex = ey = float("nan")
    t = f(x + p[0], y + p[1]); g = np.isfinite(t)
    corr = float(np.corrcoef(t[g], z[g])[0, 1]) if g.sum() > 3 else float("nan")
    if max(abs(p[0]), abs(p[1])) > max_shift + m.scale:
        raise ValueError(f"{os.path.basename(m.path) or 'map'}: the fitted shift "
                         f"({p[0]:+.2f}, {p[1]:+.2f}) arcsec runs past the search range "
                         f"({max_shift} arcsec); widen it or check the map")
    # amplitude and background back in the units of the map and the template
    return (float(p[0]), float(p[1]), float(p[2]) * sz / st, float(p[3]) * sz,
            ex, ey, corr)


def measure_offsets(cube_paths: Sequence[str], *, kind="white", band="", line="", cont="",
                    method="xcorr", reference: Optional[SkyMap] = None, radius=2.0,
                    max_shift=3.0, flux_scale=True, ext=0, on_progress=None):
    """Offsets of every exposure, from its cube. Returns a list of
    :class:`OffsetResult` in the order of ``cube_paths``."""
    method = str(method or "xcorr").strip().lower()
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, not {method!r}")
    if len(cube_paths) < 1:
        raise ValueError("no cubes given")
    maps = []
    for k, p in enumerate(cube_paths):
        if on_progress:
            on_progress(f"map {k + 1}/{len(cube_paths)}: {os.path.basename(p)}")
        maps.append(cube_map(p, kind=kind, band=band, line=line, cont=cont, ext=ext))
    out: List[OffsetResult] = []
    if method == "xcorr":
        tmpl = reference if reference is not None else maps[0]
        amps = []
        for k, m in enumerate(maps):
            if reference is None and k == 0:
                amps.append(1.0)
                out.append(OffsetResult(0.0, 0.0, 1.0, 0.0, 0.0, 1.0,
                                        "template (first exposure)", m.path))
                continue
            dx, dy, a, b, ex, ey, corr = fit_shift(m, tmpl, max_shift=max_shift)
            amps.append(a)
            out.append(OffsetResult(dx, dy, 1.0, ex, ey, corr, "", m.path))
        if flux_scale:
            a0 = amps[0]
            for r, a in zip(out, amps):
                r.flux_scale = float(a0 / a) if a and np.isfinite(a) and a > 0 else 1.0
    else:
        if reference is not None:
            rx, ry, rf, _ = centroid(reference, radius=radius)
        cents = [centroid(m, radius=radius) for m in maps]
        if reference is None:
            rx, ry = cents[0][0], cents[0][1]
        f0 = cents[0][2]
        for m, (cx, cy, fl, snr) in zip(maps, cents):
            sc = float(f0 / fl) if (flux_scale and fl > 0) else 1.0
            out.append(OffsetResult(rx - cx, ry - cy, sc, float("nan"), float("nan"), snr,
                                    f"centroid ({cx:+.3f}, {cy:+.3f})", m.path))
    return out


def frame_of_cube(path: str) -> str:
    """The exposure a per-exposure cube was built from: '<frame>_cube.fits' -> '<frame>'."""
    b = os.path.basename(path)
    for suf in ("_cube.fits", "_cube.fit", ".fits"):
        if b.endswith(suf):
            return b[: -len(suf)]
    return b


def write_offsets(path: str, results: Sequence[OffsetResult], *, header_lines=()):
    """Write the offsets in the format ``combine`` reads (one ``x_offset
    y_offset flux_scale`` row per exposure, arcsec), each row commented with
    its exposure, the uncertainty and the match quality."""
    with open(path, "w") as fh:
        fh.write("# x_offset  y_offset  flux_scale   (arcsec; one row per exposure)\n")
        for line in header_lines:
            fh.write(f"# {line}\n")
        for r in results:
            q = (f"  err ({r.err_x:.3f}, {r.err_y:.3f})" if np.isfinite(r.err_x) else "") + \
                (f"  quality {r.quality:.3f}" if np.isfinite(r.quality) else "") + \
                (f"  {r.note}" if r.note else "")
            fh.write(f"{r.x_offset:10.4f} {r.y_offset:10.4f} {r.flux_scale:8.4f}   "
                     f"# {frame_of_cube(r.path)}{q}\n")
    return path
