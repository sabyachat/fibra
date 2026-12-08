"""
fibra.core.cube
------------------
Spatial reconstruction, ported from ``cube_ifu.py`` into pure functions that
operate on / return containers.  Both algorithms from the original are kept:

* inverse-drizzle  (area-overlap, flux-conserving, sub-grid refined)
* modified-Shepard / Gaussian  (MaNGA / Law et al. 2016)

The inverse-variance cube is threaded through:  ivar_out = 1 / sum_i (w_i^2 / ivar_i).
``rss_to_cube`` is the high-level entry that feeds both flux and ivar from an RSS
container and returns a :class:`~fibra.containers.Cube`.
"""

from __future__ import annotations

from copy import copy
from typing import Optional, Tuple

import numpy as np

from ..containers import RSS, Cube, FiberMap


def rss_aligned_xy(fm, n_rss):
    """Sky positions (sky_x, sky_y) per RSS row.

    A fiber map may carry extra parked/unassigned fibers (blank trace, stored as
    0) that have no extracted spectrum, so it can be *longer* than the RSS (e.g.
    333 map rows vs 327 spectra).  The pipeline indexes RSS rows by ``trace-1``, so
    this lines the map's positions up with ``rss.flux`` by that column and drops the
    parked entries.  When the map is already 1:1 with the RSS the arrays are
    returned unchanged.  Any RSS row with no matching map entry falls back to the
    field-centre mean so it never poisons the grid extent."""
    sx = np.asarray(fm.sky_x, float)
    sy = np.asarray(fm.sky_y, float)
    trace = np.asarray(getattr(fm, "trace", None)
                       if getattr(fm, "trace", None) is not None
                       else np.arange(1, len(sx) + 1), int)
    if len(sx) == n_rss and trace.size == n_rss and np.array_equal(trace, np.arange(1, n_rss + 1)):
        return sx, sy                                  # already 1:1 with the RSS
    ax = np.full(n_rss, np.nan)
    ay = np.full(n_rss, np.nan)
    fiber_id = trace - 1
    ok = (fiber_id >= 0) & (fiber_id < n_rss)
    ax[fiber_id[ok]] = sx[ok]
    ay[fiber_id[ok]] = sy[ok]
    miss = ~np.isfinite(ax)
    if miss.any():                                     # RSS rows absent from the map
        ax[miss] = np.nanmean(ax) if np.isfinite(ax).any() else 0.0
        ay[miss] = np.nanmean(ay) if np.isfinite(ay).any() else 0.0
    return ax, ay


# ---------------------------------------------------------------------------
def aligned_sky_mask(fm, n_rss):
    """Row-aligned sky-fiber mask (True = sky) for an RSS with ``n_rss`` rows,
    using the same trace-id alignment as :func:`rss_aligned_xy`. Rows with no
    map entry (or a map with no sky information) come back False, so this is
    always safe to use for exclusion."""
    mask = np.zeros(n_rss, bool)
    try:
        sm = np.asarray(fm.sky_mask(), bool)
    except Exception:
        return mask
    if sm.size == 0 or not sm.any():
        return mask
    trace = np.asarray(getattr(fm, "trace", None)
                       if getattr(fm, "trace", None) is not None
                       else np.arange(1, sm.size + 1), int)
    fiber_id = trace - 1
    ok = (fiber_id >= 0) & (fiber_id < n_rss)
    mask[fiber_id[ok]] = sm[ok]
    return mask


def change_coords(core_x, core_y, core_diameter, input_grid_dims, output_grid_dims):
    """Rescale fiber centroids from an input grid to an output grid (same FOV).

    Scale must be equal in x and y.  (0,0) is the upper-left of the output grid.
    """
    osize_y, osize_x = output_grid_dims
    size_y, size_x = input_grid_dims
    scale_x = osize_x / size_x
    scale_y = osize_y / size_y
    if not np.isclose(scale_x, scale_y):
        raise ValueError("change_coords requires equal x/y scaling (fixed FOV).")
    s = scale_x
    return (np.asarray(core_x, float) * s,
            np.asarray(core_y, float) * s,
            np.asarray(core_diameter, float) * s)


# ---------------------------------------------------------------------------
def ifu_to_grid(fiber_data, core_x_pixels, core_y_pixels, core_diameter_pixels,
                grid_dimensions_pixels, *, use_gaussian_weights=True,
                gaussian_sigma_pixels=1.4, rlim_pixels=3.2,
                use_broadcasting=False, ivar_data=None, show_progress=False,
                sample_centers=None):
    """Reconstruct a cube from fiber spectra.  Returns (out, weight_map).

    If ``ivar_data`` is given, ``out`` is ``[flux_cube, ivar_cube]``; otherwise it
    is ``flux_cube``.  Logic preserved from the original ``cube_ifu.ifu_to_grid``.

    ``sample_centers`` optionally supplies the output pixels' centre coordinates
    as ``(XC, YC)`` arrays broadcastable to ``(1, size_y, size_x)`` in the same
    pixel units as the fiber positions — this is how :func:`rss_to_cube` places
    spaxels on a **hexagonal** lattice (odd rows staggered, rows sqrt(3)/2
    apart). Only the Gaussian kernel evaluates arbitrary centres; the drizzle
    weights integrate over square cells, so they require the default grid.
    """
    fiber_data = np.atleast_2d(np.asarray(fiber_data, float))
    N_fibers, Nels = fiber_data.shape

    cx = np.atleast_1d(np.asarray(core_x_pixels, float)).reshape(-1, 1, 1)
    cy = np.atleast_1d(np.asarray(core_y_pixels, float)).reshape(-1, 1, 1)
    cdiam = np.atleast_1d(np.asarray(core_diameter_pixels, float))
    if cdiam.size == 1 and N_fibers > 1:
        cdiam = np.full(N_fibers, float(cdiam.flat[0]))
    core_radius = (cdiam / 2.0).reshape(-1, 1, 1)

    if isinstance(grid_dimensions_pixels, int):
        size_y = size_x = grid_dimensions_pixels
    else:
        size_x, size_y = int(grid_dimensions_pixels[0]), int(grid_dimensions_pixels[1])

    Y, X = np.ogrid[0:size_y, 0:size_x]
    Y = Y[np.newaxis, ...]
    X = X[np.newaxis, ...]

    if ivar_data is not None:
        ivar_data = np.atleast_2d(np.asarray(ivar_data, float))

    # ---- weight maps -----------------------------------------------------
    if not use_gaussian_weights:
        if sample_centers is not None:
            raise ValueError("drizzle weights integrate over square pixels; "
                             "hexagonal output pixels need method: gaussian")
        # inverse-drizzle: fractional area overlap on a refined sub-grid
        weight_map = np.zeros((N_fibers, size_y, size_x))
        sel = ((np.abs(X + 0.5 - cx) < core_radius + 0.5) &
               (np.abs(Y + 0.5 - cy) < core_radius + 0.5))
        weight_map[sel] = 1.0
        idx = np.argwhere(weight_map)
        sl, rows, cols = idx[:, 0], idx[:, 1], idx[:, 2]
        rmin = [int(np.min(rows[sl == i])) for i in range(N_fibers)]
        rmax = [int(np.max(rows[sl == i])) + 1 for i in range(N_fibers)]
        cmin = [int(np.min(cols[sl == i])) for i in range(N_fibers)]
        cmax = [int(np.max(cols[sl == i])) + 1 for i in range(N_fibers)]
        rfac = (100 / cdiam).astype(int)
        rfac[rfac < 1] = 1
        for i in range(N_fibers):
            rf = rfac[i]
            rsize_y = (rmax[i] - rmin[i]) * rf
            rsize_x = (cmax[i] - cmin[i]) * rf
            Yr, Xr = np.ogrid[0:rsize_y, 0:rsize_x]
            maskr = np.zeros((rsize_y, rsize_x))
            maskr[np.sqrt((Xr + cmin[i] * rf + 0.5 - cx[i, 0, 0] * rf) ** 2 +
                          (Yr + rmin[i] * rf + 0.5 - cy[i, 0, 0] * rf) ** 2)
                  < core_radius[i, 0, 0] * rf] = 1
            patch = maskr.reshape(rmax[i] - rmin[i], rf, cmax[i] - cmin[i], rf)
            patch = patch.sum(axis=(1, 3)).astype(float) / rf ** 2
            weight_map[i, rmin[i]:rmax[i], cmin[i]:cmax[i]] = patch
        alpha = 1.0 / np.nansum(weight_map, axis=(1, 2)).reshape(-1, 1, 1)
    else:
        # modified-Shepard / Gaussian (Law et al. 2016)
        sigma = np.atleast_1d(np.asarray(gaussian_sigma_pixels, float))
        if sigma.size == 1 and N_fibers > 1:
            sigma = np.full(N_fibers, float(sigma.flat[0]))
        if sample_centers is None:
            r2 = ((X + 0.5) - cx) ** 2 + ((Y + 0.5) - cy) ** 2
        else:
            XC, YC = sample_centers
            r2 = (XC - cx) ** 2 + (YC - cy) ** 2
        weight_map = np.exp(-0.5 * r2 / sigma.reshape(N_fibers, 1, 1) ** 2)
        if rlim_pixels is not None:
            rlim = np.atleast_1d(np.asarray(rlim_pixels, float))
            if rlim.size == 1 and N_fibers > 1:
                rlim = np.full(N_fibers, float(rlim.flat[0]))
            weight_map[np.sqrt(r2) > rlim.reshape(N_fibers, 1, 1)] = 0.0
        alpha = 1.0 / (np.pi * core_radius ** 2)
        if np.ndim(alpha) and np.size(alpha) == 1:
            alpha = np.full((N_fibers, 1, 1), float(np.asarray(alpha).flat[0]))

    # ---- reconstruction --------------------------------------------------
    # Sparse-footprint, wavelength-chunked accumulation. The old code built,
    # PER WAVELENGTH, half a dozen dense (N_fibers, size_y, size_x) temporaries
    # (and with use_broadcasting=True one dense (N_fibers, Nels, size_y, size_x)
    # array -- hundreds of GB for a realistic cube). Each fiber's kernel only
    # touches a handful of spaxels, so we precompute those footprints once and
    # accumulate flux/norm/ivar per wavelength CHUNK on flat planes: peak extra
    # memory is ~3 chunk-planes regardless of fiber or channel count, and the
    # numerics (NaN-flux fibers dropped per channel, norm==0 -> 0, ivar via
    # sum w'^2/ivar with zero-ivar fibers killing the spaxel) are identical to
    # the old per-channel loop. ``use_broadcasting`` is kept for compatibility
    # but both settings now take this bounded path.
    bar = None
    if show_progress:
        try:
            from progress.bar import FillingCirclesBar
            bar = FillingCirclesBar("Spatial reconstruction", max=Nels)
        except Exception:
            bar = None

    S = size_y * size_x
    alpha_f = np.broadcast_to(np.asarray(alpha, float).reshape(-1),
                              (N_fibers,)).astype(float)
    foot_idx, foot_w = [], []
    wm_flat = weight_map.reshape(N_fibers, S)
    for f in range(N_fibers):
        wf = wm_flat[f]
        sel = np.isfinite(wf) & (wf > 0)
        foot_idx.append(np.flatnonzero(sel))
        foot_w.append(wf[sel].astype(float))

    # chunk size: keep the 3 working planes near ~256 MB, whatever the grid size
    target = 256 * 1024 * 1024
    chunk = int(max(1, min(Nels, target // max(1, 3 * S * 8))))

    out_cube = np.zeros((Nels, size_y, size_x))
    ivar_cube = np.zeros_like(out_cube) if ivar_data is not None else None
    out_flat = out_cube.reshape(Nels, S)
    ivar_flat = ivar_cube.reshape(Nels, S) if ivar_cube is not None else None

    for j0 in range(0, Nels, chunk):
        J = slice(j0, min(Nels, j0 + chunk))
        c = J.stop - J.start
        valid = ~np.isnan(fiber_data[:, J])              # (N_fibers, c)
        norm = np.zeros((c, S))
        for f in range(N_fibers):                        # pass 1: per-channel norm
            idx = foot_idx[f]
            if idx.size:
                norm[:, idx] += foot_w[f][None, :] * valid[f][:, None]
        den = np.zeros((c, S)) if ivar_data is not None else None
        ochunk = out_flat[J]                             # view into the cube
        for f in range(N_fibers):                        # pass 2: accumulate
            idx = foot_idx[f]
            if not idx.size:
                continue
            sel = norm[:, idx]                           # (c, k)
            ok = valid[f][:, None] & (sel > 0)
            with np.errstate(divide="ignore", invalid="ignore"):
                wprime = np.where(ok, alpha_f[f] * foot_w[f][None, :] / sel, 0.0)
            fj = np.where(valid[f], fiber_data[f, J], 0.0)
            ochunk[:, idx] += fj[:, None] * wprime
            if den is not None:
                iv = ivar_data[f, J]
                with np.errstate(divide="ignore", invalid="ignore"):
                    contrib = np.where(wprime > 0, wprime ** 2 / iv[:, None], 0.0)
                contrib[np.isnan(contrib)] = 0.0         # NaN-ivar fiber: skipped
                den[:, idx] += contrib                   # inf (zero-ivar) -> ivar 0
        if ivar_flat is not None:
            with np.errstate(divide="ignore", invalid="ignore"):
                iv_chunk = np.where(den > 0, 1.0 / den, 0.0)
            iv_chunk[np.isnan(iv_chunk)] = 0.0
            ivar_flat[J] = iv_chunk
        if bar is not None:
            for _ in range(c):
                bar.next()
    if bar is not None:
        bar.finish()

    if ivar_data is not None:
        return [out_cube, ivar_cube], weight_map
    return out_cube, weight_map


# ---------------------------------------------------------------------------
# Tier 3.4 -- Differential atmospheric refraction (DAR)
# ---------------------------------------------------------------------------
def _refraction_arcsec(wave_angstrom, zenith_rad, T=7.0, P=600.0, f=8.0):
    """Atmospheric refraction (arcsec) vs wavelength (Filippenko 1982).

    T [C], P [mm Hg], f [mm Hg] water-vapour pressure; defaults ~ a mid-altitude
    site. Returns R(lambda) = 206265 * (n-1) * tan(z).
    """
    wum = np.asarray(wave_angstrom, float) / 1e4               # micron
    s2 = (1.0 / wum) ** 2
    n_m1_e6 = 64.328 + 29498.1 / (146.0 - s2) + 255.4 / (41.0 - s2)   # (n-1) x 1e6, dry air, 15 C, 760 mm Hg
    n_m1 = n_m1_e6 * 1e-6
    n_m1 *= P * (1 + (1.049 - 0.0157 * T) * 1e-6 * P) / (720.883 * (1 + 0.003661 * T))
    n_m1 -= (0.0624 - 0.000680 * s2) / (1 + 0.003661 * T) * f * 1e-6
    return 206265.0 * n_m1 * np.tan(zenith_rad)


def compute_dar_offsets(wavelength, airmass, *, ref_wave=None, parallactic_angle=0.0,
                        temperature=7.0, pressure=600.0, water_vapour=8.0):
    """Per-wavelength (dx, dy) DAR offsets in **arcsec**, relative to ref_wave.

    Offsets point along the parallactic angle (deg, E of N). Use the ADR track
    ``stdcor`` already fits if you have it; this analytic model is the fallback.
    """
    wave = np.asarray(wavelength, float)
    if ref_wave is None:
        ref_wave = float(np.median(wave))
    z = np.arccos(1.0 / max(float(airmass), 1.0 + 1e-6))
    R = _refraction_arcsec(wave, z, temperature, pressure, water_vapour)
    R0 = _refraction_arcsec(np.array([ref_wave]), z, temperature, pressure, water_vapour)[0]
    dR = R - R0
    pa = np.radians(parallactic_angle)
    return dR * np.sin(pa), dR * np.cos(pa)


def apply_dar(flux_cube, ivar_cube, dx_pixels, dy_pixels):
    """Register cube planes to the reference wavelength by shifting each plane by
    ``(-dy, -dx)``. Valid because the gridding kernel is shift-invariant on the
    regular output grid (a first-order DAR correction)."""
    from scipy.ndimage import shift as ndshift
    out = np.empty_like(flux_cube)
    ivo = None if ivar_cube is None else np.empty_like(ivar_cube)
    for j in range(flux_cube.shape[0]):
        sh = (-dy_pixels[j], -dx_pixels[j])
        out[j] = ndshift(flux_cube[j], sh, order=1, mode="constant", cval=0.0)
        if ivar_cube is not None:
            ivo[j] = ndshift(ivar_cube[j], sh, order=1, mode="constant", cval=0.0)
    return out, ivo


# ---------------------------------------------------------------------------
# Tier 3.4 -- spaxel covariance
# ---------------------------------------------------------------------------
def normalized_weights(weight_map, alpha):
    """Per-spaxel normalised reconstruction weights (no-NaN case):
    w'_i = weight_map_i / sum_i(weight_map_i) * alpha_i.  Shape (nfib, ny, nx)."""
    wm = np.asarray(weight_map, float)
    norm = np.nansum(wm, axis=0)
    norm[norm == 0] = np.nan
    a = np.asarray(alpha, float).reshape(wm.shape[0], 1, 1)
    wn = wm / norm * a
    wn[np.isnan(wn)] = 0.0
    return wn


def aperture_variance(wnorm, fiber_ivar_col, spaxel_mask):
    """Exact variance of a spaxel-summed spectrum **including covariance**.

    Summed aperture value = sum_i (sum_{s in ap} w'_{i,s}) f_i, so
    Var = sum_i Wtot_i^2 / ivar_i with Wtot_i = sum over aperture of w'_{i}.
    Naive per-spaxel-ivar summation ignores the cross terms and underestimates
    this; use this helper for binned spectra.
    """
    Wtot = np.tensordot(wnorm, spaxel_mask.astype(float), axes=([1, 2], [0, 1]))
    iv = np.asarray(fiber_ivar_col, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        var_i = np.where(iv > 0, 1.0 / iv, 0.0)
    return float(np.sum(Wtot ** 2 * var_i))


def covariance_factor(wnorm, fiber_ivar_col, spaxel_mask, ivar_plane):
    """Ratio sqrt(true aperture variance) / sqrt(naive sum of spaxel variances).
    >1 means the naive ivar cube underestimates the binned error."""
    true_var = aperture_variance(wnorm, fiber_ivar_col, spaxel_mask)
    with np.errstate(divide="ignore", invalid="ignore"):
        spvar = np.where(ivar_plane > 0, 1.0 / ivar_plane, 0.0)
    naive = float(np.sum(spvar * spaxel_mask))
    if naive <= 0:
        return 1.0
    return float(np.sqrt(true_var / naive))


# ---------------------------------------------------------------------------
# Tier 3.5 -- celestial WCS
# ---------------------------------------------------------------------------
def write_linear_wcs(header, *, wave, scale_arcsec, x_lo, y_lo,
                     scale_y_arcsec=None):
    """Write the default 3-axis linear WCS every cube should carry, so viewers
    (ds9's cube slider, QFitsView, astropy) can display **wavelength** per
    plane and arcsec offsets per spaxel.

    Axes 1/2: LINEAR in arcsec, origin at the grid's fiber-map-frame origin
    (pixel centres sit at ``lo + (i + 0.5) * scale``, matching the gridding
    kernel). Axis 3: ``AWAV`` in Angstrom (arc line lists are air
    wavelengths), ``CRVAL3 = wave[0]``, ``CDELT3`` = the median channel step —
    a header comment flags a non-linear wavelength axis (``dispcor`` ``native``
    grids), where the linear WCS is the median-step approximation."""
    header["WCSAXES"] = 3
    sy = float(scale_y_arcsec) if scale_y_arcsec is not None else float(scale_arcsec)
    for ax, lo, sc in ((1, x_lo, float(scale_arcsec)), (2, y_lo, sy)):
        header[f"CTYPE{ax}"] = "LINEAR"
        header[f"CUNIT{ax}"] = "arcsec"
        header[f"CRPIX{ax}"] = 1.0
        header[f"CRVAL{ax}"] = float(lo) + 0.5 * sc
        header[f"CDELT{ax}"] = sc
    if wave is not None and np.size(wave) >= 2:
        wv = np.asarray(wave, float)
        dw = np.diff(wv)
        cd = float(np.median(dw))
        header["CTYPE3"] = "AWAV"
        header["CUNIT3"] = "Angstrom"
        header["CRPIX3"] = 1.0
        header["CRVAL3"] = float(wv[0])
        header["CDELT3"] = cd
        if cd != 0 and float(np.max(np.abs(dw - cd))) > 1e-3 * abs(cd):
            header["COMMENT"] = ("wavelength axis is non-linear; CDELT3 is the "
                                 "median channel step")
    else:                                    # no wavelength axis: keep WCS valid
        header["CTYPE3"] = "LINEAR"
        header["CUNIT3"] = "pixel"
        header["CRPIX3"] = 1.0
        header["CRVAL3"] = 1.0
        header["CDELT3"] = 1.0
    return header


def parse_angle_deg(value, *, is_ra: bool = False) -> float:
    """Angle in degrees from a header value that may be a float, a numeric
    string, or a sexagesimal string ('13:30:51.68', '-60 07 12.3'). RA in
    sexagesimal is hours and is converted (x15); signs on the leading field
    apply to the whole angle (including '-00:xx')."""
    if isinstance(value, (int, float)) and np.isfinite(value):
        return float(value)
    s = str(value).strip()
    try:
        return float(s)                          # decimal-degree string
    except ValueError:
        pass
    parts = s.replace(":", " ").split()
    if not 1 <= len(parts) <= 3:
        raise ValueError(f"cannot parse angle {value!r}")
    neg = parts[0].lstrip().startswith("-")
    nums = [abs(float(parts[0]))] + [float(p) for p in parts[1:]]
    deg = nums[0] + (nums[1] if len(nums) > 1 else 0.0) / 60.0 \
        + (nums[2] if len(nums) > 2 else 0.0) / 3600.0
    if is_ra:
        deg *= 15.0
    return -deg if neg else deg


def write_celestial_wcs(header, *, ra_deg, dec_deg, pa_deg, scale_arcsec, nx, ny,
                        crval3, cdelt3, crpix1=None, crpix2=None,
                        scale_y_arcsec=None, offset_wcs=True, spectral=True):
    """Write a 3-D RA/Dec(TAN) + wavelength WCS into a FITS header.

    RA/Dec are in DEGREES, as the FITS standard requires for celestial axes --
    readers assume it, so they cannot be written in arcsec. ``crpix1/crpix2``
    must be the pixel of the fiber-frame ORIGIN, the point that ``ra_deg`` and
    ``dec_deg`` refer to. That is the grid centre only when the grid happens to
    be centred on the origin; with automatic or asymmetric limits it is not,
    and assuming it shifted every celestial coordinate. The default (grid
    centre) is kept only for callers that do not know the origin.

    ``offset_wcs`` also writes an alternate WCS ('A', named OFFSET) giving the
    spatial axes as offsets in ARCSEC from the IFU centre, in the fiber map's
    own frame. Select it in DS9 (WCS menu -> wcsa) or with
    ``astropy.wcs.WCS(header, key='A')``.
    """
    s = scale_arcsec / 3600.0          # deg / pixel
    pa = np.radians(pa_deg)
    # the RSS header's linear/spectral keywords must not survive next to a CD
    # matrix: a reader that consults CDELTi first would take the RSS's
    # Angstrom-per-pixel as degrees-per-pixel
    for k in ("CDELT1", "CDELT2", "CDELT3", "PC1_1", "PC1_2", "PC2_1", "PC2_2",
              "CROTA1", "CROTA2"):
        if k in header:
            del header[k]
    header["WCSAXES"] = 3
    header["CTYPE1"] = "RA---TAN"; header["CUNIT1"] = "deg"
    header["CTYPE2"] = "DEC--TAN"; header["CUNIT2"] = "deg"
    if spectral:
        header["CTYPE3"] = "WAVE";     header["CUNIT3"] = "Angstrom"
    else:
        # no wavelength solution: say so, rather than label pixels as Angstrom
        header["CTYPE3"] = "PIXEL";    header["CUNIT3"] = "pixel"
        crval3, cdelt3 = 1.0, 1.0
    header["CRPIX1"] = float(crpix1) if crpix1 is not None else nx / 2.0 + 0.5
    header["CRPIX2"] = float(crpix2) if crpix2 is not None else ny / 2.0 + 0.5
    header["CRPIX3"] = 1.0
    header["CRVAL1"] = float(ra_deg)
    header["CRVAL2"] = float(dec_deg)
    header["CRVAL3"] = float(crval3)
    header["CD1_1"] = -s * np.cos(pa); header["CD1_2"] = s * np.sin(pa)
    header["CD2_1"] = s * np.sin(pa);  header["CD2_2"] = s * np.cos(pa)
    header["CD3_3"] = float(cdelt3)
    if offset_wcs:
        sy = scale_y_arcsec if scale_y_arcsec is not None else scale_arcsec
        header["WCSAXESA"] = 3
        header["WCSNAMEA"] = ("OFFSET", "spatial offsets from the IFU centre")
        header["CTYPE1A"] = "XOFFSET"; header["CUNIT1A"] = "arcsec"
        header["CTYPE2A"] = "YOFFSET"; header["CUNIT2A"] = "arcsec"
        if spectral:
            header["CTYPE3A"] = "WAVE";    header["CUNIT3A"] = "Angstrom"
        else:
            header["CTYPE3A"] = "PIXEL";   header["CUNIT3A"] = "pixel"
        header["CRPIX1A"] = header["CRPIX1"]
        header["CRPIX2A"] = header["CRPIX2"]
        header["CRPIX3A"] = 1.0
        header["CRVAL1A"] = 0.0
        header["CRVAL2A"] = 0.0
        header["CRVAL3A"] = float(crval3)
        header["CDELT1A"] = float(scale_arcsec)
        header["CDELT2A"] = float(sy)
        header["CDELT3A"] = float(cdelt3)
    return header


# ---------------------------------------------------------------------------


def rss_to_cube(rss: RSS, fibermap: Optional[FiberMap], *, plate_scale: float,
                out_arcsec_per_pixel: float = 0.5, core_diameter_arcsec: float = 1.0,
                method: str = "gaussian", gaussian_sigma_arcsec: float = 0.7,
                rlim_arcsec: float = 1.6, use_broadcasting: bool = False,
                show_progress: bool = False,
                pixel_shape: str = "rectangle",
                objects_only: bool = True,
                x_min: Optional[float] = None, x_max: Optional[float] = None,
                y_min: Optional[float] = None, y_max: Optional[float] = None,
                dar_correct: bool = False, airmass: Optional[float] = None,
                parallactic_angle: float = 0.0, ref_wave: Optional[float] = None,
                dar_temperature: float = 7.0, dar_pressure: float = 600.0,
                dar_water_vapour: float = 8.0,
                covariance: bool = False,
                celestial_wcs: bool = False, ra_deg: Optional[float] = None,
                dec_deg: Optional[float] = None, position_angle: float = 0.0,
                force_size: Optional[Tuple[int, int]] = None) -> Cube:
    """High-level: build a Cube from an RSS using its fiber map (flux + ivar).

    ``pixel_shape`` chooses the output spaxel lattice: ``rectangle`` (default;
    square spaxels of ``out_arcsec_per_pixel``) or ``hexagon`` — spaxel centres
    on a hexagonal lattice (odd rows staggered by half a pixel, rows
    sqrt(3)/2 x ``out_arcsec_per_pixel`` apart, so each spaxel is a regular
    hexagon with flat-to-flat ``out_arcsec_per_pixel``). Hexagonal pixels use
    the Gaussian kernel (``method: gaussian``); the row stagger cannot be
    expressed in a linear FITS WCS, so the header notes it and the WCS gives
    the even-row centres.

    ``objects_only`` (default) grids **object fibers only** — sky-flagged fibers
    sit far outside the science bundle and would only stretch the grid with
    empty spaxels. ``x_min``/``x_max``/``y_min``/``y_max`` (arcsec, in the fiber
    map's frame) pin the cube's spatial extent exactly; any bound left ``None``
    is taken from the (kept) fiber positions as before, and fibers outside the
    given bounds are dropped.

    Tier-3 options: ``dar_correct`` registers wavelength planes for differential
    atmospheric refraction; ``covariance`` computes a per-channel covariance
    factor (median stored in the header, full array on ``cube.covar_g``);
    ``celestial_wcs`` writes an RA/Dec(TAN)+wavelength WCS (needs ra/dec).
    """
    fm = fibermap or rss.fibermap
    if fm is None:
        raise ValueError("rss_to_cube needs a fiber map (sky_x, sky_y).")

    # arcsec -> output pixels; centre the field.  Align the map's positions to the
    # RSS rows first (the map may carry parked fibers with no spectrum, making it
    # longer than rss.flux -- see rss_aligned_xy).
    n_rows = int(rss.flux.shape[0])
    sky_x, sky_y = rss_aligned_xy(fm, n_rows)

    keep = np.ones(n_rows, bool)
    notes = []
    if objects_only:
        sm = aligned_sky_mask(fm, n_rows)
        if sm.any():
            keep &= ~sm
            notes.append(f"objects only ({int(sm.sum())} sky fibers excluded)")
    for lo, hi, arr, nm in ((x_min, x_max, sky_x, "x"), (y_min, y_max, sky_y, "y")):
        if lo is not None:
            keep &= arr >= float(lo)
        if hi is not None:
            keep &= arr <= float(hi)
    if not keep.any():
        raise ValueError("no fibers left inside the requested cube limits "
                         "(check cube.x_min/x_max/y_min/y_max and objects_only)")
    flux_in = rss.flux
    if getattr(rss, "mask", None) is not None and np.asarray(rss.mask).any():
        # masked pixels (chip gaps, excluded fibers) are left out of the
        # resampling channel by channel, like a NaN flux
        flux_in = np.where(np.asarray(rss.mask, bool), np.nan, rss.flux)
        notes.append(f"{int(np.asarray(rss.mask).sum())} masked fiber-pixels left out")
    ivar = rss.ivar
    if not keep.all():
        flux_in = flux_in[keep]
        ivar = None if ivar is None else ivar[keep]
        sky_x, sky_y = sky_x[keep], sky_y[keep]
        if (x_min, x_max, y_min, y_max) != (None, None, None, None):
            notes.append(f"{int(keep.sum())}/{n_rows} fibers inside the limits")

    shape = str(pixel_shape or "rectangle").strip().lower()
    if shape in ("rect", "square"):
        shape = "rectangle"
    if shape not in ("rectangle", "hexagon"):
        raise ValueError(f"pixel_shape {pixel_shape!r}: use 'rectangle' or 'hexagon'")
    if shape == "hexagon" and method != "gaussian":
        raise ValueError("hexagonal output pixels need method: gaussian "
                         "(drizzle integrates over square cells)")
    scale = 1.0 / out_arcsec_per_pixel  # output px per arcsec (x pitch)
    row_pitch = np.sqrt(3.0) / 2.0 if shape == "hexagon" else 1.0
    pad = core_diameter_arcsec * scale
    x_lo = float(x_min) if x_min is not None else float(np.min(sky_x))
    y_lo = float(y_min) if y_min is not None else float(np.min(sky_y))
    x = (sky_x - x_lo) * scale                  # everything in x-pixel units
    y = (sky_y - y_lo) * scale
    x_hi_px = ((float(x_max) - x_lo) * scale) if x_max is not None else (x.max() + pad)
    y_hi_px = ((float(y_max) - y_lo) * scale) if y_max is not None else (y.max() + pad)
    size_x = int(np.ceil(x_hi_px)) + 1
    size_y = int(np.ceil(y_hi_px / row_pitch)) + 1
    if force_size is not None:
        # match another cube's grid exactly, whatever its WCS type. The fiber
        # positions and the spaxel scale are unchanged, so spaxel (i, j) still
        # means the same sky offset; only the grid's extent is pinned.
        size_y, size_x = int(force_size[0]), int(force_size[1])
    core_d = core_diameter_arcsec * scale

    centers = None
    if shape == "hexagon":                      # hex lattice, still in x-px units
        rows = np.arange(size_y, dtype=float)
        XC = (np.arange(size_x, dtype=float)[None, :] + 0.5
              + 0.5 * (rows[:, None] % 2))
        YC = (rows[:, None] + 0.5) * row_pitch
        centers = (XC[None, :, :], np.broadcast_to(YC, (size_y, size_x))[None, :, :])

    result, weight_map = ifu_to_grid(
        flux_in, x, y, core_d, (size_x, size_y),
        use_gaussian_weights=(method == "gaussian"),
        gaussian_sigma_pixels=gaussian_sigma_arcsec * scale,
        rlim_pixels=rlim_arcsec * scale,
        use_broadcasting=use_broadcasting,
        ivar_data=ivar, show_progress=show_progress,
        sample_centers=centers)

    if isinstance(result, list):
        flux_cube, ivar_cube = result
    else:
        flux_cube, ivar_cube = result, None

    cube = Cube(flux=flux_cube, ivar=ivar_cube,
                wavelength=rss.wave_axis(), header=rss.header.copy())
    cube.header["CUBESCAL"] = (out_arcsec_per_pixel, "arcsec / spatial pixel (x pitch)")
    cube.header["PIXSHAPE"] = (shape, "output spaxel lattice")
    if shape == "hexagon":
        cube.header["HEXROWP"] = (out_arcsec_per_pixel * row_pitch,
                                  "hex row pitch (arcsec); odd rows +CDELT1/2 in x")
        cube.header["COMMENT"] = ("hexagonal spaxels: odd rows are staggered by "
                                  "half a pixel in x; the WCS gives even-row centres")
    cube.header["CUBEOBJO"] = (bool(objects_only), "sky fibers excluded from the grid")
    cube.header["CUBEXORG"] = (x_lo, "grid x origin (arcsec, fiber-map frame)")
    cube.header["CUBEYORG"] = (y_lo, "grid y origin (arcsec, fiber-map frame)")
    if x_min is not None or x_max is not None:
        cube.header["CUBEXLIM"] = (f"{x_min},{x_max}", "requested x limits (arcsec)")
    if y_min is not None or y_max is not None:
        cube.header["CUBEYLIM"] = (f"{y_min},{y_max}", "requested y limits (arcsec)")
    cube.header["WCSAXES"] = 3
    logmsg = (f"cube method={method} scale={out_arcsec_per_pixel} "
              f"sigma={gaussian_sigma_arcsec} rlim={rlim_arcsec}")
    if notes:
        logmsg += " [" + "; ".join(notes) + "]"

    wave = rss.wave_axis()

    # --- DAR recentring --------------------------------------------------
    if dar_correct:
        if airmass is None:
            airmass = float(rss.header.get("AIRMASS", rss.header.get("SECZ", 1.0)))
        if wave is None:
            raise ValueError("DAR needs a wavelength axis (run wavecal first).")
        dx_as, dy_as = compute_dar_offsets(wave, airmass, ref_wave=ref_wave,
                                           parallactic_angle=parallactic_angle,
                                           temperature=dar_temperature,
                                           pressure=dar_pressure,
                                           water_vapour=dar_water_vapour)
        flux_cube, ivar_cube = apply_dar(flux_cube, ivar_cube,
                                         dx_as * scale, dy_as * scale)
        cube.flux, cube.ivar = flux_cube, ivar_cube
        cube.header["DARCORR"] = (True, "differential atmospheric refraction corrected")
        cube.header["DARAIRM"] = (float(airmass), "airmass used for DAR")
        logmsg += f" dar(airmass={airmass:.3f})"

    # --- spaxel covariance ----------------------------------------------
    if covariance and ivar is not None:
        # geometric alpha (peak normalisation) for the chosen kernel
        if method == "gaussian":
            alpha = 1.0 / (np.pi * (core_d / 2.0) ** 2) * np.ones(flux_in.shape[0])
        else:
            alpha = 1.0 / np.nansum(weight_map, axis=(1, 2))
        wn = normalized_weights(weight_map, alpha)
        # fiducial 3x3 aperture at the field centre
        cyi, cxi = size_y // 2, size_x // 2
        ap = np.zeros((size_y, size_x), bool)
        ap[max(0, cyi - 1):cyi + 2, max(0, cxi - 1):cxi + 2] = True
        nchan = rss.flux.shape[1]
        g = np.ones(nchan)
        for j in range(nchan):
            g[j] = covariance_factor(wn, ivar[:, j], ap, ivar_cube[j])
        cube.covar_g = g
        cube.header["COVARMED"] = (float(np.nanmedian(g)),
                                   "median covariance factor (3x3 aperture)")
        logmsg += f" covar(med={np.nanmedian(g):.2f})"

    # --- WCS: celestial when requested + possible, else the default linear ---
    # ds9's cube slider reads the axis-3 WCS to show wavelength; without one it
    # can only show the plane index, so every cube now carries a spectral WCS.
    wrote_celestial = False
    if celestial_wcs:
        ra = ra_deg if ra_deg is not None else rss.header.get("RA")
        dec = dec_deg if dec_deg is not None else rss.header.get("DEC")
        if ra is None or dec is None:
            cube.log("celestial_wcs requested but RA/DEC unavailable; "
                     "writing the linear WCS instead")
        else:
            try:
                ra_f = parse_angle_deg(ra, is_ra=True)
                dec_f = parse_angle_deg(dec)
            except (ValueError, TypeError) as e:
                cube.log(f"celestial_wcs: could not parse RA/DEC "
                         f"({ra!r}, {dec!r}): {e}; writing the linear WCS")
                ra_f = None
            if ra_f is not None:
                crval3 = float(wave[0]) if wave is not None else 1.0
                cdelt3 = float(np.median(np.diff(wave))) if wave is not None else 1.0
                # the pixel of the fiber-frame origin, which is what RA/DEC
                # refer to: grid coordinate (0 - lo) * scale, plus half a pixel
                # for the FITS convention (pixel centres at integers)
                crpix1 = (0.0 - x_lo) * scale + 0.5
                crpix2 = (0.0 - y_lo) * scale / row_pitch + 0.5
                write_celestial_wcs(cube.header, ra_deg=ra_f, dec_deg=dec_f,
                                    pa_deg=position_angle, scale_arcsec=out_arcsec_per_pixel,
                                    nx=size_x, ny=size_y, crval3=crval3, cdelt3=cdelt3,
                                    crpix1=crpix1, crpix2=crpix2,
                                    scale_y_arcsec=out_arcsec_per_pixel * row_pitch,
                                    offset_wcs=True, spectral=wave is not None)
                logmsg += " wcs(celestial)"
                wrote_celestial = True
    if not wrote_celestial:
        write_linear_wcs(cube.header, wave=wave, scale_arcsec=out_arcsec_per_pixel,
                         x_lo=x_lo, y_lo=y_lo,
                         scale_y_arcsec=out_arcsec_per_pixel * row_pitch)
        logmsg += " wcs(linear/awav)"
    if shape == "hexagon":
        logmsg += " pixels(hexagon)"

    return cube.log(logmsg)

# ---------------------------------------------------------------------------
# Runtime estimation (for the GUI "estimate cube time" button and progress)
# ---------------------------------------------------------------------------
def estimate_cube_memory(rss, fibermap=None, *, params=None):
    """Rough peak-memory estimate for :func:`rss_to_cube` with these parameters.

    Returns ``(bytes, parts)`` where ``parts`` itemises the output cube(+ivar),
    the dense per-fiber weight map, the bounded chunk working planes, and the
    DAR shift copies. Since the reconstruction streams wavelength chunks, the
    peak is essentially the output cube plus small change — this exists so the
    GUI can say so up front."""
    p = dict(params or {})
    fm = fibermap if fibermap is not None else getattr(rss, "fibermap", None)
    if fm is None:
        return 0, {}
    n_rows = int(rss.flux.shape[0])
    sky_x, sky_y = rss_aligned_xy(fm, n_rows)
    keep = np.ones(n_rows, bool)
    if p.get("objects_only", True):
        sm = aligned_sky_mask(fm, n_rows)
        keep &= ~sm
    for lo, hi, arr in ((p.get("x_min"), p.get("x_max"), sky_x),
                        (p.get("y_min"), p.get("y_max"), sky_y)):
        if lo is not None:
            keep &= arr >= float(lo)
        if hi is not None:
            keep &= arr <= float(hi)
    if not keep.any():
        keep = np.ones(n_rows, bool)
    sky_x, sky_y = sky_x[keep], sky_y[keep]
    scale = 1.0 / float(p.get("out_arcsec_per_pixel", 0.5))
    rp = (np.sqrt(3.0) / 2.0
          if str(p.get("pixel_shape", "rectangle")).lower() == "hexagon" else 1.0)
    pad = float(p.get("core_diameter_arcsec", 1.0)) * scale
    x_lo = float(p["x_min"]) if p.get("x_min") is not None else float(np.min(sky_x))
    y_lo = float(p["y_min"]) if p.get("y_min") is not None else float(np.min(sky_y))
    x = (sky_x - x_lo) * scale
    y = (sky_y - y_lo) * scale
    x_hi = ((float(p["x_max"]) - x_lo) * scale) if p.get("x_max") is not None else (x.max() + pad)
    y_hi = ((float(p["y_max"]) - y_lo) * scale) if p.get("y_max") is not None else (y.max() + pad)
    size_x = int(np.ceil(x_hi)) + 1
    size_y = int(np.ceil(y_hi / rp)) + 1
    S = size_x * size_y
    n_fib, nchan = int(keep.sum()), rss.flux.shape[1]
    have_ivar = getattr(rss, "var", None) is not None
    cube = 8 * nchan * S * (2 if have_ivar else 1)
    wmap = 8 * n_fib * S
    chunk = int(max(1, min(nchan, (256 * 1024 * 1024) // max(1, 3 * S * 8))))
    work = 8 * chunk * S * (3 if have_ivar else 2)
    dar = cube if p.get("dar_correct") else 0
    parts = {"cube": cube, "weight_map": wmap, "working": work, "dar": dar,
             "grid": (size_x, size_y), "chunk_channels": chunk}
    return cube + wmap + work + dar, parts


def format_eta(seconds):
    """Humanise a duration in seconds into a compact string."""
    s = max(0.0, float(seconds))
    if s < 1.0:
        return f"{s * 1000:.0f} ms"
    if s < 90.0:
        return f"{s:.1f} s"
    m = s / 60.0
    if m < 90.0:
        return f"{m:.1f} min"
    return f"{m / 60.0:.1f} h"


def estimate_cube_seconds(rss, fibermap=None, *, plate_scale, params=None,
                          sample=(6, 20), min_channels=4):
    """Estimate wall-clock seconds for :func:`rss_to_cube` on THIS machine and for
    THESE parameters, by timing two small wavelength-slices on the real code path
    and extrapolating linearly.  Two points separate the one-off spatial setup
    (weight-map construction, ~constant in channel count) from the per-channel
    reconstruction cost, so the estimate holds for the full channel count.

    ``params`` is a dict of :func:`rss_to_cube` keyword arguments (``method``,
    ``out_arcsec_per_pixel``, ``dar_correct``, ``covariance`` ...); any
    ``show_progress`` entry is ignored while timing.  Returns ``(seconds, info)``
    where ``info`` carries the calibration points and the derived rates."""
    import time as _time
    from dataclasses import replace as _replace
    params = dict(params or {})
    params.pop("show_progress", None)
    fm = fibermap if fibermap is not None else getattr(rss, "fibermap", None)
    nchan = int(rss.flux.shape[1])
    info = {"nchan": nchan, "method": params.get("method", "gaussian"),
            "dar": bool(params.get("dar_correct")), "covar": bool(params.get("covariance"))}
    if nchan <= 0 or fm is None:
        return 0.0, info
    n1 = max(int(min_channels), min(int(sample[0]), nchan))
    n2 = max(n1 + 1, min(int(sample[1]), nchan))
    need_wave = bool(params.get("dar_correct"))

    def _slice(k):
        wl = rss.wavelength
        if wl is not None:
            wl = wl[:k] if wl.ndim == 1 else wl[:, :k]
        elif need_wave:                       # DAR needs a wavelength axis to time
            wl = np.linspace(4000.0, 7000.0, k)
        return _replace(rss, flux=rss.flux[:, :k],
                        var=(None if getattr(rss, "var", None) is None else rss.var[:, :k]),
                        mask=(None if getattr(rss, "mask", None) is None else rss.mask[:, :k]),
                        wavelength=wl)

    def _timed(k, repeat=2):
        sub = _slice(k)
        best = float("inf")
        for _ in range(repeat):               # min of a few runs -> steadier
            t0 = _time.perf_counter()
            rss_to_cube(sub, fm, plate_scale=plate_scale, show_progress=False, **params)
            best = min(best, _time.perf_counter() - t0)
        return best

    t1 = _timed(n1)
    t2 = _timed(n2)
    per = (t2 - t1) / (n2 - n1)               # seconds per wavelength channel
    if per > 0:
        setup = max(0.0, t1 - per * n1)       # one-off spatial setup
        est = setup + per * nchan
    else:                                     # timings too close/noisy to separate:
        setup = 0.0                           # scale the larger sample linearly (safe, slightly high)
        per = t2 / n2
        est = t2 * (nchan / n2)
    info.update(n1=n1, t1=t1, n2=n2, t2=t2, per_channel=max(0.0, per), setup=setup)
    return est, info
