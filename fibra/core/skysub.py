"""
fibra.core.skysub
--------------------
Zoned, fiber-domain sky subtraction, ported from ``sky_sub.py`` into pure
functions and generalised so it is not tied to one instrument's optics.

Per zone:

1. fit each fiber's continuum (iterative sigma-clip; Chebyshev/Legendre/Spline3);
2. model each sky emission line's *spatial* variation across fibers with a
   Chebyshev of ``skyline_order`` (sky fibers, or all fibers) and subtract it;
3. build a master sky continuum from the sky fibers (iterative sigma-clipped
   mean) and subtract it.

Net per object fiber: ``flux - spatial_line_model - master_sky_continuum``.

**Zoning is instrument-agnostic.** Fibers are binned along a per-fiber scalar
that the *instrument* supplies via ``Spectrograph.sky_zone_coordinate`` (for SMI
this is the radial non-telecentricity; the base class is telecentric and returns
``None``).  The ``zoning`` argument selects the policy: ``auto`` uses that
coordinate when present and otherwise builds a single global sky model; ``none``
forces one global model; ``instrument`` requires the coordinate; ``fibermap``
bins on a user-supplied column.  A telecentric instrument therefore needs no
special casing -- it just gets one sky model, which is the correct behaviour.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from numpy.polynomial import chebyshev, legendre
from scipy.interpolate import LSQUnivariateSpline

from ..containers import RSS, FiberMap


def _zones_by_coord(coord, is_sky, num_zones, min_sky_per_zone, split_sign=False):
    """Assign each fiber to a zone along the NT coordinate, and return the count.

    The zoning is **sky-fiber driven** so every zone can build its own sky model:

    * the effective number of zones is ``min(num_zones, n_sky // min_sky_per_zone)``
      -- i.e. ``num_zones`` is the target but is capped so each zone holds at least
      ``min_sky_per_zone`` sky fibers.  Raising ``min_sky_per_zone`` therefore
      reduces the number of zones (fewer, better-populated zones); lowering it (or
      raising ``num_zones``) allows more.
    * the zone edges are **object-fiber percentiles**, so each zone holds a similar
      number of object fibers.  Sky fibers then fall into whichever zone their own
      NT lands in (subtract_sky pools sky globally for any zone that ends up with
      too few sky fibers).
    * ``split_sign=True`` treats the two DIRECTIONS of non-telecentricity as
      separate zone families: the requested count is divided between the negative
      and the positive side (4 -> 2 + 2; an odd count gives the extra zone to the
      side with more object fibers), a hard boundary sits at NT = 0 so no zone
      ever straddles it, and each side is quantile-split on |NT| independently.
      Zones are numbered in signed-ascending order (most negative first).

    With no sky fibers the requested ``num_zones`` is used (``min_sky_per_zone``
    does not apply).  Returns ``(zone, effective_zones)`` with fiber-map-aligned
    labels ``0..effective_zones-1``."""
    coord = np.asarray(coord, float)
    n = coord.size
    if n == 0 or num_zones <= 1:
        return np.zeros(n, int), 1
    is_sky = np.asarray(is_sky, bool) if is_sky is not None else np.zeros(n, bool)
    nsky = int(is_sky.sum())
    mag = np.abs(coord)                                        # zones are radial (|NT|); the
                                                              # sign of NT only encodes the side
    obj = ~is_sky

    def _side_zones(m, sky_s, k_target):
        """Quantile zones on one side's |NT|; returns (labels 0..kk-1 by
        increasing |NT|, kk)."""
        nsky_s = int(sky_s.sum())
        if nsky > 0:
            kk = int(max(1, min(int(k_target),
                                max(1, nsky_s // max(1, int(min_sky_per_zone)))))
                     ) if nsky_s > 0 else 1
        else:
            kk = int(k_target)
        ref = m[~sky_s] if (~sky_s).any() else m
        if kk <= 1 or ref.size == 0:
            return np.zeros(m.size, int), 1
        qs = np.linspace(0.0, 100.0, kk + 1)[1:-1]
        edges = np.maximum.accumulate(np.percentile(ref, qs))
        return np.clip(np.digitize(m, edges, right=True).astype(int), 0, kk - 1), kk

    neg = coord < 0
    pos = ~neg
    if split_sign and neg.any() and pos.any():
        k = int(num_zones)
        k_neg = k // 2
        k_pos = k - k_neg
        if k % 2 and int((obj & neg).sum()) > int((obj & pos).sum()):
            k_neg, k_pos = k_pos, k_neg        # odd count: extra zone to the busier side
        zone = np.zeros(n, int)
        zid = 0
        for mask, k_side, is_neg in ((neg, k_neg, True), (pos, k_pos, False)):
            if k_side <= 0:
                k_side = 1                     # a populated side always gets a zone
            z_side, kk = _side_zones(mag[mask], is_sky[mask], k_side)
            if is_neg:
                z_side = (kk - 1) - z_side     # signed ascending: outer negative first
            zone[mask] = zid + z_side
            zid += kk
        return _drop_empty_zones(zone, zid, coord)

    if nsky > 0:
        cap = max(1, nsky // max(1, int(min_sky_per_zone)))    # min_sky caps the count
        k = int(min(int(num_zones), cap))
    else:
        k = int(num_zones)
    ref = mag[obj] if obj.any() else mag                       # object-|NT|-quantile edges
    if k <= 1 or ref.size == 0:
        return np.zeros(n, int), 1

    qs = np.linspace(0.0, 100.0, k + 1)[1:-1]
    edges = np.maximum.accumulate(np.percentile(ref, qs))      # monotonic edges
    zone = np.clip(np.digitize(mag, edges, right=True).astype(int), 0, k - 1)
    return _drop_empty_zones(zone, k, coord)


def _drop_empty_zones(zone, k, coord):
    """Renumber to the POPULATED zones and report the honest count.

    A discrete zoning coordinate (e.g. a ``zone_coord`` column that already holds
    zone ids) produces duplicate quantile edges, which leaves some zones empty
    and merges others. Claiming ``k`` zones then makes the tuner legend disagree
    with the plot and understates how coarse the real zoning is."""
    pop = np.array([int((zone == i).sum()) for i in range(k)])
    if not (pop == 0).any():
        return zone, k
    keep = np.where(pop > 0)[0]
    remap = np.zeros(k, int)
    remap[keep] = np.arange(keep.size)
    ndist = int(np.unique(np.asarray(coord, float)).size)
    print(f"[skysub] zoning: {int((pop == 0).sum())} of {k} quantile zones came out "
          f"EMPTY because the zoning coordinate takes only {ndist} distinct "
          f"values; using {keep.size} zones (counts {pop[keep].tolist()}). If that "
          f"column already holds zone ids, set zoning='database' to take them "
          f"verbatim instead of quantile-binning them.")
    return remap[zone], int(keep.size)



ZONINGS = ("auto", "none", "database")                 # HOW the zones are made
ZONE_BY = ("nt", "radius", "throughput", "flux", "slit", "column")   # WHAT auto bins on
COORD_ZONINGS = ZONE_BY[1:]                           # quantities other than the instrument's NT
_ZONE_BY_ALIASES = {"input_angle": "nt", "nontelecentricity": "nt",
                    "non_telecentricity": "nt", "non-telecentricity": "nt"}


def normalize_zoning(zoning, zone_by="nt"):
    """``(zoning, zone_by)`` checked and in canonical form.

    zoning  : auto | none | database -- how the zones are made
    zone_by : nt (non-telecentricity, i.e. the input angle at the fiber) |
              radius | throughput | flux | slit | column -- the quantity
              ``auto`` bins into zones

    Legacy values are mapped: zoning 'instrument' -> auto, 'fibermap'/'labels'
    -> database, and a quantity given as the zoning ('radius', ...) -> auto with
    that zone_by."""
    z = str(zoning or "auto").strip().lower()
    b = str(zone_by or "nt").strip().lower()
    b = _ZONE_BY_ALIASES.get(b, b)
    if z == "instrument":
        z = "auto"
    if z in ("fibermap", "labels"):
        print(f"[skysub] zoning='{z}' is a legacy name for 'database' "
              f"(the fiber database's zone_coord column, used verbatim)")
        z = "database"
    if z in ZONE_BY or z in _ZONE_BY_ALIASES:
        b = _ZONE_BY_ALIASES.get(z, z)
        print(f"[skysub] zoning='{zoning}' -> zoning='auto' with zone_by='{b}' "
              f"(zoning is how zones are made: auto | none | database; zone_by is "
              f"what auto bins on)")
        z = "auto"
    if z not in ZONINGS:
        raise ValueError(f"unknown skysub.zoning {zoning!r}; valid modes are "
                         f"{' | '.join(ZONINGS)}. A typo used to fall through to a "
                         f"single global sky zone silently.")
    if b not in ZONE_BY:
        raise ValueError(f"unknown skysub.zone_by {zone_by!r}; valid quantities are "
                         f"{' | '.join(ZONE_BY)} (input_angle is accepted for nt)")
    return z, b
SKY_COMBINES = ("mean", "wmean", "median", "sigma_clip", "minmax")
MASTER_SOURCES = ("zone_sky", "zone_all", "global_sky", "global_all")
SKYLINE_MODELS = ("fit", "average")
_THROUGHPUT_COLUMNS = ("corrected_relative_throughput", "relative_throughput", "throughput")


def _parse_xy(spec):
    """"x,y" -> (x, y) floats; blank -> None."""
    txt = str(spec or "").strip()
    if not txt:
        return None
    try:
        a, b = (float(v) for v in txt.replace(";", ",").split(","))
    except (TypeError, ValueError):
        raise ValueError(f"skysub.zone_center must be 'x,y' in arcsec, not {spec!r}")
    return a, b


def _rows_to_fibermap(values_by_row, fm, nfib):
    """Per-RSS-row values -> per-fiber-map-row values (via the trace column);
    fiber-map rows without a spectrum get the median so they still bin."""
    fid = np.asarray(fm.trace, int) - 1
    v = np.asarray(values_by_row, float)
    out = np.full(fid.size, np.nan)
    ok = (fid >= 0) & (fid < min(nfib, v.size))
    out[ok] = v[fid[ok]]
    fill = np.nanmedian(out) if np.isfinite(out).any() else 0.0
    return np.where(np.isfinite(out), out, fill)


def zone_coordinate(mode, rss, fm, is_sky, spectrograph=None, *, nt_per_arcsec=None,
                    n_sky_groups=0, zone_column="", zone_center="", flux_window="",
                    flat=None):
    """The per-fiber quantity a zoning mode bins on, aligned to the fiber map.

    Returns ``(coord, label)``.

    radius     : on-sky distance from ``zone_center`` ("x,y" arcsec; blank =
                 the object-array centre).
    throughput : ``zone_column`` of the fiber map if given; else the extracted
                 flat (``flat``: per-row values or an RSS); else the first of
                 corrected_relative_throughput / relative_throughput /
                 throughput found in the fiber map.
    flux       : each fiber's median flux in this frame (``flux_window`` "lo:hi"
                 Angstrom restricts the wavelengths; blank = all).
    slit       : the trace number, i.e. the position along the slit.
    column     : any numeric fiber-map column named by ``zone_column``.
    nt         : the instrument's non-telecentricity (input angle) coordinate
                 (None when the instrument is telecentric).
    """
    nfib = int(np.asarray(rss.flux).shape[0])
    extra = getattr(fm, "extra", {}) or {}
    col = str(zone_column or "").strip()
    is_sky = np.asarray(is_sky, bool)
    if mode in ("auto", "nt"):
        if spectrograph is None:
            return None, "non-telecentricity (arcmin)"
        return (spectrograph.sky_zone_coordinate(fm, is_sky, nt_per_arcsec=nt_per_arcsec,
                                                 n_sky_groups=n_sky_groups),
                "non-telecentricity (arcmin)")
    if mode == "radius":
        sx = np.asarray(fm.sky_x, float); sy = np.asarray(fm.sky_y, float)
        c = _parse_xy(zone_center)
        if c is None:
            obj = ~is_sky if is_sky.size == sx.size else np.ones(sx.size, bool)
            c = (float(np.median(sx[obj])), float(np.median(sy[obj]))) if obj.any() else (0.0, 0.0)
        return np.hypot(sx - c[0], sy - c[1]), f'radius from ({c[0]:.2f}, {c[1]:.2f})" (arcsec)'
    if mode == "slit":
        return np.asarray(fm.trace, float), "trace (position along the slit)"
    if mode == "column":
        if not col:
            raise ValueError("zoning='column' needs skysub.zone_column (a numeric "
                             "fiber-map column)")
        if col not in extra:
            raise ValueError(f"zoning='column': the fiber map has no column {col!r} "
                             f"(columns: {', '.join(sorted(extra)) or 'none'})")
        try:
            v = np.asarray(extra[col], float)
        except (TypeError, ValueError):
            raise ValueError(f"zoning='column': column {col!r} is not numeric")
        return v, col
    if mode == "throughput":
        if col:
            if col not in extra:
                raise ValueError(f"zoning='throughput': the fiber map has no column {col!r}")
            return np.asarray(extra[col], float), f"throughput ({col})"
        if flat is not None:
            f = flat
            if hasattr(f, "flux"):
                f = np.nanmedian(np.asarray(f.flux, float), axis=1)
            f = np.asarray(f, float)
            if f.size == nfib:
                f = f / (np.nanmedian(f) or 1.0)
                return _rows_to_fibermap(f, fm, nfib), "throughput (extracted flat, relative)"
        for c2 in _THROUGHPUT_COLUMNS:
            if c2 in extra:
                return np.asarray(extra[c2], float), f"throughput ({c2})"
        raise ValueError("zoning='throughput' found no throughput: give "
                         "skysub.zone_column, keep the extracted flat (flat_rss.fits) "
                         "in the output folder, or add a throughput column to the "
                         "fiber map")
    if mode == "flux":
        d = np.asarray(rss.flux, float)
        keep = np.ones(d.shape[1], bool)
        rng = parse_wave_mask(flux_window)
        if rng:
            w = getattr(rss, "wavelength", None)
            w = np.asarray(w, float) if w is not None else None
            if w is None or w.ndim != 1 or w.size != d.shape[1]:
                raise ValueError("zoning='flux' with a flux_window needs a 1-D wavelength axis")
            keep[:] = False
            for lo, hi in rng:
                keep |= (w >= lo) & (w <= hi)
            if not keep.any():
                raise ValueError(f"skysub.zone_flux_window {flux_window!r} holds no pixels")
        return _rows_to_fibermap(np.nanmedian(d[:, keep], axis=1), fm, nfib), \
            "median flux in this frame"
    raise ValueError(f"no zone coordinate for zoning {mode!r}")


def _bin_zones(coord, is_sky, num_zones, edges=None, sky_assign="own"):
    """Zones from a per-fiber value.

    ``edges`` (ascending, in the coordinate's units) fixes the boundaries;
    otherwise the boundaries are object-fiber percentiles so each zone holds a
    similar number of object fibers. ``sky_assign``: 'own' puts each sky fiber
    in the zone of its own value; 'spread' ranks the sky fibers by value and
    spreads them evenly over the zones (for coordinates that mean nothing for
    a sky fiber parked far from the object field, e.g. radius)."""
    coord = np.asarray(coord, float)
    n = coord.size
    is_sky = np.asarray(is_sky, bool) if is_sky is not None else np.zeros(n, bool)
    if is_sky.size != n:
        is_sky = np.zeros(n, bool)
    obj = ~is_sky
    if edges is not None and len(edges):
        e = np.sort(np.asarray(edges, float))
        k = e.size + 1
    else:
        k = int(max(1, num_zones))
        if k <= 1:
            return np.zeros(n, int), 1
        ref = coord[obj] if obj.any() else coord
        e = np.maximum.accumulate(np.percentile(ref, np.linspace(0, 100, k + 1)[1:-1]))
    zone = np.clip(np.digitize(coord, e, right=True), 0, k - 1).astype(int)
    if sky_assign == "spread" and is_sky.any():
        si = np.where(is_sky)[0]
        order = si[np.argsort(coord[si], kind="stable")]
        zone[order] = (np.arange(order.size) * k) // order.size
    return _drop_empty_zones(zone, k, coord)


def _resolve_zones(rss, fm, is_sky, spectrograph, zoning, num_zones, min_sky_per_zone,
                   nt_per_arcsec=None, n_sky_groups=0, split_sign=False, *,
                   zone_by="nt", zone_column="", zone_center="", zone_edges=None,
                   zone_flux_window="", zone_sky_assign="auto", flat=None):
    """Decide the per-fiber zone assignment.

    ``zoning`` is HOW the zones are made:

    auto     : bin ``zone_by`` into zones. With zone_by = nt (the instrument's
               non-telecentricity, i.e. the input angle at the fiber) the zone
               count is capped so each zone holds ``min_sky_per_zone`` sky
               fibers, and a telecentric instrument or a frame without sky
               fibers gets a single global zone. With the other quantities
               (radius, throughput, flux, slit, column) the boundaries are
               ``zone_edges`` or equal object-fiber counts.
    none     : a single global zone, regardless of instrument.
    database : take the fiber database's ``zone_coord`` column VERBATIM as the
               zone id of each fiber (no binning, no capping) -- for zones
               defined in the database, such as slit blocks.
    """
    zoning, zone_by = normalize_zoning(zoning, zone_by)
    nfib = rss.flux.shape[0]
    # Zones are FIBER-MAP aligned: one entry per fiber-map row, which callers map
    # onto RSS rows via the trace column.  The fiber map can be *longer* than the
    # RSS when it carries parked/unassigned fibers (blank trace, no spectrum), so a
    # single global zone must span the fiber map, not the RSS -- otherwise the zone
    # array and the fiber-map position/flag arrays disagree in length (e.g. 333 vs
    # 327) and anything indexing them together (the Step-1 scatter, _zone_rows) breaks.
    nfm = len(np.asarray(fm.sky_x)) if (fm is not None and getattr(fm, "sky_x", None) is not None) else nfib
    single = (np.zeros(nfm, int), 1)
    coord_mode = zoning == "auto" and zone_by != "nt"
    if zoning == "none" or (num_zones <= 1 and not (coord_mode and zone_edges)):
        return single

    if coord_mode:
        coord, label = zone_coordinate(zone_by, rss, fm, is_sky, spectrograph,
                                       nt_per_arcsec=nt_per_arcsec,
                                       n_sky_groups=n_sky_groups, zone_column=zone_column,
                                       zone_center=zone_center,
                                       flux_window=zone_flux_window, flat=flat)
        if coord.size != nfm:
            raise ValueError(f"zone coordinate has {coord.size} values for {nfm} fibers")
        assign = str(zone_sky_assign or "auto").strip().lower()
        if assign not in ("auto", "own", "spread"):
            raise ValueError(f"skysub.zone_sky_assign must be auto | own | spread, not {assign!r}")
        if assign == "auto":
            assign = "spread" if zone_by == "radius" else "own"
        zone, k = _bin_zones(coord, is_sky, num_zones, edges=zone_edges, sky_assign=assign)
        sky = np.asarray(is_sky, bool)
        counts = [(int(((zone == z) & ~sky).sum()), int(((zone == z) & sky).sum()))
                  for z in range(k)]
        print(f"[skysub] zoning=auto by {zone_by} ({label}): {k} zone(s), "
              f"object/sky fibers per zone {counts}")
        return zone, k

    coord = None
    if zoning == "auto" and spectrograph is not None:
        coord = spectrograph.sky_zone_coordinate(fm, is_sky, nt_per_arcsec=nt_per_arcsec,
                                                 n_sky_groups=n_sky_groups)
    elif zoning == "database":
        if "zone_coord" not in getattr(fm, "extra", {}):
            raise ValueError("zoning='database' needs a 'zone_coord' column in the "
                             "fiber map holding the zone id of each fiber "
                             "(integers; e.g. slit-block zones from the fiber "
                             "database). Add one, or use zoning='auto'/'none'.")
        lab = np.asarray(fm.extra["zone_coord"], float)
        if not np.all(np.isfinite(lab)):
            raise ValueError("zoning='database': zone_coord contains non-finite values")
        uniq = np.unique(lab)
        if uniq.size > max(16, lab.size // 4):
            raise ValueError(
                f"zoning='database': zone_coord holds {uniq.size} distinct values "
                f"across {lab.size} fibers, so it looks like a continuous "
                f"measurement rather than zone ids -- using it verbatim would "
                f"create {uniq.size} zones. Put integer zone ids in that column "
                f"(one per group), or use zoning='auto'.")
        zone = np.searchsorted(uniq, lab).astype(int)   # dense 0..K-1, ascending
        return zone, int(uniq.size)

    if coord is None:
        # auto by nt on a telecentric instrument -> one global sky model
        print(f"[skysub] zoning=auto by nt: {getattr(spectrograph, 'name', 'this instrument')} "
              f"has no non-telecentricity, so a single global sky is used (zone_by "
              f"radius/throughput/flux/slit/column bins other quantities)")
        return single

    # auto by nt needs sky fibers to populate the zones; without them (sky
    # fibers switched off) fall back to one global sky.
    nsky = int(np.asarray(is_sky, bool).sum()) if is_sky is not None else 0
    if nsky == 0:
        return single

    zone, k = _zones_by_coord(coord, is_sky, num_zones, min_sky_per_zone,
                              split_sign=split_sign)
    return zone, k   # effective count: num_zones capped so each zone holds min_sky sky fibers


def parse_wave_mask(spec):
    """Parse "lo:hi[,lo:hi...]" (Angstrom; '-' accepted for ':') into a merged,
    sorted list of [lo, hi] ranges. Blank/None -> []."""
    out = []
    for tok in str(spec or "").replace(";", ",").split(","):
        tok = tok.strip().replace("-", ":")
        if not tok:
            continue
        try:
            a, b = (float(v) for v in tok.split(":"))
        except (TypeError, ValueError):
            raise ValueError(f"could not parse wavelength-mask range {tok!r} "
                             f"(use lo:hi, comma-separate several)")
        out.append([min(a, b), max(a, b)])
    out.sort()
    merged = []
    for lo, hi in out:
        if merged and lo <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    return merged


def _continuum_fit(x, y, order, poly_type, sigma_clip, niter=5, keep=None, w=None):
    """Sigma-clipped continuum fit; ``w`` (1/sigma per pixel, optional) makes the
    fit inverse-variance weighted so noisy pixels do not steer the model."""
    mask = np.ones(len(x), bool) if keep is None else np.asarray(keep, bool).copy()
    if w is not None:
        w = np.asarray(w, float)
        w = np.where(np.isfinite(w) & (w > 0), w, 0.0)
        mask &= w > 0
    fit = np.zeros_like(y, dtype=float)
    for _ in range(niter):
        xf, yf = x[mask], y[mask]
        wf = None if w is None else w[mask]
        if len(xf) <= order + 1:
            break
        if poly_type == "Chebyshev":
            fit = chebyshev.chebval(x, chebyshev.chebfit(xf, yf, order, w=wf))
        elif poly_type == "Legendre":
            fit = legendre.legval(x, legendre.legfit(xf, yf, order, w=wf))
        elif poly_type == "Spline3":
            try:
                nk = max(1, order)
                knots = np.linspace(xf[0] + 1e-3, xf[-1] - 1e-3, nk + 2)[1:-1]
                fit = LSQUnivariateSpline(xf, yf, t=knots, k=3, w=wf)(x)
            except Exception:
                break
        else:
            raise ValueError(f"unknown poly_type '{poly_type}'")
        resid = y - fit
        s = np.std(resid[mask])
        if s == 0:
            break
        mask = np.abs(resid) < sigma_clip * s
        if keep is not None:
            mask &= keep
        if w is not None:
            mask &= w > 0
    return fit


def _master_sky(stack, iterations, sigma, var=None):
    """Sigma-clipped combination of sky-fiber spectra. With ``var`` given the
    mean is inverse-variance weighted (a plain mean of unequal-noise fibers is
    noisier than the optimal one); clipping still uses the unweighted scatter
    so a bad fiber cannot hide behind a small nominal variance."""
    mask = np.ones_like(stack, bool)
    w = None
    if var is not None:
        v = np.asarray(var, float)
        w = np.where(np.isfinite(v) & (v > 0), 1.0 / np.where(v > 0, v, 1.0), 0.0)
    mean = np.zeros(stack.shape[1])
    for _ in range(iterations):
        ms = np.ma.masked_array(stack, mask=~mask)
        mean = ms.mean(axis=0).data
        std = ms.std(axis=0).data
        std[std == 0] = 1e-5
        mask = np.abs(stack - mean) < sigma * std
    if w is None:
        return np.ma.masked_array(stack, mask=~mask).mean(axis=0).filled(0.0)
    wm = np.where(mask, w, 0.0)
    den = wm.sum(axis=0)
    num = (wm * stack).sum(axis=0)
    out = np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)
    # columns where clipping removed everything fall back to the plain mean
    empty = den <= 0
    if empty.any():
        out[empty] = np.ma.masked_array(stack, mask=~mask).mean(axis=0).filled(0.0)[empty]
    return out


def combine_sky(stack, method="sigma_clip", var=None, *, iterations=5, sigma=3.0,
                sigma_low=None, sigma_high=None, center="mean", scale="std",
                clip_combine="auto", nlow=1, nhigh=1):
    """Average a stack of fiber spectra (fibers x pixels) into a single sky.

    method      mean | wmean (inverse-variance) | median | sigma_clip | minmax
    sigma_clip  iterate ``iterations`` times: reject values more than
                ``sigma_low``/``sigma_high`` (default ``sigma``) x ``scale``
                (std | mad) from ``center`` (mean | median), then combine the
                survivors with ``clip_combine`` (mean | wmean | median; auto =
                wmean when variances are given, else mean)
    minmax      drop the ``nlow`` lowest and ``nhigh`` highest values per pixel,
                then combine the rest with ``clip_combine``

    The default (sigma_clip, center mean, scale std, clip_combine auto) is the
    sigma-clipped mean fibra has always used for the master sky, unchanged."""
    from . import stack as cstack
    method = str(method or "sigma_clip").strip().lower()
    if method not in SKY_COMBINES:
        raise ValueError(f"sky combination must be one of {' | '.join(SKY_COMBINES)}, "
                         f"not {method!r}")
    st = np.asarray(stack, float)
    if st.ndim != 2 or st.shape[0] == 0:
        return np.zeros(st.shape[-1] if st.ndim else 0)
    cc = str(clip_combine or "auto").strip().lower()
    if cc == "auto":
        cc = "wmean" if var is not None else "mean"
    if cc == "wmean" and var is None:
        cc = "mean"
    lo = float(sigma if sigma_low is None else sigma_low)
    hi = float(sigma if sigma_high is None else sigma_high)
    center = str(center or "mean").strip().lower()
    scale = str(scale or "std").strip().lower()
    if (method == "sigma_clip" and center == "mean" and scale == "std"
            and lo == hi and cc in ("mean", "wmean")):
        return _master_sky(st, int(iterations), lo, var=var if cc == "wmean" else None)
    if method == "wmean" and var is None:
        method = "mean"
    if st.shape[0] == 1:
        return st[0].copy()
    v = None if var is None else np.where(np.isfinite(np.asarray(var, float))
                                          & (np.asarray(var, float) > 0),
                                          np.asarray(var, float), np.inf)
    if method == "minmax" and int(nlow) + int(nhigh) >= st.shape[0]:
        raise ValueError(f"minmax drops {int(nlow)} + {int(nhigh)} values but only "
                         f"{st.shape[0]} fibers are being combined")
    r = cstack.combine_stack(st, v, method=method, sigma_low=lo, sigma_high=hi,
                             maxiters=int(iterations), center=center, scale=scale,
                             clip_combine=cc, nlow=int(nlow), nhigh=int(nhigh))
    return np.nan_to_num(np.asarray(r.value, float))


def _choice_for_zone(scalar, by_zone, z, valid, name):
    """Per-zone string choice: ``by_zone[z]`` when present and not None/blank,
    else the scalar; validated against ``valid``."""
    v = scalar
    if by_zone is not None and z < len(by_zone) and by_zone[z] not in (None, ""):
        v = by_zone[z]
    v = str(v).strip().lower()
    if v not in valid:
        raise ValueError(f"skysub.{name} (zone {z}) must be one of "
                         f"{' | '.join(valid)}, not {v!r}")
    return v


def _flag_for_zone(scalar, by_zone, z):
    """Per-zone boolean: ``by_zone[z]`` when present and not None, else the scalar."""
    if by_zone is not None and z < len(by_zone) and by_zone[z] is not None:
        try:
            return bool(by_zone[z])
        except Exception:
            return bool(scalar)
    return bool(scalar)


def _order_for_zone(scalar, by_zone, z):
    """Per-zone order: ``by_zone[z]`` when present and valid, else the scalar default."""
    if by_zone is not None and z < len(by_zone) and by_zone[z] is not None:
        try:
            v = int(by_zone[z])
            if v >= 1:
                return v
        except (TypeError, ValueError):
            pass
    return int(scalar)


def subtract_sky(rss: RSS, fibermap: Optional[FiberMap] = None, *, spectrograph=None,
                 zoning: str = "auto", num_zones: int = 4, continuum_order: int = 3,
                 continuum_type: str = "Chebyshev", continuum_sigma: float = 3.0,
                 skyline_order: int = 1, skyline_use_all: bool = False,
                 master_iterations: int = 5, master_sigma: float = 3.0,
                 min_sky_per_zone: int = 6, continuum_order_by_zone=None,
                 skyline_order_by_zone=None, skyline_use_all_by_zone=None,
                 nt_per_arcsec=None, wave_mask=None,
                 use_sky_fibers: bool = True, n_sky_groups: int = 0,
                 split_nt_sign: bool = False, subtract_model: bool = True,
                 ivar_weight: bool = True, line_threshold: float = 2.5,
                 line_grow: int = 2,
                 line_high_sigma: float = 2.0, line_low_sigma: float = 3.0,
                 line_clip_iter: int = 5,
                 continuum_iters: int = 5,
                 subtract_sky_continuum: bool = True,
                 zone_by: str = "nt",
                 zone_column: str = "", zone_center: str = "", zone_edges=None,
                 zone_flux_window: str = "", zone_sky_assign: str = "auto",
                 flat=None,
                 sky_combine: str = "sigma_clip", sky_combine_by_zone=None,
                 sky_clip_center: str = "mean", sky_clip_scale: str = "std",
                 sky_clip_combine: str = "auto", sky_nlow: int = 1, sky_nhigh: int = 1,
                 master_source: str = "zone_sky", master_source_by_zone=None,
                 skyline_model: str = "fit", skyline_model_by_zone=None) -> RSS:
    """Zoned fiber-domain sky subtraction. Returns a new sky-subtracted RSS.

    ``zoning`` selects how fibers are grouped before a per-zone sky is built:
    ``auto`` uses the instrument's non-telecentricity (or any field-dependent)
    coordinate when it has one and falls back to a single global sky otherwise;
    ``none`` forces a single global sky; ``instrument`` requires the instrument
    coordinate; ``fibermap`` bins on a ``zone_coord`` column.  Telecentric
    instruments need no special handling -- they simply get one global model.

    ``continuum_order_by_zone`` / ``skyline_order_by_zone`` are optional per-zone
    overrides (index = zone): an entry replaces the scalar order for that zone,
    and any missing/short/None entry falls back to the scalar default. They have
    no effect when there is a single global zone (``zoning='none'``).
    """
    fm = fibermap or rss.fibermap
    if fm is None:
        raise ValueError("subtract_sky needs a fiber map (sky_x, sky_y, sky flag).")

    nfib, npix = rss.flux.shape
    spectra = rss.flux
    x = np.arange(npix)
    # masked pixels (chip gaps, bad columns, excluded fibers) stay out of every
    # fit: the continuum fits, the sky-line detection, the spatial line fits
    bad = (np.asarray(rss.mask, bool) if rss.mask is not None
           else np.zeros(rss.flux.shape, bool)) | ~np.isfinite(spectra)

    # sky flag: prefer the fiber map (is_sky, then a Type column); the instrument's
    # sky_fibers trace list is only a last resort when the map carries no sky info.
    is_sky = fm.sky_mask()
    if not is_sky.any():
        sky_ids = set(getattr(spectrograph, "sky_fibers", ()) or ())
        if sky_ids:
            is_sky = np.array([t in sky_ids for t in fm.trace], bool)
    if not use_sky_fibers:                       # sky fibers switched off -> one global sky
        is_sky = np.zeros(len(np.asarray(fm.sky_x)), bool)

    # fiber_id (0-based) per row, aligned to RSS rows by trace order
    fiber_id = (np.asarray(fm.trace, int) - 1)

    zoning, zone_by = normalize_zoning(zoning, zone_by)
    zone, num_zones = _resolve_zones(rss, fm, is_sky, spectrograph, zoning,
                                     num_zones, min_sky_per_zone, nt_per_arcsec=nt_per_arcsec,
                                     n_sky_groups=n_sky_groups,
                                     split_sign=split_nt_sign, zone_by=zone_by,
                                     zone_column=zone_column,
                                     zone_center=zone_center, zone_edges=zone_edges,
                                     zone_flux_window=zone_flux_window,
                                     zone_sky_assign=zone_sky_assign, flat=flat)
    # validate every per-zone choice up front, so a typo fails before any work
    for z in range(num_zones):
        _choice_for_zone(sky_combine, sky_combine_by_zone, z, SKY_COMBINES, "sky_combine")
        _choice_for_zone(master_source, master_source_by_zone, z, MASTER_SOURCES, "master_source")
        _choice_for_zone(skyline_model, skyline_model_by_zone, z, SKYLINE_MODELS, "skyline_model")
    sky_kw = dict(iterations=int(master_iterations), sigma=float(master_sigma),
                  center=sky_clip_center, scale=sky_clip_scale,
                  clip_combine=sky_clip_combine, nlow=int(sky_nlow), nhigh=int(sky_nhigh))

    # map each RSS row to its zone so the continuum order can vary per zone
    row_zone = np.zeros(nfib, int)
    for fmidx in range(len(zone)):
        r = fiber_id[fmidx]
        if 0 <= r < nfib:
            row_zone[r] = int(zone[fmidx])

    keep = np.ones(npix, bool)
    if wave_mask:
        wgrid = (np.asarray(rss.wavelength, float)
                 if getattr(rss, "wavelength", None) is not None
                 and np.asarray(rss.wavelength).ndim == 1
                 and np.asarray(rss.wavelength).size == npix
                 else np.asarray(x, float))
        for lo, hi in wave_mask:
            keep[(wgrid >= lo) & (wgrid <= hi)] = False
    if not keep.any():
        raise ValueError("skysub.mask excludes every wavelength — nothing left to fit")

    continuum = np.zeros_like(spectra)
    cont_sub = np.zeros_like(spectra)
    varr = np.asarray(rss.var, float) if rss.var is not None else None
    use_w = bool(ivar_weight) and varr is not None
    for row in range(nfib):
        co = _order_for_zone(continuum_order, continuum_order_by_zone, row_zone[row])
        wrow = None
        if use_w:
            with np.errstate(divide="ignore", invalid="ignore"):
                wrow = 1.0 / np.sqrt(varr[row])
        c = _continuum_fit(x, np.where(bad[row], 0.0, spectra[row]), co, continuum_type,
                           continuum_sigma, niter=int(continuum_iters), keep=keep & ~bad[row],
                           w=wrow)
        continuum[row] = c
        cont_sub[row] = spectra[row] - c

    line_sub = cont_sub.copy()
    final = np.zeros_like(spectra)
    n_line_cols = -1                                     # -1 => legacy (all columns)
    line_union = np.zeros(npix, bool)
    line_union_raw = np.zeros(npix, bool)

    all_sky_rows = fiber_id[is_sky]                       # global sky pool (all zones)
    all_sky_rows = all_sky_rows[(all_sky_rows >= 0) & (all_sky_rows < nfib)]
    all_rows = fiber_id[(fiber_id >= 0) & (fiber_id < nfib)]   # every fiber with a spectrum

    zone_notes = []
    for z in range(num_zones):
        zmask = zone == z
        zrows = fiber_id[zmask]
        zrows = zrows[(zrows >= 0) & (zrows < nfib)]
        if zrows.size == 0:
            continue
        so = _order_for_zone(skyline_order, skyline_order_by_zone, z)
        sky_rows = fiber_id[zmask & is_sky]
        sky_rows = sky_rows[(sky_rows >= 0) & (sky_rows < nfib)]
        z_use_all = _flag_for_zone(skyline_use_all, skyline_use_all_by_zone, z)
        z_comb = _choice_for_zone(sky_combine, sky_combine_by_zone, z, SKY_COMBINES, "sky_combine")
        z_src = _choice_for_zone(master_source, master_source_by_zone, z, MASTER_SOURCES, "master_source")
        z_lmod = _choice_for_zone(skyline_model, skyline_model_by_zone, z, SKYLINE_MODELS, "skyline_model")
        if not z_use_all and sky_rows.size == 0:
            print(f"[skysub] zone {z}: no sky fibers, so its sky lines are modelled "
                  f"on all {zrows.size} fibers of the zone")
        fit_rows = zrows if (z_use_all or sky_rows.size == 0) else sky_rows
        so = int(min(int(so), max(0, fit_rows.size - 1)))    # don't over-fit few sky fibers

        # Which columns actually hold sky-LINE signal? Fitting the spatial
        # polynomial at pure-continuum columns subtracts a fresh noise
        # realisation (~sigma * sqrt((order+1)/N_sky)) from every fiber at
        # every wavelength — the classic "sky subtraction is noisy no matter
        # the order" leak. With subtract_model the spatial fit only runs where
        # the sky fibers show line flux above line_threshold x noise (grown by
        # line_grow px to catch the wings); elsewhere the line model is exactly
        # zero and object fibers keep their own noise only.
        if fit_rows.size > 1:
            ref = np.where(bad[fit_rows], np.nan, cont_sub[fit_rows])
            with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
                __import__("warnings").simplefilter("ignore", RuntimeWarning)
                mline = np.nan_to_num(np.nanmedian(ref, axis=0))
                colsig = np.nan_to_num(1.4826 * np.nanmedian(np.abs(ref - mline[None, :]), axis=0)
                                       / np.sqrt(fit_rows.size))
            gsig = np.median(colsig[keep & (colsig > 0)]) if np.any(keep & (colsig > 0)) else 0.0
            colsig = np.where(colsig > 0, colsig, gsig if gsig > 0 else 1.0)
            if gsig > 0:
                # a per-column MAD of N_sky samples is itself noisy: where it
                # dips the threshold collapses and noise columns pass. Floor it
                # at 70% of the global median so detection stays stable.
                colsig = np.maximum(colsig, 0.7 * gsig)
            colbad = bad[fit_rows].mean(axis=0) > 0.5     # e.g. a chip gap
            is_line = keep & ~colbad & (mline > float(line_threshold) * colsig)
            raw_line = is_line.copy()
            g = int(max(0, line_grow))
            if g and is_line.any():
                grown = is_line.copy()
                for s in range(1, g + 1):
                    grown[s:] |= is_line[:-s]
                    grown[:-s] |= is_line[s:]
                is_line = grown & keep
            det_cols = np.where(is_line)[0]
            # the card bookkeeping runs in EVERY mode: downstream stages
            # (telluric's sky bridge) need the detected wavelengths even when
            # the legacy every-column subtraction is selected
            line_union[det_cols] = True
            line_union_raw |= raw_line
        else:
            det_cols = np.zeros(0, int)
        if subtract_model:
            cols = det_cols
        else:
            cols = np.where(keep)[0]
        if n_line_cols < 0 and subtract_model:
            n_line_cols = 0
        if subtract_model:
            n_line_cols += int(cols.size)

        # spatial sky-line model: per column, fit Chebyshev across fit_rows.
        # The independent variable is the fiber's ACTUAL row, not its index in
        # fit_rows. With sky-only fitting the sky fibers are unevenly spaced, so
        # index space is a nonlinear stretch of slit space: a polynomial fitted
        # in the index and read off at uniformly spread points is a different
        # function of slit position, and the error is worst where the sky
        # spacing is most uneven (the slit ends). Fitting and evaluating in row
        # space makes this equivalent to IRAF fit1d(axis=2, sample=...), which
        # fits against the aperture number. Rows are rescaled to [-1, 1] over
        # the zone so the Chebyshev basis stays well conditioned.
        if z_lmod == "average" and cols.size:
            # a single sky-line spectrum for the whole zone: the chosen average
            # of the fitting fibers at each line column (no spatial variation)
            lv = varr[np.ix_(fit_rows, cols)] if use_w else None
            bsub = bad[np.ix_(fit_rows, cols)]
            if bsub.any():                     # masked pixels get no weight
                lv = np.where(bsub, np.inf, lv if lv is not None else 1.0)
            lmodel = combine_sky(np.where(bsub, 0.0, cont_sub[np.ix_(fit_rows, cols)]), z_comb,
                                 var=lv, **sky_kw)
            line_sub[np.ix_(zrows, cols)] = cont_sub[np.ix_(zrows, cols)] - lmodel[None, :]
            cols = np.zeros(0, int)            # skip the spatial fit below
        _r0, _r1 = float(zrows.min()), float(zrows.max())
        _span = (_r1 - _r0) or 1.0
        spatial = 2.0 * (fit_rows.astype(float) - _r0) / _span - 1.0
        evalpts = 2.0 * (zrows.astype(float) - _r0) / _span - 1.0
        for xpix in cols:                   # masked columns pass through untouched
            wcol = None
            bcol = bad[fit_rows, xpix]
            if use_w:
                with np.errstate(divide="ignore", invalid="ignore"):
                    wcol = 1.0 / np.sqrt(varr[fit_rows, xpix])
                wcol = np.where(np.isfinite(wcol) & (wcol > 0) & ~bcol, wcol, 0.0)
                if (wcol > 0).sum() <= so:
                    wcol = None
            if bcol.any() and wcol is None:
                wcol = (~bcol).astype(float)
                if (wcol > 0).sum() <= so:
                    continue                    # too few good fibers at this column
            yv = np.where(bcol, 0.0, cont_sub[fit_rows, xpix])
            coeffs = chebyshev.chebfit(spatial, yv, so, w=wcol)
            # IRAF fit1d-style asymmetric sigma clipping (high rejects object
            # emission, which is strictly positive; sky-line flux is common to
            # every fiber and survives). This is what makes fitting the
            # spatial model on ALL fibers safe — and with ~all fibers the
            # per-column fit noise collapses, matching the classic
            # fit1d(axis=2, sample=all, high=2, low=3) recipe. Only engaged
            # when the fit is well populated, so sparse sky-only fits keep
            # their exact legacy behaviour.
            if line_clip_iter > 0 and fit_rows.size >= max(8, 2 * (so + 2)):
                keep_sp = (wcol > 0) if wcol is not None else np.ones(fit_rows.size, bool)
                for _ in range(int(line_clip_iter)):
                    resid = yv - chebyshev.chebval(spatial, coeffs)
                    s = float(np.std(resid[keep_sp])) or 1.0
                    nk = keep_sp & (resid < line_high_sigma * s) \
                                 & (resid > -line_low_sigma * s)
                    if nk.sum() <= so + 1 or np.array_equal(nk, keep_sp):
                        break
                    keep_sp = nk
                    wk = None if wcol is None else wcol[keep_sp]
                    coeffs = chebyshev.chebfit(spatial[keep_sp], yv[keep_sp],
                                               so, w=wk)
            model = chebyshev.chebval(evalpts, coeffs)
            line_sub[zrows, xpix] = cont_sub[zrows, xpix] - model

        # master sky continuum: use this zone's sky fibers, but pool ALL sky fibers
        # when the zone holds fewer than min_sky_per_zone (object-driven zones can be
        # sky-poor) so every zone still gets a well-determined sky continuum.
        if z_src == "zone_sky":
            if sky_rows.size >= max(1, int(min_sky_per_zone)):
                msky_rows = sky_rows
            else:
                msky_rows = all_sky_rows
                if all_sky_rows.size and num_zones > 1:
                    print(f"[skysub] zone {z}: {sky_rows.size} sky fiber(s) < "
                          f"min_sky_per_zone {int(min_sky_per_zone)}; master sky from "
                          f"all {all_sky_rows.size} sky fibers")
        elif z_src == "zone_all":
            msky_rows = zrows
        elif z_src == "global_sky":
            msky_rows = all_sky_rows
        else:                                   # global_all
            msky_rows = all_rows
        if msky_rows.size:
            mvar = varr[msky_rows] if use_w else None
            msky = combine_sky(continuum[msky_rows], z_comb, var=mvar, **sky_kw)
        else:
            msky = np.zeros(npix)
        zone_notes.append((z, f"{z_comb}/{z_src}/{z_lmod}/{msky_rows.size}"))
        for r in zrows:
            # subtract_sky_continuum=False keeps the sky continuum in the
            # product (IRAF sub_skycont=no): only the sky LINES are removed and
            # each fiber's own continuum is restored untouched. The continuum
            # term is unscaled, so leaving it in is the right choice when the
            # fibers are not throughput-normalised.
            final[r] = line_sub[r] + continuum[r] - (msky if subtract_sky_continuum
                                                    else 0.0)

        # noise audit: sky fibers are ground truth (their post-subtraction
        # residual should be pure photon noise). Report the ratio to the
        # propagated sigma at continuum and at line columns, so "still noisy"
        # can be attributed: ~1x everywhere = at the photon limit (statistics
        # done); >>1 at LINES only = LSF/wavelength mismatch, not statistics;
        # >>1 at CONTINUUM = the variance chain or the sky model is off.
        if sky_rows.size and varr is not None:
            resid = final[sky_rows]
            sig = np.sqrt(np.clip(varr[sky_rows], 1e-30, None))
            lmask = np.zeros(npix, bool)
            lmask[det_cols] = True
            cmask = keep & ~lmask
            def _ratio(m):
                if not m.any():
                    return float("nan")
                return float(np.sqrt(np.nanmean((resid[:, m] / sig[:, m]) ** 2)))
            print(f"[skysub] audit zone {z}: continuum residual "
                  f"{_ratio(cmask):.2f}x photon, sky-line residual "
                  f"{_ratio(lmask & keep):.2f}x photon "
                  f"({int(lmask.sum())} line cols, {sky_rows.size} sky fibers)")

    out = RSS(flux=final, var=rss.var, mask=rss.mask, wavelength=rss.wavelength,
              fibermap=fm, header=rss.header.copy())
    # persist the detected sky-line wavelengths so downstream stages (telluric)
    # can protect themselves from residuals at exactly these wavelengths
    if line_union.any():
        wgrid = out.wave_axis() if hasattr(out, "wave_axis") else None
        if wgrid is not None and np.asarray(wgrid).ndim == 1 \
                and np.asarray(wgrid).size == npix:
            wgrid = np.asarray(wgrid, float)
            idx = np.where(line_union)[0]
            ranges, s = [], idx[0]
            for a, b in zip(idx[:-1], idx[1:]):
                if b != a + 1:
                    ranges.append((s, a)); s = b
            ranges.append((s, idx[-1]))
            # keep only ranges backed by >=2 pre-grow detections: single-column
            # noise crossings (dilated by line_grow) never reach the card
            ranges = [(a, b) for a, b in ranges
                      if int(line_union_raw[a:b + 1].sum()) >= 2]
            card = ",".join(f"{min(wgrid[a], wgrid[b]):.1f}:{max(wgrid[a], wgrid[b]):.1f}"
                            for a, b in ranges[:400])
            if card:
                out.header["SKYLINES"] = (card, "sky-line wavelength ranges detected by skysub")
    mnote = f" mask={len(wave_mask)} range(s)" if wave_mask else ""
    lnote = (f" line_cols={n_line_cols}" if (subtract_model and n_line_cols >= 0) else "")
    wnote = " ivar" if use_w else ""
    out.header["SKYZONE"] = (str(zoning) + ("" if zoning != "auto" else f" by {zone_by}"),
                             "skysub zoning (how, and what auto bins on)")
    out.header["SKYNZONE"] = (int(num_zones), "skysub number of zones")
    for z, note in zone_notes[:40]:
        out.header[f"SKYZ{z}"] = (note[:60], "sky combine/source/line model/n master")
    return out.log(f"skysub zoning={zoning} zone_by={zone_by} zones={num_zones} cont={continuum_type}"
                   f"({continuum_order}) skyline_order={skyline_order} "
                   f"use_all={skyline_use_all} sky={sky_combine} source={master_source} "
                   f"lines={skyline_model}{mnote}{lnote}{wnote}")


# ---------------------------------------------------------------------------
# Sky from a separate exposure (IFUs without sky fibers, e.g. NIRWALS)
# ---------------------------------------------------------------------------
def subtract_sky_frame(rss: RSS, sky: RSS, *, scale_order: int = 2,
                       continuum_order: int = 3, continuum_type: str = "Chebyshev",
                       continuum_sigma: float = 3.0, continuum_iters: int = 5,
                       line_threshold: float = 2.5, line_grow: int = 2,
                       clip_sigma: float = 3.0, subtract_sky_continuum: bool = True,
                       wave_mask=None) -> RSS:
    """Subtract a separate sky exposure, fiber by fiber, scaled by a smooth
    function of wavelength.

    The sky frame must hold the same fibers in the same order, reduced like the
    science up to flexure; it is resampled to the science grid when the grids
    differ. Each fiber of both frames is split into a continuum (the fit used by
    the zoned method) and a line part. At the sky-line columns (where the median
    line part of the sky frame exceeds ``line_threshold`` times its noise,
    grown by ``line_grow``), the per-column scale is the median over fibers of
    the science/sky line ratio; a polynomial of order ``scale_order`` in
    wavelength, fitted with ``clip_sigma`` rejection and weighted by the sky-line
    strength, gives k(lambda). Result: F_i - k S_i (or F_i - k (S_i - C_i^S) when
    ``subtract_sky_continuum`` is off); variance + k^2 var(S_i).
    """
    F = np.asarray(rss.flux, float)
    nfib, npix = F.shape
    if sky.flux.shape[0] != nfib:
        raise ValueError(f"sky frame has {sky.flux.shape[0]} fibers, the science {nfib}: "
                         f"reduce the sky exposure with the same trace")
    w = rss.wave_axis()
    ws = sky.wave_axis()
    S = np.asarray(sky.flux, float)
    VS = None if sky.var is None else np.asarray(sky.var, float)
    if w is not None and ws is not None and (ws.size != w.size or not np.allclose(ws, w)):
        S = np.vstack([np.interp(w, ws, r_) for r_ in S])
        if VS is not None:
            VS = np.vstack([np.interp(w, ws, r_) for r_ in VS])
    elif ws is None or w is None:
        if S.shape != F.shape:
            raise ValueError("sky frame and science differ in shape and carry no wavelength axis")
    x = np.arange(npix)
    keep = np.ones(npix, bool)
    if wave_mask:
        wg = w if w is not None else x.astype(float)
        for lo, hi in wave_mask:
            keep[(wg >= lo) & (wg <= hi)] = False
    CS = np.array([_continuum_fit(x, S[i], continuum_order, continuum_type, continuum_sigma,
                                  niter=int(continuum_iters), keep=keep) for i in range(nfib)])
    CF = np.array([_continuum_fit(x, F[i], continuum_order, continuum_type, continuum_sigma,
                                  niter=int(continuum_iters), keep=keep) for i in range(nfib)])
    LS, LF = S - CS, F - CF
    m = np.nanmedian(LS, axis=0)
    s = 1.4826 * np.nanmedian(np.abs(LS - m[None, :]), axis=0) / np.sqrt(nfib)
    g = np.nanmedian(s[keep & (s > 0)]) if np.any(keep & (s > 0)) else 1.0
    s = np.maximum(np.where(s > 0, s, g), 0.7 * g)
    is_line = keep & (m > float(line_threshold) * s)
    raw = is_line.copy()
    for k in range(1, int(max(0, line_grow)) + 1):
        is_line[k:] |= raw[:-k]; is_line[:-k] |= raw[k:]
    is_line &= keep
    cols = np.where(raw)[0]
    if cols.size < max(3, int(scale_order) + 2):
        raise ValueError(f"sky frame: only {cols.size} sky-line columns detected; lower "
                         f"skysub.line_threshold or check that the sky frame matches the science")
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(np.abs(LS[:, cols]) > 0, LF[:, cols] / LS[:, cols], np.nan)
    kcol = np.nanmedian(ratio, axis=0)
    wt = np.clip(m[cols], 0, None)
    xv = (w[cols] if w is not None else cols.astype(float))
    xn = 2 * (xv - xv.min()) / max(xv.max() - xv.min(), 1e-9) - 1
    good = np.isfinite(kcol) & (wt > 0)
    order = int(min(max(0, scale_order), max(0, good.sum() - 2)))
    coef = None
    for _ in range(6):
        coef = chebyshev.chebfit(xn[good], kcol[good], order, w=np.sqrt(wt[good]))
        res = kcol - chebyshev.chebval(xn, coef)
        sd = 1.4826 * np.nanmedian(np.abs(res[good] - np.nanmedian(res[good]))) or np.inf
        new = np.isfinite(kcol) & (wt > 0) & (np.abs(res) < clip_sigma * sd)
        if new.sum() <= order + 1 or np.array_equal(new, good):
            break
        good = new
    xall = (w if w is not None else x.astype(float))
    xna = np.clip(2 * (xall - xv.min()) / max(xv.max() - xv.min(), 1e-9) - 1, -1, 1)
    kl = chebyshev.chebval(xna, coef)                                # held flat beyond the lines
    model = kl[None, :] * (S if subtract_sky_continuum else LS)
    flux = F - model
    var = None
    if rss.var is not None:
        var = np.asarray(rss.var, float) + (0.0 if VS is None else (kl[None, :] ** 2) * VS)
    out = RSS(flux=flux, var=var, mask=rss.mask, wavelength=rss.wavelength,
              fibermap=rss.fibermap, header=rss.header.copy())
    out.header["SKYMETH"] = ("sky_frame", "sky subtraction method")
    out.header["SKYSCMED"] = (float(np.median(kl)), "median science/sky scale factor")
    out.header["SKYSCORD"] = (int(order), "order of the scale polynomial")
    if w is not None:
        idx = np.where(is_line)[0]
        if idx.size:
            ranges, a = [], idx[0]
            for p_, q_ in zip(idx[:-1], idx[1:]):
                if q_ != p_ + 1:
                    ranges.append((a, p_)); a = q_
            ranges.append((a, idx[-1]))
            card = ",".join(f"{w[a_]:.1f}:{w[b_]:.1f}" for a_, b_ in ranges[:400]
                            if raw[a_:b_ + 1].sum() >= 2)
            if card:
                out.header["SKYLINES"] = (card, "sky-line wavelength ranges detected by skysub")
    resid = (LF[:, cols] - kl[cols][None, :] * LS[:, cols])
    return out.log(f"skysub sky_frame: scale order {order}, median k={np.median(kl):.4f} "
                   f"(range {kl.min():.4f}-{kl.max():.4f}), {cols.size} line columns, "
                   f"line residual rms {np.nanstd(resid):.3g}")
