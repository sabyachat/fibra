"""
fibra.core.combine
----------------------
Multi-exposure dither registration, relative flux scaling and combination,
ported from ``auto_run_v3_2.py`` into pure functions.

Two registration modes (as in the original):
* ``manual`` -- user supplies per-exposure (X_offset, Y_offset, flux_scale);
* ``auto``   -- build per-exposure white-light images, centroid them, and derive
  offsets + relative flux scales by aperture photometry (requires photutils).

With ``mode='append'`` (the default) all exposures' fibers are then
concatenated into one super-sampled fiber set and gridded into a single cube by
:func:`fibra.core.cube.rss_to_cube`-style logic. Any other mode combines the
exposures fiber by fiber with :func:`fibra.core.stack.combine_stack` (mean,
weighted mean, median, sum, sigma clipping, min/max rejection, or the std / MAD
scatter), for repeated exposures at a single pointing. Variance is propagated
when present.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from ..containers import RSS, Cube, FiberMap
from .cube import ifu_to_grid, write_linear_wcs
from . import stack as _stack

COMBINE_MODES = ("append",) + _stack.METHODS
_STACK_KEYS = ("sigma_low", "sigma_high", "maxiters", "center", "scale", "clip_combine",
               "nlow", "nhigh", "min_keep", "ddof", "sum_rescale")


def stack_settings(cb) -> dict:
    """``mode`` plus the :func:`fibra.core.stack.combine_stack` keywords from a
    ``combine`` parameter block (``cfg.combine``)."""
    return dict(mode=str(getattr(cb, "mode", "append") or "append").strip().lower(),
                sigma_low=float(cb.sigma_low), sigma_high=float(cb.sigma_high),
                maxiters=int(cb.maxiters), center=str(cb.clip_center),
                scale=str(cb.clip_scale), clip_combine=str(cb.clip_combine),
                nlow=int(cb.nlow), nhigh=int(cb.nhigh), min_keep=int(cb.min_keep),
                ddof=int(cb.ddof), sum_rescale=bool(cb.sum_rescale))


class FrameChoiceNeeded(ValueError):
    """A file whose frames cannot be chosen automatically: several image
    extensions and no ``ext`` given. ``candidates`` is the list of
    :func:`fibra.containers.fits_image_hdus` entries, ``path`` the file."""

    def __init__(self, path, candidates, message):
        super().__init__(message)
        self.path = path
        self.candidates = candidates


def parse_planes(spec, n: int):
    """Plane indices (0-based) from ``spec``: blank or 'all' = every plane;
    otherwise comma-separated indices and ranges such as '0,2' or '1-3'."""
    s = str(spec or "").strip().lower()
    if s in ("", "all", "*"):
        return list(range(n))
    out = []
    for part in s.replace(" ", "").split(","):
        if not part:
            continue
        if "-" in part[1:]:
            a, b = part.split("-", 1) if not part.startswith("-") else (part, part)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    bad = [k for k in out if not (0 <= k < n)]
    if bad:
        raise ValueError(f"planes {bad} do not exist (the image has {n} planes, 0-{n - 1})")
    return out


def inspect_frames(paths, ext="", planes=""):
    """What :func:`read_exposures` would read, from headers only:
    ``[(path, hdu_index, hdu_name, shape, plane_indices)]``. Raises
    :class:`FrameChoiceNeeded` for a file with several image extensions when
    ``ext`` is blank, and ValueError for anything that cannot be read."""
    from astropy.io import fits
    from ..containers import fits_image_hdus, _match_hdu
    out = []
    for p in paths:
        base = os.path.basename(str(p))
        with fits.open(p) as hdul:
            cands = fits_image_hdus(hdul)
            if str(ext or "").strip():
                try:
                    k = _match_hdu(hdul, ext)
                except ValueError as err:
                    raise ValueError(f"{base}: {err}. Image HDUs: "
                                     + ", ".join(f"{c['index']} {c['name']} {c['shape']}" for c in cands)) from None
                c = next((c for c in cands if c["index"] == k), None)
                if c is None:
                    raise ValueError(f"{base}: HDU {k} ({hdul[k].name}) holds no 2-D or 3-D image")
            elif int(hdul[0].header.get("NAXIS", 0) or 0) in (2, 3) and cands and cands[0]["index"] == 0:
                c = cands[0]
            elif len(cands) == 1:
                c = cands[0]
            elif not cands:
                raise ValueError(f"{base} holds no 2-D or 3-D image to combine")
            else:
                raise FrameChoiceNeeded(
                    p, cands, f"{base} has {len(cands)} image extensions ("
                    + ", ".join(f"{c['index']} {c['name']} {c['shape']}" for c in cands)
                    + "); choose one with combine.ext")
            out.append((p, c["index"], c["name"], c["shape"], parse_planes(planes, c["nframes"])))
    return out


def read_exposures(paths, ext="", planes=""):
    """Read the frames to combine from FITS files: the image HDU chosen by
    ``ext`` (automatic when blank, see :func:`inspect_frames`), and from a 3-D
    image every plane in ``planes`` as a separate frame. Companion IVAR / VAR /
    MASK / WAVE extensions of the same shape are used; a FIBERMAP extension is
    attached to every frame. Returns ``(rss_list, labels)``."""
    from astropy.io import fits
    from ..containers import RSS
    rss, labels = [], []
    for p, k, name, shape, idx in inspect_frames(paths, ext, planes):
        base = os.path.basename(str(p))
        if len(shape) == 2:
            rss.append(RSS.read(p, ext=k))
            labels.append(f"{base}[{k}{' ' + name if name and name != 'PRIMARY' else ''}]")
            continue
        from ..containers import fibermap_from_hdul
        with fits.open(p) as hdul:
            fm = fibermap_from_hdul(hdul)
            cube = np.asarray(hdul[k].data, float)
            hdr0 = hdul[k].header.copy()

            def _aux(n):
                if n in hdul and hdul[n].data is not None and np.shape(hdul[n].data) == cube.shape:
                    return np.asarray(hdul[n].data)
                return None
            iv, vv, mk = _aux("IVAR"), _aux("VAR"), _aux("MASK")
            wave = None
            if "WAVE" in hdul and hdul["WAVE"].data is not None:
                w = np.asarray(hdul["WAVE"].data, float)
                if w.shape == (cube.shape[2],) or w.shape == cube.shape[1:]:
                    wave = w
        for j in idx:
            h = hdr0.copy()
            for kk in ("NAXIS3", "CRVAL3", "CDELT3", "CRPIX3", "CTYPE3", "CUNIT3", "CD3_3"):
                h.remove(kk, ignore_missing=True)
            h["NAXIS"] = 2
            h["FRPLANE"] = (j, "plane of the 3-D image this frame came from")
            var = None
            if iv is not None:
                with np.errstate(divide="ignore"):
                    var = np.where(iv[j] > 0, 1.0 / np.where(iv[j] > 0, iv[j], 1.0), np.inf)
            elif vv is not None:
                var = np.asarray(vv[j], float)
            rss.append(RSS(flux=cube[j], var=var, mask=(None if mk is None else mk[j] != 0),
                           wavelength=wave, fibermap=fm, header=h))
            labels.append(f"{base}[{k}{' ' + name if name and name != 'PRIMARY' else ''}, plane {j}]")
    return rss, labels


def output_path(output: str = "", output_dir: str = ".") -> str:
    """Where the combined RSS is written: ``combined_rss.fits`` in
    ``output_dir`` when ``output`` is blank; a bare file name goes in
    ``output_dir``; a path with a folder is used as given. ``.fits`` is added
    when the name has no extension."""
    name = str(output or "").strip()
    od = output_dir or "."
    if not name:
        return os.path.join(od, "combined_rss.fits")
    name = os.path.expanduser(name)
    if not os.path.splitext(name)[1]:
        name += ".fits"
    if os.path.dirname(name):
        return name
    return os.path.join(od, name)


def arc_mode(mode: str) -> str:
    """The mode for the arc frames that go with a science combination: the same
    flux combination, the mean for a scatter (std / mad) combination."""
    m = str(mode or "append").strip().lower()
    return "mean" if m in ("std", "mad") else m


@dataclass
class ExposureOffset:
    x_offset: float = 0.0      # arcsec
    y_offset: float = 0.0      # arcsec
    flux_scale: float = 1.0


def auto_register(rss_list: Sequence[RSS], fibermaps: Sequence[FiberMap], *,
                  aperture_radius_pixels: float = 5.0):
    """Derive per-exposure offsets and relative flux scales automatically.

    Uses a white-light (median over wavelength) value per fiber, builds a crude
    flux-weighted centroid in sky coordinates, and scales every exposure to the
    first.  Falls back gracefully without photutils (uses moment centroids).
    """
    offsets = []
    ref_flux = None
    ref_cx = ref_cy = None
    for k, (rss, fm) in enumerate(zip(rss_list, fibermaps)):
        white = np.nanmedian(rss.flux, axis=1)
        w = white - np.nanmedian(white)      # remove the common background level,
        w = np.clip(w, 0, None)              # or it dilutes the centroid toward the
                                             # array centre and shrinks the offsets
        tot = np.nansum(w)
        cx = np.nansum(w * fm.sky_x) / tot if tot > 0 else 0.0
        cy = np.nansum(w * fm.sky_y) / tot if tot > 0 else 0.0
        peak = np.nansum(w)
        if k == 0:
            ref_cx, ref_cy, ref_flux = cx, cy, peak
            offsets.append(ExposureOffset(0.0, 0.0, 1.0))
        else:
            scale = ref_flux / peak if peak > 0 else 1.0
            offsets.append(ExposureOffset(ref_cx - cx, ref_cy - cy, scale))
    return offsets


def resolve_offsets(rss_list: Sequence[RSS], fibermaps: Sequence[FiberMap], *,
                    method: str = "manual", offsets_file: Optional[str] = None,
                    aperture_radius_pixels: float = 5.0,
                    strict_manual: bool = False):
    """Turn the ``combine`` configuration into per-exposure offsets.

    ``auto`` -> :func:`auto_register`. ``manual`` with ``offsets_file`` ->
    parse one ``x_offset y_offset [flux_scale]`` text row per exposure (arcsec;
    commas/semicolons and ``#`` comments tolerated). ``manual`` without a file
    -> zero offsets (stack as-is) unless ``strict_manual``, in which case that
    is an error (the GUI wants the user to choose explicitly). Returns
    ``(offsets, description)``; raises ``ValueError`` with an actionable
    message on any problem."""
    import os
    if str(method).strip().lower() == "auto":
        return (auto_register(rss_list, fibermaps,
                              aperture_radius_pixels=float(aperture_radius_pixels)),
                "auto white-light registration")
    opath = (offsets_file or "").strip()
    if not opath or not os.path.exists(opath):
        if strict_manual:
            raise ValueError("combine.method is 'manual' but combine.offsets_file "
                             "is not set / not found — one 'x_offset y_offset "
                             "[flux_scale]' row per exposure (arcsec), # comments ok; "
                             "or set combine.method: auto")
        return ([ExposureOffset() for _ in rss_list],
                "no registration (zero offsets)")
    offs = read_offsets_rows(opath)
    if len(offs) != len(rss_list):
        raise ValueError(f"{os.path.basename(opath)} has {len(offs)} offset row(s) "
                         f"for {len(rss_list)} exposures — one row per exposure, "
                         f"in the same order")
    return offs, f"offsets from {os.path.basename(opath)}"


def load_astrometry(path: str, n_exposures: int):
    """Read ``combine.astrometry_file``: per-fiber positions that override the
    fiber map's ``sky_x``/``sky_y`` for combination.

    Text/CSV: ``x y`` or ``trace x y`` rows (arcsec; commas/semicolons and ``#``
    comments tolerated) — one shared table applied to every exposure. FITS: one
    bintable HDU (shared) or exactly ``n_exposures`` HDUs (per-exposure absolute
    positions). Column names are matched case-insensitively (x / x_arcsec /
    xpos / sky_x, same for y, optional trace / fiber / id).

    Returns ``(tables, per_exposure)`` where ``tables`` is one
    ``(trace_or_None, x, y)`` per exposure."""
    import os
    if not path or not os.path.exists(path):
        raise ValueError(f"astrometry file not found: {path!r}")

    def _cols(names, data):
        low = {str(n).strip().lower(): n for n in names}
        def pick(cands):
            for c in cands:
                if c in low:
                    return np.asarray(data[low[c]], float)
            return None
        x = pick(("x", "x_arcsec", "xpos", "sky_x", "xas"))
        y = pick(("y", "y_arcsec", "ypos", "sky_y", "yas"))
        t = pick(("trace", "fiber", "fibre", "id", "aperture"))
        if x is None or y is None:
            raise ValueError(f"{os.path.basename(path)}: need x and y columns "
                             f"(got {list(names)})")
        return (None if t is None else t.astype(int)), x, y

    if path.lower().endswith((".fits", ".fit", ".fits.gz")):
        from astropy.io import fits
        with fits.open(path) as hd:
            tabs = [h for h in hd if h.__class__.__name__ in
                    ("BinTableHDU", "TableHDU")]
            if len(tabs) == 1:
                t = _cols(tabs[0].data.names, tabs[0].data)
                return [t] * n_exposures, False
            if len(tabs) == n_exposures:
                return [_cols(h.data.names, h.data) for h in tabs], True
            raise ValueError(f"{os.path.basename(path)} has {len(tabs)} table "
                             f"HDU(s); expected 1 (shared) or {n_exposures} "
                             f"(one per exposure)")
    rows = []
    header = None
    for line in open(path):
        raw = line.strip()
        if not raw or raw[0] in "#!":
            continue
        toks = raw.replace(",", " ").replace(";", " ").split()
        if header is None:
            try:
                rows.append([float(v) for v in toks])
            except ValueError:
                header = toks                       # named-column CSV (fiber map)
            continue
        rows.append(toks)
    if header is not None:
        # a headered table (e.g. the fiber-map CSV itself): match columns by
        # name and simply skip non-numeric columns like Type
        cols = {}
        for k, name in enumerate(header):
            vals = []
            ok = True
            for r in rows:
                if k >= len(r):
                    ok = False; break
                try:
                    vals.append(float(r[k]))
                except ValueError:
                    ok = False; break
            if ok:
                cols[name] = np.asarray(vals, float)
        if not rows:
            raise ValueError(f"no rows parsed from {os.path.basename(path)}")
        return [_cols(list(cols), cols)] * n_exposures, False
    if not rows:
        raise ValueError(f"no rows parsed from {os.path.basename(path)}")
    arr = np.asarray(rows, float)
    if arr.shape[1] >= 3:
        tab = (arr[:, 0].astype(int), arr[:, 1], arr[:, 2])   # trace x y
    elif arr.shape[1] == 2:
        tab = (None, arr[:, 0], arr[:, 1])
    else:
        raise ValueError(f"{os.path.basename(path)}: rows need 'x y' or "
                         f"'trace x y'")
    return [tab] * n_exposures, False


def apply_astrometry_safe(fibermaps: Sequence[FiberMap], path: str):
    """Like :func:`apply_astrometry`, but a MISSING file is not fatal: the
    frames keep the positions of their own attached fiber maps
    (``paths.fibermap``) and a warning note is returned instead. A file that
    exists but cannot be parsed still raises — pointing at a wrong file should
    stay loud."""
    import os
    if not (path or "").strip():
        return list(fibermaps), False, ""
    if not os.path.exists(path.strip()):
        note = (f"WARNING astrometry file not found: {path.strip()!r} — using "
                f"the fiber-map positions attached to each frame instead")
        print(f"[combine] {note}")
        return list(fibermaps), False, note
    return apply_astrometry(fibermaps, path.strip())


def apply_astrometry(fibermaps: Sequence[FiberMap], path: str):
    """Return fiber maps with positions replaced from ``astrometry_file``.

    Per-exposure FITS tables give absolute, already-registered positions (so
    zero offsets are then legitimate); a shared table replaces positions for
    every exposure and still needs offsets/auto registration. Tables with a
    trace column are matched by fiber id; without one they must match the fiber
    count row-for-row. Returns ``(new_fibermaps, per_exposure, note)``."""
    import os
    from dataclasses import replace as _replace
    tables, per_exp = load_astrometry(path, len(fibermaps))
    out = []
    for i, (fm, (tr, x, y)) in enumerate(zip(fibermaps, tables)):
        n = len(np.atleast_1d(fm.trace))
        if tr is not None:
            pos = {int(t): k for k, t in enumerate(np.atleast_1d(tr))}
            missing = [int(t) for t in np.atleast_1d(fm.trace) if int(t) not in pos]
            if missing:
                raise ValueError(f"astrometry table {i + 1}: {len(missing)} fiber "
                                 f"trace id(s) missing (first: {missing[:5]})")
            order = [pos[int(t)] for t in np.atleast_1d(fm.trace)]
            nx, ny = np.asarray(x)[order], np.asarray(y)[order]
        else:
            if len(x) != n:
                raise ValueError(f"astrometry table {i + 1} has {len(x)} rows for "
                                 f"{n} fibers — add a trace column or match the "
                                 f"count")
            nx, ny = np.asarray(x, float), np.asarray(y, float)
        out.append(_replace(fm, sky_x=nx, sky_y=ny))
    note = (f"positions from {os.path.basename(path)} "
            f"({'per-exposure' if per_exp else 'shared'})")
    return out, per_exp, note


def read_offsets_rows(path: str):
    """Parse an offsets file: one ``x_offset y_offset [flux_scale]`` row per
    exposure (arcsec; commas/semicolons and ``#`` comments tolerated). Returns
    a list of :class:`ExposureOffset`."""
    offs = []
    for line in open(path):
        line = line.strip().replace(",", " ").replace(";", " ")
        if not line or line[0] in "#!":
            continue
        bits = line.split()
        offs.append(ExposureOffset(float(bits[0]), float(bits[1]),
                                   float(bits[2]) if len(bits) > 2 else 1.0))
    return offs


def write_offsets_file(path: str, rows, frames=None):
    """Write offsets rows (``(x, y, scale)`` triples or ExposureOffset) in the
    format :func:`read_offsets_rows` reads, with the frame each row belongs to
    recorded as a trailing comment."""
    import os
    with open(path, "w") as fh:
        fh.write("# x_offset  y_offset  flux_scale   (arcsec; one row per exposure)\n")
        for i, r in enumerate(rows):
            x, y, s = ((r.x_offset, r.y_offset, r.flux_scale)
                       if isinstance(r, ExposureOffset) else tuple(r))
            tag = f"   # {os.path.basename(frames[i])}" if frames and i < len(frames) else ""
            fh.write(f"{float(x):10.4f} {float(y):10.4f} {float(s):8.4f}{tag}\n")
    return path


def overlap_wavelengths(rss_list: Sequence[RSS], tol_frac: float = 1e-4):
    """Harmonize exposures whose wavelength coverage doesn't match, by
    **selecting the overlapping wavelength range** before combination.

    Every exposure is trimmed to ``[max(min λ), min(max λ)]``. If, after
    trimming, all exposures share one grid (same length, channels equal to
    within ``tol_frac`` of the step) they are used as-is; if the samplings
    still differ, the others are linearly interpolated onto the **first**
    exposure's trimmed grid (flux and variance; a note flags the variances as
    approximate). Raises ``ValueError`` when the ranges don't overlap, or when
    grids differ but no wavelength axes exist to align on.

    Returns ``(new_list, note)`` — ``note`` is ``None`` when nothing changed."""
    from dataclasses import replace as _replace
    n_waves = {int(r.n_wave) for r in rss_list}
    waves = [getattr(r, "wavelength", None) for r in rss_list]
    if any(w is None for w in waves):
        if len(n_waves) == 1:
            return list(rss_list), None
        raise ValueError("exposures have different channel counts "
                         f"{sorted(n_waves)} and at least one has no wavelength "
                         "axis to align on — run Dispcor first")
    waves = [np.asarray(w, float).ravel() for w in waves]
    lo = max(float(w.min()) for w in waves)
    hi = min(float(w.max()) for w in waves)
    if hi <= lo:
        raise ValueError(f"exposure wavelength ranges do not overlap "
                         f"(common range would be [{lo:.1f}, {hi:.1f}] A)")
    step = float(np.median(np.abs(np.diff(waves[0])))) or 1.0
    eps = tol_frac * step
    trimmed, cut = [], False
    for r, w in zip(rss_list, waves):
        sel = (w >= lo - eps) & (w <= hi + eps)
        if sel.all():
            trimmed.append(r)
            continue
        cut = True
        trimmed.append(_replace(
            r, flux=r.flux[:, sel],
            var=(None if getattr(r, "var", None) is None else r.var[:, sel]),
            mask=(None if getattr(r, "mask", None) is None else r.mask[:, sel]),
            wavelength=w[sel]))
    tw = [np.asarray(t.wavelength, float).ravel() for t in trimmed]
    same = (len({t.n_wave for t in trimmed}) == 1 and
            all(np.max(np.abs(w - tw[0])) <= eps for w in tw[1:]))
    if same:
        note = (f"trimmed to the overlapping range [{lo:.1f}, {hi:.1f}] A "
                f"({trimmed[0].n_wave} channels)") if cut else None
        return trimmed, note
    # samplings differ inside the overlap: resample onto the first exposure's grid
    target = tw[0]
    out = [trimmed[0]]
    for t, w in zip(trimmed[1:], tw[1:]):
        flux = np.vstack([np.interp(target, w, row) for row in t.flux])
        var = (None if getattr(t, "var", None) is None else
               np.vstack([np.interp(target, w, row) for row in t.var]))
        out.append(_replace(t, flux=flux, var=var, mask=None, wavelength=target))
    note = (f"selected the overlapping range [{lo:.1f}, {hi:.1f}] A and "
            f"resampled onto the first exposure's grid "
            f"({target.size} channels; interpolated variances are approximate)")
    return out, note


def combine_to_rss(rss_list: Sequence[RSS], fibermaps: Optional[Sequence[FiberMap]] = None,
                   offsets: Optional[Sequence[ExposureOffset]] = None, mode: str = "append",
                   **stack_kw):
    """Apply per-exposure offsets + flux scales and **concatenate** all
    exposures into one super-sampled RSS: every fiber of every exposure becomes
    a row, positions shifted by its exposure's offset. The returned fiber map
    renumbers traces 1..N and carries each exposure's sky flags, so the normal
    cube path (``objects_only``, x/y limits, DAR, covariance, WCS) applies to
    the combined data unchanged. Returns ``(rss, fibermap)``.

    Any ``mode`` other than ``'append'`` simply combines the spectra row by
    row with that method (:func:`_stack_to_rss`, ``stack_kw`` passed to
    :func:`fibra.core.stack.combine_stack`): no fiber map, offsets or
    registration are needed or used."""
    mode = str(mode or "append").strip().lower()
    if mode not in COMBINE_MODES:
        raise ValueError(f"combine.mode must be one of {COMBINE_MODES}, not {mode!r}")
    if mode != "append":
        rss_list, wave_note = overlap_wavelengths(rss_list)
        return _stack_to_rss(rss_list, wave_note, mode, **stack_kw)
    if fibermaps is None or offsets is None:
        raise ValueError("combine.mode 'append' needs each exposure's fiber map and offsets.")
    # every exposure's fiber map must describe exactly its extracted rows: the
    # coordinates are stacked while trace ids are renumbered to the flux rows,
    # so a longer map silently produces columns of different lengths (astropy
    # then fails with "Inconsistent data column lengths" at write time)
    for i, (r, f) in enumerate(zip(rss_list, fibermaps), start=1):
        n_rows = int(np.asarray(r.flux).shape[0])
        n_map = int(np.atleast_1d(f.trace).size)
        if n_rows != n_map:
            name = str(r.header.get("OBJECT", "")) or f"exposure {i}"
            head = (f"{name}: the fiber map describes {n_map} fibers but the "
                    f"data has {n_rows} rows.")
            if n_map > n_rows:
                # the map covers more fibers than were extracted
                raise ValueError(
                    f"{head} The map cannot be matched to the rows, because "
                    f"nothing records WHICH {n_map - n_rows} fibers are missing. "
                    f"This happens when a fiber-map CSV is attached to a product "
                    f"whose extraction found fewer traces than the map describes: "
                    f"re-run trace/extract so all {n_map} fibers are detected "
                    f"(check extract.n_fibers_target and the detection "
                    f"threshold), or attach a map listing only the extracted "
                    f"fibers.")
            raise ValueError(
                f"{head} A map SHORTER than the data is the wrong map for these "
                f"frames -- typically a different instrument or setup (e.g. a "
                f"244-fiber map against 327-fiber data). Point paths.fibermap at "
                f"the fiber map for THIS instrument, or clear it so each frame's "
                f"own embedded map is used.")

    from dataclasses import replace as _replace
    if not (len(rss_list) == len(fibermaps) == len(offsets)):
        raise ValueError("rss_list, fibermaps and offsets must be the same length.")
    rss_list, wave_note = overlap_wavelengths(rss_list)
    n_wave = rss_list[0].n_wave
    fluxes, vars_, xs, ys, skies, cds = [], [], [], [], [], []
    have_var = all(getattr(r, "var", None) is not None for r in rss_list)
    for rss, fm, off in zip(rss_list, fibermaps, offsets):
        if rss.n_wave != n_wave:
            raise ValueError("All exposures must share the same wavelength grid.")
        fluxes.append(rss.flux * off.flux_scale)
        if have_var:
            vars_.append(rss.var * off.flux_scale ** 2)
        xs.append(np.asarray(fm.sky_x, float) + off.x_offset)
        ys.append(np.asarray(fm.sky_y, float) + off.y_offset)
        n = len(np.atleast_1d(fm.trace))
        try:
            skies.append(np.asarray(fm.sky_mask(), bool))
        except Exception:
            skies.append(np.zeros(n, bool))
        cds.append(np.broadcast_to(np.asarray(fm.core_diameter, float).reshape(-1),
                                   (n,)).astype(float))
    flux = np.vstack(fluxes)
    ntot = flux.shape[0]
    fm_out = FiberMap(trace=np.arange(1, ntot + 1),
                      sky_x=np.concatenate(xs), sky_y=np.concatenate(ys),
                      core_diameter=np.concatenate(cds),
                      is_sky=np.concatenate(skies))
    hdr = rss_list[0].header.copy()
    hdr["NCOMBINE"] = (len(rss_list), "exposures combined")
    hdr["COMBMODE"] = ("append", "combine: every fiber of every exposure is a row")
    # record each exposure's registration offset, so anything rebuilt on this
    # product's grid later (e.g. the arc cube) can place its fibers identically
    for i, o in enumerate(offsets, start=1):
        hdr[f"XOFF{i:02d}"] = (float(o.x_offset), f"exposure {i} x offset (arcsec)")
        hdr[f"YOFF{i:02d}"] = (float(o.y_offset), f"exposure {i} y offset (arcsec)")
        hdr[f"SCAL{i:02d}"] = (float(o.flux_scale), f"exposure {i} flux scale")
    if wave_note:
        hdr["WAVETRIM"] = (True, "wavelengths harmonized before combining")
        hdr["COMMENT"] = "combine: " + wave_note
        print(f"[combine] wavelengths: {wave_note}")
    out = RSS(flux=flux, var=(np.vstack(vars_) if have_var else None),
              wavelength=rss_list[0].wavelength, fibermap=fm_out, header=hdr)
    return out, fm_out


def _stack_to_rss(rss_list, wave_note, mode, **kw):
    """Combine exposures row by row with ``mode`` (mean, median, sum, ...):
    row i of the result combines row i of every exposure. Only the spectra are
    used: no fiber map, offsets, flux scales or positions. The exposures need
    the same number of rows; the first exposure's header and embedded fiber
    map (if any) are carried along unchanged."""
    unknown = set(kw) - set(_STACK_KEYS)
    if unknown:
        raise ValueError(f"combine: unknown stack setting(s) {sorted(unknown)}")
    n0 = int(np.asarray(rss_list[0].flux).shape[0])
    for i, r in enumerate(rss_list[1:], start=2):
        if int(np.asarray(r.flux).shape[0]) != n0:
            raise ValueError(f"combine.mode '{mode}' combines the spectra row by row, but "
                             f"exposure {i} has {np.asarray(r.flux).shape[0]} rows and exposure 1 "
                             f"has {n0}.")
        if r.n_wave != rss_list[0].n_wave:
            raise ValueError("All exposures must share the same wavelength grid.")
    F = np.stack([np.asarray(r.flux, float) for r in rss_list])
    have_var = all(getattr(r, "var", None) is not None for r in rss_list)
    V = np.stack([np.asarray(r.var, float) for r in rss_list]) if have_var else None
    M = None
    if any(getattr(r, "mask", None) is not None for r in rss_list):
        M = np.stack([(np.asarray(r.mask) != 0) if getattr(r, "mask", None) is not None
                      else np.zeros(F.shape[1:], bool) for r in rss_list])
    res = _stack.combine_stack(F, V, M, method=mode, **kw)
    var = np.where(np.isfinite(res.var), res.var, np.inf)
    hdr = rss_list[0].header.copy()
    n = len(rss_list)
    hdr["NCOMBINE"] = (n, "exposures combined")
    hdr["COMBMODE"] = (mode, "combine: row-by-row method")
    used = {"sigma_clip": ("sigma_low", "sigma_high", "maxiters", "center", "scale", "clip_combine", "min_keep"),
            "minmax": ("nlow", "nhigh", "clip_combine", "min_keep"), "sum": ("sum_rescale",),
            "std": ("ddof",)}.get(mode, ())
    cards = {"sigma_low": "CMBSLOW", "sigma_high": "CMBSHIGH", "maxiters": "CMBMAXIT", "center": "CMBCENT",
             "scale": "CMBSCALE", "clip_combine": "CMBCOMB", "min_keep": "CMBMINK", "nlow": "CMBNLOW",
             "nhigh": "CMBNHIGH", "sum_rescale": "CMBRESC", "ddof": "CMBDDOF"}
    for k in used:
        if k in kw:
            hdr[cards[k]] = (kw[k], f"combine {k}")
    good = np.isfinite(F) if M is None else (np.isfinite(F) & ~M)
    nrej = int(res.rejected.sum())
    hdr["CMBREJ"] = (nrej, "values rejected by the combination")
    hdr["CMBREJF"] = (float(nrej / max(int(good.sum()), 1)), "fraction of good values rejected")
    hdr["CMBNMIN"] = (int(np.min(res.n_used)) if res.n_used.size else 0, "fewest exposures used in a pixel")
    if mode in ("std", "mad"):
        hdr["COMMENT"] = (f"combine: FLUX holds the {mode} scatter across the {n} exposures, "
                          f"not a flux")
    if wave_note:
        hdr["WAVETRIM"] = (True, "wavelengths harmonized before combining")
        hdr["COMMENT"] = "combine: " + wave_note
        print(f"[combine] wavelengths: {wave_note}")
    print(f"[combine] {n} exposures, mode={mode}: {nrej} value(s) rejected "
          f"({100.0 * nrej / max(int(good.sum()), 1):.3f} %), at least "
          f"{hdr['CMBNMIN']} exposure(s) per pixel")
    fm = getattr(rss_list[0], "fibermap", None)
    out = RSS(flux=res.value, var=var, mask=(res.n_used == 0),
              wavelength=rss_list[0].wavelength, fibermap=fm, header=hdr)
    return out, fm


def combine_exposures(rss_list: Sequence[RSS], fibermaps: Sequence[FiberMap],
                      offsets: Sequence[ExposureOffset], *, plate_scale: float,
                      out_arcsec_per_pixel: float = 0.5,
                      core_diameter_arcsec: float = 1.0, method: str = "gaussian",
                      gaussian_sigma_arcsec: float = 0.7, rlim_arcsec: float = 1.6,
                      use_broadcasting: bool = False, show_progress: bool = False) -> Cube:
    """Apply offsets + flux scales, concatenate all fibers, grid into one cube."""
    if not (len(rss_list) == len(fibermaps) == len(offsets)):
        raise ValueError("rss_list, fibermaps and offsets must be the same length.")

    n_wave = rss_list[0].n_wave
    all_flux, all_ivar, all_x, all_y = [], [], [], []
    have_var = all(r.var is not None for r in rss_list)

    for rss, fm, off in zip(rss_list, fibermaps, offsets):
        if rss.n_wave != n_wave:
            raise ValueError("All exposures must share the same wavelength grid.")
        all_flux.append(rss.flux * off.flux_scale)
        if have_var:
            # var scales as flux_scale^2
            all_ivar.append(rss.ivar / (off.flux_scale ** 2))
        all_x.append(fm.sky_x + off.x_offset)
        all_y.append(fm.sky_y + off.y_offset)

    flux = np.vstack(all_flux)
    sky_x = np.concatenate(all_x)
    sky_y = np.concatenate(all_y)
    ivar = np.vstack(all_ivar) if have_var else None

    scale = 1.0 / out_arcsec_per_pixel
    x = (sky_x - np.min(sky_x)) * scale
    y = (sky_y - np.min(sky_y)) * scale
    pad = core_diameter_arcsec * scale
    size_x = int(np.ceil(x.max() + pad)) + 1
    size_y = int(np.ceil(y.max() + pad)) + 1
    core_d = core_diameter_arcsec * scale

    result, _ = ifu_to_grid(
        flux, x, y, core_d, (size_x, size_y),
        use_gaussian_weights=(method == "gaussian"),
        gaussian_sigma_pixels=gaussian_sigma_arcsec * scale,
        rlim_pixels=rlim_arcsec * scale,
        use_broadcasting=use_broadcasting,
        ivar_data=ivar, show_progress=show_progress)

    if isinstance(result, list):
        flux_cube, ivar_cube = result
    else:
        flux_cube, ivar_cube = result, None

    cube = Cube(flux=flux_cube, ivar=ivar_cube,
                wavelength=rss_list[0].wave_axis(), header=rss_list[0].header.copy())
    cube.header["CUBESCAL"] = (out_arcsec_per_pixel, "arcsec / spatial pixel")
    cube.header["NCOMBINE"] = (len(rss_list), "exposures combined")
    write_linear_wcs(cube.header, wave=rss_list[0].wave_axis(),
                     scale_arcsec=out_arcsec_per_pixel,
                     x_lo=float(np.min(sky_x)), y_lo=float(np.min(sky_y)))
    return cube.log(f"combine n_exp={len(rss_list)} method={method}")
