"""
fibra.setup
-----------
Observation setup / frame typing (Tier 2).

Scans a directory of raw frames, reads each FITS header, and classifies every
frame (bias / dark / flat / arc / standard / science) using the instrument's
``header_keys`` map -- so the same logic works for any instrument without code
changes.  Produces a *manifest* (which file is which) plus a config seeded with
the instrument's default parameters and the discovered arc/standard.

The classification core (:func:`classify_header`) is pure and works on a plain
header dict, so it is unit-testable without FITS I/O; :func:`scan_directory`
is the thin wrapper that opens the files.
"""

from __future__ import annotations

import glob
import os
from typing import Optional

import yaml

FRAME_TYPES = ("bias", "dark", "flat", "arc", "standard", "science")

# Common header keywords that carry the frame class, tried when the instrument's
# configured ``type_keyword`` is absent from a header.
COMMON_TYPE_KEYWORDS = ("IMAGETYP", "OBSTYPE", "IMAGETYPE", "IMGTYPE", "IMGTYP",
                        "EXPTYPE", "CCDTYPE", "OBSMODE", "DATATYPE", "OBJECT")

# Default value patterns per type, used when the instrument supplies no per-type
# list (e.g. the generic spectrograph) so classification still works.
DEFAULT_PATTERNS = {
    "bias": ["bias", "zero"],
    "dark": ["dark"],
    "flat": ["flat", "domeflat", "skyflat", "lampflat", "twiflat"],
    "arc": ["arc", "comp", "comparison", "wave", "cuar", "thar", "hgar", "neon"],
    "standard": ["std", "standard", "flux", "spectrophot"],
    "science": ["object", "science", "target", "sci", "obj"],
}

# Filename tokens used as a last resort when the header gives nothing usable.
FILENAME_HINTS = {
    "bias": ["bias", "zero"],
    "dark": ["dark"],
    "flat": ["flat", "domeflat", "skyflat", "lampflat", "twiflat"],
    "arc": ["arc", "comp", "wave", "cuar", "thar", "hgar", "neon", "cal"],
    "standard": ["std", "standard", "flux", "feige", "ltt", "eg", "bd+", "hz", "g191"],
    "science": ["obj", "object", "science", "target", "sci"],
}


def _header_value(header, keywords):
    """First non-empty value among ``keywords`` (case-insensitive) in a header."""
    for kw in keywords:
        for variant in (kw, kw.upper(), kw.lower(), kw.title()):
            if variant in header and header[variant] not in (None, ""):
                return str(header[variant]).strip().lower()
    return ""


def classify_filename(path) -> str:
    """Guess a frame type from the file name alone (last-resort fallback)."""
    name = os.path.basename(str(path)).lower()
    for ftype in FRAME_TYPES:                       # specific types before 'science'
        for tok in FILENAME_HINTS.get(ftype, []):
            if tok in name:
                return ftype
    return "unknown"


def classify_header(header, header_keys: dict) -> str:
    """Return the frame type for one header dict.

    Looks at the instrument's ``type_keyword`` and, if that is missing, a list of
    common alternatives (OBSTYPE, IMAGETYPE, ...). Matches case-insensitively and
    by substring against the instrument's per-type patterns, falling back to
    sensible defaults when the instrument supplies none. Finally tries an
    exposure-time heuristic (EXPTIME == 0 -> bias) before returning 'unknown'.
    """
    hk = header_keys or {}
    type_kw = hk.get("type_keyword", "IMAGETYP")
    val = _header_value(header, (type_kw,) + COMMON_TYPE_KEYWORDS)

    if val:
        for ftype in FRAME_TYPES:
            patterns = hk.get(ftype) or DEFAULT_PATTERNS.get(ftype, [])
            for pattern in patterns:
                if str(pattern).strip().lower() in val:
                    return ftype

    exp_kw = hk.get("exptime_keyword", "EXPTIME")
    exp = header.get(exp_kw, header.get(exp_kw.upper(), header.get(exp_kw.lower())))
    try:
        if exp is not None and float(exp) == 0.0:
            return "bias"
    except (TypeError, ValueError):
        pass
    return "unknown"


def _read_header(path):
    from astropy.io import fits
    with fits.open(path) as h:
        return dict(h[0].header)


def scan_directory(input_dir: str, spectrograph, pattern: str = "*.fits") -> dict:
    """Classify every frame in ``input_dir``. Returns a manifest dict:
    ``{"instrument": name, "by_type": {type: [paths]}, "frames": [{path,type,exptime}]}``.
    """
    hkeys = spectrograph.header_keys or {}
    exp_kw = hkeys.get("exptime_keyword", "EXPTIME")
    files = sorted(glob.glob(os.path.join(input_dir, pattern)))
    by_type = {t: [] for t in FRAME_TYPES}
    by_type["unknown"] = []
    frames = []
    for f in files:
        try:
            hdr = _read_header(f)
        except Exception as e:                       # unreadable -> unknown
            by_type["unknown"].append(f)
            frames.append({"path": f, "type": "unknown", "error": str(e)})
            continue
        ftype = classify_header(hdr, hkeys)
        if ftype == "unknown":
            ftype = classify_filename(f)            # last-resort filename guess
        by_type[ftype].append(f)
        frames.append({"path": f, "type": ftype,
                       "exptime": hdr.get(exp_kw, hdr.get(str(exp_kw).upper()))})
    return {"instrument": spectrograph.name, "by_type": by_type, "frames": frames}


def write_manifest(path: str, manifest: dict) -> str:
    with open(path, "w") as fh:
        yaml.safe_dump(manifest, fh, sort_keys=False, default_flow_style=False)
    return path


def load_manifest(path: str) -> dict:
    with open(path) as fh:
        return yaml.safe_load(fh) or {}


def first_of(manifest: dict, ftype: str) -> Optional[str]:
    """First file of a given type in a manifest, or None."""
    lst = (manifest.get("by_type", {}) or {}).get(ftype, []) or []
    return lst[0] if lst else None


def apply_manifest_calibrations(cfg, manifest, *, overwrite=False, set_flat=True, set_arc=True):
    """Populate the config's calibration INPUTS from a frame-typing manifest, so a
    saved manifest is enough for the run and the tuners to know the flat and arc
    without manual entry.

    Only the single raw calibrations the pipeline consumes directly are set: the
    flat (-> ``flatnorm.flat_path`` and ``extract.trace_flat``) and the raw arc
    (-> ``wavecal.arc_raw``, boxcar-extracted with the science/flat trace at the
    wavecal step). Bias/dark/standard are deliberately NOT auto-set: bias/dark want
    master-combination (``fibra masters``), and ``fluxcal.standard`` is the reduced
    1-D standard spectrum produced by the standard target, not a raw frame.

    ``set_flat`` / ``set_arc`` let a caller skip one (e.g. when an explicit --arc
    was passed). A value is replaced when ``overwrite=True``, when it is blank, OR
    when it is STALE -- i.e. it points to a frame that is not part of THIS manifest
    (so it was bound from a different directory/target). The stale case is what lets
    switching from the standard to the science target pick up the science arc/flat
    when you re-identify the science manifest, instead of keeping the standard's.
    Returns ``[(field, path)]`` for the fields it actually set (for logging)."""
    if manifest is None:
        return []
    done = []
    known = set()
    for lst in (manifest.get("by_type", {}) or {}).values():
        for p in (lst or []):
            if p:
                known.add(os.path.abspath(p))

    def _stale(cur):
        """True if `cur` is set but is not one of this manifest's frames -- i.e. it
        was bound from a different directory/target, so re-identifying should
        replace it even without overwrite."""
        return bool(cur) and os.path.abspath(cur) not in known

    flat = first_of(manifest, "flat") or ""
    if set_flat and flat:
        if overwrite or not cfg.flatnorm.flat_path or _stale(cfg.flatnorm.flat_path):
            cfg.flatnorm.flat_path = flat; done.append(("flatnorm.flat_path", flat))
        if overwrite or not cfg.extract.trace_flat or _stale(cfg.extract.trace_flat):
            cfg.extract.trace_flat = flat; done.append(("extract.trace_flat", flat))
    arc = first_of(manifest, "arc") or ""
    if set_arc and arc:
        # a currently-set arc only counts if it isn't stale (belongs to THIS manifest)
        has_valid = ((cfg.wavecal.arc_raw and not _stale(cfg.wavecal.arc_raw))
                     or (cfg.paths.arc and not _stale(cfg.paths.arc)))
        if overwrite or not has_valid:
            cfg.wavecal.arc_raw = arc; done.append(("wavecal.arc_raw", arc))
            if _stale(cfg.paths.arc):    # a stale pre-extracted arc would shadow the new raw arc
                cfg.paths.arc = ""; done.append(("paths.arc", "cleared (stale)"))
    return done
