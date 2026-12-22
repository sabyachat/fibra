"""
fibra.provenance
----------------
Provenance keys + product store (Tier 4, steps 4.1.1-4.1.2).

A product's **key** is a cumulative hash of the frame identity plus the ordered
(stage, effective-parameters) chain up to and including that stage.  Because it
is cumulative, changing any upstream parameter changes that stage's key *and*
every downstream key, which is exactly the signal the staleness logic
(:func:`fibra.pipeline.plan_execution`) needs: a cached product is reusable only
when its stored key equals the freshly computed key.

The :class:`ProductStore` is a tiny JSON index mapping ``frame::stage`` to the
key and path of the product that was written, so a later run (or the GUI) can
decide what to reuse and what is stale -- without re-reading every FITS file.

Pure and dependency-free (stdlib only); unit-testable with no FITS I/O.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import asdict, is_dataclass
from typing import Dict, List, Optional


_SKY_GRAY_KEYS = ("gray_from_sky", "sky_nlines")


def stage_params(cfg, stage: str) -> dict:
    """Effective parameter dict for a stage (its config dataclass), or {}."""
    if stage == "flatfield":
        # flatfield has no section of its own -- it reads flatnorm + illum. Fold
        # both in so editing either invalidates the flat-field product.
        out = {}
        for sec in ("flatnorm", "illum"):
            s = getattr(cfg, sec, None)
            if is_dataclass(s):
                out[sec] = asdict(s)
        # the sky-line gray factors act in skysub, not here
        for k in _SKY_GRAY_KEYS:
            out.get("illum", {}).pop(k, None)
        return out
    if hasattr(cfg, stage):
        sec = getattr(cfg, stage)
        if is_dataclass(sec):
            out = asdict(sec)
            if stage == "extract":
                # the aperture table is data the stage depends on: hash its
                # content so an edited table re-keys extract and everything after
                out["aperture_file_sha1"] = _file_sha1(out.get("aperture_file", ""))
                # the fiber map is data every stage from extract on depends on
                # (sky flags, illumination factors, positions on the sky):
                # hash its content so an edited or swapped map re-keys extract
                # and everything after it instead of reusing products made
                # with the old map
                out["fibermap_sha1"] = _file_sha1(_fibermap_path(cfg))
                # the cross-talk correction and the profile wings act inside the
                # extraction: their settings and frame are part of its key
                cx = getattr(cfg, "crosstalk", None)
                if is_dataclass(cx):
                    out["crosstalk"] = asdict(cx)
                    out["crosstalk_frame_sha1"] = _file_sha1(getattr(cx, "pinhole", ""))
                gl = out.get("method") == "joint" and str(out.get("joint_model", "gl")).lower() == "gl"
                uses_wing = ((out.get("method") in ("optimal", "joint") and not gl
                              and str(out.get("profile", "")).lower() == "flat+wings")
                             or (gl and str(out.get("joint_wings", "")).lower() == "fixed"))
                if uses_wing:
                    try:                     # the instrument description's wing is data too
                        from .instrument import get_spectrograph
                        sp = get_spectrograph(getattr(cfg, "instrument", "SMI"))
                        out["instrument_wing"] = [float(getattr(sp, "wing_fl", 0.0)),
                                                  float(getattr(sp, "wing_gamma", 0.0))]
                    except Exception:
                        pass
                if out.get("method") == "joint" and str(out.get("joint_model", "gl")).lower() in ("gl", "kernel"):
                    # the G+L profile / kernel is calibrated on the flat: its content is data
                    fl = getattr(getattr(cfg, "flatnorm", None), "flat_path", "")
                    for cand in (out.get("trace_flat", ""), fl):
                        if cand and os.path.exists(cand):
                            out["joint_flat_sha1"] = _file_sha1(cand)
                            break
                if out.get("aploss_correct"):
                    src = str(out.get("aploss_profile", "") or "").strip()
                    if src and src.lower() != "flat":
                        out["aploss_profile_sha1"] = _file_sha1(src)
                    else:                       # the flat profile: keyed by the flat it comes from
                        fl = getattr(getattr(cfg, "flatnorm", None), "flat_path", "")
                        for cand in (out.get("trace_flat", ""), fl):
                            if cand and os.path.exists(cand):
                                out["aploss_flat_sha1"] = _file_sha1(cand)
                                break
            if stage == "skysub" and out.get("method") == "sky_frame":
                out["sky_frame_sha1"] = _file_sha1(out.get("sky_frame", ""))
            if stage == "skysub":
                il = getattr(cfg, "illum", None)
                if is_dataclass(il):
                    out["illum_sky_gray"] = {k: getattr(il, k, None) for k in _SKY_GRAY_KEYS}
            return out
    return {}


def _fibermap_path(cfg) -> str:
    """The fiber-map CSV a run would load: ``paths.fibermap``, else the
    instrument's default map (the same order as ``cli._load_fibermap``)."""
    path = str(getattr(getattr(cfg, "paths", None), "fibermap", "") or "").strip()
    if path:
        return path
    try:
        from .instrument import get_spectrograph
        return str(getattr(get_spectrograph(cfg.instrument), "default_fibermap", "") or "")
    except Exception:
        return ""


def _file_sha1(path) -> str:
    path = str(path or "").strip()
    if not path or not os.path.exists(path):
        return ""
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        h.update(fh.read())
    return h.hexdigest()[:16]


# Code revisions that change a stage's OUTPUT without changing any parameter.
# A product's key is a hash of parameters only, so after such a fix the old,
# wrong products would still match and be reused. Mixing the revision into the
# hash at that stage re-keys it and -- keys being cumulative -- every stage
# after it, while leaving earlier (unaffected) products reusable.
#   wavecal 2: in a single run, a computed flatfield product was written to disk
#              but not handed to the next stage, so wavecal and everything after
#              it were computed from the UN-flat-fielded RSS.
#   extract 2: cross-talk evaluated with the apertures actually used (per-fiber
#              table, knots, clipping) and before the aperture-loss division;
#              the flat extracted with the science's neighbour clipping and the
#              same cross-talk / aperture-loss sequence.
#   cosrem 1: fine-structure image M3 - M7(M3) (the contrast test acts at every
#             fiber_width); noise map in the frame's units.
#   cube 1:   refraction scaled (n-1) x 1e-6 (Filippenko 1982); was 1e-8.
#   detproc 1: with apply_gain off, the Poisson variance is D/g in ADU (was D).
#   extract 3: the flat gets the science's background (extract.flat_background).
#   extract 4: joint extraction is the Gaussian + Lorentzian fit of SMI Paper II
#              (extract.joint_model: gl) and the flat is extracted with it; the
#              legacy joint reports (N^-1)_ii as its variance, couples 3
#              neighbours by default, and no joint extraction gets the boxcar
#              cross-talk correction on top.
#   flatfield 1, skysub 1: illum.gray_from_sky moves from the flat-field
#              stage (where it measured the flat, which has no sky lines) to
#              skysub, measured on and applied to each science frame.
#   extract 6: joint G+L with a disc core fits the disc radius of every trace
#              on the flat (extract.joint_trace_disc) and flags traces with a
#              flat residual above extract.joint_flag_resid.
STAGE_REVISION = {"detproc": 2, "wavecal": 3, "extract": 6, "traceflex": 2, "cosrem": 1, "cube": 1,
                  "flatfield": 1, "skysub": 1}


def cumulative_keys(frame_id: str, stages: List[str], cfg,
                    extra: Optional[dict] = None) -> Dict[str, str]:
    """Map each stage -> the cumulative provenance key of its product.

    key(stage) = sha1( frame_id [+ extra] + sum over earlier+this stage of
    (stage_name + sorted-json(params)) ).  Truncated to 16 hex chars.
    """
    h = hashlib.sha1()
    h.update(str(frame_id).encode())
    if extra:
        h.update(json.dumps(extra, sort_keys=True, default=str).encode())
    keys: Dict[str, str] = {}
    for s in stages:
        h.update(b"|" + s.encode() + b"|")
        h.update(json.dumps(stage_params(cfg, s), sort_keys=True, default=str).encode())
        if s in STAGE_REVISION:
            h.update(f"|rev{STAGE_REVISION[s]}|".encode())
        keys[s] = h.hexdigest()[:16]
    return keys


class ProductStore:
    """JSON-backed index of written products: ``frame::stage -> {key, path}``."""

    def __init__(self, out_dir: str):
        self.out_dir = out_dir
        self.path = os.path.join(out_dir, "_store.json")
        self.index: Dict[str, dict] = {}
        if os.path.exists(self.path):
            try:
                with open(self.path) as fh:
                    self.index = json.load(fh)
            except Exception:
                self.index = {}

    @staticmethod
    def _id(frame: str, stage: str) -> str:
        return f"{frame}::{stage}"

    def get(self, frame: str, stage: str) -> Optional[dict]:
        return self.index.get(self._id(frame, stage))

    def valid(self, frame: str, stage: str, key: str) -> bool:
        """True iff a product exists for (frame, stage) with a matching key."""
        e = self.get(frame, stage)
        return bool(e and e.get("key") == key and os.path.exists(e.get("path", "")))

    def put(self, frame: str, stage: str, key: str, path: str) -> None:
        self.index[self._id(frame, stage)] = {
            "frame": frame, "stage": stage, "key": key, "path": path,
            "time": time.time()}
        self.save()

    def save(self) -> None:
        os.makedirs(self.out_dir, exist_ok=True)
        with open(self.path, "w") as fh:
            json.dump(self.index, fh, indent=2, sort_keys=True)
