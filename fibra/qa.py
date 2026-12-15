"""
fibra.qa
--------
QA metrics & reporting (Tier 4, steps 4.2.1-4.2.2).

Each stage's product yields a small, cheap metrics dict; a run aggregates them
per frame and flags per-stage outliers with a robust z-score.  All metrics are
computed from the in-memory product (or its header), so nothing here needs to
re-read FITS.  The report is plain JSON/text -- machine-readable and diffable.
"""

from __future__ import annotations

import json
from typing import Dict, List, Optional

import numpy as np


def _finite(a):
    a = np.asarray(a, float)
    return a[np.isfinite(a)]


def _median_snr(flux, ivar):
    if ivar is None:
        return None
    f = np.asarray(flux, float)
    iv = np.asarray(ivar, float)
    snr = f * np.sqrt(np.clip(iv, 0, None))
    snr = snr[np.isfinite(snr) & (iv > 0)]
    return float(np.median(snr)) if snr.size else None


def stage_metrics(stage: str, product) -> Dict[str, float]:
    """Compute a small metrics dict for a stage's product (kind-aware)."""
    m: Dict[str, float] = {}
    if product is None:
        return {"skipped": 1}
    hdr = getattr(product, "header", {}) or {}

    # 2-D image (detproc / cosrem)
    if hasattr(product, "data") and getattr(product, "data") is not None \
            and not hasattr(product, "flux"):
        data = _finite(product.data)
        if data.size:
            m["median"] = float(np.median(data))
        if getattr(product, "mask", None) is not None:
            m["masked_frac"] = float(np.mean(np.asarray(product.mask, bool)))
        if getattr(product, "var", None) is not None:
            v = _finite(product.var)
            if v.size:
                m["median_var"] = float(np.median(v))

    # RSS (most stages)
    if hasattr(product, "flux") and getattr(product, "flux").ndim == 2:
        flux = product.flux
        m["n_fiber"] = int(flux.shape[0])
        m["n_wave"] = int(flux.shape[1])
        ff = _finite(flux)
        if ff.size:
            m["median"] = float(np.median(ff))
        ivar = getattr(product, "ivar", None)
        snr = _median_snr(flux, ivar)
        if snr is not None:
            m["median_snr"] = snr
        if getattr(product, "mask", None) is not None:
            m["masked_frac"] = float(np.mean(np.asarray(product.mask, bool)))

    # 1-D spectrum (stdcor)
    if hasattr(product, "flux") and getattr(product, "flux").ndim == 1:
        ff = _finite(product.flux)
        if ff.size:
            m["median"] = float(np.median(ff))
            m["n_wave"] = int(product.flux.size)

    # cube
    if hasattr(product, "flux") and getattr(product, "flux").ndim == 3:
        fc = product.flux
        m["nz"], m["ny"], m["nx"] = (int(fc.shape[0]), int(fc.shape[1]), int(fc.shape[2]))
        iv = getattr(product, "ivar", None)
        if iv is not None:
            m["fill_frac"] = float(np.mean(np.asarray(iv) > 0))

    # stage-specific header cards (provenance-friendly)
    for card, key in (("FLEXSHFT", "flexure_shift"), ("FLEXNLIN", "flexure_nlines"),
                      ("COVARMED", "covar_median"), ("WAVRMS", "wavecal_rms"),
                      ("DARAIRM", "airmass"), ("TRREGOFF", "trace_offset"),
                      ("TRREGXT", "trace_xtalk_change"), ("TRREGAPP", "trace_registered"),
                      ("TRREGROT", "trace_rotation"), ("TRREGRER", "trace_rotation_err"),
                      ("TRREGRAP", "trace_rotation_corrected"),
                      ("TRWIDMED", "width_ratio_median"), ("TRWIDNFL", "width_flagged"),
                      ("SKYGSKY", "sky_gray_sky_fibers"), ("SKYGOBJ", "sky_gray_object_fibers"),
                      ("SKYGSCT", "sky_gray_scatter"), ("JNTFLAG", "joint_flagged_traces")):
        if card in hdr:
            try:
                m[key] = float(hdr[card])
            except (TypeError, ValueError):
                pass
    return m


def _robust_z(values):
    """Robust z-scores (median / MAD); returns array aligned with input."""
    v = np.asarray(values, float)
    med = np.nanmedian(v)
    mad = np.nanmedian(np.abs(v - med))
    if mad == 0:
        return np.zeros_like(v)
    return 0.6745 * (v - med) / mad


def summarize(records: List[dict], *, metric: str = "median_snr",
              z_thresh: float = 3.5) -> dict:
    """Aggregate per-stage metrics across frames and flag outliers.

    ``records`` = list of {"frame", "stage", "metrics"}.  For each stage with a
    numeric ``metric`` present on >=3 frames, frames whose robust z exceeds
    ``z_thresh`` are flagged.
    """
    by_stage: Dict[str, list] = {}
    for r in records:
        by_stage.setdefault(r["stage"], []).append(r)

    summary: Dict[str, dict] = {}
    flags: List[dict] = []
    for stage, recs in by_stage.items():
        frames = [r["frame"] for r in recs]
        vals = [r["metrics"].get(metric) for r in recs]
        present = [(f, v) for f, v in zip(frames, vals) if isinstance(v, (int, float))]
        entry = {"n_frames": len(recs)}
        if len(present) >= 3:
            fr, vv = zip(*present)
            z = _robust_z(vv)
            entry["metric"] = metric
            entry["median"] = float(np.nanmedian(vv))
            outliers = [fr[i] for i in range(len(fr)) if abs(z[i]) > z_thresh]
            entry["outliers"] = outliers
            for i in range(len(fr)):
                if abs(z[i]) > z_thresh:
                    flags.append({"frame": fr[i], "stage": stage, "metric": metric,
                                  "value": float(vv[i]), "z": float(z[i])})
        summary[stage] = entry
    return {"per_stage": summary, "flags": flags}


def write_report(path: str, records: List[dict], summary: dict) -> str:
    with open(path, "w") as fh:
        json.dump({"records": records, "summary": summary}, fh, indent=2,
                  sort_keys=True, default=str)
    return path


def format_table(records: List[dict]) -> str:
    """A compact human-readable per-frame/stage metric table."""
    cols = ["frame", "stage", "median", "median_snr", "masked_frac", "fill_frac"]
    lines = ["  ".join(f"{c:>11}" for c in cols)]
    for r in records:
        m = r["metrics"]
        row = [r["frame"][:11], r["stage"]]
        for c in cols[2:]:
            v = m.get(c)
            row.append(f"{v:11.4g}" if isinstance(v, (int, float)) else f"{'-':>11}")
        lines.append("  ".join(f"{c:>11}" for c in row))
    return "\n".join(lines)
