"""
fibra.core.detproc
------------------
Detector pre-processing (Tier 3, stage 3.1).

Overscan subtraction -> bias -> dark -> gain -> bad-pixel mask, applied to a raw
2-D frame.  This is where the **variance map is originated** at the pixel level
(Poisson on the electrons + read noise), one stage earlier than ``cosrem``: once
the frame is in electrons,

    var_e = max(counts_e, 0) + read_noise_e^2.

Downstream ``cosrem`` then only *refines* the mask; the error model already
exists.  All instrument constants (gain, read noise) come from the
``Spectrograph``; calibration frames and regions come from the config, so nothing
is hard-coded.
"""

from __future__ import annotations

from typing import Optional, Sequence

import re

import numpy as np

from ..containers import Image2D


# Canonical pipeline orientation: dispersion along axis 1 (columns), fibers
# stacked along axis 0 (rows).  Instruments whose raw frames are transposed or
# flipped relative to that are brought into line with ``detproc.orient`` rather
# than by assuming the SMI/horizontal-dispersion layout everywhere downstream.
_ORIENT_OPS = {
    "none": lambda a: a,
    "transpose": lambda a: a.T,           # vertical-dispersion detectors
    "flipx": lambda a: a[:, ::-1],        # wavelength increases the other way
    "flipy": lambda a: a[::-1, :],        # fiber order flipped top<->bottom
    "rot90": lambda a: np.rot90(a, 1),
    "rot180": lambda a: np.rot90(a, 2),
    "rot270": lambda a: np.rot90(a, 3),
}


def apply_orientation(data: np.ndarray, orient) -> np.ndarray:
    """Reorient a raw detector array into the pipeline's canonical layout.

    ``orient`` is one op name, or several joined by ``+``/``,``/space applied
    left to right, from: none, transpose, flipx, flipy, rot90, rot180, rot270.
    Applied identically to the data, variance and mask planes so the frame,
    its errors and its bad-pixel flags stay aligned."""
    if orient is None:
        return data
    out = data
    for tok in re.split(r"[+,\s]+", str(orient).strip().lower()):
        if not tok:
            continue
        op = _ORIENT_OPS.get(tok)
        if op is None:
            raise ValueError(f"unknown detector orientation {tok!r} "
                             f"(expected one or more of {sorted(_ORIENT_OPS)})")
        out = op(out)
    return np.ascontiguousarray(out)


def _as_slice(region: Optional[Sequence[int]]):
    """region = [y0, y1, x0, x1] (end-exclusive) -> (slice_y, slice_x)."""
    if region is None:
        return None
    y0, y1, x0, x1 = region
    return (slice(int(y0), int(y1)), slice(int(x0), int(x1)))


def subtract_overscan(data: np.ndarray, region: Optional[Sequence[int]],
                      axis: int = 1) -> np.ndarray:
    """Subtract an overscan level, fit row- (axis=1) or column-wise (axis=0).

    The overscan ``region`` is collapsed along ``axis`` to a 1-D bias level and
    removed from every row/column.  A robust median is used per line.
    """
    if region is None:
        return data.astype(float)
    sl = _as_slice(region)
    ov = data[sl]
    out = data.astype(float)
    if axis == 1:                       # overscan columns -> level per row
        level = np.median(ov, axis=1)
        out = out - level[:, None]
    else:                               # overscan rows -> level per column
        level = np.median(ov, axis=0)
        out = out - level[None, :]
    return out


def binning_of(header, keyword="CCDSUM", axis=1) -> int:
    """On-chip binning along the raw frame's ``axis`` (1 = columns / x, 0 =
    rows / y) from a header card such as CCDSUM = '2 2' (x first); 1 when
    absent or unreadable."""
    try:
        v = str(header.get(keyword, "") or "").replace(",", " ").split()
        if len(v) >= 2:
            return max(1, int(float(v[0] if axis == 1 else v[1])))
        if len(v) == 1:
            return max(1, int(float(v[0])))
    except (TypeError, ValueError):
        pass
    return 1


def detect_gaps(data: np.ndarray, axis: int = 1, frac: float = 0.9, min_width: int = 2):
    """Chip gaps of a mosaicked raw frame: runs of at least ``min_width``
    columns (``axis`` 1; rows for 0) where more than ``frac`` of the pixels are
    exactly zero or not finite. Returns [[lo, hi], ...] inclusive."""
    d = np.asarray(data)
    empty = (~np.isfinite(d)) | (d == 0)
    f = empty.mean(axis=0 if axis == 1 else 1)
    gap = f > frac
    runs, j, n = [], 0, gap.size
    while j < n:
        if gap[j]:
            i = j
            while j + 1 < n and gap[j + 1]:
                j += 1
            if j - i + 1 >= min_width:
                runs.append([i, j])
        j += 1
    return runs


def gap_mask(shape, gaps, *, axis=1, pad=0, binning=1, offset=0, raw=None):
    """Boolean (ny, nx) mask of the chip-gap columns (``axis`` 1) or rows
    (``axis`` 0) of a processed frame. ``gaps``: [[lo, hi], ...] inclusive in
    unbinned raw-frame pixels (divided by ``binning``, shifted by the trim
    ``offset``), or 'auto' to find them in ``raw`` (the trimmed raw frame,
    :func:`detect_gaps`). ``pad`` widens every gap by that many pixels on each
    side. Returns (mask, ranges) with ranges in processed-frame pixels."""
    m = np.zeros(shape, bool)
    n = shape[1] if axis == 1 else shape[0]
    if isinstance(gaps, str):
        if gaps.strip().lower() != "auto":
            raise ValueError(f"chip_gaps {gaps!r}: a list of [lo, hi] or 'auto'")
        rng = detect_gaps(raw, axis=axis) if raw is not None else []
    else:
        rng = []
        for g in (gaps or []):
            lo, hi = float(g[0]), float(g[1])
            rng.append([int(np.floor(lo / binning)) - int(offset),
                        int(np.ceil((hi + 1) / binning)) - 1 - int(offset)])
    out = []
    for lo, hi in rng:
        lo, hi = max(0, lo - int(pad)), min(n - 1, hi + int(pad))
        if hi < lo:
            continue
        if axis == 1:
            m[:, lo:hi + 1] = True
        else:
            m[lo:hi + 1, :] = True
        out.append([lo, hi])
    return m, out


def frame_gain(image, gain: float) -> float:
    """Gain (e-/ADU) that converts THIS frame's values to electrons: 1.0 once
    detproc has applied the gain (``BUNIT = 'electron'``), the instrument gain
    for a frame still in ADU. The noise models of later stages,
    ``var = (max(D,0) g + RN^2) / g^2`` with RN in electrons, then hold in either
    unit."""
    hdr = getattr(image, "header", None) or {}
    try:
        unit = str(hdr.get("BUNIT", "") or "").strip().lower()
    except Exception:
        unit = ""
    if unit.startswith("electron"):
        return 1.0
    return float(gain or 1.0)


def _load_frame(path):
    from ..containers import Image2D as _I
    return _I.read(path)


def process_detector(image: Image2D, *, gain: float, read_noise: float,
                     overscan_region: Optional[Sequence[int]] = None,
                     overscan_axis: int = 1,
                     trim_region: Optional[Sequence[int]] = None,
                     bias: Optional[Image2D] = None,
                     dark: Optional[Image2D] = None,
                     dark_exptime: Optional[float] = None,
                     bpm: Optional[np.ndarray] = None,
                     apply_gain: bool = True,
                     orient: str = "none",
                     chip_gaps=None, chip_gap_axis: int = 1, chip_gap_pad: int = 0,
                     binning_keyword: str = "CCDSUM") -> Image2D:
    """Run detector pre-processing and originate the variance + mask.

    Returns an :class:`Image2D` in **electrons** (if ``apply_gain``) with a
    populated ``var`` (Poisson + read noise) and ``mask``.  ``orient`` reorients
    the final frame into the pipeline's canonical layout (dispersion along
    columns, fibers along rows); overscan/trim/bias/dark act in native detector
    coordinates first, so those regions are always given in raw-frame terms.
    ``chip_gaps`` ([[lo, hi], ...] in unbinned raw-frame pixels along
    ``chip_gap_axis``, or 'auto') are masked, widened by ``chip_gap_pad``
    pixels, before the reorientation (:func:`gap_mask`).
    """
    data = subtract_overscan(image.data, overscan_region, overscan_axis)

    if trim_region is not None:
        sl = _as_slice(trim_region)
        data = data[sl]

    if bias is not None:
        data = data - bias.data

    if dark is not None:
        scale = 1.0
        exp = float(image.header.get("EXPTIME", 1.0))
        if dark_exptime:
            scale = exp / float(dark_exptime)
        data = data - scale * dark.data

    read_noise_e = float(read_noise)
    if apply_gain:
        data = data * float(gain)                      # ADU -> electrons
        g_frame = 1.0
    else:
        read_noise_e = float(read_noise) / float(gain)  # keep ADU, RN in ADU
        g_frame = float(gain)

    # originate variance: Poisson on signal (floored at 0) + read noise, in the
    # frame's units (in ADU the Poisson term is N_ADU / g)
    var = np.clip(data, 0.0, None) / g_frame + read_noise_e ** 2

    # mask: supplied BPM + any non-finite pixels
    mask = np.zeros(data.shape, bool)
    if bpm is not None:
        bpm = np.asarray(bpm, bool)
        if trim_region is not None:
            bpm = bpm[_as_slice(trim_region)]
        mask |= bpm
    gap_ranges = []
    if chip_gaps:
        raw = np.asarray(image.data)
        off = 0
        if trim_region is not None:
            raw = raw[_as_slice(trim_region)]
            off = int(trim_region[2] if int(chip_gap_axis) == 1 else trim_region[0])
        gm, gap_ranges = gap_mask(data.shape, chip_gaps, axis=int(chip_gap_axis),
                                  pad=int(chip_gap_pad), offset=off, raw=raw,
                                  binning=binning_of(image.header, binning_keyword,
                                                     int(chip_gap_axis)))
        mask |= gm
    bad = ~np.isfinite(data)
    mask |= bad
    data = np.where(bad, 0.0, data)
    var = np.where(bad, np.inf, var)

    oriented = bool(orient) and str(orient).strip().lower() not in ("", "none")
    if oriented:                                   # bring into canonical layout
        data = apply_orientation(data, orient)
        var = apply_orientation(var, orient)
        mask = apply_orientation(mask, orient)

    out = Image2D(data=data, var=var, mask=mask, header=image.header.copy())
    units = "electron" if apply_gain else "adu"
    out.header["BUNIT"] = units
    out.header["FIBRVAR"] = (True, "variance map ORIGINATED here (Poisson+RN^2) by detproc")
    out.header["FIBRVMOD"] = (f"data/{g_frame:g}+{read_noise_e:.3f}^2",
                              "variance model: max(signal,0)/g + read_noise^2")
    if oriented:
        out.header["FIBRORNT"] = (str(orient), "detector reorientation applied by detproc")
    if gap_ranges:
        out.header["CHIPGAPS"] = (";".join(f"{a}-{b}" for a, b in gap_ranges)[:60],
                                  "chip-gap pixels masked (raw axis, trimmed)")
        out = out.log(f"chip gaps masked ({'auto' if isinstance(chip_gaps, str) else 'instrument'}"
                      f", pad {int(chip_gap_pad)}): "
                      + ", ".join(f"{a}-{b}" for a, b in gap_ranges))
    return out.log(f"detproc overscan={overscan_region is not None} "
                   f"bias={bias is not None} dark={dark is not None} "
                   f"gain={apply_gain} orient={orient if oriented else 'none'} "
                   f"-> VARIANCE ORIGINATED ({units}); "
                   f"var = max(signal,0)/g + read_noise^2 (g = {g_frame:g})")
