"""
fibra.core.flexure
------------------
Sky-line flexure check (Tier 3, stage 3.3).

After wavelength calibration, instrument flexure shows up as a small, common
shift of the *known* night-sky emission lines away from their catalog
wavelengths.  This measures that shift from the sky fibers and removes it as a
wavelength **zero-point** correction (no resampling, so the variance array is
unchanged -- only the wavelength labelling moves).
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from scipy.signal import find_peaks

from ..containers import RSS

# A few bright, isolated optical night-sky lines (Angstrom) as a default ruler.
DEFAULT_SKY_LINES = (5577.338, 5889.95, 6300.304, 6363.78, 6863.955, 7340.885,
                     7821.51, 8344.602, 8827.096)


def _nearest_peak_wavelength(wave, flux, line, search):
    """Centroid of the brightest peak within +/- search A of ``line``."""
    m = (wave >= line - search) & (wave <= line + search)
    if m.sum() < 3:
        return None
    w, f = wave[m], flux[m]
    f = f - np.median(f)
    if f.max() <= 0:
        return None
    k = int(np.argmax(f))
    lo, hi = max(0, k - 2), min(f.size, k + 3)
    ww, ff = w[lo:hi], np.clip(f[lo:hi], 0, None)
    if ff.sum() <= 0:
        return None
    return float(np.sum(ww * ff) / np.sum(ff))


def measure_flexure(rss: RSS, *, sky_lines: Sequence[float] = DEFAULT_SKY_LINES,
                    is_sky=None, max_shift: float = 5.0, search: float = 4.0):
    """Return (shift_A, n_lines_used). ``shift`` = median(observed - catalog)."""
    wave = rss.wave_axis()
    if wave is None:
        raise ValueError("measure_flexure needs a wavelength axis (run wavecal first).")
    rows = np.where(np.asarray(is_sky, bool))[0] if is_sky is not None \
        else np.arange(rss.n_fiber)
    sky = np.nanmedian(rss.flux[rows], axis=0)

    diffs = []
    for line in sky_lines:
        if line < wave.min() or line > wave.max():
            continue
        obs = _nearest_peak_wavelength(wave, sky, line, search)
        if obs is not None and abs(obs - line) <= max_shift:
            diffs.append(obs - line)
    if not diffs:
        return 0.0, 0
    return float(np.median(diffs)), len(diffs)


def apply_flexure(rss: RSS, shift: float) -> RSS:
    """Remove a wavelength zero-point shift (variance unchanged)."""
    wave = rss.wave_axis()
    new_wave = None if wave is None else wave - shift
    hdr = rss.header.copy()
    if "CRVAL1" in hdr:
        hdr["CRVAL1"] = float(hdr["CRVAL1"]) - shift
    out = RSS(flux=rss.flux, var=rss.var, mask=rss.mask, wavelength=new_wave,
              fibermap=rss.fibermap, header=hdr)
    return out.log(f"flexure zero-point shift removed: {shift:+.4f} A")


def correct_flexure(rss: RSS, *, sky_lines: Sequence[float] = DEFAULT_SKY_LINES,
                    is_sky=None, max_shift: float = 5.0, search: float = 4.0) -> RSS:
    """Measure and remove the sky-line flexure zero point in one call."""
    shift, n = measure_flexure(rss, sky_lines=sky_lines, is_sky=is_sky,
                               max_shift=max_shift, search=search)
    out = apply_flexure(rss, shift)
    out.header["FLEXSHFT"] = (shift, "sky-line flexure zero-point [A]")
    out.header["FLEXNLIN"] = (n, "sky lines used for flexure")
    return out
