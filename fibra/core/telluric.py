"""
fibra.core.telluric
-------------------
Telluric-absorption correction (Tier 3, stage 3.3).

A transmission spectrum is either supplied (a file) or **derived from the
standard star**: inside the telluric band windows, the observed standard is
divided by a smooth continuum fit (made from the band-free regions), giving the
fractional atmospheric transmission; outside the bands the transmission is 1.
Science flux is then divided by the interpolated transmission, with variance
scaled by ``1 / T^2``.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np
from numpy.polynomial import chebyshev
from scipy.interpolate import interp1d

from ..containers import RSS, Spectrum

# Default optical/near-IR telluric band windows (Angstrom).
DEFAULT_BANDS: Tuple[Tuple[float, float], ...] = (
    (6860.0, 6960.0),    # B band  (O2)
    (7160.0, 7340.0),    # H2O
    (7590.0, 7710.0),    # A band  (O2)
    (8100.0, 8400.0),    # H2O
    (8900.0, 9900.0),    # H2O
)


def _in_bands(wave, bands):
    m = np.zeros(wave.shape, bool)
    for lo, hi in bands:
        m |= (wave >= lo) & (wave <= hi)
    return m


def build_telluric_from_standard(std: Spectrum, *,
                                 bands: Sequence[Tuple[float, float]] = DEFAULT_BANDS,
                                 fit_order: int = 5,
                                 floor: float = 0.02,
                                 sky_ranges: Optional[Sequence[Tuple[float, float]]] = None
                                 ) -> Tuple[np.ndarray, np.ndarray]:
    """Derive (wave, transmission) from a standard-star spectrum.

    Continuum is fit (Chebyshev) on the band-free pixels; transmission = observed
    / continuum inside bands, clipped to ``[floor, 1]``; 1.0 elsewhere.

    ``sky_ranges`` (wavelength intervals, typically skysub's detected sky-line
    ranges from the SKYLINES header card): the standard's spectrum can carry
    sky-line RESIDUALS at exactly these wavelengths — negative residuals would
    masquerade as narrow absorption and, once divided into the science, paint
    the sky lines back in. Inside the bands each such range is BRIDGED by a
    linear interpolation between the flanking transmission, so genuine broad
    telluric structure survives while sky-residual spikes never enter.
    """
    wave = np.asarray(std.wavelength, float)
    flux = np.asarray(std.flux, float)
    good = np.isfinite(flux) & (flux > 0)
    band = _in_bands(wave, bands)
    contfit = good & ~band
    if contfit.sum() < fit_order + 2:
        raise ValueError("not enough band-free pixels to fit the standard continuum")
    xn = 2 * (wave - wave.min()) / (wave.max() - wave.min()) - 1
    coef = chebyshev.chebfit(xn[contfit], flux[contfit], fit_order)
    cont = chebyshev.chebval(xn, coef)

    trans = np.ones_like(flux)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(cont > 0, flux / cont, 1.0)
    trans[band] = np.clip(ratio[band], floor, 1.0)
    trans[~np.isfinite(trans)] = 1.0

    if sky_ranges:
        n = wave.size
        for lo, hi in sky_ranges:
            m = band & (wave >= float(lo)) & (wave <= float(hi))
            if not m.any():
                continue
            i0, i1 = int(np.argmax(m)), int(n - 1 - np.argmax(m[::-1]))
            a0, a1 = max(0, i0 - 4), min(n, i1 + 5)
            fl_idx = np.r_[np.arange(a0, i0), np.arange(i1 + 1, a1)]
            gap = np.arange(i0, i1 + 1)
            if fl_idx.size >= 5:
                # quadratic through the flanks: inside a deep telluric band the
                # true transmission curves, and a straight bridge leaves a
                # curvature-sized bump at exactly the sky-line wavelengths
                xl = wave[fl_idx] - wave[i0]
                cf = np.polyfit(xl, trans[fl_idx], 2)
                trans[gap] = np.polyval(cf, wave[gap] - wave[i0])
            else:
                left = trans[a0:i0]
                right = trans[i1 + 1:a1]
                lv = float(np.median(left)) if left.size else 1.0
                rv = float(np.median(right)) if right.size else 1.0
                trans[gap] = np.linspace(lv, rv, gap.size)
        trans = np.clip(trans, floor, 1.0)
    return wave, trans


def load_transmission(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Load a (wavelength, transmission) table from a text file."""
    w, t = np.loadtxt(path, unpack=True, usecols=(0, 1))
    return np.asarray(w, float), np.asarray(t, float)


def apply_telluric(rss: RSS, trans_wave: np.ndarray, trans: np.ndarray,
                   *, floor: float = 0.02) -> RSS:
    """Divide an RSS by the (interpolated) telluric transmission; var /= T^2."""
    wave = rss.wave_axis()
    if wave is None:
        raise ValueError("apply_telluric needs a wavelength axis.")
    T = interp1d(trans_wave, trans, bounds_error=False, fill_value=1.0)(wave)
    T = np.clip(T, floor, 1.0)
    flux = rss.flux / T[None, :]
    var = None if rss.var is None else rss.var / (T[None, :] ** 2)
    out = RSS(flux=flux, var=var, mask=rss.mask, wavelength=wave,
              fibermap=rss.fibermap, header=rss.header.copy())
    out.header["TELLCORR"] = (True, "telluric absorption corrected")
    return out.log("telluric correction applied")


def correct_telluric(rss: RSS, *, source: str = "standard",
                     std: Optional[Spectrum] = None, transmission_path: str = "",
                     bands: Sequence[Tuple[float, float]] = DEFAULT_BANDS,
                     fit_order: int = 5, floor: float = 0.02,
                     sky_bridge: bool = True) -> RSS:
    """High-level: build/load the transmission and apply it.

    ``source='standard'`` derives it from ``std``; ``source='file'`` reads
    ``transmission_path``; ``source='none'`` is a no-op.
    """
    if source == "none":
        return rss.log("telluric skipped (source=none)")
    if source == "file":
        if not transmission_path:
            raise ValueError("telluric source='file' needs transmission_path")
        tw, tt = load_transmission(transmission_path)
    elif source == "standard":
        if std is None:
            raise ValueError("telluric source='standard' needs a standard Spectrum")
        sky_ranges = None
        if sky_bridge:
            card = str(std.header.get("SKYLINES", "") or "")
            if card.strip():
                try:
                    from .skysub import parse_wave_mask
                    sky_ranges = parse_wave_mask(card)
                except Exception:
                    sky_ranges = None
        tw, tt = build_telluric_from_standard(std, bands=bands, fit_order=fit_order,
                                              floor=floor, sky_ranges=sky_ranges)
        if sky_ranges:
            rss = rss.log(f"telluric: {len(sky_ranges)} sky-line range(s) bridged "
                          f"out of the transmission")
    else:
        raise ValueError(f"unknown telluric source {source!r} (standard|file|none)")
    return apply_telluric(rss, tw, tt, floor=floor)
