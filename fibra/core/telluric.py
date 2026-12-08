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

Airmass scaling. The standard and the science are rarely observed at the same
airmass. The optical depth of an unsaturated band scales linearly with
airmass; the cores of saturated lines grow more slowly, so the band's
equivalent depth scales with a power of the airmass below 1. The
transmission at the science airmass is

    T_sci = T_std ** ((X_sci / X_std) ** beta)

with ``beta`` per band (O2 and H2O). Water vapour also changes in time and
direction independently of airmass: an optional scale ``s`` on the water
exponent, T_std ** (s (X_sci / X_std) ** beta), is fitted on the science
itself (the value that leaves the median science spectrum smoothest across
each water band). The exponents are recorded in the header.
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


# O2 bands; every other band window is taken as H2O
O2_BANDS: Tuple[Tuple[float, float], ...] = (
    (6270.0, 6330.0),    # gamma band (O2)
    (6860.0, 6960.0),    # B band
    (7590.0, 7710.0),    # A band
    (12600.0, 12700.0),  # O2 1.27 um
)


def band_species(bands) -> list:
    """'O2' for a window overlapping a known O2 band by more than half its
    width, else 'H2O'."""
    out = []
    for lo, hi in bands:
        sp = "H2O"
        for a, b in O2_BANDS:
            ov = min(hi, b) - max(lo, a)
            if ov > 0.5 * min(hi - lo, b - a):
                sp = "O2"
        out.append(sp)
    return out


def scale_transmission(wave, trans, *, x_sci, x_std, bands=DEFAULT_BANDS, beta_o2=0.55,
                       beta_h2o=0.60, water_scale=1.0, floor=0.02):
    """Transmission at the science airmass from the standard's:
    T ** ((x_sci / x_std) ** beta) in each band (beta per species), times
    ``water_scale`` in the H2O bands' exponent. Returns (trans, exponents)
    with ``exponents`` a dict species -> exponent."""
    wave = np.asarray(wave, float); T = np.clip(np.asarray(trans, float), floor, 1.0)
    r = float(x_sci) / float(x_std)
    ex = {"O2": r ** float(beta_o2), "H2O": float(water_scale) * r ** float(beta_h2o)}
    out = T.copy()
    for (lo, hi), sp in zip(bands, band_species(bands)):
        m = (wave >= lo) & (wave <= hi)
        out[m] = T[m] ** ex[sp]
    return np.clip(out, floor ** max(ex.values()), 1.0), ex


def fit_water_scale(rss: RSS, trans_wave, trans, *, x_sci, x_std, bands=DEFAULT_BANDS,
                    beta_o2=0.55, beta_h2o=0.60, floor=0.02, grid=None):
    """Scale of the H2O exponent that leaves the median science spectrum
    smoothest across the water bands: for each trial scale the science is
    corrected and, in every H2O band, compared with a straight line through
    the band's edges; the summed squared residual is minimised (parabola
    through the best grid points). Returns (scale, curve)."""
    wave = rss.wave_axis()
    flux = np.asarray(rss.flux, float)
    if rss.mask is not None:
        flux = np.where(rss.mask, np.nan, flux)
    with np.errstate(all="ignore"):
        spec = np.nanmedian(flux, axis=0)
    Tw = interp1d(trans_wave, trans, bounds_error=False, fill_value=1.0)(wave)
    grid = np.linspace(0.4, 2.0, 33) if grid is None else np.asarray(grid, float)
    sp = band_species(bands)
    wb = [(lo, hi) for (lo, hi), s_ in zip(bands, sp) if s_ == "H2O"]
    if not wb:
        return 1.0, None
    chi = np.zeros(grid.size)
    for ig, sc in enumerate(grid):
        T, _ = scale_transmission(wave, Tw, x_sci=x_sci, x_std=x_std, bands=bands,
                                  beta_o2=beta_o2, beta_h2o=beta_h2o, water_scale=sc, floor=floor)
        c = spec / T
        for lo, hi in wb:
            m = (wave >= lo) & (wave <= hi) & np.isfinite(c)
            if m.sum() < 5:
                continue
            w = (hi - lo)
            el = (wave >= lo - 0.15 * w) & (wave < lo) & np.isfinite(c)
            er = (wave > hi) & (wave <= hi + 0.15 * w) & np.isfinite(c)
            if el.sum() < 2 or er.sum() < 2:
                continue
            xe = np.r_[wave[el], wave[er]]; ye = np.r_[c[el], c[er]]
            line = np.polyval(np.polyfit(xe, ye, 1), wave[m])
            chi[ig] += float(np.nansum(((c[m] - line) / np.nanmedian(np.abs(line))) ** 2))
    if not np.any(chi > 0):
        return 1.0, None
    k = int(np.argmin(chi))
    best = grid[k]
    if 0 < k < grid.size - 1:
        c0, c1, c2 = chi[k - 1], chi[k], chi[k + 1]
        den = c0 - 2 * c1 + c2
        if den > 0:
            best = grid[k] + 0.5 * (c0 - c2) / den * (grid[1] - grid[0])
    return float(best), np.c_[grid, chi]


def airmass_of(header, keyword="AIRMASS"):
    """Airmass from a header (``keyword``, else AIRMASS, else SECZ), or None."""
    for k in (keyword, "AIRMASS", "SECZ"):
        try:
            if k and k in header:
                v = float(header[k])
                if np.isfinite(v) and v >= 1.0:
                    return v
        except (TypeError, ValueError):
            continue
    return None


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
    smask = None if getattr(std, "mask", None) is None else np.asarray(std.mask, bool)
    if smask is not None:              # masked channels (chip gaps) stay out of the continuum fit
        good &= ~smask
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
    if smask is not None and (smask & band).any():   # bridge masked channels inside the bands
        okb = ~smask
        trans[smask & band] = np.interp(wave[smask & band], wave[okb], trans[okb])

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
                     sky_bridge: bool = True, airmass_scaling: bool = True,
                     beta_o2: float = 0.55, beta_h2o: float = 0.60,
                     fit_water: bool = False, airmass_keyword: str = "AIRMASS",
                     file_airmass: float = 0.0) -> RSS:
    """High-level: build/load the transmission and apply it.

    ``source='standard'`` derives it from ``std``; ``source='file'`` reads
    ``transmission_path``; ``source='none'`` is a no-op. With
    ``airmass_scaling`` the transmission is scaled from the standard's airmass
    (or ``file_airmass`` for a file; 0 = no scaling) to the science's
    (:func:`scale_transmission`); ``fit_water`` also fits the scale of the
    water exponent on the science (:func:`fit_water_scale`).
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
    x_ref = (airmass_of(std.header, airmass_keyword) if source == "standard" and std is not None
             else (float(file_airmass) if file_airmass and file_airmass >= 1 else None))
    x_sci = airmass_of(rss.header, airmass_keyword)
    ex = {"O2": 1.0, "H2O": 1.0}; ws = 1.0
    if airmass_scaling and x_ref and x_sci:
        if fit_water:
            ws, _ = fit_water_scale(rss, tw, tt, x_sci=x_sci, x_std=x_ref, bands=bands,
                                    beta_o2=beta_o2, beta_h2o=beta_h2o, floor=floor)
        tt, ex = scale_transmission(tw, tt, x_sci=x_sci, x_std=x_ref, bands=bands,
                                    beta_o2=beta_o2, beta_h2o=beta_h2o, water_scale=ws, floor=floor)
        note = (f"telluric airmass scaling: X_sci {x_sci:.3f} / X_ref {x_ref:.3f}, "
                f"exponent O2 {ex['O2']:.4f} (beta {beta_o2:g}), H2O {ex['H2O']:.4f} "
                f"(beta {beta_h2o:g}{', fitted water scale %.3f' % ws if fit_water else ''})")
        print(f"[telluric] {note}")
        rss = rss.log(note)
    elif airmass_scaling:
        miss = "science" if not x_sci else ("standard" if source == "standard" else "file (telluric.file_airmass)")
        print(f"[telluric] airmass scaling not applied: no airmass for the {miss}")
    out = apply_telluric(rss, tw, tt, floor=floor ** max(ex.values()))
    try:
        h = out.header
        h["TELASCL"] = (bool(airmass_scaling and x_ref and x_sci), "telluric scaled to science airmass")
        if x_sci:
            h["TELXSCI"] = (round(x_sci, 4), "telluric: science airmass")
        if x_ref:
            h["TELXREF"] = (round(x_ref, 4), "telluric: airmass of the transmission")
        h["TELEXO2"] = (round(ex["O2"], 5), "telluric exponent, O2 bands")
        h["TELEXH2O"] = (round(ex["H2O"], 5), "telluric exponent, H2O bands")
        h["TELBO2"] = (float(beta_o2), "telluric airmass power, O2")
        h["TELBH2O"] = (float(beta_h2o), "telluric airmass power, H2O")
        if fit_water:
            h["TELWSCL"] = (round(ws, 4), "telluric fitted water scale")
    except Exception:
        pass
    return out
