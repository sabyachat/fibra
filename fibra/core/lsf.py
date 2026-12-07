"""Line-spread-function measurement from a wavelength-calibrated arc.

The instrumental resolution varies with slit position and with wavelength, so a
cube spaxel built from several fibers has an effective LSF that only the arc,
pushed through the SAME combine and drizzle as the science, can report honestly.

The route implemented here is deliberately the direct one: build an arc CUBE
(combine the wavelength-calibrated arc exposures exactly like the science, then
drizzle), fit the arc lines in every spaxel, and interpolate sigma(lambda)
across the grid. Measuring on the cube rather than on the fibers captures the
blending the drizzle itself introduces -- a spaxel fed by fibers of differing
resolution genuinely has a wider LSF than any of them, and a fiber-space model
would miss that.

Arc lines are intrinsically narrow, so the fitted Gaussian sigma IS the LSF
(post-pixelisation: the detector binning is included, which is what you want for
fitting observed line widths).
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from ..containers import Cube

FWHM_PER_SIGMA = 2.354820045030949


def _fit_line(wave, flux, centre, half_width):
    """Gaussian + linear continuum around ``centre``; returns (sigma, snr) or None."""
    m = np.abs(wave - centre) <= half_width
    if m.sum() < 7:
        return None
    x, y = wave[m], flux[m]
    if not np.all(np.isfinite(y)):
        return None
    k = max(2, int(0.2 * x.size))
    a, b = np.polyfit(np.r_[x[:k], x[-k:]], np.r_[y[:k], y[-k:]], 1)
    resid = y - (a * x + b)
    peak = float(np.nanmax(resid))
    noise = float(1.4826 * np.median(np.abs(np.r_[resid[:k], resid[-k:]])))
    if peak <= 0:
        return None
    snr = peak / noise if noise > 0 else np.inf
    w = np.clip(resid, 0, None)
    tot = float(w.sum())
    if tot <= 0:
        return None
    # second moment first: robust, and a good start for the fit
    c0 = float((x * w).sum() / tot)
    s0 = float(np.sqrt(max(((x - c0) ** 2 * w).sum() / tot, 1e-6)))
    try:
        from scipy.optimize import curve_fit

        def g(xv, A, c, s, aa, bb):
            return A * np.exp(-0.5 * ((xv - c) / s) ** 2) + aa * xv + bb

        p, _ = curve_fit(g, x, y, p0=[peak, c0, s0, a, b], maxfev=4000)
        sig = abs(float(p[2]))
        if not np.isfinite(sig) or sig <= 0 or sig > half_width:
            return None
        return sig, snr
    except Exception:
        return (s0, snr) if 0 < s0 <= half_width else None


def find_arc_lines(wave, spectrum, *, min_snr: float = 8.0, min_sep: float = 6.0,
                   max_lines: int = 40) -> np.ndarray:
    """Locate usable arc lines in a reference spectrum (wavelengths)."""
    y = np.asarray(spectrum, float)
    w = np.asarray(wave, float)
    good = np.isfinite(y)
    if good.sum() < 20:
        return np.zeros(0)
    med = float(np.nanmedian(y[good]))
    mad = float(1.4826 * np.nanmedian(np.abs(y[good] - med))) or 1.0
    thresh = med + min_snr * mad
    cand = np.where((y[1:-1] > thresh) & (y[1:-1] >= y[:-2]) & (y[1:-1] >= y[2:]))[0] + 1
    if cand.size == 0:
        return np.zeros(0)
    order = cand[np.argsort(y[cand])[::-1]]
    picked = []
    for i in order:
        if all(abs(w[i] - w[j]) >= min_sep for j in picked):
            picked.append(i)
        if len(picked) >= max_lines:
            break
    return np.sort(w[np.array(picked, int)])


def measure_lsf_cube(cube: Cube, *, lines: Optional[Sequence[float]] = None,
                     half_width: float = 8.0, min_snr: float = 8.0,
                     poly_order: int = 2, min_lines: int = 3,
                     progress: bool = False) -> np.ndarray:
    """Measure the LSF sigma (Angstrom) in every spaxel of an ARC cube.

    Returns an array shaped like ``cube.flux`` (n_wave, ny, nx). Spaxels with too
    few usable lines are NaN; the wavelength dependence is a low-order polynomial
    through the per-line sigmas, so the result is defined on the whole grid
    rather than only at the lines.
    """
    flux = np.asarray(cube.flux, float)
    wave = np.asarray(cube.wavelength, float)
    if wave is None or wave.size != flux.shape[0]:
        raise ValueError("measure_lsf_cube needs a cube with a matching wavelength axis")
    nw, ny, nx = flux.shape

    ref = np.nanmedian(flux.reshape(nw, -1), axis=1)
    if lines is None:
        lines = find_arc_lines(wave, ref, min_snr=min_snr)
    lines = np.asarray(lines, float)
    lines = lines[(lines > wave.min() + half_width) & (lines < wave.max() - half_width)]
    if lines.size < min_lines:
        raise ValueError(f"only {lines.size} usable arc lines found in the cube "
                         f"(need {min_lines}); pass lines=... explicitly or lower "
                         f"min_snr")

    out = np.full((nw, ny, nx), np.nan)
    order = int(max(0, min(poly_order, lines.size - 1)))
    nfit = 0
    for iy in range(ny):
        for ix in range(nx):
            spec = flux[:, iy, ix]
            if not np.isfinite(spec).any():
                continue
            sig, lam = [], []
            for lc in lines:
                r = _fit_line(wave, spec, lc, half_width)
                if r is not None and r[1] >= min_snr:
                    sig.append(r[0]); lam.append(lc)
            if len(sig) < min_lines:
                continue
            sig = np.asarray(sig); lam = np.asarray(lam)
            k = int(max(0, min(order, len(sig) - 1)))
            try:
                cf = np.polyfit(lam, sig, k)
                curve = np.polyval(cf, wave)
            except Exception:
                curve = np.full(nw, float(np.median(sig)))
            # never extrapolate outside the measured span into nonsense
            lo, hi = float(np.min(sig)) * 0.5, float(np.max(sig)) * 2.0
            out[:, iy, ix] = np.clip(curve, lo, hi)
            nfit += 1
        if progress and ny > 1:
            print(f"\r[lsf] row {iy + 1}/{ny}", end="", flush=True)
    if progress:
        print()
    if nfit == 0:
        raise ValueError("no spaxel had enough usable arc lines to measure an LSF")
    print(f"[lsf] measured in {nfit}/{ny * nx} spaxels from {lines.size} arc lines "
          f"(median sigma {np.nanmedian(out):.3f} A = FWHM "
          f"{FWHM_PER_SIGMA * np.nanmedian(out):.3f} A)")
    return out
