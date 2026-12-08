"""
fibra.core.fluxcal
---------------------
Absolute flux calibration, ported from ``flux_calib.py``.  Counts are converted
to F_nu, corrected for atmospheric extinction, compared with a catalog standard
to build a sensitivity curve (fit in log-F_nu space for stability), applied to
the science RSS, and converted back to F_lambda.  Variance scales by the square
of the (deterministic) multiplicative calibration.
"""

from __future__ import annotations
import os

from typing import Optional

import numpy as np
from numpy.polynomial import legendre, chebyshev
from scipy.interpolate import LSQUnivariateSpline, interp1d

from ..containers import RSS, Spectrum

PLANCK_H = 6.62607015e-27       # erg s
C_ANG = 2.99792458e18           # Angstrom / s


def telescope_area_cm2(diameter_m: float) -> float:
    return np.pi * (diameter_m * 100.0 / 2.0) ** 2


def load_extinction(path, wave):
    if not path:
        return np.zeros_like(wave)
    ew, em = np.loadtxt(path, unpack=True, comments="#")
    return interp1d(ew, em, bounds_error=False, fill_value=(em[0], em[-1]))(wave)


def sensfunc_fit(x, y, function="spline3", order=6, low_reject=2.5, high_reject=2.5,
                 niter=5, user_mask=None):
    """Iterative sigma-clipped envelope fit (legendre/chebyshev/spline3).

    Matches the Tier-0 ``iraf_sensfunc_fit``: returns ``(envelope, rejected_mask)``
    where ``rejected_mask`` is True for points excluded by the clipping (or by the
    caller's ``user_mask``). ``user_mask`` (True == keep) lets the GUI toggle
    individual points on/off.
    """
    x = np.asarray(x, float); y = np.asarray(y, float)
    xmin, xmax = x.min(), x.max()
    xn = 2.0 * (x - xmin) / (xmax - xmin) - 1.0
    knots = np.linspace(xmin, xmax, order + 1)[1:-1] if function == "spline3" else None
    valid = np.ones(len(x), bool) if user_mask is None else np.asarray(user_mask, bool).copy()
    env = np.zeros_like(y)
    for _ in range(niter):
        if valid.sum() < order:
            break
        if function == "legendre":
            env = legendre.legval(xn, legendre.legfit(xn[valid], y[valid], order - 1))
        elif function == "chebyshev":
            env = chebyshev.chebval(xn, chebyshev.chebfit(xn[valid], y[valid], order - 1))
        elif function == "spline3":
            env = LSQUnivariateSpline(x[valid], y[valid], t=knots, k=3)(x)
        else:
            raise ValueError(f"unknown function '{function}'")
        resid = y - env
        rms = np.std(resid[valid])
        if user_mask is not None:
            new = np.asarray(user_mask, bool) & (resid >= -low_reject * rms) & (resid <= high_reject * rms)
        else:
            new = (resid >= -low_reject * rms) & (resid <= high_reject * rms)
        if np.array_equal(new, valid):
            break
        valid = new
    return env, ~valid


def _resolve_input(path, what):
    """Return an existing path for ``what``, tolerating stray whitespace,
    quotes and non-breaking spaces (the classic 'file is present but not
    found'). If genuinely missing, raise with the path's repr (which exposes
    invisible characters) and the closest names in the target directory."""
    import difflib
    raw = str(path)
    cleaned = raw.strip().strip("'\"").replace("\u00a0", " ").strip()
    for cand in (cleaned, os.path.expanduser(os.path.expandvars(cleaned))):
        if cand and os.path.exists(cand):
            if cand != raw:
                print(f"[fluxcal] {what} path cleaned: {raw!r} -> {cand!r}")
            return cand
    parent = os.path.dirname(os.path.expanduser(cleaned)) or "."
    if os.path.isdir(parent):
        names = os.listdir(parent)
        close = difflib.get_close_matches(os.path.basename(cleaned), names,
                                          n=3, cutoff=0.55)
        hint = (f" — closest names in {parent!r}: {', '.join(close)}"
                if close else f" — no similar name in {parent!r}")
    else:
        hint = f" — directory {parent!r} does not exist"
    raise FileNotFoundError(f"{what} not found: {raw!r}{hint}")


def raw_sens_points(std: Spectrum, *, catalog: str, extinction: str = "",
                    telescope_diameter_m: float = 2.0, band_width: float = 30.0,
                    catalog_scale: float = 1e-17, catalog_units: str = "flux",
                    sample_step: float = 0.0, sample_exclude: str = ""):
    """Raw per-band log-sensitivity points (log10[catalog F_nu / observed F_nu])
    BEFORE any curve fit. Shared by build_sensitivity and the interactive sensfunc
    tuner so both operate on identical points. Returns (cat_wave, log_sens,
    full_wave, info)."""
    wave = std.wavelength
    if wave is None:
        raise ValueError("standard spectrum needs a wavelength axis")
    cdelt = float(np.median(np.diff(wave)))
    area = telescope_area_cm2(telescope_diameter_m)
    exptime = float(std.header.get("EXPTIME", std.header.get("EXPOSURE", 1.0)))
    airmass = float(std.header.get("AIRMASS", std.header.get("SECZ", 1.0)))
    if "EXPTIME" not in std.header and "EXPOSURE" not in std.header:
        print("[fluxcal] WARNING: no EXPTIME in the STANDARD's header — assuming "
              "1.0 s. The absolute flux scale will be wrong by the true "
              "std/science exposure-time ratio. Re-run the standard's chain "
              "(headers now inherit EXPTIME from the raw primary HDU) or set "
              "the card by hand before fluxcal.")
    if "AIRMASS" not in std.header and "SECZ" not in std.header:
        print("[fluxcal] WARNING: no AIRMASS in the STANDARD's header — "
              "extinction correction disabled for the standard (airmass=1).")

    if (extinction or "").strip():
        extinction = _resolve_input(extinction, "fluxcal.extinction")
    ext = load_extinction(extinction, wave)
    f_nu_raw = (std.flux * PLANCK_H * wave) / (area * exptime * abs(cdelt))
    f_nu_corr = f_nu_raw * 10.0 ** (0.4 * ext * airmass)

    catalog = _resolve_input(catalog, "fluxcal.catalog")
    cat_w, cat_v = np.loadtxt(catalog, unpack=True, usecols=(0, 1))
    # catalog column 2 -> erg/cm2/s/A. IRAF onedstds/calspec-style tables are
    # in 1e-17; ESO spectrophotometric f*.dat files are in 1e-16. A wrong scale
    # is INVISIBLE in the fit (the sensitivity absorbs any constant) and shows
    # up only as the science being uniformly wrong by the same factor.
    units = str(catalog_units).strip().lower()
    if units in ("abmag", "ab", "mag", "magnitude", "magnitudes"):
        # IRAF onedstds and ESO m*.dat tables tabulate AB magnitudes
        cat_fnu = 10.0 ** (-0.4 * (cat_v + 48.60))
        cat_flam = cat_fnu * C_ANG / cat_w ** 2
        print(f"[fluxcal] catalog column 2 read as AB magnitudes")
    elif units == "flux":
        catalog_scale = float(catalog_scale)
        print(f"[fluxcal] catalog scale = {catalog_scale:g} "
              f"(column 2 x scale -> erg/cm2/s/A)")
        cv = np.asarray(cat_v, float)
        if 5.0 <= np.nanmedian(cv) <= 25.0 and np.nanmax(cv) - np.nanmin(cv) < 6.0:
            print(f"[fluxcal] WARNING: catalog column 2 looks like MAGNITUDES "
                  f"(median {np.nanmedian(cv):.2f}, range {np.nanmin(cv):.2f}-"
                  f"{np.nanmax(cv):.2f}), not fluxes. IRAF onedstds and ESO "
                  f"m*.dat tables store AB magnitudes; reading them as F_lambda "
                  f"gives a wrong sensitivity SHAPE, not just a wrong scale. "
                  f"Set fluxcal.catalog_units: abmag, or use the f*.dat flux table.")
        cat_flam = cat_v * catalog_scale
        cat_fnu = cat_flam * cat_w ** 2 / C_ANG
    else:
        raise ValueError(f"fluxcal.catalog_units must be flux or abmag, got {catalog_units!r}")

    inr = (cat_w >= wave.min()) & (cat_w <= wave.max())
    cat_step = float(np.median(np.diff(np.sort(cat_w[inr])))) if inr.sum() > 1 else np.nan
    print(f"[fluxcal] catalog: {int(inr.sum())} tabulated points inside the standard's "
          f"{wave.min():.0f}-{wave.max():.0f} A (spacing ~{cat_step:.1f} A)")

    step = float(sample_step or 0.0)
    if step > 0:
        # sample on our own grid: the catalog is interpolated (in log F_nu) between
        # its tabulated points. That is only as good as the star's spectrum is
        # smooth between them, so absorption lines must be excluded.
        lo = max(float(np.nanmin(cat_w)), float(wave.min()) + band_width / 2)
        hi = min(float(np.nanmax(cat_w)), float(wave.max()) - band_width / 2)
        grid = np.arange(lo, hi + 0.5 * step, step)
        order = np.argsort(cat_w)
        pos = cat_fnu[order] > 0
        lfnu = np.interp(grid, cat_w[order][pos], np.log10(cat_fnu[order][pos]))
        g_fnu = 10.0 ** lfnu
        g_flam = g_fnu * C_ANG / grid ** 2
        if np.isfinite(cat_step) and step < cat_step:
            print(f"[fluxcal] sampling every {step:g} A from a catalog tabulated every "
                  f"~{cat_step:.1f} A: values between tabulated points are "
                  f"INTERPOLATED, valid only where the star's spectrum is smooth -- "
                  f"exclude its absorption lines with fluxcal.sample_exclude")
        if band_width > step:
            print(f"[fluxcal] note: band_width {band_width:g} A exceeds sample_step "
                  f"{step:g} A, so neighbouring samples share pixels and are not "
                  f"independent; keep band_width <= sample_step")
        samples = zip(grid, g_fnu, g_flam)
    else:
        samples = zip(cat_w, cat_fnu, cat_flam)

    excl = []
    if str(sample_exclude or "").strip():
        from .skysub import parse_wave_mask
        excl = parse_wave_mask(str(sample_exclude))

    sw, ls = [], []
    s_obs, s_cfnu, s_cflam = [], [], []          # per-band sampled values (Tier-0 panels)
    n_excl = 0
    n_masked = 0
    smask = None if getattr(std, "mask", None) is None else np.asarray(std.mask, bool)
    for cw, cfnu, cflam in samples:
        if excl and any(not (cw + band_width / 2 < a or cw - band_width / 2 > b)
                        for a, b in excl):
            n_excl += 1
            continue
        m = (wave >= cw - band_width / 2) & (wave <= cw + band_width / 2)
        if smask is not None and m.any():
            if (m & ~smask).sum() < 0.5 * m.sum():     # mostly masked (chip gap): no point
                n_masked += 1
                continue
            m &= ~smask
        if np.any(m):
            mo = np.nanmedian(f_nu_corr[m])
            if mo > 0:
                sw.append(cw); ls.append(np.log10(cfnu / mo))
                s_obs.append(mo); s_cfnu.append(cfnu); s_cflam.append(cflam)
    print(f"[fluxcal] {len(sw)} sensitivity points"
          + (f" ({n_excl} excluded by sample_exclude)" if n_excl else "")
          + (f" ({n_masked} in masked wavelengths, e.g. chip gaps)" if n_masked else ""))
    return (np.array(sw), np.array(ls), wave,
            {"airmass": airmass, "exptime": exptime, "area": area,
             "extinction": ext, "cdelt": cdelt,
             # Tier-0 diagnostic arrays: observed F_nu and the catalog spectrum,
             # so the interactive window can show the catalog values
             "f_nu_raw": f_nu_raw, "f_nu_corr": f_nu_corr,
             "cat_wave": cat_w, "cat_fnu": cat_fnu, "cat_flam": cat_flam,
             "sampled_obs": np.array(s_obs), "sampled_cat_fnu": np.array(s_cfnu),
             "sampled_cat_flam": np.array(s_cflam)})


def build_sensitivity(std: Spectrum, *, catalog: str, extinction: str = "",
                      telescope_diameter_m: float = 2.0, function: str = "spline3",
                      order: int = 6, low_reject: float = 2.5, high_reject: float = 2.5,
                      niter: int = 5, band_width: float = 30.0,
                      catalog_scale: float = 1e-17, catalog_units: str = "flux",
                      sample_step: float = 0.0, sample_exclude: str = ""):
    """Return (sens_curve over std.wavelength, info dict)."""
    sw, ls, wave, info = raw_sens_points(
        std, catalog=catalog, extinction=extinction,
        telescope_diameter_m=telescope_diameter_m, band_width=band_width,
        catalog_scale=catalog_scale, catalog_units=catalog_units,
        sample_step=sample_step, sample_exclude=sample_exclude)
    if sw.size < max(4, order):
        raise RuntimeError("too few standard points to fit a sensitivity function")

    env, _rej = sensfunc_fit(sw, ls, function=function, order=order, low_reject=low_reject,
                             high_reject=high_reject, niter=niter)
    # interpolate log-sens onto the full wavelength axis, then 10**
    log_sens_full = interp1d(sw, env, bounds_error=False,
                             fill_value=(env[0], env[-1]))(wave)
    sens = 10.0 ** log_sens_full
    return sens, {"airmass": info["airmass"], "exptime": info["exptime"], "area": info["area"],
                  "extinction": info["extinction"], "cdelt": info["cdelt"], "wave": wave}


def apply_flux_calibration(science: RSS, sens: np.ndarray, *, sens_wave=None,
                           extinction: str = "", telescope_area: float,
                           science_diameter_m: Optional[float] = None) -> RSS:
    """Apply the sensitivity curve + extinction to a science RSS -> F_lambda.

    The sensitivity is defined on the *standard star's* wavelength grid (passed as
    ``sens_wave``), which need not match the science grid -- e.g. a standard taken
    on a different night, with a different dispersion or pixel count. It is
    therefore resampled onto the science wavelengths before being applied (this is
    what makes a cross-night standard work; applying by pixel index would mismatch
    the arrays). Extinction is purely a function of wavelength, so it is evaluated
    directly on the science grid from ``extinction`` rather than reused from the
    standard's grid.
    """
    wave = science.wave_axis()
    if wave is None:
        raise ValueError("science RSS needs a wavelength axis (run wavecal first)")
    cdelt = float(np.median(np.diff(wave)))
    exptime = float(science.header.get("EXPTIME", science.header.get("EXPOSURE", 1.0)))
    airmass = float(science.header.get("AIRMASS", science.header.get("SECZ", 1.0)))
    if "EXPTIME" not in science.header and "EXPOSURE" not in science.header:
        print("[fluxcal] WARNING: no EXPTIME in the SCIENCE header — assuming "
              "1.0 s; the absolute flux scale will be wrong.")
    if "AIRMASS" not in science.header and "SECZ" not in science.header:
        print("[fluxcal] WARNING: no AIRMASS in the SCIENCE header — "
              "extinction correction disabled (airmass=1).")
    area = telescope_area

    sens = np.asarray(sens, float)
    resampled = False
    if sens_wave is not None:
        sens_wave = np.asarray(sens_wave, float)
        if sens.shape != wave.shape or not np.array_equal(sens_wave, wave):
            sens = interp1d(sens_wave, sens, bounds_error=False,
                            fill_value=(float(sens[0]), float(sens[-1])))(wave)
            resampled = True
    elif sens.shape != wave.shape:
        raise ValueError(
            f"sensitivity length {sens.shape} != science wavelength length {wave.shape}; "
            "pass sens_wave so it can be resampled onto the science grid")
    if (extinction or "").strip():
        extinction = _resolve_input(extinction, "fluxcal.extinction")
    ext = load_extinction(extinction, wave)

    fnu_raw = (science.flux * PLANCK_H * wave[None, :]) / (area * exptime * abs(cdelt))
    fnu_corr = fnu_raw * (10.0 ** (0.4 * ext * airmass))[None, :]
    fnu_cal = fnu_corr * sens[None, :]
    flam = fnu_cal * (C_ANG / wave[None, :] ** 2)

    # multiplicative factor for variance propagation
    factor = (PLANCK_H * wave / (area * exptime * abs(cdelt))) \
        * (10.0 ** (0.4 * ext * airmass)) * sens * (C_ANG / wave ** 2)
    var = None if science.var is None else science.var * (factor[None, :] ** 2)

    hdr = science.header.copy()
    hdr["BUNIT"] = "erg/cm2/s/A"
    out = RSS(flux=flam, var=var, mask=science.mask, wavelength=wave,
              fibermap=science.fibermap, header=hdr)
    note = "fluxcal applied (airmass={:.3f}{})".format(
        airmass, ", sens resampled to science grid" if resampled else "")
    return out.log(note)
