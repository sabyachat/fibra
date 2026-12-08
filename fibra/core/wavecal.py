"""
fibra.core.wavecal
---------------------
Wavelength calibration, ported from ``wavecal.py`` into pure functions plus a
high-level :func:`calibrate` that operates on RSS containers.

Pipeline: detect arc lines on a reference fiber -> ``autoidentify`` (pattern /
spacing vote for the zero point, then iterative refit) -> ``reidentify`` across
all fibers by neighbour-seeded cross-correlation -> ``dispcor`` rectify onto a
common grid (flux-conserving rebin or kernel resample).  Variance is rebinned
with the same operator as the flux so the RSS error model survives rectification.

The RASCAL/Hough alternative seeders from the original are intentionally omitted
here; ``autoidentify`` (the spacing-vote path) is the default and is ported in
full.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from numpy.polynomial import legendre as L, chebyshev as Cheb, polynomial as Poly
from scipy.signal import find_peaks, correlate
from scipy.optimize import curve_fit
from scipy.interpolate import splrep, splev

from ..containers import RSS

_SERIES = {"legendre": L.Legendre, "chebyshev": Cheb.Chebyshev, "poly": Poly.Polynomial}


# ===========================================================================
# Dispersion solution
# ===========================================================================
class DispSolution:
    """w(pixel) with iterative sigma-clip fitting (IRAF function/order analogue)."""

    def __init__(self, kind, order, npix, domain=None, coef=None, tck=None,
                 rms=np.nan, nused=0):
        self.kind = kind
        self.order = int(order)
        self.npix = int(npix)
        self.domain = list(domain) if domain is not None else [0.0, npix - 1.0]
        self.coef = None if coef is None else list(coef)
        self.tck = None if tck is None else (list(tck[0]), list(tck[1]), int(tck[2]))
        self.rms = float(rms)
        self.nused = int(nused)

    @classmethod
    def fit(cls, pix, wave, kind="legendre", order=3, npix=None,
            niterate=3, low_reject=3.0, high_reject=3.0, domain=None):
        pix = np.asarray(pix, float)
        wave = np.asarray(wave, float)
        if pix.size == 0:
            raise ValueError("DispSolution.fit: no (pixel, wavelength) pairs to fit")
        if npix is None:
            npix = int(np.ceil(pix.max())) + 1
        if domain is None:
            domain = [0.0, npix - 1.0]
        order = max(0, min(int(order), pix.size - 1))
        if kind == "spline3" and pix.size < 4:
            kind = "legendre"
        mask = np.ones(pix.size, bool)
        coef = tck = None
        rms = np.nan
        for it in range(niterate + 1):
            p, w = pix[mask], wave[mask]
            if p.size < order + 1:
                break
            if kind in _SERIES:
                series = _SERIES[kind].fit(p, w, order, domain=domain)
                model = series(pix)
                coef = list(series.coef)
            elif kind == "spline3":
                ninterior = max(0, order - 1)
                if ninterior > 0 and p.size > ninterior + 4:
                    t = np.linspace(p.min(), p.max(), ninterior + 2)[1:-1]
                    tck = splrep(p, w, k=3, t=t)
                else:
                    tck = splrep(p, w, k=3, s=0)
                model = splev(pix, tck)
            else:
                raise ValueError(f"unknown function kind '{kind}'")
            resid = wave - model
            rms = np.sqrt(np.mean(resid[mask] ** 2))
            if it < niterate and rms > 0:
                keep = mask & (resid > -low_reject * rms) & (resid < high_reject * rms)
                if keep.sum() == mask.sum() or keep.sum() < order + 1:
                    mask = keep
                    break
                mask = keep
        if coef is None and tck is None:    # degenerate: fall back to a line
            series = _SERIES["legendre"].fit(pix, wave, max(0, min(1, pix.size - 1)),
                                             domain=domain)
            coef, kind = list(series.coef), "legendre"
            rms = float(np.sqrt(np.mean((wave - series(pix)) ** 2)))
            order = len(coef) - 1
        return cls(kind, order, npix, domain=domain, coef=coef, tck=tck,
                   rms=float(rms), nused=int(mask.sum()))

    def __call__(self, pix):
        pix = np.asarray(pix, float)
        if self.kind in _SERIES:
            return _SERIES[self.kind](self.coef, domain=self.domain)(pix)
        return splev(pix, (np.array(self.tck[0]), np.array(self.tck[1]), self.tck[2]))

    def pixel_of(self, wave):
        grid = np.arange(0.0, self.npix)
        wv = self(grid)
        if wv[0] > wv[-1]:
            grid, wv = grid[::-1], wv[::-1]
        return np.interp(np.asarray(wave, float), wv, grid)

    def edges_wave(self, npix=None):
        n = self.npix if npix is None else int(npix)
        return self(np.arange(-0.5, n + 0.5))

    def to_dict(self):
        return {"kind": self.kind, "order": self.order, "npix": self.npix,
                "domain": self.domain, "coef": self.coef, "tck": self.tck,
                "rms": self.rms, "nused": self.nused}

    @classmethod
    def from_dict(cls, d):
        return cls(d["kind"], d["order"], d["npix"], domain=d["domain"],
                   coef=d.get("coef"), tck=d.get("tck"),
                   rms=d.get("rms", np.nan), nused=d.get("nused", 0))


# ===========================================================================
# Line detection
# ===========================================================================
def _gauss(x, a, x0, s, b):
    return a * np.exp(-0.5 * ((x - x0) / s) ** 2) + b


def detect_peaks(flux, fwhm=4.0, min_snr=5.0, prom_frac=None, max_lines=None):
    f = np.asarray(flux, float)
    med = np.median(f)
    sig = 1.4826 * np.median(np.abs(f - med)) + 1e-9
    prom = min_snr * sig
    if prom_frac:
        prom = max(prom, prom_frac * (np.nanmax(f) - med))
    peaks, props = find_peaks(f, distance=max(2, fwhm),
                              height=med + min_snr * sig, prominence=prom)
    if max_lines and peaks.size > max_lines:
        order = np.argsort(props["prominences"])[::-1][:max_lines]
        peaks = np.sort(peaks[order])
    return peaks


def centroid_line(flux, x0, window=5, method="gauss"):
    f = np.asarray(flux, float)
    lo, hi = max(0, int(x0) - window), min(f.size, int(x0) + window + 1)
    xs = np.arange(lo, hi, dtype=float)
    ys = f[lo:hi]
    if ys.size < 3:
        return float(x0), 0.0
    if method == "gauss":
        try:
            b0 = np.median(ys)
            p0 = [max(ys.max() - b0, 1.0), float(x0), max(window / 2.0, 1.0), b0]
            popt, _ = curve_fit(_gauss, xs, ys, p0=p0, maxfev=4000)
            if abs(popt[1] - x0) <= window and popt[2] > 0:
                return float(popt[1]), float(popt[0])
        except Exception:
            pass
    yb = ys - ys.min()
    s = yb.sum()
    if s <= 0:
        return float(x0), 0.0
    return float((xs * yb).sum() / s), float(ys.max() - ys.min())


def refine_peaks(flux, peaks, window=5, method="gauss"):
    cen, amp = [], []
    for p in peaks:
        c, a = centroid_line(flux, p, window, method)
        cen.append(c)
        amp.append(a)
    return np.array(cen), np.array(amp)


def read_linelist(path):
    waves = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line or line[0] in "#!":
                continue
            try:
                waves.append(float(line.split()[0]))
            except ValueError:
                continue
    return np.array(sorted(waves))


def read_linelist_weighted(path):
    rows = []
    with open(path) as fh:
        for line in fh:
            line = line.strip().replace(",", " ").replace(";", " ")
            if not line or line[0] in "#!":
                continue
            parts = line.split()
            try:
                w = float(parts[0])
            except (ValueError, IndexError):
                continue
            try:
                inten = float(parts[1])
            except (ValueError, IndexError):
                inten = 1.0
            rows.append((w, inten))
    rows.sort()
    if not rows:
        return np.array([]), np.array([])
    w, i = zip(*rows)
    return np.array(w), np.array(i)


# ===========================================================================
# Identify
# ===========================================================================
def _densest_window(vals, width):
    v = np.sort(np.asarray(vals, float))
    n = v.size
    if n == 0:
        return 0, 0.0
    j = 0
    best_c, best_mean = 0, 0.0
    for i in range(n):
        while v[i] - v[j] > width:
            j += 1
        c = i - j + 1
        if c > best_c:
            best_c, best_mean = c, float(np.mean(v[j:i + 1]))
    return best_c, best_mean


def _weighted_densest(vals, weights, width):
    o = np.argsort(vals)
    v = vals[o]; w = weights[o]
    n = v.size
    if n == 0:
        return 0.0, 0.0
    j = 0; s = 0.0; best_s, best_c = -1.0, 0.0
    for i in range(n):
        s += w[i]
        while v[i] - v[j] > width:
            s -= w[j]; j += 1
        if s > best_s:
            best_s, best_c = s, 0.5 * (v[i] + v[j])
    return best_s, best_c


def _robust_inliers(mp, mw, npix, cons_order, tol, nit=6):
    mp = np.asarray(mp, float); mw = np.asarray(mw, float)
    inl = np.ones(mp.size, bool)
    for _ in range(nit):
        if inl.sum() < cons_order + 2:
            break
        s = DispSolution.fit(mp[inl], mw[inl], "poly", cons_order, npix=npix, niterate=0)
        r = mw - s(mp)
        rb = r[inl]
        med = np.median(rb)
        rstd = 1.4826 * np.median(np.abs(rb - med)) + 1e-9
        new = np.abs(r - med) < max(4.0 * rstd, tol)
        if new.sum() == inl.sum():
            break
        inl = new
    return inl


def auto_identify(flux, linelist, crval=None, cdelt=None, crpix=0.0, kind="legendre",
                  order=3, fwhm=4.0, window=5, match_tol_px=5.0, niter=6,
                  min_snr=5.0, max_lines=None, seed_solution=None,
                  wmin=None, wmax=None, verbose=True):
    """Automatic identification. Either supply an approximate LINEAR guess
    (w ~ crval + cdelt*(pixel-crpix)) or a full `seed_solution` (e.g. one fit from
    a few hand-marked lines). Detects peaks, matches them to the line list by
    predicting wavelengths from the current solution, and iteratively refits.
    `wmin`/`wmax` restrict the line list to an expected wavelength window so the
    matcher cannot lock onto the wrong part of a wide catalogue."""
    flux = np.asarray(flux, float)
    npix = flux.size
    linelist = np.asarray(linelist, float)
    if wmin is not None:
        linelist = linelist[linelist >= wmin]
    if wmax is not None:
        linelist = linelist[linelist <= wmax]
    if linelist.size < 2:
        raise ValueError("fewer than 2 line-list lines within the wavelength window")
    peaks = detect_peaks(flux, fwhm=fwhm, min_snr=min_snr, max_lines=max_lines)
    pcen, pamp = refine_peaks(flux, peaks, window, "gauss")
    if verbose:
        print(f"  detected {pcen.size} candidate lines")
    if seed_solution is not None:
        # start from the user's fitted solution (curvature and all)
        sol = seed_solution
        wv = sol(np.arange(npix, dtype=float))
        if cdelt is None:
            cdelt = float(np.median(np.diff(wv)))
        if crval is None:
            crval = float(wv[0])
    else:
        # initial linear guess as the working solution
        sol = DispSolution("poly", 1, npix, domain=[0, npix - 1],
                           coef=list(Poly.Polynomial.fit(
                               [crpix, crpix + 1], [crval, crval + cdelt], 1,
                               domain=[0, npix - 1]).coef))
    matches = (np.array([]), np.array([]))
    tol_px = match_tol_px
    for it in range(niter):
        pred = sol(pcen)                      # predicted wavelength of each peak
        tol_w = tol_px * abs(cdelt)
        midx = np.clip(np.searchsorted(linelist, pred), 1, linelist.size - 1)
        left, right = linelist[midx - 1], linelist[midx]
        nearest = np.where(np.abs(pred - left) < np.abs(pred - right), left, right)
        good = np.abs(pred - nearest) < tol_w
        # keep one peak per line (closest wins)
        uniq = {}
        for p, w, dd in sorted(zip(pcen[good], nearest[good],
                                   np.abs(pred[good] - nearest[good])),
                               key=lambda t: t[2]):
            uniq.setdefault(w, p)
        mw = np.array(sorted(uniq)); mp = np.array([uniq[w] for w in mw])
        if mp.size < 2:
            break
        # progressive order: linear first so a flexible fit cannot absorb mis-IDs;
        # cap order well below the line count so it cannot overfit a sparse match
        ord_use = 1 if it < 2 else order
        ord_use = min(ord_use, max(1, mp.size // 3))
        sol = DispSolution.fit(mp, mw, kind=kind, order=ord_use, npix=npix)
        # post-fit rejection of mis-identifications
        resid = mw - sol(mp)
        rstd = 1.4826 * np.median(np.abs(resid - np.median(resid))) + 1e-9
        keep = np.abs(resid) < max(3.0 * rstd, 0.3 * abs(cdelt))
        if keep.sum() >= ord_use + 1 and keep.sum() < mp.size:
            mp, mw = mp[keep], mw[keep]
            sol = DispSolution.fit(mp, mw, kind=kind, order=ord_use, npix=npix)
        matches = (mp, mw)
        if verbose:
            print(f"  iter {it}: order {ord_use}, {mp.size} lines, "
                  f"RMS = {sol.rms:.4f} A ({sol.rms/abs(cdelt):.3f} px)")
        tol_px = max(1.5, tol_px * 0.6)       # tighten as the fit improves

    # Final polish: re-match ALL peaks against the converged (curved) solution
    # with a generous tolerance, identify mis-identifications with a rigid
    # low-order clip, then fit the final solution at full order on the survivors.
    pred = sol(pcen)
    midx = np.clip(np.searchsorted(linelist, pred), 1, linelist.size - 1)
    left, right = linelist[midx - 1], linelist[midx]
    nearest = np.where(np.abs(pred - left) < np.abs(pred - right), left, right)
    good = np.abs(pred - nearest) < 3.0 * abs(cdelt)
    uniq = {}
    for p, w, dd in sorted(zip(pcen[good], nearest[good],
                               np.abs(pred[good] - nearest[good])), key=lambda t: t[2]):
        uniq.setdefault(w, p)
    mw = np.array(sorted(uniq)); mp = np.array([uniq[w] for w in mw])
    if mp.size >= 4:
        oeff = min(order, max(1, mp.size // 3))
        inliers = _robust_inliers(mp, mw, npix, cons_order=min(oeff, 2),
                                  tol=2.0 * abs(cdelt))
        mp, mw = mp[inliers], mw[inliers]
        oeff = min(order, max(1, mp.size // 3))
        sol = DispSolution.fit(mp, mw, kind=kind, order=oeff, npix=npix)
        matches = (mp, mw)
        if verbose:
            print(f"  polish: {int(inliers.sum())}/{inliers.size} inliers kept, "
                  f"order {oeff}, RMS = {sol.rms:.4f} A ({sol.rms/abs(cdelt):.3f} px)")
    # The progressive-order loop starts linear, and the polish re-match is seeded
    # from whatever `sol` the loop left behind; on a curved dispersion that can be
    # a poor order-1 fit, so the polish matches too few peaks and is skipped,
    # leaving `sol` linear even though the matched lines support the full order.
    # Refit the returned lines at the full effective order so the solution is
    # always consistent with the lines it reports (this is what the GUI's manual
    # "Fit" already does, and what a headless run needs for the actual solution).
    fmp, fmw = matches
    if np.size(fmp) >= 2:
        foeff = min(order, max(1, int(np.size(fmp)) // 3))
        if foeff > sol.order:
            sol = DispSolution.fit(fmp, fmw, kind=kind, order=foeff, npix=npix)
            if verbose:
                print(f"  final: order {foeff} on {np.size(fmp)} lines, "
                      f"RMS = {sol.rms:.4f} A ({sol.rms/abs(cdelt):.3f} px)")
    return sol, matches


def autoidentify(flux, linelist, crval=None, cdelt=None, crsearch=None, cdsearch=None,
                 cddir=0, ntarget=40, nbins=200, kind="legendre", order=3,
                 fwhm=4.0, window=5, match_tol_px=5.0, niter=6, min_snr=5.0,
                 intens=None, wmin=None, wmax=None, verbose=True):
    """Autonomous identification (IRAF `autoidentify`/`aidpars` analogue).

    Needs only an APPROXIMATE dispersion `cdelt` (searched within +/-`cdsearch`)
    and a line list. For each trial dispersion the zero point is found by an
    intensity x amplitude weighted spacing vote, the candidate is fully refined,
    and the candidate whose matched lines carry the most catalogue intensity is
    kept. Using the relative line strengths (`intens`) this way breaks the
    degeneracy where a dense catalogue lets a WRONG dispersion match more lines
    at lower RMS than the true one. `wmin`/`wmax` restrict the catalogue to the
    expected wavelength window."""
    flux = np.asarray(flux, float)
    npix = flux.size
    linelist = np.asarray(linelist, float)
    intens = np.ones_like(linelist) if intens is None else np.asarray(intens, float)
    m = np.ones(linelist.size, bool)
    if wmin is not None:
        m &= linelist >= wmin
    if wmax is not None:
        m &= linelist <= wmax
    linelist, intens = linelist[m], intens[m]
    if linelist.size < 2:
        raise ValueError("fewer than 2 line-list lines within the wavelength window")
    if cdelt is None:
        raise ValueError("autoidentify needs an approximate cdelt (A/pixel)")
    if cdsearch is None:
        cdsearch = 0.20 * abs(cdelt)
    peaks = detect_peaks(flux, fwhm=fwhm, min_snr=min_snr)
    pcen, pamp = refine_peaks(flux, peaks, window, "gauss")
    if pcen.size < 3:
        raise ValueError("too few lines detected; lower min_snr")
    bright = np.argsort(pamp)[::-1][:ntarget]
    pc, pa = pcen[bright], pamp[bright]
    aw = np.clip(pa, 1e-6, None)
    aw = aw / (np.median(aw) + 1e-9)                           # ~1 typical, >1 for bright
    iw = np.clip(np.log10(np.clip(intens, 1.0, None)), 0.3, None)  # line weights
    wpair = (aw[:, None] * iw[None, :]).ravel()                # constant over b
    a_tol = match_tol_px * abs(cdelt)
    blo, bhi = cdelt - cdsearch, cdelt + cdsearch
    if cddir > 0:
        blo = max(blo, 1e-9)
    elif cddir < 0:
        bhi = min(bhi, -1e-9)
    n_seed = max(11, min(int(nbins), 81))                      # bound the refine cost
    seed_order = min(order, 2)                                 # low order: no overfit
    iwln = np.clip(np.log10(np.clip(intens, 1.0, None)), 0.0, None)
    iwmap = {round(float(w), 3): float(v) for w, v in zip(linelist, iwln)}
    best = None
    for b in np.linspace(blo, bhi, n_seed):
        implied = (linelist[None, :] - b * pc[:, None]).ravel()
        _, a = _weighted_densest(implied, wpair, a_tol)
        try:
            sol, (mp, mw) = auto_identify(flux, linelist, crval=a, cdelt=b, kind=kind,
                                          order=seed_order, fwhm=fwhm, window=window,
                                          match_tol_px=match_tol_px, niter=niter,
                                          min_snr=min_snr, verbose=False)
        except Exception:
            continue
        if mp.size < 4:                                        # need a real pattern, not 2-3 strong lines
            continue
        # count-dominant score; catalogue intensity only breaks ties between
        # candidates that already match a comparable number of lines
        score = mp.size + 0.3 * sum(iwmap.get(round(float(w), 3), 0.0) for w in mw)
        if best is None or score > best[0]:
            best = (score, b, a)
    if best is None:
        raise ValueError("autoidentify failed to find a solution (try a wider cdsearch, "
                         "a tighter wmin/wmax window, or lower min_snr)")
    score, b, a = best
    sol, (mp, mw) = auto_identify(flux, linelist, crval=a, cdelt=b, kind=kind,
                                  order=order, fwhm=fwhm, window=window,
                                  match_tol_px=match_tol_px, niter=niter,
                                  min_snr=min_snr, verbose=False)
    if verbose:
        print(f"  autoidentify: best seed b={b:.5f} A/px, a={a:.2f} A -> "
              f"{mp.size} lines, score {score:.1f}, RMS {sol.rms:.4f} A")
    return sol, (mp, mw)


# ===========================================================================
# Reidentify
# ===========================================================================
def pattern_match(peaks_pix, linelist, cdelt, cdsearch, cddir=0, nbins=200,
                  a_tol=None):
    """Coordinate pattern matching (IRAF autoidentify/aidpars style): search the
    dispersion b near ``cdelt`` and vote for the zero point a where the most
    (peak, line) pairs agree. Returns (a, b, score)."""
    peaks = np.asarray(peaks_pix, float)
    ll = np.asarray(linelist, float)
    if a_tol is None:
        a_tol = 2.0 * abs(cdelt)
    blo, bhi = cdelt - cdsearch, cdelt + cdsearch
    if cddir > 0:
        blo = max(blo, 1e-9)
    elif cddir < 0:
        bhi = min(bhi, -1e-9)
    best = (-1, cdelt, 0.0)                       # score, b, a
    for b in np.linspace(blo, bhi, nbins):
        implied_a = (ll[None, :] - b * peaks[:, None]).ravel()
        c, a = _densest_window(implied_a, a_tol)
        if c > best[0]:
            best = (c, b, a)
    return best[2], best[1], best[0]


def _hough_seed(pc, atlas_w, atlas_iw, m_lo, m_hi, c_lo, c_hi, nb_m=220, nb_c=260):
    """2-D Hough accumulator over (dispersion m, intercept c): every pair of peaks
    and pair of atlas lines votes for the linear map, weighted by atlas intensity.
    Returns (m, c) of the densest cell -- a linear seed needing no zero-point guess."""
    pi, pj = np.triu_indices(pc.size, 1)
    dx = pc[pj] - pc[pi]
    wi, wj = np.triu_indices(atlas_w.size, 1)
    dl = atlas_w[wj] - atlas_w[wi]
    wgt = atlas_iw[wi] * atlas_iw[wj]
    H = np.zeros((nb_m, nb_c))
    for a in range(dx.size):
        if dx[a] <= 0:
            continue
        m = dl / dx[a]
        ok = (m >= m_lo) & (m <= m_hi)
        if not ok.any():
            continue
        c = atlas_w[wi][ok] - m[ok] * pc[pi[a]]
        okc = (c >= c_lo) & (c <= c_hi)
        if not okc.any():
            continue
        mb = ((m[ok][okc] - m_lo) / (m_hi - m_lo) * (nb_m - 1)).astype(int)
        cb = ((c[okc] - c_lo) / (c_hi - c_lo) * (nb_c - 1)).astype(int)
        np.add.at(H, (mb, cb), wgt[ok][okc])
    bm, bc = np.unravel_index(np.argmax(H), H.shape)
    return (m_lo + bm / (nb_m - 1) * (m_hi - m_lo),
            c_lo + bc / (nb_c - 1) * (c_hi - c_lo))


def rascal_identify(flux, linelist, cdelt, cdsearch=None, intens=None,
                    wmin=None, wmax=None, crange=None, kind="legendre",
                    degree=3, thresh_px=2.0, gen_px=90.0, min_snr=5.0,
                    n_peaks=50, n_atlas=95, max_tries=40000, keep_top=8,
                    seed=0, verbose=True):
    """RASCAL-style identification (the algorithm class used by ASPIRED):

    1. detect peaks, take the brightest `n_peaks`;
    2. build a 2-D Hough accumulator over (dispersion, intercept), intensity
       weighted, bounded by `cdelt`+/-`cdsearch` and the intercept range
       `crange` (defaults to the line-list window) -> robust linear seed with NO
       zero-point guess required;
    3. form a generous candidate correspondence set (each peak may map to several
       atlas lines within `gen_px` pixels of the seed, so curvature is covered);
    4. polynomial RANSAC: random stratified samples fit a degree-`degree`
       polynomial; each hypothesis is scored by an intensity-weighted count of
       peaks it explains within `thresh_px`, penalised by residual scatter (this
       breaks the dense-catalogue alias where a wrong solution threads many weak
       lines at low RMS);
    5. the best hypotheses are each extended by the iterative matcher and the one
       explaining the most lines at lowest RMS is kept.

    This is more robust than the IRAF-style spacing vote when the zero point is
    unknown and the dispersion is curved, and -- unlike a DTW/template method --
    needs only a line list, not a wavelength-calibrated template arc. On a very
    dense catalogue with strong curvature, constrain it: a tight `cdsearch`
    (the dispersion is usually known from the grating), a `wmin`/`wmax` window,
    and -- if needed -- a few hand-marked anchor lines via the seeded extender.

    Returns (DispSolution, (matched_pix, matched_wave))."""
    rng = np.random.default_rng(seed)
    flux = np.asarray(flux, float)
    npix = flux.size
    linelist = np.asarray(linelist, float)
    intens = np.ones_like(linelist) if intens is None else np.asarray(intens, float)
    m = np.ones(linelist.size, bool)
    if wmin is not None:
        m &= linelist >= wmin
    if wmax is not None:
        m &= linelist <= wmax
    linelist, intens = linelist[m], intens[m]
    if linelist.size < degree + 2:
        raise ValueError("too few line-list lines in the window for RANSAC")
    if cdsearch is None:
        cdsearch = 0.05 * abs(cdelt)
    m_lo, m_hi = abs(cdelt) - cdsearch, abs(cdelt) + cdsearch
    if crange is None:
        lo = linelist.min()
        crange = (lo - abs(cdelt) * 0.15 * npix, lo + abs(cdelt) * 0.15 * npix)
    c_lo, c_hi = crange

    peaks = detect_peaks(flux, min_snr=min_snr)
    pcen, pamp = refine_peaks(flux, peaks, 5, "gauss")
    if pcen.size < degree + 2:
        raise ValueError("too few peaks detected; lower min_snr")
    keep = np.argsort(pamp)[::-1][:n_peaks]
    pc = pcen[keep]
    ai = np.argsort(intens)[::-1][:n_atlas]
    Wa = linelist[ai]; Ia = intens[ai]
    o = np.argsort(Wa); Wa, Ia = Wa[o], Ia[o]
    iwa = 1.0 + np.log10(np.clip(Ia, 1.0, None))

    m0, c0 = _hough_seed(pc, Wa, iwa, m_lo, m_hi, c_lo, c_hi)
    # generous candidate correspondences (covers curvature away from the line)
    Px, Wv, Iv = [], [], []
    iw_of = {round(float(w), 3): float(v) for w, v in zip(Wa, iwa)}
    for p in pc:
        wp = c0 + m0 * p
        for w in Wa[np.abs(Wa - wp) < gen_px * m0]:
            Px.append(p); Wv.append(w); Iv.append(iw_of[round(float(w), 3)])
    Px = np.array(Px); Wv = np.array(Wv)
    if Px.size < degree + 2:
        raise ValueError("RANSAC found no candidate correspondences; widen gen_px/cdsearch")
    nb = degree + 1
    edges = np.linspace(pc.min(), pc.max(), nb + 1)
    bins = [np.where((Px >= edges[b]) & (Px <= edges[b + 1]))[0] for b in range(nb)]
    if any(len(b) == 0 for b in bins):
        raise ValueError("RANSAC sampling bins empty; widen the peak coverage")
    tol_w = thresh_px * m0
    tops = []
    for _ in range(max_tries):
        idx = [rng.choice(b) for b in bins]
        cf = np.polyfit(Px[idx], Wv[idx], degree)
        predp = np.polyval(cf, pc)
        j = np.clip(np.searchsorted(Wa, predp), 1, Wa.size - 1)
        jj = np.where(np.abs(predp - Wa[j - 1]) < np.abs(predp - Wa[j]), j - 1, j)
        resid = np.abs(predp - Wa[jj])
        inl = resid < tol_w
        if inl.sum() < degree + 2:
            continue
        score = float(np.sum(iwa[jj][inl]) - 3.0 * np.sqrt(np.mean(resid[inl] ** 2)))
        tops.append((score, cf))
    if not tops:
        raise ValueError("RANSAC failed to find a consensus; constrain cdsearch/window or add marks")
    tops.sort(key=lambda t: -t[0]); tops = tops[:keep_top]

    # extend each top hypothesis with the iterative matcher; keep the most complete
    best = None
    for _, cf in tops:
        seed_sol = DispSolution.fit(pc, np.polyval(cf, pc), kind, degree, npix)
        try:
            sol, (mp, mw) = auto_identify(flux, linelist, seed_solution=seed_sol,
                                          kind=kind, order=degree, match_tol_px=thresh_px,
                                          min_snr=min_snr, verbose=False)
        except Exception:
            continue
        key = (mp.size, -sol.rms)
        if best is None or key > best[0]:
            best = (key, sol, mp, mw)
    if best is None:
        raise ValueError("RANSAC hypotheses could not be extended into a solution")
    _, sol, mp, mw = best
    if verbose:
        print(f"  rascal_identify: hough seed m={m0:.5f} c={c0:.1f} -> "
              f"{mp.size} lines, RMS {sol.rms:.4f} A")
    return sol, (mp, mw)


def identify_from_marks(marks_pix, marks_wave, npix, kind="legendre", order=3):
    """Fit a dispersion solution from (pixel, wavelength) pairs marked by hand."""
    return DispSolution.fit(np.asarray(marks_pix, float), np.asarray(marks_wave, float),
                            kind=kind, order=order, npix=npix)


def _cap_outliers(x):
    """Limit isolated extreme pixels before correlating.

    Arc frames are deliberately NOT cosmic-ray cleaned (L.A.Cosmic would clip
    the sharp lines), so a cosmic ray can be many times brighter than any arc
    line. After normalisation it then dominates the cross-correlation and the
    shift matches the cosmic ray instead of the lines. Capping at a few times
    the level of the brightest lines leaves every real line's shape intact.
    """
    x = np.nan_to_num(np.asarray(x, float) - np.nanmedian(x))
    pos = x[x > 0]
    if pos.size < 10:
        return x
    cap = 3.0 * float(np.percentile(pos, 99.0))
    return np.minimum(x, cap) if cap > 0 else x


def xcorr_shift(ref, spec, max_shift=60, center=0.0):
    a = _cap_outliers(ref)
    b = _cap_outliers(spec)
    a /= (a.std() + 1e-9)
    b /= (b.std() + 1e-9)
    cc = correlate(b, a, mode="full")
    lags = np.arange(-a.size + 1, a.size)
    sel = np.abs(lags - float(center)) <= max_shift
    cc, lags = cc[sel], lags[sel]
    i = int(np.argmax(cc))
    if 0 < i < cc.size - 1:
        y0, y1, y2 = cc[i - 1], cc[i], cc[i + 1]
        den = y0 - 2 * y1 + y2
        sub = 0.5 * (y0 - y2) / den if den != 0 else 0.0
    else:
        sub = 0.0
    return float(lags[i] + sub)


def _shifted_solution(ref_solution, shift, npix):
    grid = np.arange(0.0, npix)
    w = ref_solution(grid - shift)
    return DispSolution.fit(grid, w, kind=ref_solution.kind,
                            order=ref_solution.order, npix=npix, niterate=0)


def _reid_one(spec, ref_spec, seed_pix, seed_wave, seed_sol, mode, kind, order,
              window, max_shift, npix, min_lines, expect=None, tol=3.0, min_snr=5.0):
    shift = xcorr_shift(ref_spec, spec, max_shift)
    # adjacent fibers shift by a nearly constant amount along the slit; a large
    # departure from the previous step means the correlation latched onto
    # something else (a cosmic ray, a ghost). Re-search close to the expectation.
    if expect is not None and abs(shift - expect) > tol:
        shift = xcorr_shift(ref_spec, spec, tol, center=expect)
    mp, mw = [], []
    # a line counts only if it stands clearly above this fiber's own noise:
    # "amplitude > 0" is always met by noise, so a dead or unlit fiber used to
    # "find" most of its lines, escape the high-loss flag, and seed its
    # neighbours with noise positions
    sp = np.asarray(spec, float)
    noise = 1.4826 * float(np.nanmedian(np.abs(sp - np.nanmedian(sp))))
    thresh = float(min_snr) * noise if noise > 0 else 0.0
    for p0, w in zip(seed_pix, seed_wave):
        c, amp = centroid_line(spec, p0 + shift, window, "gauss")
        if amp > thresh and amp > 0 and 0 <= c < npix:
            mp.append(c); mw.append(w)
    mp, mw = np.array(mp), np.array(mw)
    lost = len(seed_pix) - mp.size
    if mode == "refit" and mp.size >= max(min_lines, order + 1):
        sol = DispSolution.fit(mp, mw, kind=kind, order=order, npix=npix)
    else:
        sol = _shifted_solution(seed_sol, shift, npix)
        if mp.size == 0:                    # keep tracking the seed lines
            mp, mw = np.asarray(seed_pix, float) + shift, np.asarray(seed_wave, float)
    return sol, mp, mw, shift, lost


def _lines_through(sol, waves, npix):
    """Pixel positions of ALL ``waves`` under ``sol`` (lines outside the range dropped)."""
    grid = np.arange(npix, dtype=float)
    w = np.asarray(sol(grid), float)
    o = np.argsort(w)
    waves = np.asarray(waves, float)
    keep = (waves >= w[o][0]) & (waves <= w[o][-1])
    return np.interp(waves[keep], w[o], grid[o]), waves[keep]


def reidentify(arc_rss, ref_ap, ref_solution, ref_pix, ref_wave,
               kind="legendre", order=3, mode="refit", window=5, max_shift=60,
               min_lines=4, trace=True, nlost=None, verbose=True, min_snr=5.0):
    """Propagate the reference solution to every aperture.

    trace=True (IRAF-like): step outward from the reference, seeding each fiber
        from its already-solved NEIGHBOUR and cross-correlating against it. The
        line positions are carried forward, so cumulative drift across the slit
        is tracked robustly even when the end fibers are far from the reference.
    trace=False: reference every fiber directly to the central aperture.

    mode='refit' refits a per-aperture solution; mode='shift' applies the seed
    solution rigidly shifted. If more than `nlost` lines disappear in a fiber,
    it is flagged and the seed (shifted) solution is used as a fallback.
    Returns {ap_index: DispSolution} and a per-aperture QA list.
    """
    nfib, npix = arc_rss.shape
    if nlost is None:
        nlost = max(3, len(ref_pix) // 3)
    solutions = {ref_ap: ref_solution}
    qa = {ref_ap: {"ap": ref_ap, "shift_px": 0.0, "nlines": len(ref_pix),
                   "rms_A": round(float(ref_solution.rms), 4), "lost": 0,
                   "flag": "reference"}}

    def walk(seq, neighbour_of):
        seed_pix, seed_wave, seed_sol = np.asarray(ref_pix, float), \
            np.asarray(ref_wave, float), ref_solution
        good_nb = ref_ap                        # last fiber that solved cleanly
        expect = None                           # previous incremental shift
        for k in seq:
            # correlate against the last GOOD fiber, never a failed one; the
            # expected shift scales with how many fibers back that is
            nb = good_nb if trace else ref_ap
            steps = abs(k - nb) if trace else 1
            ref_spec = arc_rss[nb]
            if not trace:                       # always seed from the reference
                seed_pix, seed_wave, seed_sol = np.asarray(ref_pix, float), \
                    np.asarray(ref_wave, float), ref_solution
            sol, mp, mw, sh, lost = _reid_one(
                arc_rss[k], ref_spec, seed_pix, seed_wave, seed_sol,
                mode, kind, order, window, max_shift, npix, min_lines,
                expect=(None if (expect is None or not trace) else expect * steps),
                min_snr=min_snr)
            flag = "ok"
            if lost > nlost:
                flag = "high-loss"
                sol = _shifted_solution(seed_sol, sh, npix)
            solutions[k] = sol
            qa[k] = {"ap": k, "shift_px": round(float(sh), 3), "nlines": int(mw.size),
                     "rms_A": round(float(sol.rms), 4), "lost": int(lost), "flag": flag}
            # carry forward ONLY from a fiber that solved cleanly: seeding from a
            # failed fiber hands its lost lines to every fiber beyond it
            if trace and flag == "ok" and mp.size >= max(min_lines, order + 1):
                # seed the next fiber with the FULL reference line list placed
                # through this fiber's solution, not just the lines found here:
                # otherwise a weak line missed once is lost for every fiber
                # beyond, and the line count only ever shrinks along the slit
                seed_pix, seed_wave = _lines_through(sol, ref_wave, npix)
                seed_sol = sol
                expect = sh / max(steps, 1)
                good_nb = k

    walk(range(ref_ap + 1, nfib), lambda k: k - 1)        # outward, higher fibers
    walk(range(ref_ap - 1, -1, -1), lambda k: k + 1)      # outward, lower fibers
    qa = [qa[k] for k in range(nfib)]
    if verbose:
        rmss = [q["rms_A"] for q in qa]
        shs = [q["shift_px"] for q in qa]
        nflag = sum(q["flag"] == "high-loss" for q in qa)
        print(f"  reidentified {nfib} apertures ({'traced' if trace else 'direct'}) | "
              f"RMS median {np.median(rmss):.4f} A, max {np.max(rmss):.4f} A | "
              f"incremental shift {min(shs):.2f}..{max(shs):.2f} px | {nflag} flagged")
    return solutions, qa


# ===========================================================================
# Dispcor
# ===========================================================================
def _flux_conserving_rebin(flux, in_edges, out_edges):
    if in_edges[0] > in_edges[-1]:                 # ensure increasing
        in_edges = in_edges[::-1]
        flux = flux[::-1]
    cum = np.concatenate([[0.0], np.cumsum(flux)])
    out_cum = np.interp(out_edges, in_edges, cum,
                        left=cum[0], right=cum[-1])
    return np.diff(out_cum)


def _sinc_interp(flux, xout, nsinc=21):
    """Band-limited (Lanczos-windowed sinc) interpolation of a uniformly-sampled
    array `flux` at fractional indices `xout`. Mirrors IRAF's `sinc` option."""
    npix = flux.size
    half = max(1, nsinc // 2)
    xout = np.asarray(xout, float)
    i0 = np.floor(xout).astype(int)
    offs = np.arange(-half, half + 1)
    idx = i0[:, None] + offs[None, :]               # (nout, nsinc)
    d = xout[:, None] - idx
    w = np.sinc(d) * np.sinc(d / (half + 1))        # Lanczos window
    valid = (idx >= 0) & (idx < npix)
    vals = flux[np.clip(idx, 0, npix - 1)] * valid
    w = w * valid
    sw = w.sum(1)
    sw[sw == 0] = 1.0
    return (vals * w).sum(1) / sw


def _resample_kernel(flux, xout, kind="linear", nsinc=21):
    """Sample a uniformly-sampled flux array at fractional pixel positions `xout`
    using one of IRAF's reconstruction kernels."""
    from scipy.interpolate import InterpolatedUnivariateSpline, interp1d
    npix = flux.size
    xi = np.arange(npix)
    if kind == "linear":
        return np.interp(xout, xi, flux, left=0.0, right=0.0)
    if kind == "poly3":
        return interp1d(xi, flux, kind="cubic", bounds_error=False,
                        fill_value=0.0)(xout)
    if kind == "poly5":
        return InterpolatedUnivariateSpline(xi, flux, k=5, ext=1)(xout)
    if kind == "spline3":
        return InterpolatedUnivariateSpline(xi, flux, k=3, ext=1)(xout)
    if kind == "sinc":
        return _sinc_interp(flux, xout, nsinc)
    raise ValueError(f"unknown interpolation kernel '{kind}'")


def make_output_grid(solutions, w1=None, w2=None, dw=None, nw=None, log=False):
    """Decide the common output grid from the per-aperture solutions."""
    lo, hi, disps = [], [], []
    for s in solutions.values():
        e = s.edges_wave()
        lo.append(min(e[0], e[-1]))
        hi.append(max(e[0], e[-1]))
        disps.append(abs(np.median(np.diff(s(np.arange(s.npix))))))
    w1 = max(lo) if w1 is None else w1            # common (overlap) range
    w2 = min(hi) if w2 is None else w2
    if log:
        if dw is None:
            dw = (np.log10(w2) - np.log10(w1)) / (int(np.median([s.npix for s in solutions.values()])) - 1)
        if nw is None:
            nw = int(np.floor((np.log10(w2) - np.log10(w1)) / dw)) + 1
    else:
        if dw is None:
            dw = float(np.median(disps))
        if nw is None:
            nw = int(np.floor((w2 - w1) / dw)) + 1
    return float(w1), float(dw), int(nw), bool(log)


def dispcor(rss, solutions, w1=None, w2=None, dw=None, nw=None, log=False,
            flux_conserve=True, interp="linear", nsinc=21, verbose=True):
    """Rectify every aperture onto a common (linear or log) wavelength grid.

    flux_conserve=True : cumulative flux-conserving rebin (total counts preserved).
    flux_conserve=False: resample the flux density with the chosen `interp`
                         kernel ('linear', 'poly3', 'poly5', 'spline3', 'sinc').
    Returns (out_flux, wcs_dict). (fibra threads variance by calling this a second
    time on the variance array; see ``calibrate``.)
    """
    nfib, npix = rss.shape
    w1, dw, nw, log = make_output_grid(solutions, w1, w2, dw, nw, log)
    out = np.zeros((nfib, nw), float)
    if log:
        out_centers = 10 ** (np.log10(w1) + dw * np.arange(nw))
        out_edges = 10 ** (np.log10(w1) + dw * (np.arange(nw + 1) - 0.5))
    else:
        out_centers = w1 + dw * np.arange(nw)
        out_edges = w1 + dw * (np.arange(nw + 1) - 0.5)
    for k in range(nfib):
        sol = solutions.get(k)
        if sol is None:
            continue
        if flux_conserve:
            out[k] = _flux_conserving_rebin(rss[k], sol.edges_wave(npix), out_edges)
        else:
            xout = sol.pixel_of(out_centers)        # output wavelength -> input pixel
            out[k] = _resample_kernel(rss[k], xout, interp, nsinc)
    if verbose:
        unit = "log10(A)/px" if log else "A/px"
        how = "flux-conserved" if flux_conserve else f"interp={interp}"
        print(f"  dispcor -> grid {w1:.3f} A, {dw:.5f} {unit}, {nw} px "
              f"({'log-linear' if log else 'linear'}, {how})")
    return out, {"CRVAL1": (np.log10(w1) if log else w1), "CDELT1": dw,
                 "NW": nw, "LOG": log, "W1": w1}


def fill_masked(arr, mask):
    """Each row with its masked pixels replaced by a linear interpolation of
    the good ones (so a resampling kernel does not carry the bad values into
    the good pixels nearby); the mask itself is carried separately."""
    if mask is None or arr is None:
        return arr
    a = np.asarray(arr, float).copy()
    m = np.asarray(mask, bool) | ~np.isfinite(a)
    x = np.arange(a.shape[1])
    for k in np.where(m.any(axis=1))[0]:
        g = ~m[k]
        a[k, m[k]] = np.interp(x[m[k]], x[g], a[k, g]) if g.sum() >= 2 else 0.0
    return a


def rebin_mask(mask, solutions, dckw):
    """A pixel mask (True = bad, e.g. chip-gap columns) moved onto the output
    wavelength grid with each fiber's own solution: an output pixel is bad
    when any bad input pixel contributes to it. None stays None."""
    if mask is None:
        return None
    m = np.asarray(mask, bool)
    if not dckw.get("flux_conserve", True):          # an interpolation kernel spreads a pixel
        pad = {"linear": 1, "poly3": 2, "poly5": 3, "spline3": 3}.get(
            str(dckw.get("interp", "linear")), int(dckw.get("nsinc", 21)) // 2)
        g = m.copy()
        for k in range(1, pad + 1):
            g[:, k:] |= m[:, :-k]; g[:, :-k] |= m[:, k:]
        m = g
    kw = dict(dckw); kw["verbose"] = False
    kw["flux_conserve"] = True                     # overlap fractions, whatever the flux kernel
    frac, _ = dispcor(m.astype(float), solutions, **kw)
    return frac > 1e-6


def wavelength_map(solutions, npix, nfib=None):
    """Per-pixel wavelength image at NATIVE resolution: row k = solution k
    evaluated at every pixel. Returned as an (Nfib, Npix) array, e.g. to store as a
    companion wavelength extension alongside un-resampled flux."""
    nfib = (max(solutions) + 1) if nfib is None else nfib
    wm = np.zeros((nfib, npix), float)
    g = np.arange(npix)
    for k, s in solutions.items():
        wm[k] = s(g)
    return wm


# ===========================================================================
# High-level container entry
# ===========================================================================
def calibrate(arc_rss: RSS, science_rss: RSS, *, linelist: str, kind: str = "legendre",
              order: int = 3, cdelt: float = 0.5, cdsearch: float = 0.1,
              min_snr: float = 5.0, fwhm: float = 4.0, reidentify_mode: str = "refit",
              reidentify_window: int = 5, reidentify_max_shift: int = 60,
              reidentify_nlost: int = -1, reidentify_trace: bool = True,
              flux_conserve: bool = True, interp: str = "linear",
              output_sampling: str = "linear", output_w1: float = 0.0,
              output_w2: float = 0.0, output_dw: float = 0.0, output_nw: int = 0,
              nsinc: int = 21, save_wave_ext: bool = False,
              wmin: float = 0.0, wmax: float = 0.0, ref_ap: Optional[int] = None,
              identify_method: str = "rascal", cddir: int = 0,
              ref_lines: Optional[tuple] = None,
              return_arc: bool = False) -> RSS:
    """Identify on a reference fiber, reidentify all fibers, dispcor the science RSS.

    ``identify_method``: ``rascal`` (Hough seed + polynomial RANSAC; finds the most
    lines and needs no zero-point guess) or ``spacing`` (the lighter spacing-vote
    autoidentify). ``rascal`` falls back to ``spacing`` if it cannot find a
    consensus.

    ``ref_lines``: ``(pixels, wavelengths)`` of USER-identified lines on the
    reference aperture. When given, the reference solution is fit from exactly
    these pairs (``identify_from_marks``) and NO automatic identification runs
    -- reidentify then propagates only these lines to every fiber. This is how
    an interactive Identify session is honoured by the batch pipeline.
    """
    waves, intens = read_linelist_weighted(linelist)
    if waves.size == 0:
        raise ValueError(f"empty line list: {linelist}")

    arc = arc_rss.flux
    nfib, npix = arc.shape
    if ref_ap is None:
        ref_ap = nfib // 2

    def _spacing():
        return autoidentify(arc[ref_ap], waves, cdelt=cdelt, cdsearch=cdsearch, cddir=int(cddir), kind=kind,
                            order=order, fwhm=fwhm, min_snr=min_snr, intens=intens,
                            wmin=(wmin or None), wmax=(wmax or None))

    if ref_lines is not None:
        mp = np.asarray(ref_lines[0], float)
        mw = np.asarray(ref_lines[1], float)
        if mp.size < 2:
            raise ValueError("ref_lines needs at least 2 (pixel, wavelength) pairs")
        sol_ref = identify_from_marks(list(mp), list(mw), npix, kind, order)
        ident_note = f"identify=user({mp.size} lines)"
    elif identify_method == "rascal":
        try:
            sol_ref, (mp, mw) = rascal_identify(
                arc[ref_ap], waves, cdelt=cdelt, cdsearch=cdsearch, intens=intens,
                wmin=(wmin or None), wmax=(wmax or None), kind=kind, degree=order,
                min_snr=min_snr, verbose=False)
        except Exception as e:
            print(f"[wavecal] rascal identification found no solution ({e}); "
                  f"falling back to the spacing method")
            sol_ref, (mp, mw) = _spacing()
            identify_method = "spacing (rascal failed)"
        ident_note = f"identify={identify_method}"
    else:
        sol_ref, (mp, mw) = _spacing()
        ident_note = f"identify={identify_method}"

    solutions, _qa = reidentify(arc, ref_ap, sol_ref, mp, mw, kind=kind, order=order,
                                mode=reidentify_mode, window=reidentify_window,
                                max_shift=reidentify_max_shift, trace=reidentify_trace,
                                nlost=(None if reidentify_nlost is None or reidentify_nlost < 0
                                       else reidentify_nlost), verbose=True,
                                min_snr=min_snr)
    _bad = [q for q in _qa if q["flag"] not in ("ok", "reference")]
    _few = [q for q in _qa if q["flag"] == "ok" and q["nlines"] < 0.6 * len(mp)]
    if _bad or _few:
        print(f"[wavecal] WARNING: {len(_bad)} fiber(s) failed reidentification "
              f"(fallback solution used): "
              + ", ".join(f"{q['ap']} (lost {q['lost']}, shift {q['shift_px']:+.1f} px)"
                          for q in _bad[:10])
              + (f"; {len(_few)} solved with under 60% of the {len(mp)} lines: "
                 + ", ".join(str(q['ap']) for q in _few[:15]) if _few else ""))

    hdr = science_rss.header.copy()
    hdr["WCNFLAG"] = (len(_bad), "fibers whose arc reidentification failed")
    hdr["WCNFEW"] = (len(_few), "fibers solved with < 60% of the arc lines")
    if _bad:
        hdr["WCFLAGD"] = (",".join(str(q["ap"]) for q in _bad)[:60], "failed fiber rows (0-based)")
    # native: no resampling -- keep the pixel grid and attach the wavelength map
    if output_sampling == "native":
        wmap = wavelength_map(solutions, science_rss.flux.shape[1],
                              nfib=science_rss.flux.shape[0])
        rss = RSS(flux=science_rss.flux, var=science_rss.var, mask=science_rss.mask,
                  wavelength=wmap, fibermap=science_rss.fibermap, header=hdr)
        _r = rss.log(f"wavecal {ident_note} ref_ap={ref_ap} ref_rms={sol_ref.rms:.4f}A "
                     f"kind={kind} order={order} sampling=native")
        if save_wave_ext:
            _r.native_wavemap = wmap
        # native sampling: no rectification happened, so the arc is already on
        # this grid (its own pixels) and is returned unchanged but stamped
        if not return_arc:
            return _r
        _a = RSS(flux=arc_rss.flux, var=arc_rss.var, wavelength=wmap,
                 fibermap=arc_rss.fibermap if arc_rss.fibermap is not None
                 else science_rss.fibermap, header=arc_rss.header.copy())
        return _r, _a.log("wavecal (arc on the native grid; no rectification)")

    log = (output_sampling == "log")
    dckw = dict(w1=(output_w1 or None), w2=(output_w2 or None), dw=(output_dw or None),
                nw=(output_nw or None), log=log, flux_conserve=flux_conserve,
                interp=interp, nsinc=nsinc, verbose=False)
    smk = science_rss.mask
    out_flux, wcs = dispcor(fill_masked(science_rss.flux, smk), solutions, **dckw)
    out_var = None
    if science_rss.var is not None:                 # thread variance through the same grid
        out_var, _ = dispcor(fill_masked(science_rss.var, smk), solutions, **dckw)
    out_mask = rebin_mask(science_rss.mask, solutions, dckw)

    hdr["CRVAL1"] = wcs["CRVAL1"]
    hdr["CDELT1"] = wcs["CDELT1"]
    hdr["CRPIX1"] = 1.0
    hdr["CTYPE1"] = "LOG" if wcs.get("LOG") else "LINEAR"
    if log:
        wave = 10 ** (np.log10(wcs["CRVAL1"]) + wcs["CDELT1"] * np.arange(wcs["NW"]))
    else:
        wave = wcs["CRVAL1"] + wcs["CDELT1"] * np.arange(wcs["NW"])

    rss = RSS(flux=out_flux, var=out_var, mask=out_mask, wavelength=wave,
              fibermap=science_rss.fibermap, header=hdr)
    rss = rss.log(f"wavecal {ident_note} ref_ap={ref_ap} ref_rms={sol_ref.rms:.4f}A "
                  f"kind={kind} order={order} conserve={flux_conserve} "
                  f"sampling={output_sampling}")
    if save_wave_ext:
        rss.native_wavemap = wavelength_map(solutions, science_rss.flux.shape[1],
                                            nfib=science_rss.flux.shape[0])
    if not return_arc:
        return rss
    # Rectify the ARC through the SAME solutions and the SAME dispcor keywords,
    # so it lands on a bit-identical wavelength grid. That makes the arc a
    # first-class product: combined and cubed exactly like the science, it
    # yields an arc cube whose WAVE axis is the science cube's by construction,
    # and whose lines measure the LSF per spaxel.
    arc_flux, arc_wcs = dispcor(arc_rss.flux, solutions, **dckw)
    arc_var = None
    if arc_rss.var is not None:
        arc_var, _ = dispcor(arc_rss.var, solutions, **dckw)
    ahdr = arc_rss.header.copy()
    for k in ("CRVAL1", "CDELT1", "CRPIX1", "CTYPE1"):
        ahdr[k] = hdr[k]
    arc_out = RSS(flux=arc_flux, var=arc_var, mask=rebin_mask(arc_rss.mask, solutions, dckw),
                  wavelength=wave,
                  fibermap=arc_rss.fibermap if arc_rss.fibermap is not None
                  else science_rss.fibermap, header=ahdr)
    arc_out = arc_out.log(f"wavecal (arc rectified on the science grid) "
                          f"ref_ap={ref_ap} ref_rms={sol_ref.rms:.4f}A "
                          f"kind={kind} order={order} sampling={output_sampling}")
    return rss, arc_out
