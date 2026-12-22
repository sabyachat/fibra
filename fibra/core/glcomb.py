"""
fibra.core.glcomb
-----------------
Gaussian + Lorentzian comb model of the fiber cross-dispersion profile and the
joint (cross-talk deconvolving) extraction that uses it.

The profile follows SMI Paper II (Eq. 1, \\S4.1 and \\S4.4). A trace at offset
``y`` from its centre is

    P(y) = exp(-y^2 / 2 sigma^2) + f_l / (1 + (y / gamma)^2)

-- a Gaussian core plus a Lorentzian near wing whose peak is the fraction
``f_l`` of the core peak. The core can instead be flat-topped (``core =
'disc'``): the image of a uniformly lit fibre face, a disc of radius ``r_d``
whose chord profile 2 sqrt(r_d^2 - y^2) is convolved with a Gaussian of width
``sigma``, normalised to unit peak. A Gaussian core fitted to a flat-topped
profile leaves the shoulders to the wing and drives ``f_l`` toward zero. The broad scattered-light halo (the Moffat term of
Paper II) varies over ~100 rows, so over a group of traces it is a pedestal;
it is carried by a constant per group, as in the Paper II comb fit, or removed
beforehand with ``extract.background = surface``.

Calibration (:func:`fit_flat`)
    The continuum flat is cut at ``ncuts`` dispersion columns (median of
    ``2*half+1`` columns each). At every cut the traces are taken in groups of
    ``segment`` (16 in Paper II) and each group is fitted with a comb of these
    profiles plus a constant: a centre offset and a core width per trace, one
    ``f_l`` and ``gamma`` per group, the amplitudes and the constant solved
    linearly at every step (variable projection). The two neighbours on either
    side of a group are in the model with free amplitudes, so their light does
    not bias the edge traces. The per-trace widths and offsets, and the per-group
    wing parameters, are then smoothed along the dispersion with Legendre
    polynomials; the wing parameters are interpolated between group centres
    along the slit, so they vary smoothly from trace to trace.

    Profiles are integrated over each pixel (erf for the core, arctan for the
    wing), in the fit and in the extraction alike.

Extraction (:func:`extract_joint_gl`)
    Every column is solved group by group. The unknowns of a group are the
    amplitudes of its ``segment`` core traces, of ``margin`` traces on either
    side (enough to cover the wing reach), and the constant; the rows are those
    of the core and margin traces. Only the core amplitudes are kept: each
    trace is solved in the group where it sits away from the edges, so
    truncation at the group edges does not reach it. The system is solved by
    weighted least squares in two passes, the second with the CCD variance of
    the full model (all traces plus constant) in every pixel; the reported
    variance is the diagonal of the inverse normal matrix, so the noise added
    by the deconvolution is included. The correlation between adjacent traces
    is returned for diagnostics.

    Each profile is normalised to unit integral within +-``reach`` rows, so the
    extracted flux is the trace's light within that distance of its centre. The
    flat must be extracted the same way for the flat field to divide out the
    profile normalisation (the pipeline does this).

    ``shift = 'frame'`` fits one rigid offset of all traces against the frame
    before the solve, for frames taken away from their flat (trace flexure,
    Paper II Appendix B).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence

import numpy as np
from numpy.polynomial import legendre as _leg
from scipy.special import erf

SQ2 = np.sqrt(2.0)
SQPI2 = np.sqrt(np.pi / 2.0)
SQ2PI = np.sqrt(2.0 * np.pi)


# ---------------------------------------------------------------------------
# Profile
# ---------------------------------------------------------------------------
CORES = ("gaussian", "disc")


def _gpix(dy, sigma):
    """Pixel-integrated unit-peak Gaussian: integral over [dy-0.5, dy+0.5]."""
    s = sigma * SQ2
    return sigma * SQPI2 * (erf((dy + 0.5) / s) - erf((dy - 0.5) / s))


def _disc_nodes(rd, sigma):
    """Gauss-Chebyshev (second kind) nodes and weights for the chord profile
    sqrt(1 - x^2) on [-1, 1]; the number of nodes follows r_d / sigma (16-26
    nodes reach 1e-5 of the peak for r_d / sigma up to ~7)."""
    ratio = float(np.nanmax(np.asarray(rd, float) / np.maximum(np.asarray(sigma, float), 0.3)))
    n = int(np.clip(np.ceil(2.0 * ratio) + 6, 8, 40))
    i = np.arange(1, n + 1)
    x = np.cos(i * np.pi / (n + 1))
    w = np.pi / (n + 1) * np.sin(i * np.pi / (n + 1)) ** 2
    return x, w


def _has_disc(rd):
    return rd is not None and np.any(np.asarray(rd, float) > 1e-3)


def core_pixel(dy, sigma, rd=None):
    """Pixel-integrated core at offsets ``dy``: a unit-peak Gaussian, or with
    ``rd`` the chord profile of a disc of radius ``rd`` convolved with that
    Gaussian, normalised to unit peak (continuous profile at y = 0). r_d -> 0
    gives the Gaussian. Arguments broadcast."""
    if not _has_disc(rd):
        return _gpix(dy, sigma)
    dy, sigma, rd = np.broadcast_arrays(np.asarray(dy, float), np.asarray(sigma, float),
                                        np.maximum(np.asarray(rd, float), 0.0))
    out = np.zeros(dy.shape)
    near = np.abs(dy) < rd + 8.0 * sigma + 1.0       # the core is < 1e-13 beyond
    if not near.any():
        return out
    d, sg, r = dy[near], sigma[near], rd[near]
    x, w = _disc_nodes(r, sg)
    num = np.zeros(d.shape); den = np.zeros(d.shape)
    for xi, wi in zip(x, w):
        u = r * xi
        num += wi * _gpix(d - u, sg)
        den += wi * np.exp(-0.5 * (u / sg) ** 2)
    out[near] = num / den
    return out


def core_terms(dy, sigma, rd):
    """Core (disc or Gaussian) and its derivatives with respect to the offset
    ``dy``, ``sigma`` and ``rd``: (C, dC/ddy, dC/dsigma, dC/drd). ``dy``
    (nrow, ntrace); ``sigma``, ``rd`` (ntrace,)."""
    sg = np.asarray(sigma, float)[None, :]
    if rd is None:
        rdv = np.zeros_like(sg)
    else:
        rdv = np.maximum(np.asarray(rd, float), 0.0)[None, :]
    x, w = _disc_nodes(np.maximum(rdv, 1e-6), sg) if _has_disc(rd) else (np.array([0.0]), np.array([1.0]))
    SG = np.broadcast_to(sg, dy.shape); RD = np.broadcast_to(rdv, dy.shape)
    near = np.abs(dy) < RD + 8.0 * SG + 1.0          # the core is < 1e-13 beyond
    out = [np.zeros(dy.shape) for _ in range(4)]
    d, sgn, rdn = dy[near], SG[near], RD[near]
    num = np.zeros(d.shape); dnd = np.zeros(d.shape); dns = np.zeros(d.shape)
    dnr = np.zeros(d.shape)
    den = np.zeros(d.shape); dds = np.zeros(d.shape); ddr = np.zeros(d.shape)
    for xi, wi in zip(x, w):
        u = rdn * xi
        z = d - u
        up = (z + 0.5) / (sgn * SQ2); um = (z - 0.5) / (sgn * SQ2)
        G = sgn * SQPI2 * (erf(up) - erf(um))
        ep, em = np.exp(-up ** 2), np.exp(-um ** 2)
        dGdz = ep - em
        num += wi * G
        dnd += wi * dGdz
        dns += wi * (G / sgn - SQ2 * (up * ep - um * em))
        dnr += wi * (-xi) * dGdz
        e = np.exp(-0.5 * (u / sgn) ** 2)
        den += wi * e
        dds += wi * e * u ** 2 / sgn ** 3
        ddr += wi * e * (-u * xi / sgn ** 2)
    C = num / den
    out[0][near] = C
    out[1][near] = dnd / den
    out[2][near] = dns / den - C * dds / den
    out[3][near] = dnr / den - C * ddr / den
    return tuple(out)


def core_norm(sigma, reach, rd=None):
    """Integral of the core within +-``reach`` rows."""
    if not _has_disc(rd):
        return sigma * SQ2PI * erf(reach / (sigma * SQ2))
    sigma, rd = np.broadcast_arrays(np.asarray(sigma, float), np.maximum(np.asarray(rd, float), 0.0))
    x, w = _disc_nodes(rd, sigma)
    num = np.zeros(sigma.shape); den = np.zeros(sigma.shape)
    for xi, wi in zip(x, w):
        u = rd * xi
        num += wi * sigma * SQPI2 * (erf((reach - u) / (sigma * SQ2)) + erf((reach + u) / (sigma * SQ2)))
        den += wi * np.exp(-0.5 * (u / sigma) ** 2)
    return num / den


def gl_pixel(dy, sigma, fl, gamma, rd=None):
    """Pixel-integrated G+L profile at offsets ``dy`` (rows) from the centre:
    integral over [dy-0.5, dy+0.5] of core(y) + fl / (1 + (y/g)^2), the core a
    unit-peak Gaussian exp(-y^2/2s^2) or, with ``rd``, the flat-topped disc
    core (:func:`core_pixel`). Arguments broadcast."""
    g = core_pixel(dy, sigma, rd)
    lw = fl * gamma * (np.arctan((dy + 0.5) / gamma) - np.arctan((dy - 0.5) / gamma))
    return g + lw


def gl_norm(sigma, fl, gamma, reach, rd=None):
    """Integral of the G+L profile within +-``reach`` rows."""
    return core_norm(sigma, reach, rd) + 2.0 * fl * gamma * np.arctan(reach / gamma)


def gl_unit(dy, sigma, fl, gamma, reach, rd=None):
    """G+L profile normalised to unit integral within +-``reach``, zero beyond."""
    p = gl_pixel(dy, sigma, fl, gamma, rd) / gl_norm(sigma, fl, gamma, reach, rd)
    return np.where(np.abs(dy) <= reach + 0.5, p, 0.0)


def auto_reach(sigma, fl, gamma, floor=2e-3, cap=80.0, rd=None):
    """Distance (rows) where the profile falls below ``floor`` of the core peak."""
    sigma = float(np.median(sigma)); fl = float(np.median(fl)); gamma = float(np.median(gamma))
    r0 = float(np.median(rd)) if rd is not None else 0.0
    rg = r0 + sigma * np.sqrt(2.0 * np.log(1.0 / floor))
    rl = gamma * np.sqrt(max(fl / floor - 1.0, 0.0)) if fl > 0 else 0.0
    return float(np.clip(max(rg, rl), 3.0 * sigma + r0, cap))


def _ccd_var(model, gain, read_noise):
    g = float(gain or 1.0)
    return (np.maximum(model, 0.0) * g + float(read_noise) ** 2) / g ** 2


# ---------------------------------------------------------------------------
# Model container
# ---------------------------------------------------------------------------
@dataclass
class GLModel:
    """Smoothed G+L profile of every trace as a function of column.

    ``c_*`` are Legendre coefficients (nfib, order+1) in t = 2 (x - x0)/(x1 - x0) - 1
    for the core width ``sigma``, the profile-centre offset from the trace
    ``dmu``, the wing peak ratio ``fl`` and log(``gamma``); ``c_rd`` the disc
    radius of a flat-topped core (``core = 'disc'``; None for a Gaussian
    core). ``cuts`` holds the unsmoothed per-cut fits for QA."""
    x0: float
    x1: float
    c_sigma: np.ndarray
    c_dmu: np.ndarray
    c_fl: np.ndarray
    c_lgam: np.ndarray
    reach: float
    segment: int
    pitch: float
    wings: str = "flat"
    source: str = ""
    cuts: Dict[str, np.ndarray] = field(default_factory=dict)
    c_rd: Optional[np.ndarray] = None
    core: str = "gaussian"

    @property
    def nfib(self) -> int:
        return int(self.c_sigma.shape[0])

    def __len__(self):
        return self.nfib

    def _t(self, cols):
        cols = np.asarray(cols, float)
        span = max(self.x1 - self.x0, 1.0)
        return np.clip(2.0 * (cols - self.x0) / span - 1.0, -1.0, 1.0)

    def params(self, cols):
        """(sigma, dmu, fl, gamma), each (nfib, ncol), at columns ``cols``."""
        V = _leg.legvander(self._t(cols), self.c_sigma.shape[1] - 1)     # (ncol, k+1)
        sig = np.maximum(self.c_sigma @ V.T, 0.3)
        dmu = self.c_dmu @ V.T
        fl = np.clip(self.c_fl @ V.T, 0.0, 1.0)
        gam = np.exp(self.c_lgam @ V.T)
        return sig, dmu, fl, gam

    def disc(self, cols):
        """Disc radius r_d (nfib, ncol) of a flat-topped core, or None."""
        if self.c_rd is None or self.core != "disc":
            return None
        V = _leg.legvander(self._t(cols), self.c_rd.shape[1] - 1)
        return np.maximum(self.c_rd @ V.T, 0.0)

    def summary(self) -> str:
        mid = [0.5 * (self.x0 + self.x1)]
        sig, dmu, fl, gam = self.params(mid)
        rd = self.disc(mid)
        core = (f"disc core r_d {np.median(rd):.2f} rows with sigma {np.median(sig):.2f} rows "
                if rd is not None else f"core sigma {np.median(sig):.2f} rows ")
        return (f"{self.nfib} traces, {core}"
                f"(sigma 5-95%: {np.percentile(sig, 5):.2f}-{np.percentile(sig, 95):.2f}), "
                f"wing f_l {np.median(fl):.3f}, gamma {np.median(gam):.1f} rows, "
                f"reach +-{self.reach:.0f} rows, groups of {self.segment}, pitch {self.pitch:.1f}")

    # -- persistence ----------------------------------------------------
    def save(self, path: str) -> None:
        d = dict(x0=self.x0, x1=self.x1, c_sigma=self.c_sigma, c_dmu=self.c_dmu,
                 c_fl=self.c_fl, c_lgam=self.c_lgam, reach=self.reach,
                 segment=self.segment, pitch=self.pitch, wings=self.wings,
                 source=self.source, core=self.core)
        if self.c_rd is not None:
            d["c_rd"] = self.c_rd
        for k, v in self.cuts.items():
            d["cut_" + k] = v
        np.savez(path, **d)

    @classmethod
    def load(cls, path: str) -> "GLModel":
        z = np.load(path, allow_pickle=False)
        cuts = {k[4:]: z[k] for k in z.files if k.startswith("cut_")}
        return cls(x0=float(z["x0"]), x1=float(z["x1"]), c_sigma=z["c_sigma"],
                   c_dmu=z["c_dmu"], c_fl=z["c_fl"], c_lgam=z["c_lgam"],
                   reach=float(z["reach"]), segment=int(z["segment"]),
                   pitch=float(z["pitch"]), wings=str(z["wings"]),
                   source=str(z["source"]), cuts=cuts,
                   c_rd=(z["c_rd"] if "c_rd" in z.files else None),
                   core=(str(z["core"]) if "core" in z.files else "gaussian"))


# ---------------------------------------------------------------------------
# Calibration on the flat
# ---------------------------------------------------------------------------
def _groups(n, segment):
    """Consecutive index groups of ``segment``; a short last group (< segment/2)
    is merged into the previous one."""
    segment = int(max(2, segment))
    edges = list(range(0, n, segment)) + [n]
    if len(edges) > 2 and edges[-1] - edges[-2] < segment / 2:
        edges.pop(-2)
    return [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]


def _fwhm_sigma(prof, centres):
    """Median core sigma from the half-maximum widths of the brightest peaks."""
    out = []
    n = prof.size
    for c in centres:
        j = int(round(c))
        if j < 2 or j > n - 3:
            continue
        lo = max(0, j - 12); hi = min(n, j + 13)
        seg = prof[lo:hi]
        base = np.nanmin(seg); pk = prof[j] - base
        if not np.isfinite(pk) or pk <= 0:
            continue
        half = base + 0.5 * pk
        left = j
        while left > lo and prof[left] > half:
            left -= 1
        right = j
        while right < hi - 1 and prof[right] > half:
            right += 1
        if left == lo or right == hi - 1:
            continue
        xl = left + (half - prof[left]) / (prof[left + 1] - prof[left] + 1e-30)
        xr = right - (half - prof[right]) / (prof[right - 1] - prof[right] + 1e-30)
        out.append((xr - xl) / 2.3548)
    return float(np.median(out)) if out else np.nan


def _bg_cols(rows, order, lo=None, hi=None):
    """Legendre columns P0..P_order over ``rows`` mapped to [-1, 1]."""
    rows = np.asarray(rows, float)
    lo = rows.min() if lo is None else lo
    hi = rows.max() if hi is None else hi
    t = 2.0 * (rows - lo) / max(hi - lo, 1.0) - 1.0
    return _leg.legvander(t, int(order))


def fit_group(prof, centres, core, *, pitch, sigma0, wings=None, bg_order=1,
              fl0=0.03, gamma0=None, max_nfev=300):
    """Fit one group of traces in a cut profile.

    ``prof``: the cut (1-D, rows); ``centres``: trace centres in the cut (all
    traces, spatial order); ``core``: (a, b) indices of the group's traces.
    The two traces on either side are in the model with free amplitudes and
    the group's median width. ``wings``: None to fit ``f_l`` and ``gamma``,
    ``(fl, gamma)`` to hold them fixed, or ``(0, 1)`` for a Gaussian-only fit.
    ``bg_order``: polynomial order of the background across the group (-1 =
    none, 0 = constant as in Paper II, 1 = sloped; the slope takes up the
    gradient of the scattered-light halo).

    Returns a dict with per-trace ``sigma``, ``dmu``, ``amp`` and the group's
    ``fl``, ``gamma``, ``const``, ``rms`` (residual rms / peak) and ``ok``."""
    from scipy.optimize import least_squares
    a, b = core
    n = len(centres)
    ma, mb = max(0, a - 2), min(n, b + 2)
    cc = np.asarray(centres[a:b], float)
    cm = np.concatenate([centres[ma:a], centres[b:mb]]).astype(float)
    lo = int(np.floor(cc.min() - pitch)); hi = int(np.ceil(cc.max() + pitch))
    lo = max(lo, 0); hi = min(hi, prof.size - 1)
    rows = np.arange(lo, hi + 1, dtype=float)
    y = prof[lo:hi + 1].astype(float)
    good = np.isfinite(y)
    rows, y = rows[good], y[good]
    k = b - a
    if rows.size < 3 * k + 4:
        return None
    pmax = float(np.nanmax(y)) if y.size else 0.0
    if not np.isfinite(pmax) or pmax <= 0:
        return None
    w = 1.0 / np.sqrt(np.maximum(y, 0.0) + (2e-3 * pmax) ** 2 + 1.0)
    gamma0 = float(gamma0 if gamma0 else pitch)
    fit_w = wings is None
    BG = _bg_cols(rows, bg_order) if bg_order >= 0 else None

    def design(th):
        dmu = th[:k]; sig = th[k:2 * k]
        if fit_w:
            fl, gam = th[2 * k], np.exp(th[2 * k + 1])
        else:
            fl, gam = wings
        smed = float(np.median(sig))
        cen = np.concatenate([cc + dmu, cm])
        ss = np.concatenate([sig, np.full(cm.size, smed)])
        A = gl_pixel(rows[:, None] - cen[None, :], ss[None, :], fl, gam)
        if bg_order >= 0:
            A = np.column_stack([A, BG])
        return A

    def solve(A):
        Aw = A * w[:, None]
        coef, *_ = np.linalg.lstsq(Aw, y * w, rcond=None)
        return coef

    def resid(th):
        A = design(th)
        coef = solve(A)
        return w * (y - A @ coef)

    th0 = [np.zeros(k), np.full(k, sigma0)]
    lb = [np.full(k, -1.5), np.full(k, 0.4 * sigma0)]
    ub = [np.full(k, 1.5), np.full(k, 3.0 * sigma0)]
    if fit_w:
        th0 += [[fl0], [np.log(gamma0)]]
        lb += [[0.0], [np.log(max(0.5, 0.8 * sigma0))]]
        ub += [[0.3], [np.log(8.0 * pitch)]]
    th0 = np.concatenate(th0); lb = np.concatenate(lb); ub = np.concatenate(ub)
    th0 = np.clip(th0, lb + 1e-9, ub - 1e-9)
    try:
        r = least_squares(resid, th0, bounds=(lb, ub), x_scale="jac",
                          diff_step=1e-3, max_nfev=max_nfev)
        th = r.x; ok = bool(r.success) or r.status == 0
    except Exception:
        return None
    A = design(th)
    coef = solve(A)
    model = A @ coef
    fl, gam = (th[2 * k], float(np.exp(th[2 * k + 1]))) if fit_w else wings
    return dict(dmu=th[:k], sigma=th[k:2 * k], amp=coef[:k],
                fl=float(fl), gamma=float(gam),
                const=float(coef[k + cm.size]) if bg_order >= 0 else 0.0,
                rms=float(np.sqrt(np.mean((y - model) ** 2)) / pmax), ok=ok)


def _robust_legfit(t, v, order, wts=None, nclip=2, clip=3.0):
    """Legendre fit with sigma clipping; the order drops when few points are
    valid, and the coefficients are always padded to ``order + 1``."""
    full = int(order) + 1
    c = _robust_legfit_raw(t, v, order, wts=wts, nclip=nclip, clip=clip)
    if c is None:
        return None
    out = np.zeros(full)
    out[:min(full, c.size)] = c[:full]
    return out


def _robust_legfit_raw(t, v, order, wts=None, nclip=2, clip=3.0):
    t = np.asarray(t, float); v = np.asarray(v, float)
    keep = np.isfinite(v) & np.isfinite(t)
    if wts is not None:
        keep &= np.asarray(wts) > 0
    order = int(min(order, max(0, keep.sum() - 2)))
    if keep.sum() == 0:
        return None
    if keep.sum() <= order:
        return np.r_[np.nanmedian(v[keep]), np.zeros(order)]
    c = _leg.legfit(t[keep], v[keep], order)
    for _ in range(nclip):
        r = v - _leg.legval(t, c)
        s = 1.4826 * np.nanmedian(np.abs(r[keep])) or np.inf
        new = keep & (np.abs(r) <= clip * s)
        if new.sum() == keep.sum() or new.sum() <= order + 1:
            break
        keep = new
        c = _leg.legfit(t[keep], v[keep], order)
    return c


# ---------------------------------------------------------------------------
# Whole-slit forward model of a flat cut (wings from the flat itself)
# ---------------------------------------------------------------------------
def moffat_profile(dy, gm, q):
    """Broad scattered-light halo of Paper II: (1 + (y / gamma_m)^2)^-q."""
    return (1.0 + (dy / gm) ** 2) ** (-q)


def slit_columns(rows, cen, sig, fl, gam, fm=0.0, gm=1.0, q=0.53, rd=None):
    """(nrow, ntrace) unit-amplitude profiles core + f_l L + f_m M of every trace."""
    dy = rows[:, None] - cen[None, :]
    A = gl_pixel(dy, sig[None, :], fl[None, :], gam[None, :],
                 None if rd is None else np.asarray(rd, float)[None, :])
    if fm:
        A = A + fm * moffat_profile(dy, gm, q)
    return A


def fit_slit_wings(prof, cen, sig, *, pitch, slit_order=2, halo=True, q=0.53, edge=5,
                   start=None, max_nfev=200, disc=False):
    """Wings and halo from the whole slit at one cut, with the cores fixed.

    Model of the whole cut: sum_i a_i [G(sigma_i) + f_l(s_i) L(gamma(s_i)) +
    f_m M(gamma_m, q)] + c, with s the slit position. In a regular comb the
    wings of all traces add up to a pedestal; over the whole slit that
    pedestal follows the traces' amplitudes and falls off at the slit ends,
    gaps and dead fibres over ~gamma rows, while the halo varies over
    ~gamma_m rows and the constant not at all -- the slit-scale shape is what
    separates them. Nonlinear: Legendre coefficients of f_l and log gamma
    along the slit (order ``slit_order``), f_m and log gamma_m; linear: every
    amplitude and the constant. ``disc``: the core is flat-topped, with a disc
    radius r_d along the slit (Legendre, ``slit_order``) fitted here too.
    Returns dict(fl, gamma, rd (per trace), fm, gm, amp, const, rms, theta);
    theta = [f_l coeffs, log gamma coeffs, (r_d coeffs), (f_m, log gamma_m)]."""
    from scipy.optimize import least_squares
    ny = prof.size
    rows = np.arange(ny, dtype=float)
    ok = np.isfinite(prof) & (rows >= edge) & (rows <= ny - 1 - edge)
    r = rows[ok]; y = prof[ok]
    pmax = float(np.nanmax(y))
    w = 1.0 / np.sqrt(np.maximum(y, 0.0) + (2e-3 * pmax) ** 2 + 1.0)
    cen = np.asarray(cen, float); sig = np.asarray(sig, float)
    sp = 2 * (cen - cen.min()) / max(float(np.ptp(cen)), 1.0) - 1
    Vs = _leg.legvander(sp, slit_order)
    dy = r[:, None] - cen[None, :]
    G0 = None if disc else gl_pixel(dy, sig[None, :], 0.0, 1.0)
    k1 = slit_order + 1
    kd = k1 if disc else 0

    def unpack(th):
        fl = np.clip(Vs @ th[:k1], 0.0, 1.0)
        gam = np.exp(Vs @ th[k1:2 * k1])
        rd = np.maximum(Vs @ th[2 * k1:2 * k1 + kd], 0.0) if disc else None
        j = 2 * k1 + kd
        fm, gm = (th[j], float(np.exp(th[j + 1]))) if halo else (0.0, 1.0)
        return fl, gam, fm, gm, rd

    def design(th):
        fl, gam, fm, gm, rd = unpack(th)
        G = core_pixel(dy, sig[None, :], rd[None, :]) if disc else G0
        A = G + (fl * gam)[None, :] * (np.arctan((dy + 0.5) / gam[None, :])
                                       - np.arctan((dy - 0.5) / gam[None, :]))
        if halo:
            A = A + fm * moffat_profile(dy, gm, q)
        return np.column_stack([A, np.ones(r.size)])

    def solve(A):
        Aw = A * w[:, None]
        N = Aw.T @ Aw
        N[np.diag_indices_from(N)] += 1e-10 * np.trace(N) / N.shape[0]
        return np.linalg.solve(N, Aw.T @ (y * w))

    def resid(th):
        A = design(th)
        return w * (y - A @ solve(A))

    lb = np.r_[0.0, -0.1 * np.ones(slit_order), np.log(0.8 * np.median(sig)),
               -1.5 * np.ones(slit_order)]
    ub = np.r_[0.3, 0.1 * np.ones(slit_order), np.log(8 * pitch), 1.5 * np.ones(slit_order)]
    th0 = np.r_[0.03, np.zeros(slit_order), np.log(pitch), np.zeros(slit_order)]
    if disc:
        lb = np.r_[lb, 0.0, -0.15 * pitch * np.ones(slit_order)]
        ub = np.r_[ub, 0.6 * pitch, 0.15 * pitch * np.ones(slit_order)]
        th0 = np.r_[th0, 1.6 * float(np.median(sig)), np.zeros(slit_order)]
    if halo:
        lb = np.r_[lb, 0.0, np.log(3 * pitch)]
        ub = np.r_[ub, 0.05, np.log(200 * pitch)]
        th0 = np.r_[th0, 0.003, np.log(10 * pitch)]
    if start is not None and len(start) == len(th0):
        th0 = np.asarray(start, float)
    th0 = np.clip(th0, lb + 1e-9, ub - 1e-9)
    res = least_squares(resid, th0, bounds=(lb, ub), x_scale="jac", diff_step=1e-3,
                        max_nfev=max_nfev)
    fl, gam, fm, gm, rd = unpack(res.x)
    A = design(res.x)
    coef = solve(A)
    model = np.full(ny, np.nan); model[ok] = A @ coef
    return dict(fl=fl, gamma=gam, rd=rd, fm=float(fm), gm=float(gm), amp=coef[:-1],
                const=float(coef[-1]), theta=res.x, model=model,
                rms=float(np.sqrt(np.mean((y - A @ coef) ** 2)) / pmax))


def refine_group_cores(prof, cen0, dmu, sig, st, *, pitch, segment=16, q=0.53, max_nfev=100):
    """Every group's core widths and centres refitted inside the whole-slit
    model: the other traces' fitted light (core, wing and halo) and the single
    constant are held fixed, so this step and :func:`fit_slit_wings` minimise
    the same objective (block coordinate descent)."""
    from scipy.optimize import least_squares
    ny = prof.size
    rows = np.arange(ny, dtype=float)
    nf = cen0.size
    order = np.argsort(cen0)
    fl, gam, fm, gm = st["fl"], st["gamma"], st["fm"], st["gm"]
    rd = st.get("rd")
    rdi = (lambda idx: None) if rd is None else (lambda idx: rd[idx])
    amp = np.asarray(st["amp"], float).copy()
    sig = np.asarray(sig, float).copy(); dmu = np.asarray(dmu, float).copy()
    full = slit_columns(rows, cen0 + dmu, sig, fl, gam, fm, gm, q, rd) * amp[None, :]
    total = full.sum(axis=1) + st["const"]
    pmax = float(np.nanmax(prof))
    for (a, b) in _groups(nf, segment):
        idx = order[a:b]
        lo = int(max(0, np.floor(cen0[idx].min() - pitch)))
        hi = int(min(ny - 1, np.ceil(cen0[idx].max() + pitch)))
        rr = rows[lo:hi + 1]
        y = prof[lo:hi + 1] - (total[lo:hi + 1] - full[lo:hi + 1][:, idx].sum(axis=1))
        good = np.isfinite(y)
        w = np.where(good, 1.0 / np.sqrt(np.maximum(np.nan_to_num(prof[lo:hi + 1]), 0)
                                         + (2e-3 * pmax) ** 2 + 1.0), 0.0)
        y = np.where(good, y, 0.0)
        k = idx.size

        def design(th):
            return slit_columns(rr, cen0[idx] + th[:k], th[k:], fl[idx], gam[idx], fm, gm, q,
                                rdi(idx))

        def resid(th):
            A = design(th) * w[:, None]
            c, *_ = np.linalg.lstsq(A, y * w, rcond=None)
            return y * w - A @ c

        def jac(th):
            # variable projection (Kaufman): r = P_perp(theta) y w with the
            # amplitudes eliminated; a parameter of trace i changes only
            # column i, so dr/dtheta = -P_perp (dA_i/dtheta) c_i
            dy = rr[:, None] - (cen0[idx] + th[:k])[None, :]
            rdk = rdi(idx)
            C, dCdy, dCds, _ = core_terms(dy, th[k:], rdk)
            g = gam[idx][None, :]
            vp = (dy + 0.5) / g; vm = (dy - 0.5) / g
            A = C + (fl[idx] * gam[idx])[None, :] * (np.arctan(vp) - np.arctan(vm))
            dAdy = dCdy + fl[idx][None, :] * (1.0 / (1.0 + vp ** 2) - 1.0 / (1.0 + vm ** 2))
            if fm:
                u = 1.0 + (dy / gm) ** 2
                A = A + fm * u ** (-q)
                dAdy = dAdy + fm * (-q) * u ** (-q - 1.0) * 2.0 * dy / gm ** 2
            Aw = A * w[:, None]
            Q, R = np.linalg.qr(Aw)
            c = np.linalg.lstsq(R, Q.T @ (y * w), rcond=None)[0]
            D = np.hstack([-dAdy * w[:, None] * c[None, :], dCds * w[:, None] * c[None, :]])
            D = D - Q @ (Q.T @ D)                 # project out the amplitudes' span
            return -D

        th0 = np.r_[dmu[idx], sig[idx]]
        lb = np.r_[dmu[idx] - 1.0, 0.5 * sig[idx]]
        ub = np.r_[dmu[idx] + 1.0, 2.0 * sig[idx]]
        try:
            res = least_squares(resid, np.clip(th0, lb + 1e-9, ub - 1e-9), bounds=(lb, ub),
                                jac=jac, x_scale="jac", max_nfev=max_nfev)
        except Exception:
            continue
        dmu[idx] = res.x[:k]; sig[idx] = res.x[k:]
        A = design(res.x) * w[:, None]
        c, *_ = np.linalg.lstsq(A, y * w, rcond=None)
        new = slit_columns(rows, cen0[idx] + dmu[idx], sig[idx], fl[idx], gam[idx], fm, gm, q,
                           rdi(idx)) * c[None, :]
        total = total - full[:, idx].sum(axis=1) + new.sum(axis=1)
        full[:, idx] = new
    return dmu, sig


def polish_slit(prof, cen0, sig, dmu, st, *, pitch, slit_order=2, halo=True, q=0.53, edge=5,
                max_iter=40, tol=1e-7, disc=False):
    """Joint Levenberg-Marquardt fit of the whole-slit model of one cut: every
    trace's amplitude, centre offset and core width, the slit polynomials of
    f_l and log gamma, the halo (f_m, log gamma_m) and the constant, with an
    analytic Jacobian. The block steps of :func:`fit_cut_slit` reach the
    valley floor quickly but then crawl along it (cores and wings trade off);
    the joint step follows the valley. ``st`` is a :func:`fit_slit_wings`
    result used as the start; ``disc`` adds the slit polynomial of the disc
    radius of a flat-topped core. Returns the same dict layout."""
    ny = prof.size
    rows = np.arange(ny, dtype=float)
    ok = np.isfinite(prof) & (rows >= edge) & (rows <= ny - 1 - edge)
    r = rows[ok]; y = prof[ok]
    pmax = float(np.nanmax(y))
    w = 1.0 / np.sqrt(np.maximum(y, 0.0) + (2e-3 * pmax) ** 2 + 1.0)
    nf = cen0.size
    sp = 2 * (cen0 - cen0.min()) / max(float(np.ptp(cen0)), 1.0) - 1
    Vs = _leg.legvander(sp, slit_order)
    k1 = slit_order + 1
    kd = k1 if disc else 0
    th = np.asarray(st["theta"], float)
    p = dict(a=np.asarray(st["amp"], float).copy(), d=np.asarray(dmu, float).copy(),
             s=np.asarray(sig, float).copy(), cf=th[:k1].copy(), cg=th[k1:2 * k1].copy(),
             cr=th[2 * k1:2 * k1 + kd].copy(),
             fm=float(st["fm"]) if halo else 0.0, lgm=float(np.log(st["gm"])) if halo else 0.0,
             c=float(st["const"]))
    na = 3 * nf
    npar = na + 2 * k1 + kd + (2 if halo else 0) + 1
    lg_lo, lg_hi = np.log(0.8 * float(np.median(sig))), np.log(8 * pitch)

    def evaluate(p, jac=True):
        a, d, sg = p["a"], p["d"], np.maximum(p["s"], 0.3)
        fl = np.clip(Vs @ p["cf"], 0.0, 1.0); gam = np.exp(Vs @ p["cg"])
        dy = r[:, None] - (cen0 + d)[None, :]
        rd = np.maximum(Vs @ p["cr"], 0.0) if disc else None
        G, dGdy, dGds, dGdr = core_terms(dy, sg, rd)
        vp = (dy + 0.5) / gam; vm = (dy - 0.5) / gam
        AT = np.arctan(vp) - np.arctan(vm)
        Lw = fl * gam * AT
        P = G + Lw
        if halo:
            gm = np.exp(p["lgm"]); z = (dy / gm) ** 2
            Mh = (1.0 + z) ** (-q)
            P = P + p["fm"] * Mh
        model = P @ a + p["c"]
        res = w * (y - model)
        if not jac:
            return res, None
        J = np.empty((r.size, npar))
        J[:, :nf] = P
        dPdy = dGdy + fl * (1.0 / (1.0 + vp ** 2) - 1.0 / (1.0 + vm ** 2))
        if halo:
            dPdy = dPdy + p["fm"] * (-2.0 * q * dy / gm ** 2) * (1.0 + z) ** (-q - 1.0)
        J[:, nf:2 * nf] = -dPdy * a                                  # d/d centre
        J[:, 2 * nf:na] = dGds * a                                   # d/d sigma
        dLdf = gam * AT                                              # d/d f_l per trace
        dLdg = fl * (AT - (vp / (1.0 + vp ** 2) - vm / (1.0 + vm ** 2)))   # d/d gamma
        J[:, na:na + k1] = (dLdf * a) @ Vs
        J[:, na + k1:na + 2 * k1] = (dLdg * gam * a) @ Vs            # d/d log-gamma coeffs
        j = na + 2 * k1
        if disc:
            J[:, j:j + kd] = (dGdr * a) @ Vs                         # d/d r_d coeffs
            j += kd
        if halo:
            J[:, j] = Mh @ a
            J[:, j + 1] = (p["fm"] * 2.0 * q * z * (1.0 + z) ** (-q - 1.0)) @ a
            j += 2
        J[:, j] = 1.0
        return res, J * w[:, None]

    def step(p, dlt):
        q2 = dict(p)
        q2["a"] = p["a"] + dlt[:nf]
        q2["d"] = np.clip(p["d"] + dlt[nf:2 * nf], -2.0, 2.0)
        q2["s"] = np.maximum(p["s"] + dlt[2 * nf:na], 0.3)
        # the same bounds as fit_slit_wings
        cf = p["cf"] + dlt[na:na + k1]
        cf[0] = np.clip(cf[0], 0.0, 0.3); cf[1:] = np.clip(cf[1:], -0.1, 0.1)
        cg = p["cg"] + dlt[na + k1:na + 2 * k1]
        cg[0] = np.clip(cg[0], lg_lo, lg_hi); cg[1:] = np.clip(cg[1:], -1.5, 1.5)
        q2["cf"], q2["cg"] = cf, cg
        j = na + 2 * k1
        if disc:
            cr = p["cr"] + dlt[j:j + kd]
            cr[0] = np.clip(cr[0], 0.0, 0.6 * pitch); cr[1:] = np.clip(cr[1:], -0.15 * pitch, 0.15 * pitch)
            q2["cr"] = cr
            j += kd
        if halo:
            q2["fm"] = float(np.clip(p["fm"] + dlt[j], 0.0, 0.05))
            q2["lgm"] = float(np.clip(p["lgm"] + dlt[j + 1], np.log(3 * pitch), np.log(200 * pitch)))
            j += 2
        q2["c"] = p["c"] + dlt[j]
        return q2

    res, J = evaluate(p)
    chi = float(res @ res)
    lam = 1e-3
    for _ in range(int(max_iter)):
        JtJ = J.T @ J
        g = J.T @ res
        dg = np.diag(JtJ).copy(); dg[dg <= 0] = 1.0
        improved = False
        for _try in range(8):
            try:
                dlt = np.linalg.solve(JtJ + lam * np.diag(dg), g)
            except np.linalg.LinAlgError:
                lam *= 10; continue
            p2 = step(p, dlt)
            r2, _ = evaluate(p2, jac=False)
            c2 = float(r2 @ r2)
            if c2 < chi:
                rel = (chi - c2) / max(chi, 1e-300)
                p, chi = p2, c2
                lam = max(lam / 3.0, 1e-9)
                improved = True
                break
            lam *= 5.0
        if not improved or rel < tol:
            break
        res, J = evaluate(p)
    res, _ = evaluate(p, jac=False)
    fl = np.clip(Vs @ p["cf"], 0.0, 1.0); gam = np.exp(Vs @ p["cg"])
    rd = np.maximum(Vs @ p["cr"], 0.0) if disc else None
    model = np.full(ny, np.nan); model[ok] = y - res / w
    return dict(fl=fl, gamma=gam, rd=rd, fm=float(p["fm"]),
                gm=float(np.exp(p["lgm"])) if halo else 1.0,
                amp=p["a"], const=float(p["c"]), sigma=np.maximum(p["s"], 0.3), dmu=p["d"],
                theta=np.r_[p["cf"], p["cg"], p["cr"], ([p["fm"], p["lgm"]] if halo else [])],
                model=model, rms=float(np.sqrt(np.mean((res / w) ** 2)) / pmax))


def fit_cut_slit(prof, cen0, *, pitch, segment=16, slit_order=2, rounds=2, halo=True,
                 q=0.53, sigma0=None, polish=True, core="gaussian"):
    """Whole-slit fit of one flat cut: start from group fits of the cores with
    Paper II wings (f_l 0.03, gamma = pitch), then ``rounds`` of [wings + halo
    + amplitudes + constant over the whole slit, cores of every group inside
    that model], a whole-slit fit, and (``polish``) a joint Levenberg-Marquardt
    fit of everything (:func:`polish_slit`). ``core = 'disc'``: flat-topped
    cores (disc radius along the slit, Gaussian width per trace), started from
    the Gaussian group fits with sigma 0.6 x the Gaussian width and r_d of the
    same second moment. Returns that dict plus ``rms_history``."""
    nf = cen0.size
    order = np.argsort(cen0)
    s0 = sigma0 if sigma0 else _fwhm_sigma(prof, cen0[order])
    s0 = s0 if np.isfinite(s0) else pitch / 4.5
    sig = np.full(nf, s0); dmu = np.zeros(nf)
    for (a, b) in _groups(nf, segment):
        r = fit_group(prof, cen0[order], (a, b), pitch=pitch, sigma0=s0,
                      wings=(0.03, pitch), bg_order=0)
        if r is not None:
            sig[order[a:b]] = r["sigma"]; dmu[order[a:b]] = r["dmu"]
    disc = str(core).lower() == "disc"
    if str(core).lower() not in CORES:
        raise ValueError(f"core {core!r}: use {' | '.join(CORES)}")
    if disc:                     # same second moment: sigma_G^2 = sigma^2 + r_d^2 / 4
        sig = 0.6 * sig
    hist, start = [], None
    for _ in range(int(max(1, rounds))):
        st = fit_slit_wings(prof, cen0 + dmu, sig, pitch=pitch, slit_order=slit_order,
                            halo=halo, q=q, start=start, disc=disc)
        hist.append(st["rms"]); start = st["theta"]
        dmu, sig = refine_group_cores(prof, cen0, dmu, sig, st, pitch=pitch, segment=segment, q=q)
    st = fit_slit_wings(prof, cen0 + dmu, sig, pitch=pitch, slit_order=slit_order, halo=halo,
                        q=q, start=start, disc=disc)
    hist.append(st["rms"])
    if polish:
        # the halo has separate basins (a broad, nearly flat halo traded against
        # broader wings is a local minimum): start the joint fit from the block
        # result and from narrow halos, and keep the lowest residual
        starts = [st]
        if halo:
            for gm0 in (3.0, 6.0):
                s1 = dict(st)
                th = np.array(st["theta"], float).copy()
                th[-2] = max(float(st["fm"]), 0.003); th[-1] = np.log(gm0 * pitch)
                s1.update(theta=th, fm=th[-2], gm=gm0 * pitch)
                starts.append(s1)
        best = None
        for s0 in starts:                       # a short run from every start ...
            cand = polish_slit(prof, cen0, sig, dmu, s0, pitch=pitch, slit_order=slit_order,
                               halo=halo, q=q, max_iter=15, tol=1e-10, disc=disc)
            if best is None or cand["rms"] < best["rms"]:
                best = cand
        st = polish_slit(prof, cen0, best["sigma"], best["dmu"], best, pitch=pitch,  # ... the best to the end
                         slit_order=slit_order, halo=halo, q=q, max_iter=60, tol=1e-9, disc=disc)
        hist.append(st["rms"])
    else:
        st.update(sigma=sig, dmu=dmu)
    st.update(rms_history=np.array(hist))
    return st


def trace_residuals(prof, model, cen, pitch):
    """Residual rms of a cut model around every trace, as a fraction of the
    cut's peak: rows within +- pitch/2 of the trace centre. ``cen`` in the
    order of the returned values."""
    rows = np.arange(prof.size, dtype=float)
    pk = float(np.nanmax(prof))
    out = np.full(np.size(cen), np.nan)
    d = prof - model
    for i, c in enumerate(np.asarray(cen, float)):
        sel = (np.abs(rows - c) <= 0.5 * pitch) & np.isfinite(d)
        if sel.sum() >= 3:
            out[i] = float(np.sqrt(np.mean(d[sel] ** 2))) / pk
    return out


def refine_trace_discs(data, coeffs, x, st, *, pitch, half=10, ncut=5, segment=16, prior=0.5,
                       q=0.53, usable=None, edge=5, max_nfev=60):
    """Disc radius, centre offset and core width per trace, fitted together
    over ``ncut`` adjacent cuts around column ``x``, inside the whole-slit
    model of that column (:func:`fit_cut_slit` result ``st``).

    The whole-slit fit takes the disc radius from a smooth function along the
    slit; a trace whose fibre face images smaller or larger than that function
    (a fibre at the slit end, say) keeps a residual that its centre and width
    cannot absorb. Here every trace has its own radius. The cuts are
    ``2 half + 1`` columns wide and contiguous; their parameters (radius,
    centre offset from the trace, core width) are shared, the amplitudes are
    free per cut, and the wings, halo and constant are those of ``st``, so a
    single cut, whose radius and width trade off, does not decide the radius
    alone. The traces are solved in groups of ``segment`` with the light of
    the other traces held fixed, in two passes with the group edges shifted by
    half a group. A Gaussian pull of width ``prior`` (rows) toward the slit
    function, and of the same width toward the core width of the whole-slit
    fit, keeps the radius and width of a trace the flat does not constrain
    (the information from the flat on its radius below that of the pull) near
    the whole-slit values; ``prior`` <= 0 = no pull. ``coeffs`` the trace polynomials
    in slit order (the order of ``st``); ``usable`` (nx,) bool, columns a cut
    may use. Returns dict(rd, rd_slit, rd_err, rd_data_err, pulled, sigma,
    dmu, columns, resid) with the per-trace values in slit order; ``resid`` is
    the residual rms around each trace (fraction of the peak, rms over the
    cuts) with the per-trace radii."""
    from scipy.optimize import least_squares
    data = np.asarray(data, float)
    ny, nx = data.shape
    nf = len(coeffs)
    rows = np.arange(ny, dtype=float)
    w2 = int(2 * half + 1)
    ncut = int(max(1, ncut))
    xs = [int(x) + int(round((j - 0.5 * (ncut - 1)) * w2)) for j in range(ncut)]
    lo_x, hi_x = half, nx - 1 - half
    xs = np.unique(np.clip(xs, lo_x, hi_x))
    if usable is not None:
        u = np.asarray(usable, bool)
        xs = np.array([c for c in xs if u[c]], int) if u[xs].any() else xs
    K = xs.size
    P = []
    for c in xs:
        with np.errstate(all="ignore"):
            P.append(np.nanmedian(data[:, max(0, c - half):min(nx, c + half + 1)], axis=1))
    P = np.array(P)
    C = np.array([[np.polyval(cc, c) for cc in coeffs] for c in xs])     # (K, nf)
    okr = (rows >= edge) & (rows <= ny - 1 - edge)
    pk = np.array([float(np.nanmax(p[okr])) for p in P])
    W = np.array([np.where(okr & np.isfinite(p),
                           1.0 / np.sqrt(np.maximum(np.nan_to_num(p), 0.0)
                                         + (2e-3 * m) ** 2 + 1.0), 0.0) for p, m in zip(P, pk)])
    Y = np.where(np.isfinite(P), P, 0.0)
    fl, gam = np.asarray(st["fl"], float), np.asarray(st["gamma"], float)
    fm, gm = float(st["fm"]), float(st["gm"])
    rd_slit = np.asarray(st["rd"], float).copy()
    rd = rd_slit.copy()
    sig = np.asarray(st["sigma"], float).copy()
    sig_slit = sig.copy()
    dmu = np.asarray(st["dmu"], float).copy()
    sig_hi = 0.45 * pitch

    def columns(k, idx, d, s, r):
        return slit_columns(rows, C[k, idx] + d, s, fl[idx], gam[idx], fm, gm, q, r)

    # amplitudes and a constant per cut, every trace at once
    full = np.zeros((K, ny, nf)); const = np.zeros(K)
    for k in range(K):
        A = columns(k, np.arange(nf), dmu, sig, rd)
        Aw = np.column_stack([A, np.ones(ny)]) * W[k][:, None]
        cf = np.linalg.lstsq(Aw, Y[k] * W[k], rcond=None)[0]
        full[k] = A * cf[None, :nf]; const[k] = cf[-1]
    total = full.sum(axis=2) + const[:, None]
    pw = 1.0 / prior if prior and prior > 0 else 0.0
    data_err = np.full(nf, np.nan)

    for shift in (0, int(segment) // 2):
        edges = [0] + list(range(shift if shift else segment, nf, int(segment))) + [nf]
        edges = sorted(set(edges))
        for a, b in zip(edges[:-1], edges[1:]):
            idx = np.arange(a, b)
            kk = idx.size
            if kk == 0:
                continue
            lo = int(max(0, np.floor(C[:, idx].min() - pitch)))
            hi = int(min(ny - 1, np.ceil(C[:, idx].max() + pitch)))
            sl = slice(lo, hi + 1)
            yk = [Y[k, sl] - (total[k, sl] - full[k, sl][:, idx].sum(axis=1)) for k in range(K)]
            wk = [W[k, sl] for k in range(K)]

            def resid(th, with_prior=True):
                d, s, r = th[:kk], th[kk:2 * kk], th[2 * kk:]
                out = []
                for k in range(K):
                    A = columns(k, idx, d, s, r)[sl] * wk[k][:, None]
                    c, *_ = np.linalg.lstsq(A, yk[k] * wk[k], rcond=None)
                    out.append(yk[k] * wk[k] - A @ c)
                out = np.concatenate(out)
                if with_prior and pw:
                    out = np.r_[out, pw * (r - rd_slit[idx]), pw * (s - sig_slit[idx])]
                return out

            rr = rows[sl]

            def jac(th):
                # variable projection (Kaufman): the amplitudes eliminated per
                # cut; a parameter of trace i changes only column i of every
                # cut, so dr_k/dtheta = -P_perp (dA_ki/dtheta) c_ki
                d, s, r = th[:kk], th[kk:2 * kk], th[2 * kk:]
                blocks = []
                for k in range(K):
                    dy = rr[:, None] - (C[k, idx] + d)[None, :]
                    Cc, dCdy, dCds, dCdr = core_terms(dy, s, r)
                    g = gam[idx][None, :]
                    vp = (dy + 0.5) / g; vm = (dy - 0.5) / g
                    A = Cc + (fl[idx] * gam[idx])[None, :] * (np.arctan(vp) - np.arctan(vm))
                    dAdy = dCdy + fl[idx][None, :] * (1.0 / (1.0 + vp ** 2) - 1.0 / (1.0 + vm ** 2))
                    if fm:
                        u = 1.0 + (dy / gm) ** 2
                        A = A + fm * u ** (-q)
                        dAdy = dAdy + fm * (-q) * u ** (-q - 1.0) * 2.0 * dy / gm ** 2
                    w_ = wk[k][:, None]
                    Q, R = np.linalg.qr(A * w_)
                    c = np.linalg.lstsq(R, Q.T @ (yk[k] * wk[k]), rcond=None)[0]
                    D = np.hstack([-dAdy * w_ * c[None, :], dCds * w_ * c[None, :],
                                   (dCdr if dCdr is not None else np.zeros_like(dCds)) * w_ * c[None, :]])
                    blocks.append(-(D - Q @ (Q.T @ D)))
                J = np.vstack(blocks)
                if pw:
                    Jp = np.zeros((2 * kk, 3 * kk))
                    Jp[np.arange(kk), 2 * kk + np.arange(kk)] = pw
                    Jp[kk + np.arange(kk), kk + np.arange(kk)] = pw
                    J = np.vstack([J, Jp])
                return J

            th0 = np.r_[dmu[idx], sig[idx], rd[idx]]
            lb = np.r_[dmu[idx] - 1.0, np.full(kk, 0.3), np.zeros(kk)]
            ub = np.r_[dmu[idx] + 1.0, np.full(kk, sig_hi), np.full(kk, 0.6 * pitch)]
            try:
                res = least_squares(resid, np.clip(th0, lb + 1e-9, ub - 1e-9), bounds=(lb, ub),
                                    jac=jac, x_scale="jac", max_nfev=max_nfev)
            except Exception:
                continue
            dmu[idx], sig[idx], rd[idx] = res.x[:kk], res.x[kk:2 * kk], res.x[2 * kk:]
            # radius error from the flat alone (the pull left out)
            try:
                nd = res.fun.size - (2 * kk if pw else 0)
                Jd = res.jac[:nd]
                s2 = float(res.fun[:nd] @ res.fun[:nd]) / max(nd - 3 * kk - K * kk, 1)
                cov = np.linalg.pinv(Jd.T @ Jd) * s2
                data_err[idx] = np.sqrt(np.maximum(np.diag(cov)[2 * kk:], 0.0))
            except Exception:
                pass
            for k in range(K):
                A = columns(k, idx, dmu[idx], sig[idx], rd[idx])
                Aw = A[sl] * wk[k][:, None]
                c, *_ = np.linalg.lstsq(Aw, yk[k] * wk[k], rcond=None)
                new = A * c[None, :]
                total[k] = total[k] - full[k][:, idx].sum(axis=1) + new.sum(axis=1)
                full[k][:, idx] = new
    pulled = np.isfinite(data_err) & (data_err > prior) if pw else np.zeros(nf, bool)
    err = (1.0 / np.sqrt(1.0 / data_err ** 2 + pw ** 2)) if pw else data_err
    res_k = np.array([trace_residuals(np.where(okr, P[k], np.nan), total[k], C[k] + dmu, pitch)
                      for k in range(K)])
    with np.errstate(all="ignore"):
        resid_t = np.sqrt(np.nanmean(res_k ** 2, axis=0))
    return dict(rd=rd, rd_slit=rd_slit, rd_err=err, rd_data_err=data_err, pulled=pulled,
                sigma=sig, dmu=dmu, columns=xs, resid=resid_t)


def fit_flat(data, coeffs, *, segment=16, ncuts=9, half=10, order=3, wings="flat",
             fixed_wings=None, reach=0.0, wing_floor=2e-3, reach_cap=80.0,
             bg_order=0, columns=None, mask=None, source="", verbose=True,
             slit_order=2, halo=True, halo_q=0.53, rounds=3, core="gaussian",
             auto_gain=0.2, trace_disc=True, disc_cuts=5, disc_prior=0.5,
             flag_resid=0.025) -> GLModel:
    """Calibrate the G+L profile of every trace on a continuum flat.

    ``data`` (ny, nx) with the dispersion along columns; ``coeffs`` the trace
    polynomials. ``wings``:

    * ``flat`` -- from the flat itself, with a forward model of the whole slit
      at every cut (:func:`fit_cut_slit`: Paper II Eq. 1 for every trace, halo
      included, one constant; ``slit_order``, ``halo``, ``halo_q``, ``rounds``);
    * ``fixed`` -- ``fixed_wings`` held fixed while the cores are fitted:
      ``(fl, gamma)`` scalars or per-trace arrays, or ``(c_fl, c_lgam)``
      Legendre coefficient arrays (nfib, k+1);
    * ``none`` -- Gaussian only;
    * ``group`` -- f_l and gamma fitted per group of ``segment`` traces with a
      free constant (0.2.7 development; in a packed comb the wing pedestal
      trades off with that constant -- kept for comparison only).
    ``reach`` 0 = where the median profile falls below ``wing_floor`` of the
    core peak. ``core``: ``gaussian``, ``disc`` (flat-topped, fitted with the
    whole-slit model; the other wing modes use a Gaussian core) or ``auto``
    (both fitted at the middle cut; disc when it lowers the residual rms by
    more than ``auto_gain``, 20 %). ``trace_disc`` (disc core): the disc
    radius of every trace, with its centre and core width, refitted at every
    cut over ``disc_cuts`` adjacent cuts inside the whole-slit model, with a
    pull of ``disc_prior`` rows toward the radius along the slit
    (:func:`refine_trace_discs`); false = the radius along the slit for every
    trace. ``flag_resid``: traces whose residual around the trace (median over
    the cuts) exceeds this fraction of the peak are flagged in the QA
    (``cuts['flagged']``)."""
    core = str(core or "gaussian").strip().lower()
    if core not in CORES + ("auto",):
        raise ValueError(f"core {core!r}: use auto | {' | '.join(CORES)}")
    if core == "auto" and wings != "flat":
        core = "gaussian"
    if core == "disc" and wings != "flat":
        if verbose:
            print(f"[glcomb] the flat-topped (disc) core is fitted with the whole-slit model "
                  f"(wings 'flat'); wings {wings!r} uses a Gaussian core")
        core = "gaussian"
    data = np.asarray(data, float)
    if mask is not None:
        data = np.where(mask, np.nan, data)
    ny, nx = data.shape
    coeffs = np.asarray(coeffs, float)
    nf = len(coeffs)
    if nf < 3:
        raise ValueError("G+L calibration needs at least 3 traces")
    margin = int(min(50, max(half + 1, nx // 20)))
    if columns is None:
        columns = np.linspace(margin, nx - 1 - margin, int(max(3, ncuts))).round().astype(int)
    columns = np.asarray(columns, int)
    usable = None
    if mask is not None:                 # move cuts off masked columns (chip gaps)
        colbad = np.asarray(mask, bool).mean(axis=0) > 0.5
        usable = np.array([colbad[max(0, c - half):c + half + 1].mean() < 0.25
                           for c in range(nx)])
        usable[:margin] = False; usable[nx - margin:] = False
        if usable.any():
            ok = np.where(usable)[0]
            columns = np.unique(ok[np.argmin(np.abs(ok[None, :] - columns[:, None]), axis=1)])
    mid = nx // 2
    cmid = np.array([np.polyval(c, mid) for c in coeffs])
    order_sp = np.argsort(cmid)
    pitch = float(np.median(np.diff(cmid[order_sp])))
    groups = _groups(nf, segment)
    gcen = np.array([0.5 * (a + b - 1) for a, b in groups])          # group centres (spatial index)

    nc = columns.size
    S = np.full((nc, nf), np.nan); M = np.full((nc, nf), np.nan); A = np.full((nc, nf), np.nan)
    gfl = np.full((nc, len(groups)), np.nan); ggam = np.full_like(gfl, np.nan)
    gconst = np.full_like(gfl, np.nan); grms = np.full_like(gfl, np.nan)
    SFL = np.full((nc, nf), np.nan); SGAM = np.full((nc, nf), np.nan)
    SRD = np.full((nc, nf), np.nan)
    RDSL = np.full((nc, nf), np.nan); RDERR = np.full((nc, nf), np.nan)
    PULL = np.zeros((nc, nf), bool); TRES = np.full((nc, nf), np.nan)
    disc_cols = []
    HALO = np.full((nc, 4), np.nan)
    mid_prof = mid_model = None
    x0, x1 = 0.0, float(nx - 1)
    wing_leg = None
    if wings == "fixed":
        if fixed_wings is None:
            raise ValueError("wings='fixed' needs fixed_wings")
        f0, g0 = (np.asarray(v, float) for v in fixed_wings)
        if f0.ndim == 2:                         # Legendre coefficients per trace
            wing_leg = (f0, g0)
            tcut = 2.0 * (columns - x0) / (x1 - x0) - 1.0
            Vc = _leg.legvander(tcut, f0.shape[1] - 1)
            FFL = np.clip(f0 @ Vc.T, 0, 1)                # (nf, ncut)
            FGAM = np.exp(g0 @ Vc.T)
        else:
            FFL = np.repeat(np.broadcast_to(f0, (nf,))[:, None], columns.size, axis=1)
            FGAM = np.repeat(np.broadcast_to(g0, (nf,))[:, None], columns.size, axis=1)
    core_choice = None
    if core == "auto":
        xm = int(columns[nc // 2])
        with np.errstate(all="ignore"):
            pm = np.nanmedian(data[:, max(0, xm - half):min(nx, xm + half + 1)], axis=1)
        cm_ = np.array([np.polyval(coeffs[i], xm) for i in order_sp])
        s0m = _fwhm_sigma(pm, cm_)
        s0m = s0m if np.isfinite(s0m) else pitch / 4.5
        rr = {}
        for cc in CORES:
            rr[cc] = fit_cut_slit(pm, cm_, pitch=pitch, segment=segment, slit_order=slit_order,
                                  rounds=rounds, halo=halo, q=halo_q, sigma0=s0m, core=cc)["rms"]
        core = "disc" if rr["disc"] < (1.0 - auto_gain) * rr["gaussian"] else "gaussian"
        core_choice = (rr["gaussian"], rr["disc"], core)
        if verbose:
            print(f"[glcomb] core auto at x={xm}: whole-slit residual rms {100 * rr['gaussian']:.2f}% "
                  f"(Gaussian core) vs {100 * rr['disc']:.2f}% (flat-topped disc core) of peak "
                  f"-> {core}")
    for ic, x in enumerate(columns):
        lo = max(0, x - half); hi = min(nx, x + half + 1)
        with np.errstate(all="ignore"):
            prof = np.nanmedian(data[:, lo:hi], axis=1)
        cen = np.array([np.polyval(coeffs[i], x) for i in order_sp])
        s0 = _fwhm_sigma(prof, cen)
        if not np.isfinite(s0):
            s0 = pitch / 4.5
        if wings == "flat":
            st = fit_cut_slit(prof, cen, pitch=pitch, segment=segment, slit_order=slit_order,
                              rounds=rounds, halo=halo, q=halo_q, sigma0=s0, core=core)
            S[ic, order_sp] = st["sigma"]; M[ic, order_sp] = st["dmu"]
            A[ic, order_sp] = st["amp"]
            SFL[ic, order_sp] = st["fl"]; SGAM[ic, order_sp] = st["gamma"]
            if st.get("rd") is not None:
                SRD[ic, order_sp] = st["rd"]
            refined = None
            if core == "disc" and trace_disc and st.get("rd") is not None:
                refined = refine_trace_discs(data, coeffs[order_sp], x, st, pitch=pitch,
                                             half=half, ncut=disc_cuts, segment=segment,
                                             prior=disc_prior, q=halo_q, usable=usable)
                S[ic, order_sp] = refined["sigma"]; M[ic, order_sp] = refined["dmu"]
                SRD[ic, order_sp] = refined["rd"]; RDSL[ic, order_sp] = refined["rd_slit"]
                RDERR[ic, order_sp] = refined["rd_err"]; PULL[ic, order_sp] = refined["pulled"]
                TRES[ic, order_sp] = refined["resid"]
                disc_cols.append(refined["columns"])
            else:
                TRES[ic, order_sp] = trace_residuals(prof, st["model"], cen + st["dmu"], pitch)
            HALO[ic] = (st["fm"], st["gm"], st["const"], st["rms"])
            for ig, (a, b) in enumerate(groups):
                gfl[ic, ig] = np.median(st["fl"][a:b]); ggam[ic, ig] = np.median(st["gamma"][a:b])
                grms[ic, ig] = st["rms"]; gconst[ic, ig] = st["const"]
            if ic == nc // 2:
                mid_prof, mid_model = prof, st["model"]
            if verbose:
                rdt = (f"disc r_d {np.median(st['rd']):.2f} rows, " if st.get("rd") is not None else "")
                print(f"[glcomb] cut x={x}: whole slit -- {rdt}sigma {np.nanmedian(st['sigma']):.2f} rows, "
                      f"f_l {np.median(st['fl']):.3f}, gamma {np.median(st['gamma']):.1f}, halo "
                      f"f_m {st['fm']:.4f} gamma_m {st['gm']:.0f}, residual rms "
                      f"{100 * st['rms']:.2f}% of peak")
                if refined is not None:
                    dr = refined["rd"] - refined["rd_slit"]
                    with np.errstate(all="ignore"):
                        nsig = int(np.sum(np.abs(dr) > 3 * refined["rd_err"]))
                    print(f"[glcomb] cut x={x}: disc radius per trace over {refined['columns'].size} "
                          f"cuts -- {nsig} trace(s) differ from the radius along the slit by more "
                          f"than 3 sigma (largest {np.max(np.abs(dr)):.2f} rows), "
                          f"{int(refined['pulled'].sum())} held near it (not constrained by the "
                          f"flat); residual around the traces median "
                          f"{100 * np.nanmedian(refined['resid']):.2f}%, max "
                          f"{100 * np.nanmax(refined['resid']):.2f}% of peak")
            continue
        for ig, (a, b) in enumerate(groups):
            if wings == "group":
                wg = None
            elif wings == "none":
                wg = (0.0, 1.0)
            else:
                idx = order_sp[a:b]
                wg = (float(np.median(FFL[idx, ic])), float(np.median(FGAM[idx, ic])))
            r = fit_group(prof, cen, (a, b), pitch=pitch, sigma0=s0, wings=wg,
                          bg_order=bg_order)
            if r is None:
                continue
            idx = order_sp[a:b]
            S[ic, idx] = r["sigma"]; M[ic, idx] = r["dmu"]; A[ic, idx] = r["amp"]
            gfl[ic, ig] = r["fl"]; ggam[ic, ig] = r["gamma"]
            gconst[ic, ig] = r["const"]; grms[ic, ig] = r["rms"]
        if verbose:
            print(f"[glcomb] cut x={x}: sigma {np.nanmedian(S[ic]):.2f} rows, "
                  f"f_l {np.nanmedian(gfl[ic]):.3f}, gamma {np.nanmedian(ggam[ic]):.1f}, "
                  f"residual rms {100 * np.nanmedian(grms[ic]):.2f}% of peak")

    # -- smooth along the dispersion ----------------------------------------
    t = 2.0 * (columns - x0) / (x1 - x0) - 1.0
    ordx = int(min(order, max(0, nc - 2)))
    # a trace whose amplitude is tiny in a cut (dead fibre, gap) gives no width
    amed = np.nanmedian(A, axis=1, keepdims=True)
    live = np.isfinite(A) & (A > 0.05 * np.where(np.isfinite(amed), amed, 0))
    cs = np.full((nf, ordx + 1), np.nan); cm = np.zeros((nf, ordx + 1))
    for i in range(nf):
        if live[:, i].sum() >= 2:
            c = _robust_legfit(t, np.where(live[:, i], S[:, i], np.nan), ordx)
            if c is not None:
                cs[i] = c
            c = _robust_legfit(t, np.where(live[:, i], M[:, i], np.nan), ordx)
            if c is not None:
                cm[i] = c
    bad = ~np.all(np.isfinite(cs), axis=1)
    if bad.all():
        raise RuntimeError("G+L calibration: no trace could be fitted on the flat")
    if bad.any():                          # dead traces: the median of their slit neighbours
        pos = np.empty(nf, int); pos[order_sp] = np.arange(nf)
        for i in np.where(bad)[0]:
            nb = [order_sp[j] for j in range(max(0, pos[i] - 3), min(nf, pos[i] + 4))
                  if not bad[order_sp[j]]]
            cs[i] = np.median(cs[nb], axis=0) if nb else np.nanmedian(cs[~bad], axis=0)
        if verbose:
            print(f"[glcomb] {int(bad.sum())} trace(s) without a usable fit (dead or in a gap) "
                  f"take the width of their slit neighbours")
    # wings per group, then interpolated along the slit between group centres
    ng = len(groups)
    cgf = np.zeros((ng, ordx + 1)); cgg = np.zeros((ng, ordx + 1))
    for g in range(ng):
        c = _robust_legfit(t, gfl[:, g], ordx)
        cgf[g] = c if c is not None else np.r_[np.nanmedian(gfl), np.zeros(ordx)]
        c = _robust_legfit(t, np.log(ggam[:, g]), ordx)
        cgg[g] = c if c is not None else np.r_[np.log(np.nanmedian(ggam)), np.zeros(ordx)]
    pos = np.empty(nf, int); pos[order_sp] = np.arange(nf)
    cf = np.zeros((nf, ordx + 1)); cg = np.zeros((nf, ordx + 1))
    for j in range(ordx + 1):
        cf[:, j] = np.interp(pos, gcen, cgf[:, j])
        cg[:, j] = np.interp(pos, gcen, cgg[:, j])
    if wings == "flat":                      # per trace from the whole-slit fits
        for i in range(nf):
            c = _robust_legfit(t, SFL[:, i], ordx)
            cf[i] = c if c is not None else np.r_[np.nanmedian(SFL), np.zeros(ordx)]
            c = _robust_legfit(t, np.log(SGAM[:, i]), ordx)
            cg[i] = c if c is not None else np.r_[np.log(np.nanmedian(SGAM)), np.zeros(ordx)]
    crd = None
    if core == "disc":                       # disc radius per trace along the dispersion
        crd = np.zeros((nf, ordx + 1))
        for i in range(nf):
            c = _robust_legfit(t, SRD[:, i], ordx)
            crd[i] = c if c is not None else np.r_[np.nanmedian(SRD), np.zeros(ordx)]
    if wings == "none":
        cf[:] = 0.0; cg[:] = 0.0
    elif wings == "fixed":
        if wing_leg is not None:                 # keep the per-trace wings as given
            kk = min(wing_leg[0].shape[1], ordx + 1)
            cf[:] = 0.0; cg[:] = 0.0
            cf[:, :kk] = wing_leg[0][:, :kk]; cg[:, :kk] = wing_leg[1][:, :kk]
        else:
            cf[:] = 0.0; cg[:] = 0.0
            cf[:, 0] = np.broadcast_to(f0, (nf,)); cg[:, 0] = np.log(np.broadcast_to(g0, (nf,)))
    model = GLModel(x0=x0, x1=x1, c_sigma=cs, c_dmu=cm, c_fl=cf, c_lgam=cg,
                    reach=0.0, segment=int(segment), pitch=pitch, wings=str(wings),
                    source=str(source), c_rd=crd, core=core,
                    cuts=dict(columns=columns, sigma=S, dmu=M, amp=A, group_fl=gfl,
                              group_gamma=ggam, group_const=gconst, group_rms=grms,
                              group_edges=np.array(groups, int), order=order_sp,
                              **({} if wings != "flat" else dict(
                                  slit_fl=SFL, slit_gamma=SGAM, halo=HALO, slit_rd=SRD,
                                  **({} if not disc_cols else dict(
                                      rd_slit=RDSL, rd_err=RDERR, rd_pulled=PULL)),
                                  **({} if core_choice is None else dict(
                                      core_auto=np.array(core_choice[:2], float))),
                                  mid_prof=mid_prof, mid_model=mid_model))))
    if wings == "flat":
        # where the summed-wing pedestal is not constant -- the features that
        # separate the wing from a constant background in the whole-slit fit
        sp = cmid[order_sp]
        ngap = int(np.sum(np.diff(sp) > 1.5 * pitch))
        icm = nc // 2
        am = A[icm, order_sp]
        dead = np.isfinite(am) & (am < 0.05 * np.nanmedian(am))
        ndead = int(dead.sum())
        model.cuts["constraints"] = np.array([2, ngap, ndead], int)
        if verbose:
            print(f"[glcomb] wing constraints along the slit (pedestal not constant): the 2 slit "
                  f"ends, {ngap} gap(s) between slit blocks, {ndead} dead fibre(s)")
    with np.errstate(all="ignore"):
        tres = np.nanmedian(TRES, axis=0)
    if np.isfinite(tres).any():
        flagged = np.where(np.isfinite(tres) & (tres > float(flag_resid)))[0]
        model.cuts["trace_resid"] = TRES
        model.cuts["flagged"] = flagged.astype(int)
        model.cuts["flag_resid"] = np.array(float(flag_resid))
        model.cuts["disc_trace"] = np.array(int(bool(disc_cols)))
        if verbose:
            worst = np.argsort(np.nan_to_num(tres, nan=-1))[::-1][:3]
            wtxt = ", ".join(f"{i + 1} ({100 * tres[i]:.1f}%)" for i in worst)
            print(f"[glcomb] residual of the flat around every trace: median "
                  f"{100 * np.nanmedian(tres):.2f}% of peak; {flagged.size} trace(s) above "
                  f"{100 * flag_resid:.1f}%" + (f": {', '.join(str(i + 1) for i in flagged[:20])}"
                                               f"{' ...' if flagged.size > 20 else ''}"
                                               if flagged.size else "")
                  + f"; largest {wtxt} (traces numbered from 1, as in extract.aperture_file)")
    sig, _, fl, gam = model.params([mid])
    model.reach = float(reach) if reach and reach > 0 else auto_reach(
        sig, fl, gam, floor=wing_floor, cap=reach_cap, rd=model.disc([mid]))
    if verbose:
        print(f"[glcomb] profile model: {model.summary()}")
    return model


# ---------------------------------------------------------------------------
# Joint extraction
# ---------------------------------------------------------------------------
def _solve_batch(N, rhs, ridge):
    """Batched solve of N a = rhs with a relative ridge; also returns inv(N)."""
    nb, k, _ = N.shape
    d = np.einsum("bii->bi", N).copy()
    scale = np.where(d > 0, d, 0.0)
    floor = 1e-12 * np.max(scale, axis=1, keepdims=True) + 1e-300
    Nr = N.copy()
    idx = np.arange(k)
    Nr[:, idx, idx] += ridge * scale + floor
    try:
        Ninv = np.linalg.inv(Nr)
    except np.linalg.LinAlgError:
        Ninv = np.linalg.pinv(Nr)
    a = np.einsum("bij,bj->bi", Ninv, rhs)
    return a, Ninv


def measure_shift(data, cen, sig, fl, gam, reach, groups, order_sp, pitch, *,
                  columns, half=10, srange=4.0, step=0.25, bg_order=1, rd=None,
                  return_columns=False):
    """Rigid offset (rows) of all traces that best fits the frame at ``columns``:
    a grid search over +-``srange`` refined by a parabola, per column, and the
    median over columns. ``cen`` etc. are (nfib, nx) arrays. With
    ``return_columns`` the columns where an offset was measured are returned
    as a third value (aligned with the per-column offsets)."""
    ny, nx = data.shape
    grid = np.arange(-srange, srange + 1e-9, step)
    best = []
    used = []
    for x in columns:
        lo = max(0, x - half); hi = min(nx, x + half + 1)
        with np.errstate(all="ignore"):
            prof = np.nanmedian(data[:, lo:hi], axis=1)
        chi = np.zeros(grid.size)
        for (a, b) in groups:
            idx = order_sp[a:b]
            r0 = int(max(0, np.floor(cen[idx, x].min() - pitch / 2)))
            r1 = int(min(ny - 1, np.ceil(cen[idx, x].max() + pitch / 2)))
            rows = np.arange(r0, r1 + 1, dtype=float)
            y = prof[r0:r1 + 1]
            ok = np.isfinite(y)
            if ok.sum() < 3 * len(idx):
                continue
            rows, y = rows[ok], y[ok]
            w = 1.0 / np.sqrt(np.maximum(y, 0) + 1.0)
            # neighbours on both sides so their light is modelled
            ia, ib = max(0, a - 2), min(len(order_sp), b + 2)
            jdx = order_sp[ia:ib]
            for g, d in enumerate(grid):
                P = gl_unit(rows[:, None] - (cen[jdx, x] + d)[None, :], sig[jdx, x][None, :],
                            fl[jdx, x][None, :], gam[jdx, x][None, :], reach,
                            None if rd is None else rd[jdx, x][None, :])
                Am = np.column_stack([P, _bg_cols(rows, bg_order)]) if bg_order >= 0 else P
                coef, *_ = np.linalg.lstsq(Am * w[:, None], y * w, rcond=None)
                chi[g] += float(np.sum((w * (y - Am @ coef)) ** 2))
        if not np.any(chi > 0):
            continue
        k = int(np.argmin(chi))
        if 0 < k < grid.size - 1:
            c0, c1, c2 = chi[k - 1], chi[k], chi[k + 1]
            den = c0 - 2 * c1 + c2
            off = 0.5 * (c0 - c2) / den if den > 0 else 0.0
            best.append(grid[k] + step * float(np.clip(off, -1, 1)))
        else:
            best.append(grid[k])
        used.append(int(x))
    if not best:
        return (0.0, np.array([]), np.array([], int)) if return_columns else (0.0, np.array([]))
    best = np.asarray(best, float)
    if return_columns:
        return float(np.median(best)), best, np.asarray(used, int)
    return float(np.median(best)), best


BG_MODES = ("gaps", "surface", "none", "constant", "linear", "quadratic")
_BG_ORDERS = {"none": -1, "gaps": -1, "surface": -1, "constant": 0, "segment": 0,
              "linear": 1, "quadratic": 2}


def bg_order_of(background) -> int:
    """Per-group polynomial order of a background mode (-1 = no term in the solve)."""
    if isinstance(background, (int, np.integer)):
        return int(background)
    key = str(background).strip().lower()
    if key not in _BG_ORDERS:
        raise ValueError(f"joint background {background!r}: use "
                         f"{' | '.join(BG_MODES)}")
    return _BG_ORDERS[key]


def _solve_groups(data, bad, cen, sig, fl, gam, R, groups, order_sp, m, pitch, *,
                  gain, read_noise, bgo, clip, ridge, chunk, want_model, bgimg=None,
                  col_step=1, rd=None, profile=None):
    """One joint solve of the whole frame, group by group (see the module
    docstring). ``data`` is background-subtracted; ``bgimg`` is the background
    that was removed, added back in the noise model so its photon noise is in
    the weights and the variances. Returns flux, var, corr, mask, nclip and,
    with ``want_model``, the model image of the kept traces (ny, nx).
    ``col_step`` > 1 solves every ``col_step``-th column only (the background
    iterations, which only need column-bin averages of the model).
    ``profile(dy, S, xs)``: unit profile values (nc, nr, ns) for traces ``S``
    at columns ``xs`` in place of the G+L profile (the kernel model of
    :mod:`fibra.core.kernel`)."""
    ny, nx = data.shape
    nf = cen.shape[0]
    cols = np.arange(0, nx, int(max(1, col_step)))
    flux = np.zeros((nf, nx)); fvar = np.zeros((nf, nx))
    corr = np.zeros((nf, nx)); fmask = np.zeros((nf, nx), bool)
    Mimg = np.zeros((ny, nx)) if want_model else None
    nclip = 0
    for (a, b) in groups:
        sa, sb = max(0, a - m), min(nf, b + m)
        S = order_sp[sa:sb]                       # solve set, spatial order
        core = np.arange(a - sa, b - sa)          # positions of the kept traces in S
        ns = S.size
        lo = np.floor(cen[S].min(axis=0) - 0.5 * pitch).astype(int)
        hi = np.ceil(cen[S].max(axis=0) + 0.5 * pitch).astype(int)
        nr = int(np.max(hi - lo)) + 1
        rr = np.arange(nr)
        for c0 in range(0, cols.size, int(chunk)):
            xs = cols[c0:c0 + int(chunk)]
            r = lo[xs][:, None] + rr[None, :]                       # (nc, nr)
            valid = (r <= hi[xs][:, None]) & (r >= 0) & (r < ny)
            rc = np.clip(r, 0, ny - 1)
            D = data[rc, xs[:, None]]
            B = bgimg[rc, xs[:, None]] if bgimg is not None else 0.0
            good = valid & ~bad[rc, xs[:, None]]
            dy = r[:, :, None] - cen[S][:, xs].T[:, None, :]        # (nc, nr, ns)
            if profile is not None:
                P = profile(dy, S, xs)
            else:
                P = gl_unit(dy, sig[S][:, xs].T[:, None, :], fl[S][:, xs].T[:, None, :],
                            gam[S][:, xs].T[:, None, :], R,
                            None if rd is None else rd[S][:, xs].T[:, None, :])
            if bgo >= 0:
                span = np.maximum(hi[xs] - lo[xs], 1)[:, None]
                tt = 2.0 * (r - lo[xs][:, None]) / span - 1.0
                Am = np.concatenate([P, _leg.legvander(tt, bgo)], axis=2)
            else:
                Am = P
            gf = good.astype(float)
            V = _ccd_var(D + B, gain, read_noise)                   # pass 1: from the data
            npass = 2 + (1 if clip and clip > 0 else 0)
            for ip in range(npass):
                W = gf / V
                AW = Am * W[:, :, None]
                N = np.swapaxes(AW, 1, 2) @ Am
                rhs = np.einsum("crk,cr->ck", AW, D)
                coef, Ninv = _solve_batch(N, rhs, ridge)
                Mod = np.einsum("crk,ck->cr", Am, coef)
                V = _ccd_var(Mod + B, gain, read_noise)             # pass 2: from the model
                if ip == 1 and clip and clip > 0:
                    z = np.abs(D - Mod) / np.sqrt(V)
                    rej = good & (z > float(clip))
                    nclip += int(rej.sum())
                    gf = (good & ~rej).astype(float)
            diag = np.einsum("cii->ci", Ninv)
            idx = S[core]
            flux[idx[:, None], xs[None, :]] = coef[:, core].T
            fvar[idx[:, None], xs[None, :]] = np.maximum(diag[:, core], 0.0).T
            Ndiag = np.einsum("cii->ci", N)
            fmask[idx[:, None], xs[None, :]] = (Ndiag[:, core] <= 0).T
            up = core + 1                          # correlation with the next trace up
            okn = up < ns
            if okn.any():
                cu = core[okn]; nu = up[okn]
                cij = Ninv[:, cu, nu]
                den = np.sqrt(np.maximum(diag[:, cu] * diag[:, nu], 1e-300))
                corr[S[cu][:, None], xs[None, :]] = (cij / den).T
            if want_model:
                Mc = np.einsum("crk,ck->cr", P[:, :, core], coef[:, core]) * valid
                for j, x in enumerate(xs):
                    r0 = lo[x]
                    a0 = max(0, -r0); a1 = min(nr, ny - r0)
                    if a1 > a0:
                        Mimg[r0 + a0:r0 + a1, x] += Mc[j, a0:a1]
    return flux, fvar, corr, fmask, nclip, Mimg


def gap_runs(cen_col, ny, pitch, sigma, *, gap_frac=0.75, end_extent=3.0, edge=5):
    """Trace-free row runs at one column: rows farther than
    max(``gap_frac`` x pitch, 3 sigma) from every trace centre, grouped into
    contiguous runs; the runs beyond the outermost traces are limited to
    ``end_extent`` pitches. Returns a list of (row0, row1) inclusive."""
    c = np.sort(np.asarray(cen_col, float))
    dmin = max(gap_frac * pitch, 3.0 * float(sigma))
    rows = np.arange(ny, dtype=float)
    k = np.searchsorted(c, rows)
    d = np.minimum(np.abs(rows - c[np.clip(k - 1, 0, c.size - 1)]),
                   np.abs(rows - c[np.clip(k, 0, c.size - 1)]))
    free = (d >= dmin) & (rows >= edge) & (rows <= ny - 1 - edge)
    free &= (rows >= c[0] - end_extent * pitch) & (rows <= c[-1] + end_extent * pitch)
    runs = []
    j = 0
    while j < ny:
        if free[j]:
            i = j
            while j + 1 < ny and free[j + 1]:
                j += 1
            runs.append((i, j))
        j += 1
    return runs


def _clipped_mean(a, axis=1, nsig=5.0, niter=3):
    """Sigma-clipped mean along ``axis`` (NaN-aware): unbiased for Poisson
    counts, unlike the median, and robust to cosmic rays."""
    a = np.asarray(a, float)
    m = np.isfinite(a)
    with np.errstate(all="ignore"):
        for _ in range(int(niter)):
            v = np.where(m, a, np.nan)
            mu = np.nanmean(v, axis=axis, keepdims=True)
            sd = np.nanstd(v, axis=axis, keepdims=True)
            new = m & (np.abs(a - mu) <= nsig * np.where(sd > 0, sd, np.inf))
            if np.array_equal(new, m):
                break
            m = new
        return np.nanmean(np.where(m, a, np.nan), axis=axis)


def gap_surface(resid, cen, pitch, sigma, *, ncol=0, gap_frac=0.75, end_extent=3.0,
                min_rows=2):
    """Smooth background from the residual image ``resid`` (data - traces model)
    at the trace-free rows: at ``ncol`` sampled columns (0 = one per ~150
    columns, at least 7) the residual is averaged (sigma-clipped) over the
    column's bin and over every trace-free run; a curve through the run centres
    (cubic spline with >= 4 runs, linear with 2-3, constant with 1) gives the
    slit profile, and the curves are interpolated linearly along the
    dispersion. Returns (surface, n_runs at the middle column)."""
    from scipy.interpolate import CubicSpline
    ny, nx = resid.shape
    ncol = int(ncol) if ncol and ncol > 0 else int(max(7, nx // 150))
    ncol = min(ncol, nx)
    edges = np.linspace(0, nx, ncol + 1).astype(int)
    cx, curves, nmid = [], [], 0
    yy = np.arange(ny, dtype=float)
    for k in range(ncol):
        a, b = edges[k], max(edges[k + 1], edges[k] + 1)
        x = (a + b - 1) // 2
        prof = _clipped_mean(resid[:, a:b], axis=1)
        runs = [(i, j) for i, j in gap_runs(cen[:, x], ny, pitch, sigma, gap_frac=gap_frac,
                                            end_extent=end_extent) if j - i + 1 >= min_rows]
        if k == ncol // 2:
            nmid = len(runs)
        if not runs:
            continue
        ry = np.array([0.5 * (i + j) for i, j in runs])
        rv = np.array([np.nanmean(prof[i:j + 1]) for i, j in runs])
        ok = np.isfinite(rv)
        ry, rv = ry[ok], rv[ok]
        if ry.size == 0:
            continue
        if ry.size >= 4:
            curve = CubicSpline(ry, rv, bc_type="natural", extrapolate=True)(yy)
            curve = np.where(yy < ry[0], rv[0], np.where(yy > ry[-1], rv[-1], curve))
        elif ry.size >= 2:
            curve = np.interp(yy, ry, rv)
        else:
            curve = np.full(ny, rv[0])
        cx.append(float(x)); curves.append(curve)
    if not curves:
        return np.zeros((ny, nx)), 0
    curves = np.array(curves)
    if len(cx) == 1:
        return np.repeat(curves[0][:, None], nx, axis=1), nmid
    xs = np.arange(nx, dtype=float)
    out = np.empty((ny, nx))
    for j in range(ny):
        out[j] = np.interp(xs, cx, curves[:, j])
    return out, nmid


def extract_joint_gl(image, coeffs, model: GLModel, *, gain=1.0, read_noise=3.5,
                     background="gaps", bg_iter=2, bg_step=4, surface=None, reach=0.0, margin=0,
                     shift="none", shift_range=4.0, clip=0.0, ridge=1e-6, saturation=0.0,
                     chunk=96, fibermap=None, verbose=True):
    """Joint G+L extraction of every trace (see the module docstring).

    ``background``:

    * ``gaps`` (default) -- a smooth 2D background measured on the trace-free
      rows (slit gaps, slit ends) from the residual of the traces model, so the
      wing light in the gaps is not taken for background; solved and refined
      ``bg_iter`` times;
    * ``surface`` -- ``surface`` (ny, nx) is subtracted before the solve (the
      extraction's anchor-picked scattered-light surface);
    * ``none``;
    * ``constant`` | ``linear`` | ``quadratic`` -- a polynomial per group in
      the solve (the Paper II comb fit uses a constant). In a packed comb these
      terms trade off with a common offset or trend of the amplitudes, so they
      are only safe where groups contain gaps.

    ``reach``: 0 = the model's. ``margin``: 0 = enough neighbours to cover the
    reach. ``shift``: ``none`` | ``frame``. ``clip`` > 0 rejects pixels more
    than ``clip`` sigma from the model and solves again. Returns an RSS; its
    attributes ``neighbour_corr`` (nfib, nx; correlation with the next trace up
    the slit), ``joint_shift`` and ``background_image`` carry the diagnostics."""
    from ..containers import RSS
    if getattr(model, "kind", "") == "kernel":
        from .kernel import extract_joint_kernel
        return extract_joint_kernel(image, coeffs, model, gain=gain, read_noise=read_noise,
                                    background=background, bg_iter=bg_iter, bg_step=bg_step,
                                    surface=surface, reach=reach, margin=margin, shift=shift,
                                    shift_range=shift_range, clip=clip, ridge=ridge,
                                    saturation=saturation, chunk=chunk, fibermap=fibermap,
                                    verbose=verbose)
    data = np.asarray(image.data, float)
    ny, nx = data.shape
    bad = (np.asarray(image.mask, bool) if image.mask is not None
           else np.zeros(data.shape, bool))
    if saturation and saturation > 0:
        bad = bad | (data >= float(saturation))
    bad = bad | ~np.isfinite(data)
    data = np.where(np.isfinite(data), data, 0.0)
    coeffs = np.asarray(coeffs, float)
    nf = len(coeffs)
    if model.nfib != nf:
        raise ValueError(f"joint extraction: the G+L profile model has {model.nfib} traces, "
                         f"the trace has {nf}; calibrate the profile on a flat traced with the "
                         f"same settings")
    mode = str(background).strip().lower()
    bgo = bg_order_of(mode)
    cols = np.arange(nx)
    cen = np.array([np.polyval(c, cols) for c in coeffs])
    sig, dmu, fl, gam = model.params(cols)
    rd = model.disc(cols)
    cen = cen + dmu
    R = float(reach) if reach and reach > 0 else float(model.reach)
    order_sp = np.argsort(cen[:, nx // 2])
    pitch = float(np.median(np.diff(cen[order_sp, nx // 2])))
    groups = _groups(nf, model.segment)
    bgimg = np.zeros((ny, nx))
    if mode == "surface":
        if surface is None:
            if verbose:
                print("[extract] joint: background 'surface' but no surface given; none subtracted")
        else:
            bgimg = np.asarray(surface, float)

    dshift = 0.0
    if str(shift).lower() == "frame":
        mcols = model.cuts.get("columns")
        mcols = (np.asarray(mcols, int) if mcols is not None and len(mcols)
                 else np.linspace(50, nx - 51, 7).astype(int))
        dshift, per = measure_shift(np.where(bad, np.nan, data - bgimg), cen, sig, fl, gam, R,
                                    groups, order_sp, pitch, columns=mcols, srange=shift_range,
                                    bg_order=max(bgo, 0) if mode != "none" else -1, rd=rd)
        cen = cen + dshift
        if verbose:
            spread = f", spread {np.ptp(per):.2f}" if per.size > 1 else ""
            print(f"[extract] joint: traces shifted by {dshift:+.2f} rows to match the frame "
                  f"(median of {per.size} cuts{spread})")

    m = int(margin) if margin and margin > 0 else int(np.ceil((R + 0.5 * pitch) / pitch))
    kw = dict(gain=gain, read_noise=read_noise, bgo=bgo, clip=clip, ridge=ridge, chunk=chunk, rd=rd)
    smed = float(np.median(sig)) + (0.5 * float(np.median(rd)) if rd is not None else 0.0)
    nruns = 0
    if mode == "gaps":
        step = int(max(1, bg_step))
        solved = np.zeros(nx, bool); solved[::step] = True
        for it in range(int(max(1, bg_iter))):
            *_, Mimg = _solve_groups(data - bgimg, bad, cen, sig, fl, gam, R, groups, order_sp,
                                     m, pitch, want_model=True, bgimg=bgimg, col_step=step, **kw)
            resid = np.where(bad | ~solved[None, :], np.nan, data - bgimg - Mimg)
            # every background sample averages >= 24 solved columns, so its noise
            # (shared by all traces, not in the variance) stays negligible
            ncol = int(max(1, min(max(7, nx // 150), nx // (step * 24))))
            add, nruns = gap_surface(resid, cen, pitch, smed, ncol=ncol)
            bgimg = bgimg + add
        if verbose:
            print(f"[extract] joint: background from {nruns} trace-free runs (slit gaps and "
                  f"ends) at the middle column, {int(max(1, bg_iter))} refinement(s); "
                  f"median {np.median(bgimg):.1f} counts")
        if nruns == 0 and verbose:
            print("[extract] joint: WARNING no trace-free rows found; background left at zero "
                  "(set extract.joint_background to surface or constant)")
    flux, fvar, corr, fmask, nclip, _ = _solve_groups(data - bgimg, bad, cen, sig, fl, gam, R,
                                                       groups, order_sp, m, pitch,
                                                       want_model=False, bgimg=bgimg, **kw)
    rss = RSS(flux=flux, var=fvar, mask=fmask if image.mask is not None else None,
              fibermap=fibermap, header=image.header.copy())
    try:
        rss.header["EXTRMETH"] = ("joint-gl", "fibra extraction method")
        rss.header["JNTREACH"] = (round(R, 2), "joint: profile normalised within +- rows")
        rss.header["JNTSHIFT"] = (round(dshift, 3), "joint: rigid trace shift applied (rows)")
        rss.header["JNTBG"] = (mode, "joint: background")
        if model.cuts.get("disc_trace") is not None and rd is not None:
            rss.header["JNTDISC"] = ("trace" if int(model.cuts["disc_trace"]) else "slit",
                                     "joint: disc radius per trace or along the slit")
        if model.cuts.get("flagged") is not None:
            fg = np.asarray(model.cuts["flagged"], int)
            rss.header["JNTFLAG"] = (int(fg.size), "joint: traces with a flat residual above limit")
            rss.header["JNTFRES"] = (float(model.cuts.get("flag_resid", 0.0)),
                                     "joint: flat residual limit (fraction of peak)")
            if fg.size:
                txt = ",".join(str(i + 1) for i in fg)
                rss.header["JNTFLAGS"] = (txt[:60] + ("..." if len(txt) > 60 else ""),
                                          "joint: flagged traces (from 1)")
    except Exception:
        pass
    rss = rss.log(f"extract joint G+L (Paper II): {model.summary()}; background {mode}, "
                  f"margin {m}, shift {dshift:+.2f}"
                  f"{f', clip {clip:g} sigma ({nclip} px)' if clip and clip > 0 else ''}")
    rss.neighbour_corr = corr
    rss.joint_shift = dshift
    rss.background_image = bgimg
    if verbose:
        nz = corr[np.abs(corr) > 0]
        med = float(np.median(nz)) if nz.size else 0.0
        print(f"[extract] joint G+L: {nf} traces in {len(groups)} groups (+-{m} margin traces), "
              f"reach +-{R:.0f} rows; median correlation with the next trace {med:+.3f}")
    return rss


# ---------------------------------------------------------------------------
# QA
# ---------------------------------------------------------------------------
def save_qa(model: GLModel, path: str, *, plate: float = 0.0) -> Optional[str]:
    """Four panels: core sigma, f_l, gamma (per cut) against slit position, and
    the residual rms per group; written to ``path`` (PNG). Returns the path or
    None when matplotlib is missing."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None
    c = model.cuts
    if not c:
        return None
    cols = np.asarray(c["columns"]); order_sp = np.asarray(c["order"])
    edges = np.asarray(c["group_edges"])
    gpos = edges.mean(axis=1)
    pos = np.empty(len(order_sp), int); pos[order_sp] = np.arange(len(order_sp))
    okabe = ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7", "#000000"]
    slit = c.get("mid_prof") is not None and np.size(c.get("mid_prof")) > 1
    if slit:
        fig = plt.figure(figsize=(10, 10), constrained_layout=True)
        gs = fig.add_gridspec(4, 2, height_ratios=[1, 1, 1.1, 0.45])
        ax = np.array([[fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])],
                       [fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]])
        axs = fig.add_subplot(gs[2, :]); axr = fig.add_subplot(gs[3, :], sharex=axs)
        d = np.asarray(c["mid_prof"], float); mm = np.asarray(c["mid_model"], float)
        yy = np.arange(d.size)
        pk = np.nanmax(d)
        axs.semilogy(yy, np.clip(d / pk, 1e-5, None), color="#000000", lw=0.6, label="flat cut")
        axs.semilogy(yy, np.clip(mm / pk, 1e-5, None), color="#D55E00", lw=0.6,
                     label="whole-slit model")
        mid = len(cols) // 2
        hp = np.asarray(c["halo"])[mid] if "halo" in c else None
        if hp is not None:
            axs.set_title(f"whole-slit model at x={cols[mid]}: halo f_m {hp[0]:.4f}, gamma_m "
                          f"{hp[1]:.0f} rows, constant {hp[2]:.1f}, residual rms {100 * hp[3]:.2f}% "
                          f"of peak", fontsize=8)
        axs.set_ylabel("counts / peak"); axs.legend(fontsize=7)
        axr.plot(yy, 100 * (d - mm) / pk, color="#0072B2", lw=0.5)
        axr.axhline(0, color="#999999", lw=0.5)
        axr.set_ylabel("residual (% peak)"); axr.set_xlabel("row")
    else:
        fig, ax = plt.subplots(2, 2, figsize=(10, 6.5), constrained_layout=True)
    for i, x in enumerate(cols):
        col = okabe[i % len(okabe)]
        ax[0, 0].plot(pos, c["sigma"][i], ".", ms=2.5, color=col, label=f"x={x}")
        ax[0, 1].plot(gpos, c["group_fl"][i], "o-", ms=3, color=col)
        ax[1, 0].plot(gpos, c["group_gamma"][i], "o-", ms=3, color=col)
        ax[1, 1].plot(gpos, 100 * c["group_rms"][i], "o-", ms=3, color=col)
    sig, _, fl, gam = model.params(cols)
    ax[0, 0].set_ylabel("core sigma (rows)")
    ax[0, 1].set_ylabel("wing peak ratio f_l")
    ax[1, 0].set_ylabel("wing gamma (rows)")
    ax[1, 1].set_ylabel("residual rms (% of peak)")
    for a in ax.ravel():
        a.set_xlabel("trace (slit order)")
    if slit and "slit_fl" in c:                  # per-trace wings of the whole-slit fits
        for i, x in enumerate(cols):
            col = okabe[i % len(okabe)]
            ax[0, 1].plot(pos[order_sp], np.asarray(c["slit_fl"])[i][order_sp], "-", lw=0.8, color=col)
            ax[1, 0].plot(pos[order_sp], np.asarray(c["slit_gamma"])[i][order_sp], "-", lw=0.8, color=col)
    ax[0, 0].legend(fontsize=7, ncol=2, markerscale=3)
    fig.suptitle(f"G+L profile model ({model.wings} wings): {model.summary()}", fontsize=9)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path
