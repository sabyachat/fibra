"""Joint extraction with a convolution kernel calibrated on the flat
(``extract.joint_model: kernel``).

The cross-dispersion cut of the flat at a column is modelled as the trace
positions -- a delta function of free amplitude at each trace centre --
convolved with a kernel, plus a low-order background:

    F(y) = sum_i A_i K_z(i)(y - c_i - dmu_i) + B(y).

The kernel is not a parametric profile: it is a sampled function on a grid of
``1/oversample`` rows over +- ``reach`` rows (the effective, pixel-sampled
profile), so it follows whatever shape the fibre image has -- a flat-topped
core, wings, or a shoulder on a single side. The kernel varies along the slit
as a Legendre series in the slit position s of the trace (``slit_order``):
K(u; s) = sum_m P_m(s) K_m(u), each K_m a sampled function; a trace's kernel
is normalised to unit integral. The asymmetry of SMI fibre images grows toward
both slit ends with opposite sign, which a series of order 3-4 follows. A
series rather than independent kernels per slit zone matters: in a regular
comb of nearly equal amplitudes, light at a neighbour's position (+- a pitch)
cannot be told from that neighbour's own amplitude, and only the traces beside
the slit gaps and at the slit ends, where that light would fall on empty
rows, constrain it; a series shares their constraint with the whole slit.
Traces at different sub-pixel phases sample the kernel at different points,
which is what makes a sampled kernel solvable; a second-difference penalty
keeps it smooth where the phases are sparse.

The fit at every cut alternates linear solves:

1. the amplitudes (and the background), the kernels held;
2. the kernels (and the background), the amplitudes held; each kernel is then
   renormalised to unit integral;
3. every few iterations, a centre offset per trace (linearised in the
   derivative of its kernel), with its smooth part along the slit (the slit
   series) removed, since the kernel absorbs a shift that varies smoothly
   along the slit.

With ``per_trace`` (the default) the kernels of all traces are then fitted
together at the cut, in a single linear solve with the amplitudes held: every
trace's kernel is its series kernel plus a correction of its own, smoothed
like the series and pulled toward it (``trace_pull``); amplitudes and kernels
are solved in turn three times. The pull is what makes the solve determinate:
light at a neighbour's position cannot be told from that neighbour's
amplitude in a regular comb, and without the pull the kernels take the flat's
noise and trade light with the neighbours.

The kernels and offsets are stored per cut and interpolated linearly along the
dispersion. The science (and the flat itself) is extracted with the stored
kernels: at every column the amplitudes of all traces of a group are solved
together by weighted least squares (the solver of the Gaussian + Lorentzian
joint, :mod:`fibra.core.glcomb`), the kernel shapes held, so the amplitudes are
the only free parameters.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class KernelModel:
    """Kernels calibrated on the flat (module docstring)."""
    columns: np.ndarray                 # (ncut,) cut columns
    kern: np.ndarray                    # (ncut, slit_order + 1, nk) Legendre coefficient kernels along the slit
    zone_rank: np.ndarray               # unused (kept for the file format); empty
    rank: np.ndarray                    # (nf,) slit rank of every trace (0 = lowest row)
    dmu: np.ndarray                     # (ncut, nf) centre offset of every trace from its trace polynomial
    reach: float                        # kernel defined within +- reach rows
    oversample: int                     # kernel samples per row
    segment: int = 16                   # traces per solve group in the extraction
    resid: Optional[np.ndarray] = None  # (ncut, nf) residual rms around each trace, fraction of the cut peak
    rms: Optional[np.ndarray] = None    # (ncut,) residual rms of the cut model, fraction of the peak
    bg_order: int = 2
    source: str = ""
    cuts: dict = field(default_factory=dict)
    kind: str = "kernel"
    tkern: Optional[np.ndarray] = None  # (ncut, nf, nk) per-trace kernels (per_trace fit), unit integral

    @property
    def nfib(self) -> int:
        return int(self.rank.size)

    def __len__(self):
        return self.nfib

    @property
    def grid(self) -> np.ndarray:
        nk = self.kern.shape[-1]
        return -self.reach + np.arange(nk) / float(self.oversample)

    def zone_weights(self) -> np.ndarray:
        """(nf, slit_order + 1) Legendre values P_m(s) of every trace's slit
        position s."""
        return _slit_basis(self.rank, self.kern.shape[1] - 1)

    def trace_kernels(self, ic: int) -> np.ndarray:
        """(nf, nk) unit-integral kernels of every trace at cut ``ic``."""
        if self.tkern is not None:
            return self.tkern[ic]
        return _unit(self.zone_weights() @ self.kern[ic], self.oversample)

    def _col_weights(self, cols):
        c = np.asarray(self.columns, float)
        x = np.asarray(cols, float)
        if c.size == 1:
            return np.zeros(x.size, int), np.zeros(x.size, int), np.zeros(x.size)
        j = np.clip(np.searchsorted(c, x) - 1, 0, c.size - 2)
        t = np.clip((x - c[j]) / (c[j + 1] - c[j]), 0.0, 1.0)
        return j, j + 1, t

    def offsets(self, cols) -> np.ndarray:
        """(nf, ncol) centre offset of every trace at ``cols``."""
        a, b, t = self._col_weights(cols)
        return (self.dmu[a] * (1 - t)[:, None] + self.dmu[b] * t[:, None]).T

    def kernels_at(self, cols, traces) -> np.ndarray:
        """(ncol, ntr, nk) kernels of ``traces`` at ``cols`` (linear in the
        column between cuts)."""
        a, b, t = self._col_weights(cols)
        if self.tkern is not None:
            tr = np.asarray(traces, int)
            return (self.tkern[a][:, tr] * (1 - t)[:, None, None]
                    + self.tkern[b][:, tr] * t[:, None, None])
        W = self.zone_weights()[np.asarray(traces, int)]           # (ntr, nz)
        Ka = _unit(np.einsum("tz,czk->ctk", W, self.kern[a]), self.oversample)
        Kb = _unit(np.einsum("tz,czk->ctk", W, self.kern[b]), self.oversample)
        return Ka * (1 - t)[:, None, None] + Kb * t[:, None, None]

    def profile(self, dy, traces, cols) -> np.ndarray:
        """Unit-integral profile values at offsets ``dy`` (ncol, nrow, ntr)
        from the centres of ``traces`` at ``cols``: the stored kernels,
        linearly interpolated in the offset; zero beyond +- reach."""
        K = self.kernels_at(cols, traces)                         # (nc, ns, nk)
        return _eval_kernel(K, np.asarray(dy, float), self.reach, self.oversample)

    def sigma_equiv(self) -> float:
        """Median rms width of the traces' kernels (rows), for the trace-free-row
        definitions of the background."""
        u = self.grid
        k = np.concatenate([self.trace_kernels(i) for i in range(self.columns.size)])
        with np.errstate(all="ignore"):
            m1 = (k * u).sum(1) / k.sum(1)
            m2 = (k * u ** 2).sum(1) / k.sum(1) - m1 ** 2
        return float(np.sqrt(np.nanmedian(np.clip(m2, 1e-6, None))))

    def asymmetry(self) -> np.ndarray:
        """(ncut, nf) first moment of every trace's kernel (rows): its shift
        of light toward higher (positive) or lower rows from the centre."""
        u = self.grid
        k = np.array([self.trace_kernels(i) for i in range(self.columns.size)])
        with np.errstate(all="ignore"):
            return (k * u).sum(-1) / k.sum(-1)

    def summary(self) -> str:
        rr = "" if self.rms is None else f", residual rms median {100 * np.nanmedian(self.rms):.2f}% of peak"
        per = ", a kernel per trace" if self.tkern is not None else ""
        return (f"kernel model: {self.nfib} traces{per}, slit order {self.kern.shape[1] - 1}, {self.columns.size} cuts, "
                f"+-{self.reach:g} rows at {self.oversample} samples/row{rr}")

    def save(self, path: str) -> str:
        np.savez_compressed(path, kind="kernel", columns=self.columns, kern=self.kern,
                            zone_rank=self.zone_rank, rank=self.rank, dmu=self.dmu,
                            reach=self.reach, oversample=self.oversample, segment=self.segment,
                            resid=self.resid if self.resid is not None else np.zeros(0),
                            rms=self.rms if self.rms is not None else np.zeros(0),
                            bg_order=self.bg_order, source=self.source,
                            tkern=self.tkern if self.tkern is not None else np.zeros(0),
                            **{f"cut_{k}": np.asarray(v) for k, v in self.cuts.items()})
        return path

    @classmethod
    def load(cls, path: str) -> "KernelModel":
        z = np.load(path, allow_pickle=False)
        if "kind" not in z.files or str(z["kind"]) != "kernel":
            raise ValueError(f"{path} is not a kernel profile model")
        cuts = {k[4:]: z[k] for k in z.files if k.startswith("cut_")}
        res = z["resid"] if z["resid"].size else None
        rms = z["rms"] if z["rms"].size else None
        return cls(columns=z["columns"], kern=z["kern"], zone_rank=z["zone_rank"], rank=z["rank"],
                   dmu=z["dmu"], reach=float(z["reach"]), oversample=int(z["oversample"]),
                   segment=int(z["segment"]), resid=res, rms=rms, bg_order=int(z["bg_order"]),
                   source=str(z["source"]), cuts=cuts,
                   tkern=(z["tkern"] if "tkern" in z.files and z["tkern"].size else None))


def is_kernel_model(model) -> bool:
    return getattr(model, "kind", "") == "kernel"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _slit_basis(rank, order):
    """(nf, order + 1) Legendre values of the slit position s = 2 rank /
    (nf - 1) - 1 of every trace."""
    from numpy.polynomial import legendre as L
    rank = np.asarray(rank, float)
    n = rank.size
    s = 2.0 * rank / max(n - 1, 1) - 1.0
    return L.legvander(s, int(order))


def _unit(K, os_):
    """Kernels along the last axis normalised to unit integral."""
    I = K.sum(-1, keepdims=True) / float(os_)
    return K / np.where(np.abs(I) > 0, I, 1.0)


def _eval_kernel(K, dy, reach, os_):
    """K (nc, ns, nk) sampled on -reach + k/os; dy (nc, nr, ns). Linear
    interpolation; zero outside the grid."""
    nk = K.shape[-1]
    x = (dy + reach) * os_
    i0 = np.floor(x).astype(int)
    f = x - i0
    inside = (i0 >= 0) & (i0 < nk - 1)
    i0c = np.clip(i0, 0, nk - 2)
    Kt = np.swapaxes(K, 1, 2)                                     # (nc, nk, ns)
    v0 = np.take_along_axis(Kt, i0c, axis=1)
    v1 = np.take_along_axis(Kt, i0c + 1, axis=1)
    return np.where(inside, v0 * (1 - f) + v1 * f, 0.0)


def _leg_rows(rows, lo, hi, order):
    from numpy.polynomial import legendre as L
    t = 2.0 * (rows - lo) / max(hi - lo, 1.0) - 1.0
    return L.legvander(t, order) if order >= 0 else np.zeros((rows.size, 0))


def _kernel_vals(kz, u, reach, os_):
    """Kernel samples kz (nk,) at offsets u (any shape)."""
    nk = kz.size
    x = (u + reach) * os_
    i0 = np.floor(x).astype(int)
    f = x - i0
    inside = (i0 >= 0) & (i0 < nk - 1)
    i0c = np.clip(i0, 0, nk - 2)
    return np.where(inside, kz[i0c] * (1 - f) + kz[i0c + 1] * f, 0.0)


def _second_diff(n):
    import scipy.sparse as sp
    if n < 3:
        return sp.csr_matrix((0, n))
    e = np.ones(n)
    return sp.diags([e[:-2], -2 * e[:-2], e[:-2]], [0, 1, 2], shape=(n - 2, n))


# ---------------------------------------------------------------------------
# calibration on the flat
# ---------------------------------------------------------------------------
def fit_cut(prof, cen, *, reach, oversample=2, slit_order=4, bg_order=2, smooth=0.1,
            wing_smooth=10.0, iters=8, centre_every=2, read_noise=3.5, sigma0=None, dmu0=None,
            kern0=None, per_trace=False, trace_pull=1.0, trace_iters=3):
    """Kernel fit of a single cut (module docstring). ``cen`` the trace
    centres at the cut (any order). ``per_trace``: after the series fit, a
    kernel for every trace, all fitted together in a single linear solve with
    the amplitudes held, each pulled toward its series kernel with weight
    ``trace_pull`` (relative to the data) and smoothed like the series;
    ``trace_iters`` rounds of kernels and amplitudes. Returns dict(kern
    (slit_order + 1, nk), tkern (nf, nk) or None, rank, dmu (nf,), amp (nf,),
    bg (ny,), model (ny,), rms)."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve
    prof = np.asarray(prof, float)
    ny = prof.size
    cen = np.asarray(cen, float)
    nf = cen.size
    order = np.argsort(cen)
    rank = np.empty(nf); rank[order] = np.arange(nf)
    W = _slit_basis(rank, int(min(slit_order, max(nf - 2, 0))))  # (nf, nz)
    nz = W.shape[1]
    zone_rank = np.zeros(0)
    os_ = int(max(1, oversample))
    R = float(reach)
    nk = int(round(2 * R * os_)) + 1
    u = -R + np.arange(nk) / os_
    lo = int(max(0, np.floor(cen.min() - R - 2))); hi = int(min(ny - 1, np.ceil(cen.max() + R + 2)))
    rows = np.arange(lo, hi + 1, dtype=float)
    z = prof[lo:hi + 1]
    ok = np.isfinite(z)
    zf = np.where(ok, z, 0.0)
    w = np.where(ok, 1.0 / np.sqrt(np.clip(zf, 0.0, None) + read_noise ** 2), 0.0)
    nr = rows.size
    Lb = _leg_rows(rows, lo, hi, int(bg_order))
    nb = Lb.shape[1]
    if kern0 is not None:
        K = np.array(kern0, float)
    else:
        s0 = float(sigma0) if sigma0 else 2.0
        g = np.exp(-0.5 * (u / s0) ** 2)
        K = np.zeros((nz, nk)); K[0] = g / (g.sum() / os_)
    dmu = np.zeros(nf) if dmu0 is None else np.array(dmu0, float)
    # trace windows (rows within +- R of each trace)
    win = [np.where(np.abs(rows - c) <= R)[0] for c in cen]
    D2 = _second_diff(nk)
    # the penalty grows beyond half a pitch: light at a neighbour's position
    # trades off against that neighbour's amplitude, so the wings are kept
    # smooth rather than free there
    pitch = float(np.median(np.diff(np.sort(cen)))) if nf > 1 else R
    uc = u[1:-1] if nk >= 3 else u
    wpen = 1.0 + float(wing_smooth) * np.clip(np.abs(uc) / (0.5 * pitch) - 1.0, 0.0, None) ** 2
    D2 = __import__("scipy.sparse", fromlist=["diags"]).diags(np.sqrt(wpen)) @ D2 if nk >= 3 else D2
    amp = np.zeros(nf); bgc = np.zeros(nb)

    Kt_own = None                                                 # per-trace kernels, when fitted

    def trace_kernels():
        if Kt_own is not None:
            return Kt_own
        return _unit(W @ K, os_)                                  # (nf, nk)

    def design_amp(Kt):
        ri, ci, vv = [], [], []
        for i in range(nf):
            r = win[i]
            if r.size == 0:
                continue
            ri.append(r); ci.append(np.full(r.size, i))
            vv.append(_kernel_vals(Kt[i], rows[r] - cen[i] - dmu[i], R, os_))
        A = sp.csr_matrix((np.concatenate(vv), (np.concatenate(ri), np.concatenate(ci))),
                          shape=(nr, nf))
        return sp.hstack([A, sp.csr_matrix(Lb)]).tocsr()

    def wls(A, ridge_rows=None, ridge=1e-9):
        Aw = sp.diags(w) @ A
        N = (Aw.T @ Aw).tocsc()
        rhs = Aw.T @ (w * zf)
        if ridge_rows is not None:
            N = N + ridge_rows
        dg = N.diagonal()
        N = N + sp.diags(ridge * (dg.max() if dg.size else 1.0) * np.ones(N.shape[0]))
        return spsolve(N, rhs)

    def solve_amp():
        nonlocal amp, bgc
        A = design_amp(trace_kernels())
        x = wls(A)
        amp, bgc = x[:nf], x[nf:]

    def solve_kernel():
        nonlocal K, bgc
        Iold = (W @ K).sum(1) / os_                               # the amplitudes refer to unit kernels
        Iold = np.where(np.abs(Iold) > 0, Iold, 1.0)
        ri, ci, vv = [], [], []
        for i in range(nf):
            r = win[i]
            if r.size == 0 or amp[i] == 0:
                continue
            x = (rows[r] - cen[i] - dmu[i] + R) * os_
            i0 = np.floor(x).astype(int); f = x - i0
            good = (i0 >= 0) & (i0 < nk - 1)
            r, i0, f = r[good], i0[good], f[good]
            for zz in range(nz):
                a = amp[i] * W[i, zz] / Iold[i]
                ri += [r, r]; ci += [zz * nk + i0, zz * nk + i0 + 1]; vv += [a * (1 - f), a * f]
        A = sp.csr_matrix((np.concatenate(vv), (np.concatenate(ri), np.concatenate(ci))),
                          shape=(nr, nz * nk))
        A = sp.hstack([A, sp.csr_matrix(Lb)]).tocsr()
        Aw = sp.diags(w) @ A
        N = (Aw.T @ Aw).tocsc()
        scale = float(np.median(N.diagonal()[:nz * nk][N.diagonal()[:nz * nk] > 0])) \
            if (N.diagonal()[:nz * nk] > 0).any() else 1.0
        P = sp.block_diag([D2] * nz + [sp.csr_matrix((0, nb))]) if nk >= 3 else None
        reg = (float(smooth) * scale) * (P.T @ P) if P is not None else 0
        # the kernel ends held near zero
        endw = np.zeros(nz * nk + nb)
        for zz in range(nz):
            endw[zz * nk] = endw[zz * nk + nk - 1] = scale
        x = spsolve((N + reg + sp.diags(endw + 1e-9 * scale)).tocsc(), Aw.T @ (w * zf))
        Kn = x[:nz * nk].reshape(nz, nk)
        bgc = x[nz * nk:]
        nrm = Kn[0].sum() / os_
        K = Kn / (nrm if abs(nrm) > 0 else 1.0)

    def solve_centres():
        nonlocal dmu
        Kt = trace_kernels()
        dK = np.gradient(Kt, 1.0 / os_, axis=1)
        ri, ci, vv = [], [], []
        for i in range(nf):
            r = win[i]
            if r.size == 0:
                continue
            uu = rows[r] - cen[i] - dmu[i]
            ri += [r, r]; ci += [np.full(r.size, i), np.full(r.size, nf + i)]
            vv += [_kernel_vals(Kt[i], uu, R, os_), _kernel_vals(dK[i], uu, R, os_)]
        A = sp.csr_matrix((np.concatenate(vv), (np.concatenate(ri), np.concatenate(ci))),
                          shape=(nr, 2 * nf))
        A = sp.hstack([A, sp.csr_matrix(Lb)]).tocsr()
        x = wls(A)
        a, b = x[:nf], x[nf:2 * nf]
        with np.errstate(all="ignore"):
            d = np.where(a > 0, -b / a, 0.0)
        d = np.clip(np.nan_to_num(d), -0.5, 0.5)
        dmu = dmu + d
        # a shift that varies smoothly along the slit belongs to the kernel
        coef, *_ = np.linalg.lstsq(W, dmu, rcond=None)
        dmu = dmu - W @ coef
        dmu = np.clip(dmu, -0.5 * R, 0.5 * R)

    solve_amp()
    for it in range(int(iters)):
        solve_kernel()
        solve_amp()
        if centre_every and (it + 1) % int(centre_every) == 0 and it + 1 < int(iters):
            solve_centres()
            solve_amp()
    if per_trace:
        # all traces' kernels in a single solve: K_i = series_i + D_i, the
        # amplitudes held; a pull of each D_i toward zero (the series) and the
        # series' smoothing keep the light at a neighbour's position, which
        # the comb alone cannot assign, near the series' value
        base = _unit(W @ K, os_)
        Kt_own = base.copy()
        Dw = D2.tocsr() if nk >= 3 else None
        for _ in range(int(max(1, trace_iters))):
            ri, ci, vv = [], [], []
            for i in range(nf):
                r = win[i]
                if r.size == 0 or amp[i] == 0:
                    continue
                x = (rows[r] - cen[i] - dmu[i] + R) * os_
                i0 = np.floor(x).astype(int); f = x - i0
                good = (i0 >= 0) & (i0 < nk - 1)
                r, i0, f = r[good], i0[good], f[good]
                ri += [r, r]; ci += [i * nk + i0, i * nk + i0 + 1]
                vv += [amp[i] * (1 - f), amp[i] * f]
            A = sp.csr_matrix((np.concatenate(vv), (np.concatenate(ri), np.concatenate(ci))),
                              shape=(nr, nf * nk))
            # data minus the series model and the background: the D_i fit the remainder
            Ab = design_amp(base)
            resid0 = zf - Ab @ np.r_[amp, bgc]
            Aw = sp.diags(w) @ A
            N = (Aw.T @ Aw).tocsc()
            dg = N.diagonal()
            scale = float(np.median(dg[dg > 0])) if (dg > 0).any() else 1.0
            reg = sp.diags(np.full(nf * nk, float(trace_pull) * scale))
            if Dw is not None:
                P = sp.block_diag([Dw] * nf)
                reg = reg + (float(smooth) * scale) * (P.T @ P)
            endw = np.zeros(nf * nk)
            endw[0::nk] = endw[nk - 1::nk] = scale
            dx = spsolve((N + reg + sp.diags(endw)).tocsc(), Aw.T @ (w * resid0))
            Kt_own = _unit(base + dx.reshape(nf, nk), os_)
            solve_amp()
    A = design_amp(trace_kernels())
    model_c = A @ np.r_[amp, bgc]
    model = np.zeros(ny); model[lo:hi + 1] = model_c
    bg = np.zeros(ny); bg[lo:hi + 1] = Lb @ bgc if nb else 0.0
    pk = float(np.nanmax(prof))
    rms = float(np.sqrt(np.nanmean(np.where(ok, z - model_c, np.nan) ** 2))) / pk if pk > 0 else np.nan
    return dict(kern=K, tkern=Kt_own, zone_rank=zone_rank, rank=rank, dmu=dmu, amp=amp, bg=bg,
                model=model, rms=rms)


def fit_flat(data, coeffs, *, ncuts=9, half=10, reach=0.0, oversample=2, slit_order=4, bg_order=2,
             smooth=0.1, iters=8, segment=16, mask=None, read_noise=3.5, source="",
             flag_resid=0.025, per_trace=True, trace_pull=1.0, verbose=True) -> KernelModel:
    """Calibrate the kernels on the flat at ``ncuts`` columns (each the median
    of ``2 half + 1`` columns). ``reach``: kernel half-extent in rows, 0 =
    the median trace spacing (light beyond it falls to the background; a
    longer kernel puts light at the neighbours' positions, where the flat
    cannot tell it from their amplitudes away from the slit gaps and ends). Traces whose residual (rms within half a
    spacing, fraction of the cut peak, median over cuts) exceeds
    ``flag_resid`` are listed in ``cuts['flagged']``. ``per_trace``: a kernel
    for every trace at every cut, all fitted together (:func:`fit_cut`),
    pulled toward the slit series with weight ``trace_pull``."""
    from .glcomb import _fwhm_sigma, trace_residuals
    d = np.asarray(data, float)
    if mask is not None:
        d = np.where(np.asarray(mask, bool), np.nan, d)
    ny, nx = d.shape
    coeffs = np.asarray(coeffs, float)
    nf = len(coeffs)
    if nf < 2:
        raise ValueError("kernel model needs at least two traces")
    cm = np.array([np.polyval(c, nx // 2) for c in coeffs])
    pitch = float(np.median(np.diff(np.sort(cm))))
    R = float(reach) if reach and reach > 0 else pitch
    cols = np.unique(np.linspace(half + 1, nx - half - 2, int(max(1, ncuts))).round().astype(int))
    KK, DM, RS, RES, TK = [], [], [], [], []
    zr = rk = None
    kprev = None
    for ic, x in enumerate(cols):
        with np.errstate(all="ignore"):
            prof = np.nanmedian(d[:, max(0, x - half):min(nx, x + half + 1)], axis=1)
        cen = np.array([np.polyval(c, x) for c in coeffs])
        s0 = _fwhm_sigma(np.nan_to_num(prof), np.sort(cen))
        r = fit_cut(prof, cen, reach=R, oversample=oversample, slit_order=slit_order, bg_order=bg_order,
                    smooth=smooth, iters=iters, read_noise=read_noise, sigma0=s0, kern0=kprev,
                    per_trace=per_trace, trace_pull=trace_pull)
        kprev = r["kern"]
        KK.append(r["kern"]); DM.append(r["dmu"]); RS.append(r["rms"]); TK.append(r["tkern"])
        RES.append(trace_residuals(prof, r["model"], cen + r["dmu"], pitch))
        zr, rk = r["zone_rank"], r["rank"]
        if verbose:
            print(f"[kernel] cut x={x}: kernel of slit order {r['kern'].shape[0] - 1}, residual rms "
                  f"{100 * r['rms']:.2f}% of peak, centre offsets rms "
                  f"{np.sqrt(np.mean(r['dmu'] ** 2)):.3f} rows")
    model = KernelModel(columns=cols, kern=np.array(KK), zone_rank=zr, rank=rk, dmu=np.array(DM),
                        reach=R, oversample=int(oversample), segment=int(segment),
                        resid=np.array(RES), rms=np.array(RS), bg_order=int(bg_order),
                        source=str(source),
                        tkern=np.array(TK) if per_trace else None)
    with np.errstate(all="ignore"):
        tres = np.nanmedian(model.resid, axis=0)
    flagged = np.where(np.isfinite(tres) & (tres > float(flag_resid)))[0]
    model.cuts["flagged"] = flagged.astype(int)
    model.cuts["flag_resid"] = np.array(float(flag_resid))
    model.cuts["columns"] = cols
    if verbose:
        asy = model.asymmetry()
        print(f"[kernel] {model.summary()}; first moment of the traces' kernels "
              f"{np.nanmin(asy):+.2f} to {np.nanmax(asy):+.2f} rows; {flagged.size} trace(s) "
              f"with a residual above {100 * flag_resid:.1f}%"
              + (f": {', '.join(str(i + 1) for i in flagged[:20])}" if flagged.size else ""))
    return model


# ---------------------------------------------------------------------------
# extraction
# ---------------------------------------------------------------------------
def extract_joint_kernel(image, coeffs, model: KernelModel, *, gain=1.0, read_noise=3.5,
                         background="gaps", bg_iter=2, bg_step=4, surface=None, reach=0.0,
                         margin=0, shift="none", shift_range=4.0, clip=0.0, ridge=1e-6,
                         saturation=0.0, chunk=96, fibermap=None, verbose=True):
    """Extract every trace with the stored kernels (module docstring): at every
    column the amplitudes of all traces of a group are the only free
    parameters (plus a background polynomial per group with ``background`` =
    constant | linear | quadratic). ``background`` gaps | surface | none as in
    :func:`fibra.core.glcomb.extract_joint_gl`. ``reach`` is the model's (the
    kernel's extent); ``shift`` must be none (register the traces with the
    traceflex stage instead)."""
    from ..containers import RSS
    from . import glcomb as gc
    data = np.asarray(image.data, float)
    ny, nx = data.shape
    bad = (np.asarray(image.mask, bool) if image.mask is not None else np.zeros(data.shape, bool))
    if saturation and saturation > 0:
        bad = bad | (data >= float(saturation))
    bad = bad | ~np.isfinite(data)
    data = np.where(np.isfinite(data), data, 0.0)
    coeffs = np.asarray(coeffs, float)
    nf = len(coeffs)
    if model.nfib != nf:
        raise ValueError(f"kernel extraction: the kernel model has {model.nfib} traces, the trace "
                         f"has {nf}; calibrate the kernels on a flat traced with the same settings")
    if str(shift).lower() not in ("none", ""):
        if verbose:
            print("[extract] joint kernel: joint_shift is not used with the kernel model "
                  "(the traceflex stage registers the traces)")
    mode = str(background).strip().lower()
    bgo = gc.bg_order_of(mode)
    cols = np.arange(nx)
    cen = np.array([np.polyval(c, cols) for c in coeffs]) + model.offsets(cols)
    R = float(model.reach)
    order_sp = np.argsort(cen[:, nx // 2])
    pitch = float(np.median(np.diff(cen[order_sp, nx // 2])))
    groups = gc._groups(nf, model.segment)
    bgimg = np.zeros((ny, nx))
    if mode == "surface":
        if surface is None:
            if verbose:
                print("[extract] joint kernel: background 'surface' but no surface given; none subtracted")
        else:
            bgimg = np.asarray(surface, float)
    m = int(margin) if margin and margin > 0 else int(np.ceil((R + 0.5 * pitch) / pitch))
    dummy = np.zeros_like(cen)

    def prof(dy, S, xs):
        return model.profile(dy, S, xs)

    kw = dict(gain=gain, read_noise=read_noise, bgo=bgo, clip=clip, ridge=ridge, chunk=chunk,
              profile=prof)
    smed = model.sigma_equiv()
    nruns = 0
    if mode == "gaps":
        step = int(max(1, bg_step))
        solved = np.zeros(nx, bool); solved[::step] = True
        for it in range(int(max(1, bg_iter))):
            *_, Mimg = gc._solve_groups(data - bgimg, bad, cen, dummy, dummy, dummy, R, groups,
                                        order_sp, m, pitch, want_model=True, bgimg=bgimg,
                                        col_step=step, **kw)
            resid = np.where(bad | ~solved[None, :], np.nan, data - bgimg - Mimg)
            ncol = int(max(1, min(max(7, nx // 150), nx // (step * 24))))
            add, nruns = gc.gap_surface(resid, cen, pitch, smed, ncol=ncol)
            bgimg = bgimg + add
        if verbose:
            print(f"[extract] joint kernel: background from {nruns} trace-free runs, "
                  f"{int(max(1, bg_iter))} refinement(s); median {np.median(bgimg):.1f} counts")
    flux, fvar, corr, fmask, nclip, _ = gc._solve_groups(data - bgimg, bad, cen, dummy, dummy,
                                                         dummy, R, groups, order_sp, m, pitch,
                                                         want_model=False, bgimg=bgimg, **kw)
    rss = RSS(flux=flux, var=fvar, mask=fmask if image.mask is not None else None,
              fibermap=fibermap, header=image.header.copy())
    try:
        rss.header["EXTRMETH"] = ("joint-kernel", "fibra extraction method")
        rss.header["JNTREACH"] = (round(R, 2), "joint: kernel defined within +- rows")
        rss.header["JNTBG"] = (mode, "joint: background")
        rss.header["JNTKORD"] = (int(model.kern.shape[1] - 1), "joint: kernel slit order")
        rss.header["JNTKCUTS"] = (int(model.columns.size), "joint: kernel cuts along the dispersion")
        if model.rms is not None:
            rss.header["JNTKRMS"] = (round(float(np.nanmedian(model.rms)), 5),
                                     "joint: kernel fit residual of the flat (peak)")
        fg = np.asarray(model.cuts.get("flagged", np.zeros(0)), int)
        rss.header["JNTFLAG"] = (int(fg.size), "joint: traces with a flat residual above limit")
        if fg.size:
            txt = ",".join(str(i + 1) for i in fg)
            rss.header["JNTFLAGS"] = (txt[:60] + ("..." if len(txt) > 60 else ""),
                                      "joint: flagged traces (from 1)")
    except Exception:
        pass
    rss = rss.log(f"extract joint kernel: {model.summary()}; background {mode}, margin {m}"
                  f"{f', clip {clip:g} sigma ({nclip} px)' if clip and clip > 0 else ''}")
    rss.neighbour_corr = corr
    rss.joint_shift = 0.0
    rss.background_image = bgimg
    if verbose:
        nz = corr[np.abs(corr) > 0]
        med = float(np.median(nz)) if nz.size else 0.0
        print(f"[extract] joint kernel: {nf} traces in {len(groups)} groups (+-{m} margin traces), "
              f"kernels +-{R:.0f} rows; median correlation with the next trace {med:+.3f}")
    return rss


def save_qa(model: KernelModel, path: str) -> Optional[str]:
    """Two panels: the kernels of traces along the slit at the middle cut
    (offset from the trace centre), and the residual rms around every trace
    (median over the cuts) against the trace number; written to ``path``
    (PNG)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None
    ic = model.columns.size // 2
    u = model.grid
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    cmap = plt.get_cmap("viridis")
    Kt = model.trace_kernels(ic)
    order = np.argsort(model.rank)
    pick = order[np.unique(np.linspace(0, model.nfib - 1, 7).round().astype(int))]
    for j, i in enumerate(pick):
        ax[0].plot(u, Kt[i], color=cmap(j / max(len(pick) - 1, 1)), lw=1, label=f"trace {i + 1}")
    ax[0].legend(fontsize=9, frameon=False)
    ax[0].set_xlabel("offset from the trace centre (rows)")
    ax[0].set_ylabel("kernel (unit integral)")
    ax[0].set_title(f"kernels along the slit at column {int(model.columns[ic])}")
    if model.resid is not None:
        with np.errstate(all="ignore"):
            tr = np.nanmedian(model.resid, axis=0)
        ax[1].plot(np.arange(1, tr.size + 1), 100 * tr, ".", ms=3)
        fr = float(model.cuts.get("flag_resid", 0.0))
        if fr:
            ax[1].axhline(100 * fr, color="C3", lw=1)
    ax[1].set_xlabel("trace")
    ax[1].set_ylabel("residual rms around the trace (% of peak)")
    for a in ax:
        a.tick_params(direction="in", top=True, right=True, labelsize=11)
        a.xaxis.label.set_size(12); a.yaxis.label.set_size(12)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path
