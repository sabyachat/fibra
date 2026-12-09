"""
fibra.core.tracereg
-------------------
Trace registration and profile-width check of a science frame against the
flat, measured from the sky emission lines.

Every on-sky frame carries the night-sky lines in every fibre. At a sky-line
column the light of each fibre is the line alone once the continuum along the
dispersion is removed, so the cross-dispersion cut there shows the traces as
they sit in this frame, with the profile of this frame. Against the profile
model of the flat (:class:`fibra.core.glcomb.GLModel`) this gives

* the trace offset (rows) of the frame from the flat traces -- the median over
  sky-line columns of a rigid offset of all traces
  (:func:`fibra.core.glcomb.measure_shift`);
* each fibre's profile width relative to the flat (defocus) -- the core width
  refitted per trace with the offset applied, as the ratio of the profile's
  Gaussian-equivalent width (sigma_eff^2 = sigma^2 + r_d^2 / 4).

Neither is modelled in the extraction. The consequences are computed from the
flat model alone (:func:`expected_crosstalk`): a unit trace of the flat profile,
moved by the offset (or widened), is extracted with the unmoved profiles by
the configured method, and the light found in the neighbours and the change of
the trace's own flux are reported. :func:`tolerable_width` turns that into the
largest width change whose effect stays below a tolerance, and fibres beyond
it are flagged. The pipeline reports the offset and the expected cross-talk,
asks whether to register, and records the result (header, provenance, QA).
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from . import glcomb as gc


def line_image(data, mask=None, width=31):
    """Data minus its continuum along the dispersion (running median of
    ``width`` columns, per row): what remains is the line light."""
    from scipy.ndimage import median_filter
    d = np.asarray(data, float)
    if mask is not None:
        d = np.where(mask, np.nan, d)
    fill = np.where(np.isfinite(d), d, np.nanmedian(d))
    cont = median_filter(fill, size=(1, int(width)), mode="nearest")
    return d - cont


def skyline_columns(limg, cen, *, nlines=10, min_sep=12, edge=20, snr=8.0, bad_cols=None,
                    level=None):
    """Columns of the brightest sky lines: the line image sampled at the trace
    centres and averaged over the traces gives a sky-line spectrum; its peaks
    above ``snr`` times the noise, at least ``min_sep`` columns apart and
    ``edge`` from the ends (and off ``bad_cols``), brightest first. The noise
    is the robust scatter of that spectrum, but not below the photon noise of
    the median over the traces of ``level`` (the continuum image), so a frame
    without lines gives none."""
    ny, nx = limg.shape
    rows = np.clip(np.round(cen).astype(int), 0, ny - 1)
    samp = limg[rows, np.arange(nx)[None, :]]
    with np.errstate(all="ignore"):
        s = np.nanmedian(samp, axis=0)
    s = np.where(np.isfinite(s), s, 0.0)
    noise = 1.4826 * np.median(np.abs(s - np.median(s))) + 1e-12
    if level is not None:
        lv = np.asarray(level, float)[rows, np.arange(nx)[None, :]]
        with np.errstate(all="ignore"):
            pn = 1.2533 * np.sqrt(np.maximum(np.nanmedian(lv), 1.0) / max(cen.shape[0], 1))
        noise = max(noise, float(pn))
    pk = np.where((s[1:-1] > s[:-2]) & (s[1:-1] >= s[2:]) & (s[1:-1] > snr * noise))[0] + 1
    pk = pk[(pk >= edge) & (pk < nx - edge)]
    if bad_cols is not None:
        bc = np.asarray(bad_cols, bool)
        pk = np.array([p for p in pk if not bc[max(0, p - 3):p + 4].any()], int)
    pk = pk[np.argsort(-s[pk])] if pk.size else pk
    keep = []
    for p in pk:
        if all(abs(p - q) >= min_sep for q in keep):
            keep.append(int(p))
        if len(keep) >= nlines:
            break
    return np.array(sorted(keep), int), s / noise


def _eff_width(sig, rd):
    return np.sqrt(sig ** 2 + (0.0 if rd is None else rd ** 2 / 4.0))


def fit_rotation(columns, offsets, x0, *, clip=3.0, iters=5):
    """Straight line through the per-column trace offsets, ``a + theta * (x - x0)``:
    the offset ``a`` at the reference column ``x0`` and the rotation ``theta``
    (rows per column, the angle in radians for a small rotation), by least
    squares with iterative clipping at ``clip`` robust deviations. The errors
    come from the scatter of the kept offsets about the line. Returns a dict
    (``a``, ``theta``, ``a_err``, ``theta_err``, ``rms``, ``used``) or None
    with fewer than three columns or a column span under a tenth of the
    columns' range."""
    x = np.asarray(columns, float)
    y = np.asarray(offsets, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.ptp(x[ok]) <= 0:
        return None
    keep = ok.copy()
    for _ in range(iters):
        if keep.sum() < 3:
            return None
        A = np.column_stack([np.ones(keep.sum()), x[keep] - x0])
        coef, *_ = np.linalg.lstsq(A, y[keep], rcond=None)
        res = y - (coef[0] + coef[1] * (x - x0))
        s = 1.4826 * np.median(np.abs(res[keep])) if keep.sum() > 3 else np.std(res[keep])
        new = ok & (np.abs(res) <= clip * max(s, 1e-3))
        if new.sum() < 3 or np.array_equal(new, keep):
            keep = new if new.sum() >= 3 else keep
            break
        keep = new
    A = np.column_stack([np.ones(keep.sum()), x[keep] - x0])
    coef, *_ = np.linalg.lstsq(A, y[keep], rcond=None)
    res = y[keep] - A @ coef
    dof = max(int(keep.sum()) - 2, 1)
    rms = float(np.sqrt(np.sum(res ** 2) / dof))
    cov = np.linalg.inv(A.T @ A) * max(rms, 1e-3) ** 2
    return dict(a=float(coef[0]), theta=float(coef[1]), a_err=float(np.sqrt(cov[0, 0])),
                theta_err=float(np.sqrt(cov[1, 1])), rms=rms, used=keep)


def measure(image, coeffs, model: gc.GLModel, *, nlines=10, half=1, srange=3.0, snr=8.0,
            widths=True, min_line_snr=20.0, cont_width=31, flat_image=None, rot_sigma=3.0):
    """Trace offset and per-fibre width ratio of ``image`` against ``model``
    from the sky lines. Returns a dict: ``offset`` (rows, median over line
    columns), ``offset_err`` (scatter / sqrt(n)), ``per_column``,
    ``columns``, ``width_ratio`` (nfib; NaN where the lines are too faint),
    ``width_err`` (its error from the scatter over the line columns),
    ``n_lines``; ``offset`` is None when no sky line is found. The rotation:
    a straight line through the per-column offsets (:func:`fit_rotation`)
    about the middle column ``x0`` gives ``offset0`` (its offset at ``x0``),
    ``rotation`` (rows per column, i.e. radians) and their errors, and
    ``rotation_significant`` (the rotation exceeds ``rot_sigma`` times its
    error, judged with at least five kept lines); the widths are then measured at the traces moved by that line.
    ``columns`` are the line columns with a measured offset. With
    ``flat_image`` the width is measured differentially: the same estimator
    on the flat's own cuts at the same columns is the reference, so what the
    profile model leaves out (the halo, traces beyond the margins) cancels."""
    data = np.asarray(image.data, float)
    mask = np.asarray(image.mask, bool) if getattr(image, "mask", None) is not None else None
    ny, nx = data.shape
    coeffs = np.asarray(coeffs, float)
    nf = len(coeffs)
    allc = np.arange(nx)
    cen = np.array([np.polyval(c, allc) for c in coeffs])
    sig, dmu, fl, gam = model.params(allc)
    rd = model.disc(allc)
    cen = cen + dmu
    limg = line_image(data, mask, width=cont_width)
    bad_cols = mask.all(axis=0) if mask is not None else None
    cols, _ = skyline_columns(limg, cen, nlines=nlines, snr=snr, bad_cols=bad_cols,
                              level=np.where(np.isfinite(limg), data - limg, 0.0))
    x0 = nx // 2
    out = dict(offset=None, offset_err=None, per_column=np.array([]), columns=cols,
               width_ratio=np.full(nf, np.nan), width_err=np.full(nf, np.nan),
               n_lines=int(cols.size), x0=int(x0), offset0=None, offset0_err=None,
               rotation=None, rotation_err=None, rotation_significant=False,
               line_residual_rms=None, line_used=np.array([], bool))
    if cols.size == 0:
        return out
    order_sp = np.argsort(cen[:, nx // 2])
    pitch = float(np.median(np.diff(cen[order_sp, nx // 2])))
    groups = gc._groups(nf, model.segment)
    R = float(model.reach)
    off, per, used = gc.measure_shift(limg, cen, sig, fl, gam, R, groups, order_sp, pitch,
                                      columns=cols, half=half, srange=srange, step=0.1,
                                      bg_order=0, rd=rd, return_columns=True)
    if per.size == 0:
        return out
    out.update(offset=float(off), per_column=per, columns=used,
               offset_err=float(1.2533 * np.std(per) / np.sqrt(per.size)) if per.size > 1 else None)
    rot = fit_rotation(used, per, x0)
    shift = np.full(nx, float(off))
    if rot is not None:
        sigr = abs(rot["theta"]) / rot["theta_err"] if rot["theta_err"] > 0 else np.inf
        # judged only with at least five kept lines: the error comes from their scatter
        out.update(offset0=rot["a"], offset0_err=rot["a_err"], rotation=rot["theta"],
                   rotation_err=rot["theta_err"],
                   rotation_significant=bool(sigr > rot_sigma and rot["used"].sum() >= 5),
                   line_residual_rms=rot["rms"], line_used=rot["used"])
        if out["rotation_significant"]:
            shift = rot["a"] + rot["theta"] * (np.arange(nx) - x0)
    out["shift"] = shift
    if widths:
        ks, ks_err = _width_scales(limg, cen + shift[None, :], sig, fl, gam, rd, R, cols, half,
                                   order_sp, groups, pitch, min_line_snr, return_err=True)
        if flat_image is not None:
            fdat = np.asarray(flat_image.data, float)
            if getattr(flat_image, "mask", None) is not None:
                fdat = np.where(flat_image.mask, np.nan, fdat)
            kf = _width_scales(fdat, cen, sig, fl, gam, rd, R, cols, half, order_sp, groups,
                               pitch, min_line_snr)
        else:
            kf = np.ones(nf)
        mid = nx // 2
        s_m = sig[:, mid]; r_m = None if rd is None else rd[:, mid]
        out["width_ratio"] = _eff_width(ks * s_m, r_m) / _eff_width(kf * s_m, r_m)
        out["width_err"] = np.abs(_eff_width((ks + ks_err) * s_m, r_m) / _eff_width(kf * s_m, r_m)
                                  - out["width_ratio"])
        out["width_reference"] = "flat" if flat_image is not None else "model"
    return out


def _width_scales(limg, cen, sig, fl, gam, rd, R, cols, half, order_sp, groups, pitch,
                  min_snr, return_err=False):
    """Core width scale per trace (sigma multiplier against the model) at each
    line column, group by group with two traces either side free too and a
    constant for the halo; median over columns. ``return_err``: also the
    error of that median from the scatter over the columns (NaN for a trace
    measured at fewer than three columns)."""
    from scipy.optimize import least_squares
    ny, nx = limg.shape
    nf = cen.shape[0]
    K = np.full((cols.size, nf), np.nan)
    for ic, x in enumerate(cols):
        lo_, hi_ = max(0, x - half), min(nx, x + half + 1)
        with np.errstate(all="ignore"):
            prof = np.nanmean(limg[:, lo_:hi_], axis=1)
        for (a, b) in groups:
            ia, ib = max(0, a - 2), min(nf, b + 2)
            jdx = order_sp[ia:ib]
            core = np.arange(a - ia, b - ia)
            r0 = int(max(0, np.floor(cen[jdx, x].min() - pitch / 2)))
            r1 = int(min(ny - 1, np.ceil(cen[jdx, x].max() + pitch / 2)))
            rows = np.arange(r0, r1 + 1, dtype=float)
            y = prof[r0:r1 + 1]
            ok = np.isfinite(y)
            if ok.sum() < 3 * jdx.size:
                continue
            rows, y = rows[ok], y[ok]
            noise = 1.4826 * np.median(np.abs(np.diff(y))) / np.sqrt(2) + 1e-12
            dy = rows[:, None] - cen[jdx, x][None, :]
            s0 = sig[jdx, x]; f0 = fl[jdx, x]; g0 = gam[jdx, x]
            r0d = None if rd is None else rd[jdx, x]
            nc = jdx.size

            BG = np.ones((rows.size, 1))       # the halo of all traces, locally

            def design(k):
                ss = s0 * k                     # margin traces free too, only the core kept
                P = gc.gl_unit(dy, ss[None, :], f0[None, :], g0[None, :], R,
                               None if r0d is None else r0d[None, :])
                return np.column_stack([P, BG])

            def resid(k):
                A = design(k)
                c, *_ = np.linalg.lstsq(A, y, rcond=None)
                return (y - A @ c) / noise

            try:
                res = least_squares(resid, np.ones(nc), bounds=(0.5 * np.ones(nc), 2.0 * np.ones(nc)),
                                    x_scale="jac", diff_step=1e-3, max_nfev=60)
            except Exception:
                continue
            A = design(res.x)
            c, *_ = np.linalg.lstsq(A, y, rcond=None)
            amp_snr = (c * np.sqrt(np.sum(A ** 2, axis=0)) / noise)[:nc]
            k = res.x.copy()
            k[amp_snr < min_snr] = np.nan
            K[ic, jdx[core]] = k[core]
    with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(K, axis=0)
        n = np.sum(np.isfinite(K), axis=0)
        err = np.where(n >= 3, 1.2533 * np.nanstd(K, axis=0, ddof=1) / np.sqrt(np.maximum(n, 1)), np.nan)
    if return_err:
        return med, err
    return med


# ---------------------------------------------------------------------------
# consequences, from the flat model
# ---------------------------------------------------------------------------
def _cut_profiles(model, coeffs, x, ny):
    allc = np.array([x])
    cen = np.array([np.polyval(c, x) for c in np.asarray(coeffs, float)])
    sig, dmu, fl, gam = (v[:, 0] for v in model.params(allc))
    rd = model.disc(allc)
    rd = None if rd is None else rd[:, 0]
    return cen + dmu, sig, fl, gam, rd


def expected_crosstalk(model: gc.GLModel, coeffs, *, method="joint", offset=0.0, width=1.0,
                       lower=-5.0, upper=5.0, columns=None, ntrace=7, ny=None, kmax=2):
    """Light of a trace found in its neighbours, and the change of its own
    flux, when the frame's profile is the flat's moved by ``offset`` rows and
    with the core widened by ``width`` (Gaussian-equivalent width ratio),
    while the extraction uses the flat's profiles and positions. ``method``:
    ``joint`` (all traces of the neighbourhood solved together), ``optimal``
    (profile-weighted, uniform variance) or ``boxcar`` (aperture ``lower`` ..
    ``upper``). Averaged over ``ntrace`` live traces at the slit centre and
    over ``columns`` (default: the model's cut columns). Returns dict
    ``leak`` (k = -kmax..kmax without 0, fraction of the trace's own extracted
    flux), ``own`` (own flux / own flux at offset 0 and width 1, minus 1) and
    the same at zero offset and unit width (``leak0``)."""
    coeffs = np.asarray(coeffs, float)
    nf = len(coeffs)
    cols = np.asarray(model.cuts.get("columns", [int(0.5 * (model.x0 + model.x1))])
                      if columns is None else columns, int)
    R = float(model.reach)
    ks = [k for k in range(-kmax, kmax + 1) if k]
    L = np.zeros((cols.size, len(ks))); L0 = np.zeros_like(L); own = np.zeros(cols.size)
    for ic, x in enumerate(cols):
        cen, sig, fl, gam, rd = _cut_profiles(model, coeffs, x, ny)
        order = np.argsort(cen)
        pitch = float(np.median(np.diff(cen[order])))
        span = R + 3 * pitch
        mid = nf // 2
        picks = order[max(kmax, mid - ntrace // 2):min(nf - kmax, mid - ntrace // 2 + ntrace)]
        lk = np.zeros((picks.size, len(ks))); lk0 = np.zeros_like(lk); ow = np.zeros(picks.size)
        for ip, t in enumerate(picks):
            pos = int(np.where(order == t)[0][0])
            nb = order[max(0, pos - 6):min(nf, pos + 7)]
            rows = np.arange(np.floor(cen[t] - span), np.ceil(cen[t] + span) + 1)
            dyn = rows[:, None] - cen[nb][None, :]
            rdn = None if rd is None else rd[nb][None, :]
            P = gc.gl_unit(dyn, sig[nb][None, :], fl[nb][None, :], gam[nb][None, :], R, rdn)
            jt = int(np.where(nb == t)[0][0])

            def science(off, wid):
                s_t = sig[t]
                if wid != 1.0:          # widen the Gaussian-equivalent width by ``wid``
                    r2 = 0.0 if rd is None else rd[t] ** 2 / 4.0
                    s_t = np.sqrt(max((wid ** 2) * (sig[t] ** 2 + r2) - r2, 0.09))
                return gc.gl_unit(rows - cen[t] - off, s_t, fl[t], gam[t], R,
                                  None if rd is None else rd[t])

            def extract(D):
                if method == "joint":
                    a, *_ = np.linalg.lstsq(P, D, rcond=None)
                    return a
                if method == "optimal":
                    return (P * D[:, None]).sum(axis=0) / (P ** 2).sum(axis=0)
                lo = cen[nb] + lower; hi = cen[nb] + upper     # boxcar, partial pixels
                ov = np.clip(np.minimum(rows[:, None] + 0.5, hi[None, :])
                             - np.maximum(rows[:, None] - 0.5, lo[None, :]), 0, 1)
                return (ov * D[:, None]).sum(axis=0)

            a0 = extract(science(0.0, 1.0))
            a1 = extract(science(offset, width))
            for j, k in enumerate(ks):
                pj = pos + k
                if 0 <= pj < nf:
                    jj = np.where(nb == order[pj])[0]
                    if jj.size:
                        lk[ip, j] = a1[jj[0]] / a1[jt]
                        lk0[ip, j] = a0[jj[0]] / a0[jt]
            ow[ip] = a1[jt] / a0[jt] - 1.0
        L[ic] = lk.mean(axis=0); L0[ic] = lk0.mean(axis=0); own[ic] = ow.mean()
    return dict(k=np.array(ks), leak=L.mean(axis=0), leak0=L0.mean(axis=0),
                own=float(own.mean()), method=method, offset=float(offset), width=float(width))


def effect(xt) -> float:
    """Size of an :func:`expected_crosstalk` result: the largest change of the
    light in a neighbour (from the matched case) or of the trace's own flux."""
    return float(max(np.max(np.abs(xt["leak"] - xt["leak0"])), abs(xt["own"])))


def tolerable_width(model, coeffs, *, method="joint", tol=0.01, lower=-5.0, upper=5.0,
                    wmax=1.5):
    """Largest fractional width change |w - 1| (Gaussian-equivalent width,
    broader or narrower) whose effect (:func:`effect`) stays below ``tol``,
    from the flat model."""
    lim = []
    for sgn in (+1, -1):
        prev = 0.0
        found = None
        for dw in np.arange(0.01, wmax - 1 + 1e-9, 0.01):
            w = 1.0 + sgn * dw
            if w <= 0.3:
                break
            e = effect(expected_crosstalk(model, coeffs, method=method, width=w, lower=lower,
                                          upper=upper, ntrace=3,
                                          columns=[int(0.5 * (model.x0 + model.x1))]))
            if e >= tol:
                found = prev + (dw - prev) * 0.5
                break
            prev = dw
        lim.append(found if found is not None else wmax - 1)
    return float(min(lim))
