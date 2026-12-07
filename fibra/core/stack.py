"""
fibra.core.stack
----------------
Combine a stack of frames along its first axis, pixel by pixel, with a choice
of estimator and rejection. Shared by the exposure combination of the
``combine`` stage (fiber by fiber) and by ``fibra masters`` (2-D frames).

Pure numpy: ``data`` has shape ``(N, ...)``; ``var`` and ``mask`` (True = bad)
have the same shape or are None. Non-finite values, and non-positive variances
when the method uses the variances, count as bad.

Methods
-------
mean        unweighted mean of the good values
wmean       inverse-variance weighted mean (needs ``var``)
median      median of the good values
sum         sum of the good values, rescaled by N / n_good when ``sum_rescale``
sigma_clip  iterative rejection about ``center`` (median | mean) in units of
            ``scale`` (std | mad | noise), with ``sigma_low`` / ``sigma_high``,
            up to ``maxiters`` rounds; a rejected value is never put back. A
            round that would leave fewer than ``min_keep`` values keeps the
            ``min_keep`` values closest to the centre (as IRAF's nkeep); the
            kept values are combined with ``clip_combine``
minmax      reject the ``nlow`` lowest and ``nhigh`` highest good values
            (skipped where fewer than ``min_keep`` would remain); the kept
            values are combined with ``clip_combine``
std         standard deviation of the good values (``ddof``): a scatter map,
            not a flux
mad         1.4826 x median absolute deviation from the median: a robust
            scatter map, not a flux

Variance of the result
----------------------
mean, sum   from the input variances when given, otherwise from the
            scatter of the good values (needs n_good >= 2)
wmean       1 / sum(1 / var)
median      pi/2 x the variance of the mean (large-N Gaussian value)
std         std^2 / (2 (n - 1)) (Gaussian approximation)
mad         1.36 x mad^2 / n (Gaussian, asymptotic efficiency 0.37)
Pixels with no good value get NaN and infinite variance.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

METHODS = ("mean", "wmean", "median", "sum", "sigma_clip", "minmax", "std", "mad")
CLIP_COMBINE = ("mean", "wmean", "median", "sum")
CENTERS = ("median", "mean")
SCALES = ("std", "mad", "noise")
MAD_TO_SIGMA = 1.482602218505602


@dataclass
class StackResult:
    value: np.ndarray        # combined value, shape data.shape[1:]
    var: np.ndarray          # its variance (approximate for median, std, mad)
    n_used: np.ndarray       # number of frames used per pixel
    rejected: np.ndarray     # (N, ...) True where a good input value was rejected


def _nan(d, bad):
    return np.where(bad, np.nan, d)


def _count(bad):
    return np.sum(~bad, axis=0)


def _combine_kept(d, v, bad, how, n_total, sum_rescale, ddof):
    """Combine the values not flagged in ``bad``; returns (value, var)."""
    n = _count(bad)
    ns = np.maximum(n, 1).astype(float)
    x = _nan(d, bad)
    with np.errstate(invalid="ignore", divide="ignore"):
        if how == "wmean":
            w = np.where(bad, 0.0, 1.0 / np.where(bad, 1.0, v))
            ws = w.sum(axis=0)
            val = np.where(ws > 0, np.nansum(w * np.where(bad, 0.0, d), axis=0) / np.where(ws > 0, ws, 1.0), np.nan)
            var = np.where(ws > 0, 1.0 / np.where(ws > 0, ws, 1.0), np.inf)
            return val, var
        if v is not None:
            var_mean = np.nansum(_nan(v, bad), axis=0) / ns ** 2
        else:
            s2 = np.nanvar(x, axis=0, ddof=1) if x.shape[0] > 1 else np.full(x.shape[1:], np.nan)
            var_mean = np.where(n >= 2, s2 / ns, np.inf)
        if how == "mean":
            val = np.nanmean(x, axis=0)
            var = var_mean
        elif how == "median":
            val = np.nanmedian(x, axis=0)
            var = var_mean * (np.pi / 2.0)
        elif how == "sum":
            f = (n_total / ns) if sum_rescale else np.ones_like(ns)
            val = np.nansum(x, axis=0) * f
            var = var_mean * ns ** 2 * f ** 2
        else:
            raise ValueError(f"unknown combination {how!r}")
    val = np.where(n > 0, val, np.nan)
    var = np.where(n > 0, var, np.inf)
    return val, var


def combine_stack(data, var=None, mask=None, *, method: str = "median",
                  sigma_low: float = 3.0, sigma_high: float = 3.0, maxiters: int = 5,
                  center: str = "median", scale: str = "mad", clip_combine: str = "mean",
                  nlow: int = 1, nhigh: int = 1, min_keep: int = 1, ddof: int = 1,
                  sum_rescale: bool = True, chunk_elements: int = 4_000_000) -> StackResult:
    """Combine ``data`` (N, ...) along axis 0. See the module docstring.

    Pixels are independent, so a large stack is processed in blocks of at most
    ``chunk_elements`` values (N x pixels) to bound the memory of the
    temporaries; the result does not depend on the block size."""
    method = str(method).strip().lower()
    if method not in METHODS:
        raise ValueError(f"stack method must be one of {METHODS}, not {method!r}")
    d = np.asarray(data)
    if d.ndim < 1 or d.shape[0] < 1:
        raise ValueError("combine_stack: empty stack")
    N, tail = d.shape[0], d.shape[1:]
    if var is not None and np.shape(var) != d.shape:
        raise ValueError(f"combine_stack: var shape {np.shape(var)} differs from data {d.shape}")
    if mask is not None and np.shape(mask) != d.shape:
        raise ValueError(f"combine_stack: mask shape {np.shape(mask)} differs from data {d.shape}")
    needs_var = method == "wmean" or (method in ("sigma_clip", "minmax") and clip_combine == "wmean") \
        or (method == "sigma_clip" and scale == "noise")
    if needs_var and var is None:
        raise ValueError(f"method {method!r} with these settings needs the input variances")
    if method in ("sigma_clip", "minmax") and clip_combine not in CLIP_COMBINE:
        raise ValueError(f"clip_combine must be one of {CLIP_COMBINE}, not {clip_combine!r}")
    if method == "sigma_clip" and center not in CENTERS:
        raise ValueError(f"center must be one of {CENTERS}, not {center!r}")
    if method == "sigma_clip" and scale not in SCALES:
        raise ValueError(f"scale must be one of {SCALES}, not {scale!r}")
    P = int(np.prod(tail)) if tail else 1
    d2 = d.reshape(N, P)
    v2 = None if var is None else np.asarray(var).reshape(N, P)
    m2 = None if mask is None else np.asarray(mask).reshape(N, P)
    kw = dict(method=method, sigma_low=sigma_low, sigma_high=sigma_high, maxiters=maxiters,
              center=center, scale=scale, clip_combine=clip_combine, nlow=nlow, nhigh=nhigh,
              min_keep=min_keep, ddof=ddof, sum_rescale=sum_rescale)
    step = max(1, int(chunk_elements) // max(N, 1))
    if step >= P:
        r = _combine_block(d2, v2, m2, **kw)
        return StackResult(r.value.reshape(tail), r.var.reshape(tail), r.n_used.reshape(tail),
                           r.rejected.reshape(d.shape))
    val = np.empty(P); vv = np.empty(P); nu = np.empty(P, dtype=int); rej = np.zeros((N, P), bool)
    for a in range(0, P, step):
        b = min(P, a + step)
        r = _combine_block(d2[:, a:b], None if v2 is None else v2[:, a:b],
                           None if m2 is None else m2[:, a:b], **kw)
        val[a:b], vv[a:b], nu[a:b], rej[:, a:b] = r.value, r.var, r.n_used, r.rejected
    return StackResult(val.reshape(tail), vv.reshape(tail), nu.reshape(tail), rej.reshape(d.shape))


def _combine_block(data, var, mask, *, method, sigma_low, sigma_high, maxiters, center, scale,
                   clip_combine, nlow, nhigh, min_keep, ddof, sum_rescale) -> StackResult:
    """:func:`combine_stack` on one block (N, P) of pixels."""
    d = np.asarray(data, dtype=float)
    N = d.shape[0]
    v = None if var is None else np.asarray(var, dtype=float)
    bad = ~np.isfinite(d)
    if mask is not None:
        bad |= np.asarray(mask, dtype=bool)
    if v is not None:
        bad |= ~np.isfinite(v) | (v <= 0)
    bad0 = bad.copy()
    min_keep = max(1, int(min_keep))

    if method in ("mean", "wmean", "median", "sum"):
        val, vv = _combine_kept(d, v, bad, method, N, sum_rescale, ddof)
        return StackResult(val, vv, _count(bad), bad & ~bad0)

    if method == "std":
        n = _count(bad)
        with np.errstate(invalid="ignore", divide="ignore"):
            s = np.nanstd(_nan(d, bad), axis=0, ddof=ddof)
            ok = n > ddof
            val = np.where(ok, s, np.nan)
            vv = np.where(ok & (n >= 2), val ** 2 / (2.0 * np.maximum(n - 1, 1)), np.inf)
        return StackResult(val, vv, n, bad & ~bad0)

    if method == "mad":
        n = _count(bad)
        with np.errstate(invalid="ignore", divide="ignore"):
            x = _nan(d, bad)
            med = np.nanmedian(x, axis=0)
            val = MAD_TO_SIGMA * np.nanmedian(np.abs(x - med), axis=0)
            val = np.where(n > 0, val, np.nan)
            vv = np.where(n >= 2, 1.36 * val ** 2 / np.maximum(n, 1), np.inf)
        return StackResult(val, vv, n, bad & ~bad0)

    if method == "minmax":
        nlow, nhigh = max(0, int(nlow)), max(0, int(nhigh))
        key = np.where(bad, np.inf, d)
        order = np.argsort(key, axis=0, kind="stable")
        rank = np.empty_like(order)
        np.put_along_axis(rank, order, np.broadcast_to(np.arange(N).reshape((N,) + (1,) * (d.ndim - 1)), order.shape), axis=0)
        n = _count(bad)
        allow = (n - nlow - nhigh) >= min_keep
        rej = (~bad) & allow & ((rank < nlow) | (rank >= (n - nhigh)))
        bad = bad | rej
        val, vv = _combine_kept(d, v, bad, clip_combine, N, sum_rescale, ddof)
        return StackResult(val, vv, _count(bad), bad & ~bad0)

    # sigma_clip
    with np.errstate(invalid="ignore", divide="ignore"):
        for _ in range(max(1, int(maxiters))):
            x = _nan(d, bad)
            c = np.nanmedian(x, axis=0) if center == "median" else np.nanmean(x, axis=0)
            if scale == "std":
                s = np.nanstd(x, axis=0, ddof=ddof)
            elif scale == "mad":
                s = MAD_TO_SIGMA * np.nanmedian(np.abs(x - c), axis=0)
            else:
                s = np.sqrt(v)                              # each value's own noise
            s = np.where(np.isfinite(s) & (s > 0), s, np.inf)   # never clip a flat or noiseless set
            r = d - c
            new = (~bad) & ((r < -sigma_low * s) | (r > sigma_high * s))
            short = _count(bad | new) < min_keep
            if short.any():
                # a round that would leave fewer than min_keep values keeps the
                # min_keep values closest to the centre instead (IRAF nkeep)
                z = np.where(bad, np.inf, np.abs(r) / s)
                order = np.argsort(z, axis=0, kind="stable")
                rank = np.empty_like(order)
                np.put_along_axis(rank, order, np.broadcast_to(
                    np.arange(N).reshape((N,) + (1,) * (d.ndim - 1)), order.shape), axis=0)
                new = np.where(short[None, ...], (~bad) & (rank >= min_keep), new)
            if not new.any():
                break
            bad = bad | new
    val, vv = _combine_kept(d, v, bad, clip_combine, N, sum_rescale, ddof)
    return StackResult(val, vv, _count(bad), bad & ~bad0)
