"""
fibra.core.imcombine
---------------------
Combine many raw 2-D detector frames into a single master frame (master bias,
dark, flat, or arc). Pure and FITS-free: it operates on :class:`Image2D`
containers only.

This is calibration *assembly* -- N frames in, one master out -- and is kept
deliberately separate from the per-object reduction chain, which only *consumes*
the resulting masters through the bias/dark/flat/arc paths in the config. Keeping
the two apart means a master is built once (and can be inspected) rather than
rebuilt inside the per-object loop.
"""
from __future__ import annotations

import numpy as np

from ..containers import Image2D


def _scale_factors(stack: np.ndarray, scale: str) -> np.ndarray:
    """Per-frame multiplicative factors bringing each frame to a common level
    (useful for flats taken at different lamp brightness / exposure)."""
    if scale == "none":
        return np.ones(stack.shape[0])
    fn = np.nanmedian if scale == "median" else np.nanmean
    levels = fn(stack.reshape(stack.shape[0], -1), axis=1)
    levels = np.where((levels == 0) | ~np.isfinite(levels), 1.0, levels)
    return float(np.nanmean(levels)) / levels


def combine_images(images, *, method: str = "median", reject: str = "sigclip",
                   sigma_low: float = 3.0, sigma_high: float = 3.0,
                   iters: int = 5, scale: str = "none", center: str = "median",
                   clip_scale: str = "auto", clip_combine: str = "mean",
                   nlow: int = 1, nhigh: int = 1, min_keep: int = 1, ddof: int = 1,
                   sum_rescale: bool = True) -> Image2D:
    """Stack ``images`` (a list of :class:`Image2D`) into one master Image2D,
    pixel by pixel, with :func:`fibra.core.stack.combine_stack`.

    Parameters
    ----------
    method : ``'median'`` | ``'mean'`` | ``'wmean'`` | ``'sum'`` -- the
        estimator, after the rejection chosen by ``reject``;
        or ``'sigma_clip'`` | ``'minmax'`` -- rejection and combination in a
        single method (the kept values are combined with ``clip_combine``);
        or ``'std'`` | ``'mad'`` -- the per-pixel scatter across the frames
        (for example a read-noise map from biases); ``reject`` is ignored.
    reject : ``'none'`` | ``'sigclip'`` | ``'minmax'`` -- rejection before a
        ``median``/``mean``/``wmean``/``sum`` combination. ``sigclip`` needs
        >= 3 frames to do anything. Incoming bad-pixel masks are always honoured.
    sigma_low, sigma_high, iters : sigma-clip thresholds and maximum rounds.
    center : ``'median'`` | ``'mean'`` -- centre of each clipping round.
    clip_scale : ``'auto'`` | ``'noise'`` | ``'mad'`` | ``'std'`` -- scale of
        each clipping round; ``auto`` (the behaviour before 0.2.5) uses each
        value's own noise when every frame has a variance, otherwise the MAD.
    clip_combine : combination of the kept values for ``method='sigma_clip'``
        or ``'minmax'``.
    nlow, nhigh : values dropped at each end of each pixel for ``minmax``.
    min_keep : never reject below this many values in a pixel.
    ddof : delta degrees of freedom of ``std`` (and std-scaled clipping).
    sum_rescale : rescale a ``sum`` by N / n_used where values were rejected.
    scale : ``'none'`` | ``'mean'`` | ``'median'`` -- rescale each frame to a
        common level before combining (recommended for flats).

    Variance is propagated from the inputs when every frame carries one, else
    it is estimated from the inter-frame scatter (sample variance, ddof 1).
    ``median`` carries the usual pi/2 penalty relative to the mean.
    """
    from . import stack as cst
    if not images:
        raise ValueError("combine_images: no frames given")
    shapes = {im.data.shape for im in images}
    if len(shapes) != 1:
        raise ValueError(f"combine_images: frames have different shapes: {shapes}")
    method = str(method).strip().lower()
    reject = str(reject).strip().lower()
    if method not in cst.METHODS:
        raise ValueError(f"combine_images: unknown method {method!r}; one of {cst.METHODS}")
    if reject not in ("none", "sigclip", "minmax"):
        raise ValueError(f"combine_images: unknown reject {reject!r}; none | sigclip | minmax")

    n = len(images)
    stack = np.array([np.asarray(im.data, float) for im in images])      # (N, ny, nx)
    fac = _scale_factors(stack, scale)
    stack = stack * fac[:, None, None]
    have_var = all(getattr(im, "var", None) is not None for im in images)
    vstack = (np.array([np.asarray(im.var, float) for im in images]) * (fac ** 2)[:, None, None]
              if have_var else None)
    mstack = None
    if any(getattr(im, "mask", None) is not None for im in images):
        mstack = np.array([np.asarray(im.mask, dtype=bool) if getattr(im, "mask", None) is not None
                           else np.zeros(stack.shape[1:], bool) for im in images])

    cs = str(clip_scale).strip().lower()
    if cs == "auto":
        cs = "noise" if have_var else "mad"
    kw = dict(sigma_low=sigma_low, sigma_high=sigma_high, maxiters=iters, center=center,
              scale=cs, nlow=nlow, nhigh=nhigh, min_keep=min_keep, ddof=ddof,
              sum_rescale=sum_rescale)
    if method in ("mean", "median", "sum", "wmean") and reject == "sigclip" and n >= 3:
        eff, comb = "sigma_clip", method
    elif method in ("mean", "median", "sum", "wmean") and reject == "minmax":
        eff, comb = "minmax", method
    elif method in ("sigma_clip", "minmax"):
        eff, comb = method, clip_combine
    else:
        eff, comb = method, clip_combine
    res = cst.combine_stack(stack, vstack, mstack, method=eff, clip_combine=comb, **kw)
    out = res.value
    # a pixel with no usable value in any frame: plain median of the stack
    empty = res.n_used == 0
    if empty.any():
        out = out.copy()
        out[empty] = np.nanmedian(stack[:, empty], axis=0)
    var = np.where(np.isfinite(res.var), res.var, 0.0)

    try:
        hdr = images[0].header.copy() if hasattr(images[0].header, "copy") else dict(images[0].header)
    except Exception:
        hdr = {}
    master = Image2D(data=out, var=var, header=hdr)
    detail = {"sigma_clip": f" clip=({sigma_low},{sigma_high}) x {cs} about {center}, iters={iters},"
                            f" min_keep={min_keep}",
              "minmax": f" nlow={nlow} nhigh={nhigh} min_keep={min_keep}"}.get(eff, "")
    nrej = int(res.rejected.sum())
    master.log(f"imcombine: {n} frames method={method} reject={reject} -> {eff}"
               f"{'(' + comb + ')' if eff in ('sigma_clip', 'minmax') else ''}{detail} scale={scale};"
               f" {nrej} value(s) rejected")
    return master
