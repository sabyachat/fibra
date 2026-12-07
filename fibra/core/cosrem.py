"""
fibra.core.cosrem
--------------------
Cosmic-ray rejection, refactored from the original ``cosrem.py`` GUI into pure
functions.  Algorithms are preserved verbatim in spirit:

* ``clean_lacosmic`` -- the IFU-aware Laplacian proxy (van Dokkum 2001 /
  Husemann et al. 2012): asymmetric fiber-aware background, Poisson+read-noise
  noise map, 3x3 Laplacian edge detection, fine-structure contrast test, mask
  dilation, replacement of flagged pixels by the background model.
* ``clean_temporal`` -- median + MAD clipping across a stack of dithers.

The crucial Tier-1 addition: these functions **originate the variance and mask
arrays** and return an :class:`~fibra.containers.Image2D` carrying them, so
every downstream stage (extraction, cube) has a real error model to propagate.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.ndimage import median_filter, convolve, binary_dilation

from ..containers import Image2D

MAD_TO_SIGMA = 1.4826
LAPLACIAN_NOISE_FACTOR = np.sqrt(20.0)
_LAP_KERNEL = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=np.float32)


def poisson_variance(data: np.ndarray, gain: float, read_noise: float) -> np.ndarray:
    """First-principles variance map in the frame's units: signal/gain + (RN/gain)^2,
    with RN in electrons and ``gain`` the factor converting the frame to electrons
    (1 for a frame already in electrons; see ``fibra.core.detproc.frame_gain``)."""
    signal_e = np.maximum(data, 0.0) * gain
    var_e = signal_e + read_noise ** 2
    return var_e / gain ** 2


def clean_lacosmic(image: Image2D, *, gain: float = 1.0, read_noise: float = 3.5,
                   sigclip: float = 5.0, fiber_width: int = 3,
                   contrast: float = 3.0, grow: int = 2) -> Image2D:
    """Single-frame IFU Laplacian cosmic-ray rejection.

    Returns a new :class:`Image2D` with flagged pixels replaced by the
    background model, a propagated ``var`` array, and a ``mask`` (True == CR or
    previously-bad pixel).

    ``gain`` converts the frame's values to electrons (1 for a frame already in
    electrons) and ``read_noise`` is in electrons, so the noise model holds in
    either unit. The fine-structure image is van Dokkum's (2001)
    ``M3 - M7(M3)`` of the background-subtracted frame, floored at 1 % of the
    noise: a cosmic ray (one or two pixels) is removed by the 3x3 median and
    leaves a large Laplacian-to-fine-structure ratio, while a resolved line or
    trace survives it and is protected by ``contrast``.
    """
    data = image.data
    fiber_width = int(max(1, fiber_width))

    # 1. asymmetric fiber-aware background (smooth along dispersion, protect traces)
    bg_model = median_filter(data, size=(fiber_width, 15))
    residual = data - bg_model

    # 2. Poisson + read-noise floor from the background model (frame units)
    noise_map = np.sqrt(poisson_variance(np.maximum(bg_model, 1e-5), gain, read_noise))

    # 3. spatial Laplacian (positive part only -- CRs add energy)
    laplacian = np.maximum(convolve(residual, _LAP_KERNEL), 0.0)

    # 4. fine-structure image (van Dokkum 2001: M3 - M7(M3)) protects resolved
    #    sharp features; floored at 1 % of the noise as in L.A.Cosmic
    m3 = median_filter(residual, size=3)
    fine = np.maximum(m3 - median_filter(m3, size=7), 0.01 * noise_map)

    # 5. significance + contrast test
    lap_snr = laplacian / (LAPLACIAN_NOISE_FACTOR * noise_map)
    crmask = (lap_snr > sigclip) & ((laplacian / fine) > contrast)
    if grow > 0:
        crmask = binary_dilation(crmask, iterations=int(grow))

    # carry forward any incoming mask
    mask = crmask if image.mask is None else (image.mask | crmask)

    cleaned = np.where(crmask, bg_model, data)

    # variance from the *cleaned* signal model; flagged pixels get large variance
    var = poisson_variance(np.where(crmask, bg_model, data), gain, read_noise)
    var = np.where(crmask, var * 1e3, var)   # de-weight repaired pixels

    out = Image2D(data=cleaned, var=var, mask=mask, header=image.header.copy())
    return out.log(f"cosrem lacosmic sigclip={sigclip} fiber_width={fiber_width} "
                   f"contrast={contrast} grow={grow}; n_cr={int(crmask.sum())}")


def clean_temporal(frames: Sequence[Image2D], *, gain: float = 1.0,
                   read_noise: float = 3.5, sigma_high: float = 3.5):
    """Median+MAD temporal clipping across >=3 aligned dithers.

    Returns a list of cleaned :class:`Image2D` (one per input frame), each with a
    variance map (from the MAD) and a mask of replaced pixels.
    """
    if len(frames) < 3:
        raise ValueError("Temporal median-clipping needs at least 3 exposures.")
    cube = np.stack([f.data for f in frames], axis=0)

    baseline = np.nanmedian(cube, axis=0)
    mad = np.nanmedian(np.abs(cube - baseline), axis=0)
    sigma_map = mad * MAD_TO_SIGMA
    var2d = np.where(sigma_map > 0, sigma_map ** 2,
                     poisson_variance(baseline, gain, read_noise))

    outlier = cube > (baseline + sigma_high * sigma_map)

    out = []
    for i, f in enumerate(frames):
        cleaned = np.where(outlier[i], baseline, cube[i])
        mask = outlier[i] if f.mask is None else (f.mask | outlier[i])
        img = Image2D(data=cleaned, var=var2d.copy(), mask=mask,
                      header=f.header.copy())
        img.log(f"cosrem temporal sigma_high={sigma_high}; "
                f"n_rej={int(outlier[i].sum())}")
        out.append(img)
    return out
