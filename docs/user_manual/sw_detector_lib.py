"""Steps 1-4 of fibra.core.cosrem.clean_lacosmic, reused by the sweeps."""
import numpy as np
from scipy.ndimage import median_filter, convolve
from fibra.core import cosrem as ccr


def lacosmic_stages(data, fw, rn, gain=1.0):
    """fibra.core.cosrem.clean_lacosmic steps 1-4 (fibra 0.2.4), kept so the thresholds
    of step 5 can be swept without recomputing the filters (checked against the
    function at the delivered setting)."""
    bg = median_filter(data, size=(fw, 15))
    res = data - bg
    noise = np.sqrt(ccr.poisson_variance(np.maximum(bg, 1e-5), gain, rn))
    lap = np.maximum(convolve(res, ccr._LAP_KERNEL), 0.0)
    m3 = median_filter(res, size=3)
    fine = np.maximum(m3 - median_filter(m3, size=7), 0.01 * noise)
    return lap / (ccr.LAPLACIAN_NOISE_FACTOR * noise), lap / fine


