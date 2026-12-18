"""fibra 0.2.13: the 100% EE fit of the flat behind the contamination and the
aperture-loss profile (background from the fibre-free rows, a Gaussian per
trace on its core, all Gaussians of a block refitted together)."""
import os
import sys

import numpy as np
from scipy.special import ndtr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fibra.core import contamination as ct                     # noqa: E402

NY, NX, P, S = 760, 400, 14.5, 3.6
BLOCKS = (12, 12, 12)                 # three blocks of 12 fibres, 2-pitch gaps between them


def _flat(seed=3):
    """Gaussian traces on a smooth scattered-light background (about a
    quarter of the light), as on the SMI-300 flat."""
    rng = np.random.default_rng(seed)
    y = np.arange(NY, dtype=float)
    cen, y0 = [], 90.0
    for nb in BLOCKS:
        cen += list(y0 + P * np.arange(nb)); y0 = cen[-1] + 3 * P
    cen = np.array(cen)
    amp = 1500.0 * (1 + 0.15 * rng.standard_normal(cen.size))
    bg = 260.0 * np.exp(-0.5 * ((y - 380.0) / 230.0) ** 2) + 40.0
    prof = bg + (amp[None, :] * np.exp(-0.5 * ((y[:, None] - cen[None, :]) / S) ** 2)).sum(axis=1)
    img = prof[:, None] + rng.normal(0, 2.0, (NY, NX))
    coeffs = np.array([[0.0, c - 0.2] for c in cen])           # traces 0.2 px off
    return img, coeffs, cen, amp, bg


def test_ee_fit_recovers_the_gaussians_and_the_background():
    img, coeffs, cen, amp, bg = _flat()
    m = ct.measure(img, coeffs, ncuts=5, half=10, fit="ee")
    assert m.fit == "ee" and m.ncut == 5 and not m.dropped
    assert np.allclose(m.mu, cen[:, None], atol=0.05)
    assert np.allclose(m.sigma, S, rtol=0.02)
    # the background inside a block is interpolated between the fibre-free
    # rows; with scattered light peaking inside a block this costs ~2%
    assert np.allclose(m.flux, (amp * S * np.sqrt(2 * np.pi))[:, None], rtol=0.035)
    assert (m.flags == 0).all() and np.nanmax(m.logres) < 0.02
    assert (m.nseg == len(BLOCKS) + 1).all()                   # 2 gaps + 2 slit ends
    assert np.allclose(m.g_frac + m.bg_frac, 1.0, atol=0.005)
    # the fibre-free rows (0.8 pitch = 3.2 sigma out) still hold a little of
    # the outer Gaussian tails, so the background comes out a few % high
    rel = m.const / np.interp(cen, np.arange(NY), bg)[:, None] - 1
    assert np.median(np.abs(rel)) < 0.10 and np.max(np.abs(rel)) < 0.15
    # contamination of an interior fibre against the analytic value
    w, i = 5.4, 5
    C, _ = ct.fractions(m, -w, w)
    own = amp[i] * (ndtr(w / S) - ndtr(-w / S))
    nb = sum(amp[j] * (ndtr((cen[i] + w - cen[j]) / S) - ndtr((cen[i] - w - cen[j]) / S))
             for j in range(i - 3, i + 4) if j != i)
    assert abs(np.median(C[i]) - nb / (own + nb)) < 0.002
    # the window fit leaves part of the light to its constant
    mw = ct.measure(img, coeffs, ncuts=5, half=10, fit="window")
    assert np.median(mw.flux / m.flux) < 0.9
    assert ct.describe_fit(m) and not ct.describe_fit(mw)


def test_ee_acceptance_flags_a_misfit_and_round_trip(tmp_path):
    img, coeffs, cen, amp, bg = _flat()
    y = np.arange(NY, dtype=float)
    # a fibre with a double-peaked image the single Gaussian cannot follow
    img = img + (1.0 * amp[17] * np.exp(-0.5 * ((y - cen[17] - 5.0) / 1.2) ** 2))[:, None]
    m = ct.measure(img, coeffs, ncuts=3, half=10, fit="ee", accept=0.1)
    assert (m.flags[17] == 4).all() and (np.delete(m.flags, [16, 17, 18], axis=0) == 0).all()
    path = ct.save_measurement(m, str(tmp_path / "c.npz"))
    r = ct.load_measurement(path)
    assert r.fit == "ee" and r.accept == 0.1 and np.allclose(r.logres, m.logres, equal_nan=True)
    assert np.array_equal(r.nseg, m.nseg)


def test_free_background_holds_at_zero_and_flat_beyond_segments():
    y = np.arange(300, dtype=float)
    cen = 100.0 + 14.5 * np.arange(8)
    prof = -5.0 + np.zeros(300)                                # a negative pedestal (bias error)
    bg, n = ct.free_background(prof, cen, 14.5)
    assert n == 2 and (bg == 0).all()
    prof = 20.0 + 0.1 * y
    bg, n = ct.free_background(prof, cen, 14.5)
    assert n == 2 and bg[0] == bg[50] and bg[-1] == bg[-50]
