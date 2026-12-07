"""Checks of the 0.2.4 features: profile frames with isolated traces, the
Gaussian+Lorentzian wing fit, measured profiles in optimal extraction, and sky
subtraction from a separate sky exposure. Run: python tests/test_features_024.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from astropy.io import fits                                              # noqa: E402
from fibra.containers import Image2D, RSS                                # noqa: E402
from fibra.core import crosstalk as cxt, extract as cext, skysub as csky  # noqa: E402


def gl(dy, s, eta, gam):
    return (1 - eta) * np.exp(-0.5 * (dy / s) ** 2) + eta / (1 + (dy / gam) ** 2)


def frame_with_isolated(ny=900, nx=400, seed=0):
    """A packed block of faint traces (pitch 14) plus four bright traces with
    empty slit around them, all with the same Gaussian+Lorentzian profile."""
    rng = np.random.default_rng(seed)
    y = np.arange(ny)[:, None]
    img = np.zeros((ny, nx))
    for yc in np.arange(40, 300, 14.0):                         # packed, faint
        img += 300.0 * gl(y - yc, 3.0, 0.03, 6.0)
    iso = [400.0, 520.0, 650.0, 800.0]
    for yc in iso:                                              # isolated, bright
        img += 5000.0 * gl(y - (yc + 0.002 * (np.arange(nx)[None, :] - nx / 2)), 3.0, 0.03, 6.0)
    img += 20.0
    return rng.poisson(img).astype(float), iso


def test_isolated_traces_and_wings():
    d, iso = frame_with_isolated()
    model = cxt.build_model(d, n_traces=4, halfwidth=25, nxbins=4)        # isolation 0 -> halfwidth
    ys = np.array([np.polyval(c, d.shape[1] / 2) for c in model["pin_coeffs"]])
    assert np.allclose(np.sort(ys), iso, atol=1.0), ys
    wf = cxt.fit_wings(model)
    assert np.all(np.abs(wf["sigma"] - 3.0) < 0.3), wf
    # eta and gamma trade off against each other; the light in the wing is the
    # well-determined quantity: pi*eta*gamma against the core's sqrt(2 pi) sigma (1 - eta)
    def wing_frac(s_, e_, g_):
        return np.pi * e_ * g_ / (np.sqrt(2 * np.pi) * s_ * (1 - e_) + np.pi * e_ * g_)
    true = wing_frac(3.0, 0.03, 6.0)
    got = wing_frac(wf["sigma"], wf["eta"], wf["gamma"])
    assert np.all(np.abs(got / true - 1) < 0.25), (got, true)
    # without the isolation test the brightest peaks are still taken, but asking
    # for more isolated traces than exist fails with a clear message
    try:
        cxt.build_model(d, n_traces=6, halfwidth=25, nxbins=4)
        raise AssertionError("expected a ValueError")
    except ValueError as e:
        assert "isolated" in str(e)


def test_optimal_measured_profile():
    rng = np.random.default_rng(5)
    ny, nx = 60, 200
    y = np.arange(ny)[:, None]
    truth = 1000.0
    prof = gl(y - 30.0, 3.5, 0.0, 1.0); prof = prof / prof.sum()
    d = rng.poisson(truth * prof * np.ones((1, nx)) + 30.0).astype(float) - 30.0
    img = Image2D(data=d, var=None, mask=np.zeros(d.shape, bool), header=fits.Header())
    coeffs = np.array([[0.0, 30.0]])
    wrong = cext.extract_optimal(img, coeffs, fwhm=3.0, lower=-10, upper=10, gain=1.0, read_noise=3.0)
    pm = dict(kind="flat", sigma=np.full((1, nx), 3.5), dmu=np.zeros((1, nx)),
              eta=np.zeros(1), gamma=np.ones(1))
    right = cext.extract_optimal(img, coeffs, fwhm=3.0, lower=-10, upper=10, gain=1.0,
                                 read_noise=3.0, profile_model=pm)
    box = cext.extract_boxcar(img, coeffs, lower=-10, upper=10, clip_neighbours=False)
    fw, fr, fb = np.median(wrong.flux), np.median(right.flux), np.median(box.flux)
    assert abs(fr / fb - 1) < 0.02 and fw / fb < 0.8, (fw, fr, fb)


def test_sky_frame():
    rng = np.random.default_rng(7)
    nfib, npix = 40, 800
    w = np.linspace(6500, 7500, npix)
    lines = sum(a * np.exp(-0.5 * ((w - c) / 1.2) ** 2)
                for a, c in ((400, 6600), (900, 6850), (300, 6950), (700, 7200), (500, 7400), (250, 7050)))
    thr = 1 + 0.1 * rng.standard_normal(nfib)                         # fiber throughput
    sky_true = (50 + lines)[None, :] * thr[:, None]
    k = 1.2 + 0.15 * (w - 7000) / 500                                 # science/sky scale
    obj = np.zeros((nfib, npix)); obj[10:20] += 30 * np.exp(-0.5 * ((w - 6720) / 40) ** 2)
    sci = rng.normal(obj + k * sky_true, 3.0)
    sky = rng.normal(sky_true, 3.0)
    r1 = RSS(flux=sci, var=np.full(sci.shape, 9.0), wavelength=w, header=fits.Header())
    r2 = RSS(flux=sky, var=np.full(sky.shape, 9.0), wavelength=w, header=fits.Header())
    out = csky.subtract_sky_frame(r1, r2, scale_order=1)
    resid = out.flux - obj
    lc = lines > 50
    assert np.std(resid[:, lc]) < 8.0, np.std(resid[:, lc])           # noise of both frames ~ 3*sqrt(1+k^2)
    assert abs(out.header["SKYSCMED"] - np.median(k)) < 0.03, out.header["SKYSCMED"]
    assert np.allclose(out.var, 9.0 + 9.0 * k[None, :] ** 2, rtol=0.05)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
