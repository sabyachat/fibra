"""Checks of the 0.2.4 corrections: refraction scale, noise models in the frame's
units, and the cosmic-ray contrast test. Run: python tests/test_fixes_024.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from astropy.io import fits                                              # noqa: E402
from fibra.containers import Image2D                                   # noqa: E402


def H(**kw):
    h = fits.Header()
    for k, v in kw.items():
        h[k] = v
    return h
from fibra.core import cube as ccube, cosrem as ccr, extract as cext   # noqa: E402
from fibra.core.detproc import frame_gain, process_detector            # noqa: E402


def test_refraction_scale():
    # Filippenko (1982): (n-1) x 1e6 ~ 276 for dry air at 15 C, 760 mm Hg, 6000 A.
    # At 600 mm Hg, 7 C, z = 45 deg the refraction is ~45-50 arcsec.
    R = ccube._refraction_arcsec(np.array([6000.0]), np.radians(45.0))[0]
    assert 40.0 < R < 55.0, R
    # differential refraction 4000 -> 7500 A at airmass 1.24 is close to 1 arcsec
    dx, dy = ccube.compute_dar_offsets(np.array([4000.0, 7500.0]), 1.243, ref_wave=7500.0,
                                       parallactic_angle=0.0)
    d = float(np.hypot(dx[0], dy[0]))
    assert 0.7 < d < 1.2, d


def test_frame_gain():
    raw = Image2D(data=np.full((20, 20), 400.0), header=H())
    e = process_detector(raw, gain=2.0, read_noise=4.0, apply_gain=True)
    adu = process_detector(raw, gain=2.0, read_noise=4.0, apply_gain=False)
    assert frame_gain(e, 2.0) == 1.0 and frame_gain(adu, 2.0) == 2.0
    # cosrem's variance agrees with detproc's in both units
    for img in (e, adu):
        g = frame_gain(img, 2.0)
        v = ccr.poisson_variance(img.data, g, 4.0)
        assert np.allclose(v, img.var), (g, v[0, 0], img.var[0, 0])


def _fiber_frame(gain_units=1.0, seed=1):
    rng = np.random.default_rng(seed)
    ny, nx = 80, 300
    y = np.arange(ny)[:, None]
    prof = np.exp(-0.5 * ((y - 40.0) / 3.0) ** 2)
    signal_e = 400.0 * prof * np.ones((1, nx)) + 20.0
    data_e = rng.poisson(signal_e) + rng.normal(0, 4.0, signal_e.shape)
    return data_e / gain_units, np.array([[0.0, 40.0]])          # trace y = 40


def test_optimal_units():
    # the same exposure in electrons and in ADU (gain 2) gives the same S/N
    sn = []
    for g, unit in ((1.0, "electron"), (2.0, "adu")):
        d, coeffs = _fiber_frame(g)
        img = Image2D(data=d, var=None, mask=np.zeros(d.shape, bool), header=H(BUNIT=unit))
        r = cext.extract_optimal(img, coeffs, fwhm=7.06, lower=-10, upper=10,
                                 gain=frame_gain(img, 2.0), read_noise=4.0)
        sn.append(np.median(r.flux / np.sqrt(r.var)))
    assert abs(sn[0] / sn[1] - 1) < 0.02, sn


def test_contrast_acts():
    # a resolved line (Gaussian, sigma 1.7 px along x, across a fiber) and a
    # single-pixel hit: the hit is flagged, the line is protected by the contrast,
    # and the contrast changes the result at a large fiber_width as well
    rng = np.random.default_rng(3)
    ny, nx = 120, 200
    y = np.arange(ny)[:, None]; x = np.arange(nx)[None, :]
    fiber = np.exp(-0.5 * ((y - 60) / 3.0) ** 2)
    line = 3000.0 * np.exp(-0.5 * ((x - 100) / 1.7) ** 2) * fiber
    data = 50.0 + 200.0 * fiber + line
    data = rng.poisson(data).astype(float)
    data[30, 40] += 3000.0                                       # cosmic ray in a gap
    img = Image2D(data=data, var=None, mask=None, header=H(BUNIT="electron"))
    counts = {}
    for fw in (3, 12):
        for c in (1.0, 3.0, 8.0):
            out = ccr.clean_lacosmic(img, gain=1.0, read_noise=4.0, sigclip=5.0,
                                     fiber_width=fw, contrast=c, grow=0)
            m = out.mask
            assert m[30, 40], (fw, c)
            counts[(fw, c)] = int(m[50:71, 90:111].sum())          # pixels flagged on the line
    assert counts[(12, 3.0)] == 0 and counts[(3, 3.0)] == 0, counts
    assert counts[(12, 1.0)] > counts[(12, 8.0)], counts


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)


def test_active_target_top_level_wins(tmp_path):
    """A top-level edit of the active target's parameter must reach a run with
    --target (it used to be replaced by the stale snapshot)."""
    from fibra.config import ReductionConfig
    c = ReductionConfig()
    c.fluxcal.band_width = 30.0
    c.save_target("science"); c.save_target("standard")
    c.active_target = "science"
    p = str(tmp_path / "t.yaml"); c.save(p)
    txt = open(p).read()
    i = txt.index("targets:")
    top = txt[:i].replace("band_width: 30.0", "band_width: 10.0", 1)
    assert top != txt[:i]
    open(p, "w").write(top + txt[i:])
    c2 = ReductionConfig.load(p)
    rep = c2.select_target("science")
    assert c2.fluxcal.band_width == 10.0
    assert [r[0] for r in rep] == ["fluxcal.band_width"]
    c3 = ReductionConfig.load(p)
    assert c3.select_target("standard") == [] and c3.fluxcal.band_width == 30.0
