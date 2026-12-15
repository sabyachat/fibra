"""fibra 0.2.11: illum.gray_from_sky measured on and applied to each science
frame in the skysub stage (it measured the flat before, which has no sky
lines)."""
import os
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from astropy.io import fits                                    # noqa: E402
from fibra.config import ReductionConfig                       # noqa: E402
from fibra.containers import RSS, FiberMap                    # noqa: E402
from fibra import pipeline as pl                              # noqa: E402
from fibra import provenance as prov                          # noqa: E402

N, NPIX = 60, 500
LINES = ((80, 300.0), (150, 260.0), (220, 500.0), (300, 240.0), (380, 200.0), (440, 220.0))


def _frame(seed=1):
    """60 fibers; sky bundles 1-6 and 55-60 with throughputs 0.88 and 1.19
    relative to the object fibers (scatter 3%), as on SMI-300 after the flat;
    the galaxy has an emission line away from the sky lines."""
    rng = np.random.default_rng(seed)
    x = np.arange(NPIX, dtype=float)
    sky = 60.0 + 0.02 * x
    for c, a in LINES:
        sky = sky + a * np.exp(-0.5 * ((x - c) / 1.6) ** 2)
    is_sky = np.zeros(N, bool); is_sky[:6] = True; is_sky[-6:] = True
    g = 1.0 + 0.03 * rng.standard_normal(N)
    g[:6] = 0.88; g[-6:] = 1.19
    gal = np.zeros((N, NPIX))
    gal[10:50] = 150.0 + 900.0 * np.exp(-0.5 * ((x - 260) / 2.0) ** 2)[None, :]
    flux = g[:, None] * (sky[None, :] + gal) + rng.normal(0, 2.0, (N, NPIX))
    var = np.full((N, NPIX), 4.0)
    fm = FiberMap(trace=np.arange(1, N + 1), sky_x=np.arange(N, dtype=float),
                  sky_y=np.zeros(N), core_diameter=1.0, is_sky=is_sky)
    rss = RSS(flux=flux, var=var, wavelength=6000.0 + x, fibermap=fm, header=fits.Header())
    return rss, fm, g, is_sky, sky, gal


def _ctx(rss, fm, tmp, gray=True):
    cfg = ReductionConfig()
    cfg.illum.gray_from_sky = gray
    cfg.illum.sky_nlines = 5
    return SimpleNamespace(cfg=cfg, fm=fm, rss=rss, out=str(tmp), name="frame",
                           spec=None, skip_reason=None)


def test_gray_factors_measured_on_the_science_and_divided_out(tmp_path):
    rss, fm, g, is_sky, *_ = _frame()
    ctx = _ctx(rss, fm, tmp_path)
    pl._sky_gray(ctx)
    out = ctx.rss
    rel = g / np.median(g)
    est = rss.flux[:, 0] / out.flux[:, 0]                       # the factor divided out
    assert np.max(np.abs(est / rel - 1)) < 0.02
    assert np.allclose(out.var * est[:, None] ** 2, rss.var)
    h = out.header
    assert h["SKYGRAY"] is True and h["SKYGNL"] == 5
    assert abs(h["SKYGSKY"] - np.median(rel[is_sky])) < 0.15     # median of two bundles
    assert abs(h["SKYGOBJ"] - 1.0) < 0.01 and 0.02 < h["SKYGSCT"] < 0.05
    assert h["SKYGLO"] < 0.9 and h["SKYGHI"] > 1.15
    wl = [float(v) for v in h["SKYGWL"].split(",")]
    assert all(min(abs(w - (6000 + c)) for c, _ in LINES) < 1.0 for w in wl)
    rows = open(os.path.join(tmp_path, "frame_skygray.csv")).read().split()
    assert rows[0] == "fiber,factor,is_sky" and len(rows) == N + 1
    # off: frame unchanged
    ctx0 = _ctx(rss, fm, tmp_path, gray=False)
    pl._sky_gray(ctx0)
    assert ctx0.rss is rss


def test_sky_subtraction_with_gray_factors(tmp_path):
    """The sky subtraction of the skysub stage removes the sky lines from the
    object fibers when the gray factors are divided out first."""
    rss, fm, g, is_sky, sky, gal = _frame()
    res = {}
    for gray in (False, True):
        ctx = _ctx(rss, fm, tmp_path, gray=gray)
        ctx.cfg.skysub.zoning = "none"
        out = pl._skysub(ctx)
        obj = ~is_sky
        # object light left after the subtraction: g * galaxy, or, with the
        # factors (normalised to median 1) divided out, median(g) * galaxy
        tgt = gal[obj] * (np.median(g) if gray else g[obj, None])
        d = out.flux[obj] - tgt
        cols = np.r_[[np.arange(c - 3, c + 4) for c, _ in LINES]].ravel()
        res[gray] = float(np.sqrt(np.mean(d[:, cols] ** 2)))
        if gray:
            assert out.header.get("SKYGRAY") is True
    assert res[True] < 0.5 * res[False], res


def test_gray_keys_key_skysub_not_flatfield():
    a = ReductionConfig(); b = ReductionConfig()
    b.illum.gray_from_sky = True
    assert prov.stage_params(a, "flatfield") == prov.stage_params(b, "flatfield")
    assert prov.stage_params(a, "skysub") != prov.stage_params(b, "skysub")
    b.illum.model = "smooth"
    assert prov.stage_params(a, "flatfield") != prov.stage_params(b, "flatfield")
