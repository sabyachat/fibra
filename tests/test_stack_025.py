"""Checks of the 0.2.5 frame-combination methods (fibra.core.stack) and of their
use by the combine stage and `fibra masters`. Run: python tests/test_stack_025.py"""
import os
import sys
import tempfile
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from astropy.io import fits                                           # noqa: E402
from astropy.stats import sigma_clip, mad_std                         # noqa: E402
from fibra.containers import RSS, FiberMap, Image2D                  # noqa: E402
from fibra.core import combine as ccomb, imcombine as cic             # noqa: E402
from fibra.core.stack import combine_stack, METHODS                   # noqa: E402
from fibra.config import ReductionConfig                              # noqa: E402

warnings.simplefilter("ignore")


def _close(a, b, tol=1e-10):
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape, (a.shape, b.shape)
    ok = (np.isnan(a) & np.isnan(b)) | (np.abs(a - b) <= tol * (1 + np.abs(b)))
    assert ok.all(), (np.nanmax(np.abs(a - b)), ok.mean())


def _stack(seed=3, N=7, ny=40, nx=30):
    rng = np.random.default_rng(seed)
    truth = rng.uniform(50, 500, (ny, nx))
    sig = np.sqrt(truth) + 5.0
    d = truth + rng.normal(0, 1, (N, ny, nx)) * sig
    V = np.broadcast_to(sig ** 2, d.shape).copy()
    cr = rng.random(d.shape) < 0.04
    d[cr] += rng.uniform(200, 5000, cr.sum())
    M = rng.random(d.shape) < 0.02
    return d, V, M, cr, truth, sig


def test_estimators():
    d, V, M, cr, truth, sig = _stack()
    N = d.shape[0]
    dn = np.where(M, np.nan, d)
    ng = (~M).sum(0)
    r = combine_stack(d, V, M, method="mean")
    _close(r.value, np.nanmean(dn, 0)); _close(r.var, np.nansum(np.where(M, np.nan, V), 0) / ng ** 2)
    _close(combine_stack(d, None, M, method="mean").var, np.nanvar(dn, 0, ddof=1) / ng)
    _close(combine_stack(d, V, M, method="median").value, np.nanmedian(dn, 0))
    _close(combine_stack(d, V, M, method="sum").value, np.nansum(dn, 0) * N / ng)
    _close(combine_stack(d, V, M, method="sum", sum_rescale=False).value, np.nansum(dn, 0))
    w = np.where(M, 0, 1 / V)
    r = combine_stack(d, V, M, method="wmean")
    _close(r.value, (w * np.nan_to_num(dn)).sum(0) / w.sum(0)); _close(r.var, 1 / w.sum(0))
    _close(combine_stack(d, V, M, method="std").value, np.nanstd(dn, 0, ddof=1))
    r = combine_stack(d, V, M, method="mad")
    _close(r.value, mad_std(dn, axis=0, ignore_nan=True))
    assert (r.n_used == ng).all()


def test_sigma_clip_matches_astropy():
    d, V, M, cr, truth, sig = _stack()
    dn = np.where(M, np.nan, d)
    for cen, sc in (("median", "std"), ("mean", "std"), ("median", "mad")):
        ref = sigma_clip(np.ma.masked_invalid(dn), sigma_lower=2.5, sigma_upper=3.0, maxiters=6, axis=0,
                         cenfunc=cen, stdfunc=("mad_std" if sc == "mad" else "std"))
        r = combine_stack(d, V, M, method="sigma_clip", sigma_low=2.5, sigma_high=3.0, maxiters=6,
                          center=cen, scale=sc, ddof=0)
        agree = (np.ma.getmaskarray(ref) == (M | r.rejected)).mean()
        # astropy puts back values that fall inside its final bounds; fibra never does
        assert agree > 0.999, (cen, sc, agree)


def test_noise_clip_and_std_limit():
    d, V, M, cr, truth, sig = _stack()
    big = cr & ~M & (d - truth > 10 * sig)
    r = combine_stack(d, V, M, method="sigma_clip", scale="noise")
    assert r.rejected[big].mean() > 0.99 and r.rejected[~cr & ~M].mean() < 0.02
    # with 7 values a single outlier is at most 6/sqrt(7) = 2.27 std from the mean
    r = combine_stack(d, V, M, method="sigma_clip", scale="std", center="mean", ddof=0)
    assert r.rejected[big].mean() < 0.05


def test_blocks_give_the_same_result():
    d, V, M, cr, truth, sig = _stack()
    for kw in (dict(method="sigma_clip", scale="mad", min_keep=3), dict(method="minmax", nhigh=2),
               dict(method="wmean"), dict(method="std")):
        a = combine_stack(d, V, M, **kw)
        b = combine_stack(d, V, M, chunk_elements=7 * 37, **kw)     # blocks of 37 pixels
        _close(a.value, b.value); _close(a.var, b.var)
        assert (a.n_used == b.n_used).all() and (a.rejected == b.rejected).all()


def test_minmax_and_limits():
    d, V, M, cr, truth, sig = _stack()
    dn = np.where(M, np.nan, d)
    r = combine_stack(d, V, M, method="minmax", nlow=1, nhigh=2, min_keep=2)
    ref = np.full(d.shape[1:], np.nan)
    for j in range(d.shape[1]):
        for i in range(d.shape[2]):
            g = np.sort(dn[:, j, i][np.isfinite(dn[:, j, i])])
            if len(g) - 3 >= 2:
                g = g[1:len(g) - 2]
            ref[j, i] = g.mean()
    _close(r.value, ref)
    x = np.array([[1.0], [1.1], [50.0], [0.9]])
    r = combine_stack(x, method="sigma_clip", scale="std", sigma_low=0.1, sigma_high=0.1, min_keep=2)
    assert r.n_used[0] == 2 and abs(r.value[0] - 0.95) < 1e-9, (r.n_used, r.value)   # 1.0 and 0.9: closest to the centre 1.0
    r = combine_stack(np.full((3, 2), np.nan), method="median")
    assert np.isnan(r.value).all() and np.isinf(r.var).all()
    for bad in (dict(method="wmean"), dict(method="sigma_clip", scale="noise"), dict(method="nope")):
        try:
            combine_stack(d, None, **bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad}")


def _rss(seed, nfib=12, nwave=200, cr=False, scale=1.0):
    rng = np.random.default_rng(seed)
    w = np.linspace(6600.0, 7000.0, nwave)
    truth = 10.0 + 5.0 * np.sin(np.arange(nfib))[:, None] + 0.01 * (w - 6600.0)[None, :]
    var = np.full((nfib, nwave), 0.25)
    f = truth + rng.normal(0, 0.5, (nfib, nwave))
    if cr:
        f[3, 50] += 500.0
    fm = FiberMap(trace=np.arange(1, nfib + 1), sky_x=np.arange(nfib, dtype=float),
                  sky_y=np.zeros(nfib), core_diameter=1.0, is_sky=np.zeros(nfib, bool))
    return RSS(flux=f * scale, var=var * scale ** 2, wavelength=w, fibermap=fm, header=fits.Header()), fm, truth


def test_combine_stage_modes():
    rl, fl = [], []
    for k in range(5):
        r, f, truth = _rss(k, cr=(k == 2))
        rl.append(r); fl.append(f)
    offs = [ccomb.ExposureOffset() for _ in rl]
    # append keeps every fiber of every exposure
    a, fa = ccomb.combine_to_rss(rl, fl, offs)
    assert a.flux.shape[0] == 5 * 12 and a.header["COMBMODE"] == "append"
    # mean fiber by fiber
    m, fm = ccomb.combine_to_rss(rl, fl, offs, mode="mean")
    assert m.flux.shape == (12, 200) and m.header["NCOMBINE"] == 5 and m.header["COMBMODE"] == "mean"
    _close(m.flux, np.mean([r.flux for r in rl], 0))
    _close(m.var, np.full((12, 200), 0.25 / 5))
    # the cosmic ray survives the mean, not the clipped mean
    s, _ = ccomb.combine_to_rss(rl, fl, offs, mode="sigma_clip", scale="mad", sigma_low=4, sigma_high=4)
    assert m.flux[3, 50] - truth[3, 50] > 50 and abs(s.flux[3, 50] - truth[3, 50]) < 2
    assert s.header["CMBREJ"] >= 1 and s.header["CMBSCALE"] == "mad"
    # plain modes need no fiber map, offsets or registration, and ignore them if given
    m0, fm0 = ccomb.combine_to_rss(rl, mode="mean")
    _close(m0.flux, m.flux)
    offs2 = [ccomb.ExposureOffset(0.7, -0.3, 2.0) for _ in rl]
    m2, _ = ccomb.combine_to_rss(rl, fl, offs2, mode="mean")
    _close(m2.flux, m.flux)
    bare = [RSS(flux=r.flux, var=r.var, wavelength=r.wavelength, header=fits.Header()) for r in rl]
    mb, fmb = ccomb.combine_to_rss(bare, mode="median")
    assert fmb is None and mb.flux.shape == (12, 200)
    _close(mb.flux, np.median([r.flux for r in rl], 0))
    # different numbers of rows cannot be combined row by row
    try:
        ccomb.combine_to_rss(rl[:-1] + [_rss(9, nfib=11)[0]], mode="median")
    except ValueError as e:
        assert "rows" in str(e), e
    else:
        raise AssertionError("combined exposures with different numbers of rows")
    # append still needs the fiber maps and offsets
    try:
        ccomb.combine_to_rss(rl)
    except ValueError as e:
        assert "fiber map" in str(e), e
    else:
        raise AssertionError("append without fiber maps accepted")
    # round trip through FITS keeps the header cards and the cube path sees one fiber map
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "c.fits"); s.write(p)
        back = RSS.read(p)
        assert back.header["COMBMODE"] == "sigma_clip" and back.flux.shape == (12, 200)


def _imcombine_024(images, **kw):
    import importlib.util
    spec = importlib.util.spec_from_file_location("ic024", os.environ["FIBRA_IMCOMBINE_024"])
    mod = importlib.util.module_from_spec(spec)
    src = open(os.environ["FIBRA_IMCOMBINE_024"]).read().replace("from ..containers import Image2D",
                                                                 "from fibra.containers import Image2D")
    exec(compile(src, "imcombine_024", "exec"), mod.__dict__)
    return mod.combine_images(images, **kw)


def test_masters_backward_compatible():
    d, V, M, cr, truth, sig = _stack(N=6)
    with_var = [Image2D(data=d[k], var=V[k], mask=M[k]) for k in range(d.shape[0])]
    no_var = [Image2D(data=d[k]) for k in range(d.shape[0])]
    for imgs, kw in ((with_var, dict(method="median", reject="sigclip")),
                     (with_var, dict(method="mean", reject="sigclip", sigma_low=2.5)),
                     (with_var, dict(method="sum", reject="none")),
                     (no_var, dict(method="median", reject="sigclip")),
                     (no_var, dict(method="mean", reject="none", scale="median"))):
        new = cic.combine_images(imgs, **kw)
        if os.environ.get("FIBRA_IMCOMBINE_024"):
            # same values as 0.2.4 except where 0.2.4's clipping rejected every
            # value of a pixel (it then returned the plain median; 0.2.5 keeps the
            # value closest to the centre): only pixels hit by a cosmic ray in at
            # least half of the frames
            old = _imcombine_024(imgs, **kw)
            diff = np.abs(new.data - old.data) > 1e-9 * (1 + np.abs(old.data))
            assert diff.mean() < 0.005, diff.mean()
            assert (cr.sum(0)[diff] >= d.shape[0] // 2).all()
            if imgs is with_var and kw["method"] != "sum":
                _close(np.where(diff, 0, new.var), np.where(diff, 0, old.var), 1e-9)
    # the new methods
    r = cic.combine_images(no_var, method="std")
    _close(r.data, np.std(d, 0, ddof=1))
    r = cic.combine_images(with_var, method="minmax", nlow=0, nhigh=1, clip_combine="mean")
    assert np.isfinite(r.data).all()
    r = cic.combine_images(with_var, method="median", reject="minmax", nlow=1, nhigh=1)
    assert np.isfinite(r.data).all()


def test_config_and_settings():
    c = ReductionConfig()
    assert c.combine.mode == "append"
    c.combine.mode = "sigma_clip"; c.combine.clip_scale = "noise"; c.combine.sigma_high = 4.0
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "c.yaml"); c.save(p)
        c2 = ReductionConfig.load(p)
    st = ccomb.stack_settings(c2.combine)
    assert st["mode"] == "sigma_clip" and st["scale"] == "noise" and st["sigma_high"] == 4.0
    assert set(st) - {"mode"} == set(ccomb._STACK_KEYS)
    assert ccomb.arc_mode("std") == "mean" and ccomb.arc_mode("append") == "append"
    for k in ("mode", "sigma_low", "sigma_high", "maxiters", "clip_center", "clip_scale", "clip_combine",
              "nlow", "nhigh", "min_keep", "ddof", "sum_rescale"):
        assert f"combine.{k}" in ReductionConfig._DESC, k
    assert set(METHODS) < set(ccomb.COMBINE_MODES)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)


def test_frames_from_extensions_and_planes():
    """Which image of a FITS file is combined: automatic when unambiguous, asked
    (FrameChoiceNeeded) when a file has several image extensions, and every
    plane (or the chosen ones) of a 3-D image as a separate frame."""
    rng = np.random.default_rng(5)
    with tempfile.TemporaryDirectory() as td:
        # a fibra product: spectra in the primary HDU (unchanged behaviour)
        r, f, truth = _rss(1)
        prod = os.path.join(td, "prod.fits"); r.write(prod)
        back = RSS.read(prod)
        assert back.flux.shape == (12, 200) and back.var is not None and back.fibermap is not None
        # a raw-style file: empty primary + a single SCI image -> automatic
        raw = os.path.join(td, "raw.fits")
        fits.HDUList([fits.PrimaryHDU(header=fits.Header({"OBJECT": "X"})),
                      fits.ImageHDU(rng.normal(size=(12, 200)), name="SCI")]).writeto(raw)
        rr = RSS.read(raw)
        assert rr.flux.shape == (12, 200) and rr.header["OBJECT"] == "X"
        # several image extensions: refused with the list, not an IndexError
        multi = os.path.join(td, "multi.fits")
        a, b = rng.normal(size=(12, 200)), rng.normal(size=(12, 200)) + 5
        fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(a, name="SCI1"), fits.ImageHDU(b, name="SCI2"),
                      fits.ImageHDU(np.ones((12, 200)), name="IVAR")]).writeto(multi)
        try:
            RSS.read(multi)
        except ValueError as e:
            assert "SCI1" in str(e) and "SCI2" in str(e) and "IVAR" not in str(e).split("extensions:")[1], e
        else:
            raise AssertionError("ambiguous file read without a choice")
        try:
            ccomb.inspect_frames([multi, multi])
        except ccomb.FrameChoiceNeeded as e:
            assert [c["name"] for c in e.candidates] == ["SCI1", "SCI2"]
        else:
            raise AssertionError("no FrameChoiceNeeded")
        fr, lab = ccomb.read_exposures([multi, multi], ext="SCI2")
        _close(fr[0].flux, b); assert fr[0].var is not None          # IVAR of the same shape used
        fr, lab = ccomb.read_exposures([multi], ext="2")
        _close(fr[0].flux, b)
        try:
            ccomb.read_exposures([multi], ext="SCI9")
        except ValueError as e:
            assert "SCI9" in str(e) and "SCI1" in str(e)
        # a 3-D image: every plane, or the chosen planes, are frames
        cube = np.stack([truth + rng.normal(0, 0.5, truth.shape) for _ in range(4)])
        stk = os.path.join(td, "stack.fits")
        fits.HDUList([fits.PrimaryHDU(cube), fits.ImageHDU(np.full(cube.shape, 4.0), name="IVAR"),
                      fits.ImageHDU(np.linspace(6600, 7000, 200), name="WAVE")]).writeto(stk)
        info = ccomb.inspect_frames([stk])
        assert info[0][3] == (4, 12, 200) and info[0][4] == [0, 1, 2, 3]
        fr, lab = ccomb.read_exposures([stk])
        assert len(fr) == 4 and fr[2].flux.shape == (12, 200) and "plane 2" in lab[2]
        _close(fr[0].var, np.full((12, 200), 0.25))
        m, _ = ccomb.combine_to_rss(fr, mode="mean")
        _close(m.flux, cube.mean(0))
        fr, lab = ccomb.read_exposures([stk], planes="0,2-3")
        assert [x.header["FRPLANE"] for x in fr] == [0, 2, 3]
        for bad in ("7", "x"):
            try:
                ccomb.read_exposures([stk], planes=bad)
            except ValueError:
                continue
            raise AssertionError(f"planes {bad!r} accepted")


def test_output_path():
    od = os.path.join("prod", "sci")
    assert ccomb.output_path("", od) == os.path.join(od, "combined_rss.fits")
    assert ccomb.output_path("ngc1234_mean", od) == os.path.join(od, "ngc1234_mean.fits")
    assert ccomb.output_path("ngc1234_mean.fits", od) == os.path.join(od, "ngc1234_mean.fits")
    assert ccomb.output_path(os.path.join("elsewhere", "x.fit"), od) == os.path.join("elsewhere", "x.fit")
    assert "combine.output" in ReductionConfig._DESC and ReductionConfig().combine.output == ""
