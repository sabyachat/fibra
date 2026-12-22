"""fibra 0.2.7: joint extraction with the Gaussian + Lorentzian profile of SMI
Paper II (fibra.core.glcomb).

The synthetic frames (tests/synth_glcomb.py) are rendered independently of the
module: continuous profiles integrated on a sub-pixel grid, plus a broad
Moffat halo (q = 0.53) that is NOT in the fitted model, gaps along the slit,
a broad trace and a nearly dead one, curved traces, and CCD noise.

Run: python -m pytest tests/test_joint_gl_027.py  (about a minute)."""
import contextlib
import io
import os
import sys
import tempfile

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from astropy.io import fits                                    # noqa: E402
import synth_glcomb as sg                                      # noqa: E402
from fibra.containers import Image2D                           # noqa: E402
from fibra.core import glcomb as gc, extract as cext           # noqa: E402

NF, NX = 48, 120
LINE = 20


@pytest.fixture(scope="module")
def frames():
    F = sg.make_frames(nfib=NF, nx=NX, seed=0, line_fibre=LINE)
    C = sg.make_frames(nfib=NF, nx=NX, seed=0, line_fibre=LINE, noise=False)
    P = sg.make_pinhole(nfib=NF, nx=NX, sel=(4, 12, 20, 28, 36, 44))
    C0 = sg.make_frames(nfib=NF, nx=NX, seed=0, line_fibre=LINE, noise=False, line_amp=0.0)
    F["sci_noline_clean"] = C0["sci"]
    return F, C, P


@pytest.fixture(scope="module")
def model(frames):
    """The default profile model: cores and wings from the whole-slit model of
    the flat (no pinhole data)."""
    F, _, _ = frames
    return gc.fit_flat(F["flat"], F["coeffs"], ncuts=5, half=8, wings="flat", verbose=False)


def _leaks(extract, with_line, without_line, ks=(-3, -2, -1, 1, 2, 3)):
    """Light of the emission line in trace LINE found in trace LINE+k, as a
    fraction of the line's own extracted flux, from noise-free frames with and
    without the line (no baseline to estimate)."""
    d = (extract(with_line).flux - extract(without_line).flux).sum(axis=1)
    return np.array([d[LINE + k] / d[LINE] for k in ks])


def test_profile_pixel_integral_and_norm():
    dy = np.arange(-200, 201, dtype=float)
    p = gc.gl_pixel(dy, 3.0, 0.03, 12.0)
    assert np.isclose(p.sum(), gc.gl_norm(3.0, 0.03, 12.0, 200.5), rtol=1e-6)
    u = gc.gl_unit(dy, 3.0, 0.03, 12.0, 40.0)
    assert np.isclose(u.sum(), 1.0, atol=2e-3) and np.all(u[np.abs(dy) > 40.5] == 0)
    # the reach is where the wing drops below the floor
    r = gc.auto_reach(3.0, 0.03, 12.0, floor=2e-3)
    assert 0.03 / (1 + (r / 12.0) ** 2) == pytest.approx(2e-3, rel=1e-3)


def test_wing_fitted_on_flat_not_instrument():
    """flat+wings takes each fiber's Lorentzian wing from the whole-slit fit
    of the flat; the instrument description's wing
    (SMI Paper II demonstration: f_l 0.03, gamma 13 rows) is used only by
    joint_wings: fixed, overridable in the config; pinhole data are never read."""
    from types import SimpleNamespace
    from fibra.config import ReductionConfig
    from fibra.instrument import get_spectrograph
    from fibra import pipeline as pl
    spec = get_spectrograph("SMI")
    assert (spec.wing_fl, spec.wing_gamma) == (0.03, 13.0)
    cfg = ReductionConfig()
    cfg.crosstalk.pinhole = "/does/not/exist.fits"
    assert pl.wing_params(cfg, spec)[:2] == (0.03, 13.0)
    cfg.extract.wing_gamma = 11.0                        # SMI-200 (Paper II)
    fl, g, src = pl.wing_params(cfg, spec)
    assert (fl, g) == (0.03, 11.0) and "config" in src
    generic = get_spectrograph("GENERIC")
    cfg2 = ReductionConfig()
    assert pl.wing_params(cfg2, generic)[:2] == (0.0, 0.0)
    # flat+wings in the profile model: eta = f_l / (1 + f_l), f_l and gamma from the flat
    F = sg.make_frames(nfib=NF, nx=60, seed=1, line_fibre=8)
    with tempfile.TemporaryDirectory() as d:
        fp = os.path.join(d, "flat.fits"); _write(fp, F["flat"])
        cfg3 = ReductionConfig()
        cfg3.instrument = "smi"; cfg3.detproc.apply_gain = False
        cfg3.extract.method = "optimal"; cfg3.extract.profile = "flat+wings"
        cfg3.extract.trace_flat = fp
        cfg3.extract.joint_ncuts = 3; cfg3.extract.joint_core = "gaussian"
        cfg3.crosstalk.pinhole = "/does/not/exist.fits"
        ctx = SimpleNamespace(cfg=cfg3, spec=spec, out=d, ext=0)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            pm = pl.profile_model_for(ctx, F["coeffs"], 60)
        fl_t = np.median(F["fl"], axis=1); g_t = np.median(F["gamma"], axis=1)
        live = np.ones(NF, bool); live[10] = False
        fl_f = pm["eta"] / (1 - pm["eta"])
        assert abs(np.median(fl_f[live] / fl_t[live]) - 1) < 0.3, np.median(fl_f / fl_t)
        assert abs(np.median(pm["gamma"][live] / g_t[live]) - 1) < 0.3
        assert not np.allclose(pm["eta"], 0.03 / 1.03)
        assert "from the flat" in buf.getvalue()
        # joint_wings fixed: the instrument description's wing
        cfg3.extract.joint_wings = "fixed"
        ctx = SimpleNamespace(cfg=cfg3, spec=spec, out=d, ext=0)
        with contextlib.redirect_stdout(io.StringIO()):
            pm = pl.profile_model_for(ctx, F["coeffs"], 60)
        assert np.allclose(pm["eta"], 0.03 / 1.03) and np.allclose(pm["gamma"], 13.0)


def test_flat_cores(frames, model):
    F, _, _ = frames
    sig, dmu, fl, gam = model.params(np.arange(NX))
    live = np.ones(NF, bool); live[10] = False
    rs = sig[live] / F["sigma"][live] - 1
    assert abs(np.median(rs)) < 0.01 and np.percentile(np.abs(rs), 95) < 0.04
    assert np.median(sig[37 % NF]) > 1.3 * np.median(sig)          # the broad trace is resolved
    assert np.percentile(np.abs(dmu), 95) < 0.1


def test_no_pinhole_option():
    """Pinhole data are never used: the joint wings come from the flat, and the
    old pinhole-based options are gone."""
    from fibra.config import ReductionConfig
    from fibra import pipeline as pl
    assert not hasattr(gc, "fit_pinhole_wings") and not hasattr(gc, "wings_for_traces")
    cfg = ReductionConfig()
    cfg.crosstalk.pinhole = "/some/pinhole.fits"            # set for boxcar: ignored by joint
    assert pl._joint_wings_source(cfg) == "flat"
    cfg.extract.joint_wings = "pinhole"
    with pytest.raises(ValueError):
        pl._joint_wings_source(cfg)
    import fibra.config as C
    src = open(C.__file__).read()
    import re
    d = re.search(r'"extract\.joint_wings": "(.*?)",\n' % (), src).group(1)
    assert "pinhole" not in d, d
    d = re.search(r'"extract\.profile": "(.*?)",\n' % (), src).group(1)
    assert "crosstalk.pinhole" not in d and "instrument description" in d, d


def test_whole_slit_noise_free_recovers_truth():
    """On a noise-free cut the joint whole-slit fit recovers the profile.

    The cores are determined to better than 0.3 %. Inside a comb the wing peak
    ratio f_l and the half width gamma trade off along a shallow valley; the
    synthetic frames themselves are exact only to ~1e-4 of the peak (7 samples
    per pixel), so below that level the valley floor is not unique and the
    solution depends on floating-point details (it differs between Python
    versions). The wing is therefore checked at the level the data define."""
    C = sg.make_frames(nfib=NF, nx=40, seed=0, noise=False)
    x = 20
    cen0 = np.array([np.polyval(c, x) for c in C["coeffs"]])
    o = np.argsort(cen0)
    st = gc.fit_cut_slit(C["flat"][:, x], cen0[o], pitch=14.0)
    live = np.ones(NF, bool); live[10] = False
    assert np.median(np.abs(st["sigma"][live[o]] / C["sigma"][o, x][live[o]] - 1)) < 0.003
    assert abs(np.median(st["fl"] / C["fl"][o, x] - 1)) < 0.10
    assert abs(np.median(st["gamma"] / C["gamma"][o, x] - 1)) < 0.15
    # the halo itself trades off with the constant on a slit this short (~800 rows);
    # extraction does not use it
    assert st["rms"] < 1e-4


def test_group_comb_mode_still_runs(frames):
    F, _, _ = frames
    m = gc.fit_flat(F["flat"], F["coeffs"], ncuts=3, half=8, wings="group", verbose=False)
    assert np.isfinite(m.params(np.arange(NX))[0]).all()


def test_joint_accuracy_leak_and_variance(frames, model):
    F, C, _ = frames
    m = model
    img = lambda d: Image2D(data=d)
    rf = gc.extract_joint_gl(img(F["flat"]), F["coeffs"], m, read_noise=3.0, verbose=False)
    rs = gc.extract_joint_gl(img(F["sci"]), F["coeffs"], m, read_noise=3.0, verbose=False)
    lc = NX // 2
    cc = np.r_[0:lc - 15, lc + 15:NX]
    live = np.ones(NF, bool); live[10] = False
    truth = F["amp_sci"] / F["amp_flat"]
    pf = np.median(rs.flux[:, cc] / rf.flux[:, cc] / truth[:, cc], axis=1)[live]
    pf = pf / np.median(pf) - 1
    assert np.std(pf) < 0.01 and np.max(np.abs(pf)) < 0.04, (np.std(pf), np.max(np.abs(pf)))
    jx = lambda d: gc.extract_joint_gl(img(d), F["coeffs"], m, read_noise=3.0, verbose=False)
    bx = lambda d: cext.extract_boxcar(img(d), F["coeffs"], lower=-5.8, upper=5.8)
    lj = _leaks(jx, C["sci"], F["sci_noline_clean"])
    lb = _leaks(bx, C["sci"], F["sci_noline_clean"])
    assert np.max(np.abs(lj)) < 0.01, lj                           # joint: < 1 % to +-3
    assert lb[2] > 0.025 and lb[3] > 0.025, lb                     # boxcar: ~3.5 % to +-1
    # variance: noisy minus noise-free extraction against the reported sigma
    rc = gc.extract_joint_gl(img(C["sci"]), F["coeffs"], m, read_noise=3.0, verbose=False)
    pull = ((rs.flux - rc.flux) / np.sqrt(rs.var))[live][:, 10:-10]
    assert 0.92 < np.std(pull) < 1.10, np.std(pull)
    assert abs(np.mean(pull)) < 0.15
    # diagnostics
    assert rs.header["EXTRMETH"] == "joint-gl"
    corr = rs.neighbour_corr[live]
    assert -0.3 < np.median(corr[corr != 0]) < 0.0
    assert rs.background_image.shape == F["sci"].shape


def test_background_modes(frames, model):
    F, _, _ = frames
    m = model
    for bg in ("none", "constant", "linear"):
        r = gc.extract_joint_gl(Image2D(data=F["sci"]), F["coeffs"], m, read_noise=3.0,
                                background=bg, verbose=False)
        assert np.isfinite(r.flux).all() and r.header["JNTBG"] == bg
    with pytest.raises(ValueError):
        gc.extract_joint_gl(Image2D(data=F["sci"]), F["coeffs"], m, background="bogus",
                            verbose=False)
    with pytest.raises(ValueError):                                 # trace count mismatch
        gc.extract_joint_gl(Image2D(data=F["sci"]), F["coeffs"][:-1], m, verbose=False)


def test_frame_shift_recovers_flexure(model):
    m = model
    S = sg.make_frames(nfib=NF, nx=NX, seed=0, line_fibre=LINE, flat_shift=1.6)
    r1 = gc.extract_joint_gl(Image2D(data=S["sci"]), S["coeffs"], m, read_noise=3.0,
                             shift="frame", verbose=False)
    assert r1.joint_shift == pytest.approx(1.6, abs=0.15)
    S1 = sg.make_frames(nfib=NF, nx=NX, seed=0, line_fibre=LINE, flat_shift=1.6, noise=False)
    S0 = sg.make_frames(nfib=NF, nx=NX, seed=0, line_fibre=LINE, flat_shift=1.6, noise=False,
                        line_amp=0.0)
    for shift, lim in (("none", None), ("frame", 0.01)):
        jx = lambda d: gc.extract_joint_gl(Image2D(data=d), S["coeffs"], m, read_noise=3.0,
                                           shift=shift, verbose=False)
        lk = _leaks(jx, S1["sci"], S0["sci"], ks=(-1, 1))
        if lim is None:
            l0 = np.max(np.abs(lk))
            assert l0 > 0.015, lk                    # 1.6 rows off: the flat traces leak
        else:
            assert np.max(np.abs(lk)) < lim and np.max(np.abs(lk)) < 0.4 * l0, (lk, l0)


def test_model_save_load_roundtrip(model, tmp_path):
    m = model
    p = tmp_path / "m.npz"
    m.save(str(p))
    m2 = gc.GLModel.load(str(p))
    cols = np.arange(0, NX, 7)
    for a, b in zip(m.params(cols), m2.params(cols)):
        assert np.allclose(a, b)
    assert m2.reach == m.reach and m2.segment == m.segment and "columns" in m2.cuts


def test_config_choices_and_opts():
    import re
    import fibra.config as C
    from fibra.gui.app import _choices_from_desc
    from fibra import pipeline as pl
    src = open(C.__file__).read()
    want = {"joint_model": ["gl", "kernel", "legacy"],
            "joint_wings": ["auto", "flat", "fixed", "none"],
            "joint_background": ["gaps", "surface", "none", "constant", "linear", "quadratic"],
            "joint_shift": ["none", "frame"]}
    for k, v in want.items():
        d = re.search(r'"extract\.%s": "(.*?)",\n' % k, src).group(1)
        assert _choices_from_desc(d) == v
    p = C.ExtractParams()
    assert p.joint_model == "gl" and p.joint_background == "gaps"
    o = pl.joint_opts(p)
    assert o == dict(background="gaps", bg_iter=2, reach=0.0, shift="none",
                     shift_range=4.0, clip=0.0)


def test_legacy_joint_variance_is_inverse_diagonal(frames):
    """The legacy joint reports (N^-1)_ii, which includes the neighbours'
    uncertainty, and couples 3 neighbours by default."""
    from fibra.core.extract import _banded_inv_diag
    from fibra.config import ExtractParams
    import inspect
    rng = np.random.default_rng(0)
    n, bw = 60, 3
    A = rng.normal(size=(n, n))
    N = A @ A.T + n * np.eye(n)
    N = np.where(np.abs(np.subtract.outer(np.arange(n), np.arange(n))) <= bw, N, 0) + 2 * n * np.eye(n)
    ab = np.zeros((bw + 1, n))
    for k in range(bw + 1):
        ab[bw - k, k:] = np.diag(N, k)
    assert np.allclose(_banded_inv_diag(ab), np.diag(np.linalg.inv(N)))
    assert np.all(_banded_inv_diag(ab) >= 1.0 / np.diag(N) - 1e-15)
    assert ExtractParams().neighbours == 3
    assert inspect.signature(cext.extract_joint).parameters["neighbours"].default == 3
    assert inspect.signature(cext.extract_fibres).parameters["neighbours"].default == 3
    F, C, _ = frames
    live = np.ones(NF, bool); live[10] = False
    rn = cext.extract_joint(Image2D(data=F["sci"]), F["coeffs"], fwhm=8.0, read_noise=3.0)
    rc = cext.extract_joint(Image2D(data=C["sci"]), F["coeffs"], fwhm=8.0, read_noise=3.0)
    pull = ((rn.flux - rc.flux) / np.sqrt(rn.var))[live][:, 10:-10]
    assert 0.95 < np.std(pull) < 1.05, np.std(pull)
    # one weight per pixel from all traces: the leak into the two neighbours is
    # symmetric (0.2.6 weighted each fiber by its own model: 5 % and 15 %)
    lx = lambda d: cext.extract_joint(Image2D(data=d), F["coeffs"], fwhm=8.0, read_noise=3.0)
    lk = _leaks(lx, C["sci"], F["sci_noline_clean"], ks=(-1, 1))
    assert np.all(lk > 0) and np.all(lk < 0.04) and max(lk) / min(lk) < 1.4, lk


def test_pipeline_legacy_joint_skips_crosstalk(frames):
    """With crosstalk.pinhole set for the boxcar cross-talk correction, a joint
    extraction must not get that correction on top, and the legacy joint's
    flat+wings profile takes its wing from the flat, not the pinhole."""
    from fibra.config import ReductionConfig
    from fibra.instrument import get_spectrograph
    from fibra import pipeline as pl
    from fibra.core import crosstalk as cxt
    F, _, P = frames
    with tempfile.TemporaryDirectory() as d:
        fp, sp, pp = (os.path.join(d, n) for n in ("flat.fits", "sci.fits", "pin.fits"))
        _write(fp, F["flat"]); _write(sp, F["sci"]); _write(pp, P["img"])
        cfg = ReductionConfig()
        cfg.instrument = "smi"
        cfg.detproc.apply_gain = False
        cfg.extract.method = "joint"
        cfg.extract.joint_model = "legacy"
        cfg.extract.fwhm = 8.0
        cfg.extract.profile = "flat+wings"            # wing from the whole-slit fit of the flat
        cfg.extract.joint_ncuts = 3
        cfg.extract.joint_core = "gaussian"
        cfg.extract.trace_source = "flat"
        cfg.extract.trace_flat = fp
        cfg.extract.n_fibers_target = NF
        cfg.extract.peak_distance = 8
        cfg.extract.trace_order = 2
        cfg.crosstalk.pinhole = pp
        cfg.crosstalk.n_traces = 6
        out = os.path.join(d, "out"); os.makedirs(out)
        called = []
        orig = cxt.apply_crosstalk
        cxt.apply_crosstalk = lambda rss, *a, **k: (called.append(rss.header.get("EXTRMETH", "")), orig(rss, *a, **k))[1]
        try:
            ctx = pl.Ctx(cfg, get_spectrograph("smi"), None, out)
            ctx.load_frame(sp, "sci")
            pl._detproc(ctx)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rss = pl._extract(ctx)
        finally:
            cxt.apply_crosstalk = orig
        assert "cross-talk correction not applied to the science" in buf.getvalue()
        # flat+wings: the wing comes from the flat, never the pinhole
        assert "wing of every fiber from the flat" in buf.getvalue()
        assert "instrument description" not in buf.getvalue()
        assert not os.path.exists(os.path.join(out, "crosstalk_model.npz"))
        assert len(called) == 0                  # neither the joint science nor the joint flat
        assert "joint" not in rss.header.get("EXTRMETH", "")   # legacy joint: no gl header
        # the flat is extracted with the legacy joint too, never boxcar
        assert "legacy-joint-extracted" in buf.getvalue()
        flat = pl._ensure_flat_rss(ctx)
        hist = " ".join(str(h) for h in flat.header.get("HISTORY", []))
        assert "extract joint" in hist and "boxcar" not in hist


def _write(path, data):
    fits.PrimaryHDU(np.asarray(data, np.float32)).writeto(path, overwrite=True)


def test_pipeline_extract_joint_gl(frames):
    from fibra.config import ReductionConfig
    from fibra.instrument import get_spectrograph
    from fibra import pipeline as pl
    from fibra.provenance import cumulative_keys
    F, _, P = frames
    with tempfile.TemporaryDirectory() as d:
        fp, sp = (os.path.join(d, n) for n in ("flat.fits", "sci.fits"))
        _write(fp, F["flat"]); _write(sp, F["sci"])
        cfg = ReductionConfig()
        cfg.instrument = "smi"
        spec = get_spectrograph("smi")
        cfg.detproc.apply_gain = False
        cfg.extract.method = "joint"
        cfg.extract.trace_source = "flat"
        cfg.extract.trace_flat = fp
        cfg.extract.n_fibers_target = NF
        cfg.extract.peak_distance = 8
        cfg.extract.trace_order = 2
        cfg.extract.joint_ncuts = 5
        cfg.extract.joint_cut_half = 8
        out = os.path.join(d, "out")
        os.makedirs(out)
        stages = ["detproc", "cosrem", "extract", "flatfield"]
        k_gl = cumulative_keys("sci", stages, cfg)
        ctx = pl.Ctx(cfg, spec, None, out)
        ctx.load_frame(sp, "sci")
        pl._detproc(ctx)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rss = pl._extract(ctx)
        log = buf.getvalue()
        assert rss.flux.shape == (NF, NX)
        assert rss.header["EXTRMETH"] == "joint-gl"
        assert "crosstalk" not in log.lower() or "skipped" not in log.lower()
        assert "wings from the flat" in log                          # the whole-slit model
        for f in ("joint_glprofile.npz", "joint_glprofile.npz.key", "flat_rss.fits",
                  "sci_jointcorr.fits"):
            assert os.path.exists(os.path.join(out, f)), f
        flat = pl._ensure_flat_rss(ctx)
        assert flat.header["EXTRMETH"] == "joint-gl"
        # flat-fielded relative fluxes against the truth
        lc = NX // 2
        cc = np.r_[0:lc - 15, lc + 15:NX]
        live = np.ones(NF, bool); live[10] = False
        truth = F["amp_sci"] / F["amp_flat"]
        pf = np.median(rss.flux[:, cc] / flat.flux[:, cc] / truth[:, cc], axis=1)[live]
        pf = pf / np.median(pf) - 1
        assert np.std(pf) < 0.012, np.std(pf)
        # the cached model is reused by a new run
        ctx2 = pl.Ctx(cfg, spec, None, out)
        ctx2.load_frame(sp, "sci")
        pl._detproc(ctx2)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            pl._extract(ctx2)
        assert "reusing joint_glprofile.npz" in buf.getvalue()
        # provenance: legacy and gl differ; a changed flat re-keys extract
        cfg.extract.joint_model = "legacy"
        assert cumulative_keys("sci", stages, cfg)["extract"] != k_gl["extract"]
        cfg.extract.joint_model = "gl"
        _write(fp, F["flat"] * 1.01)
        k2 = cumulative_keys("sci", stages, cfg)
        assert k2["extract"] != k_gl["extract"] and k2["detproc"] == k_gl["detproc"]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))


def test_disc_core_recovers_flat_topped_profile():
    """Flat-topped cores (fibre-face disc convolved with a Gaussian): the disc
    core recovers r_d, sigma and the wing; a Gaussian core fitted to the same
    cut leaves the shoulders to the wing and drives f_l toward zero."""
    D = sg.make_disc_cut(nfib=NF)
    live = np.ones(NF, bool); live[10] = False
    d = gc.fit_cut_slit(D["prof"], D["cen"], pitch=14.0, core="disc")
    assert abs(np.median(d["rd"] / D["rd"] - 1)) < 0.01
    assert abs(np.median(d["sigma"][live] / D["sigma"][live] - 1)) < 0.02
    assert abs(np.median(d["fl"] / D["fl"] - 1)) < 0.05
    assert abs(np.median(d["gamma"] / D["gamma"] - 1)) < 0.05
    assert d["rms"] < 1e-4
    g = gc.fit_cut_slit(D["prof"], D["cen"], pitch=14.0, core="gaussian")
    assert np.median(g["fl"]) < 0.3 * np.median(D["fl"])
    assert g["rms"] > 30 * d["rms"]


def test_disc_core_auto_and_extraction(tmp_path):
    """core='auto' picks the disc core on a flat with flat-topped cores; the
    joint extraction with it keeps the leak to the neighbours small and the
    model round-trips through the npz."""
    kw = dict(nfib=NF, nx=40, seed=0, line_fibre=LINE, disc_rd=5.0, line_col=20)
    F = sg.make_frames(**kw)
    C = sg.make_frames(noise=False, **kw)
    C0 = sg.make_frames(noise=False, line_amp=0.0, **kw)
    m = gc.fit_flat(F["flat"], F["coeffs"], ncuts=3, half=6, wings="flat", core="auto",
                    verbose=False)
    assert m.core == "disc" and m.c_rd is not None
    ga, di = m.cuts["core_auto"]
    assert di < 0.5 * ga
    assert abs(np.median(m.disc([20])) / 5.0 - 1) < 0.05
    img = lambda d: Image2D(data=d)
    jx = lambda d: gc.extract_joint_gl(img(d), F["coeffs"], m, read_noise=3.0, verbose=False)
    lj = _leaks(jx, C["sci"], C0["sci"])
    assert np.max(np.abs(lj)) < 0.015, lj
    p = str(tmp_path / "m.npz"); m.save(p)
    m2 = gc.GLModel.load(p)
    assert m2.core == "disc" and np.allclose(m2.c_rd, m.c_rd)
    assert np.allclose(m2.disc([5, 30]), m.disc([5, 30]))


def test_disc_radius_per_trace_and_flag():
    """A fibre at the slit end with a smaller disc radius than the rest, and
    an interior fibre with a larger one: the per-trace radius fit (several
    adjacent cuts, inside the whole-slit model) recovers both radii, lowers
    the flat residual around them, and the radius along the slit alone leaves
    them with a residual that the QA flags."""
    odd = {NF - 1: 3.8, 26: 6.3}
    kw = dict(nfib=NF, nx=48, seed=2, line_fibre=LINE, disc_rd=5.0, disc_rd_trace=odd)
    F = sg.make_frames(**kw)
    fit = lambda **k: gc.fit_flat(F["flat"], F["coeffs"], ncuts=3, half=4, wings="flat",
                                  core="disc", verbose=False, **k)
    mt = fit(trace_disc=True, disc_cuts=5)
    ms = fit(trace_disc=False, flag_resid=0.01)
    rt = mt.disc([24])[:, 0]; rs = ms.disc([24])[:, 0]
    for i, r in odd.items():
        assert abs(rt[i] - r) < 0.25, (i, rt[i], r)
        assert abs(rs[i] - r) > 0.5, (i, rs[i], r)
    live = np.array([i for i in range(NF) if i not in odd and i != 10])
    assert abs(np.median(rt[live]) - 5.0) < 0.1
    tt = np.nanmedian(mt.cuts["trace_resid"], axis=0)
    ts = np.nanmedian(ms.cuts["trace_resid"], axis=0)
    for i in odd:
        assert tt[i] < 0.5 * ts[i], (i, tt[i], ts[i])
        assert i in set(ms.cuts["flagged"].tolist())
    assert int(mt.cuts["disc_trace"]) == 1 and int(ms.cuts["disc_trace"]) == 0
    assert mt.cuts["rd_slit"].shape == mt.cuts["slit_rd"].shape
    # the nearly dead fibre (2% throughput) is weakly constrained: the pull
    # holds it near the slit radius in at least a cut, and its radius stays near 5
    assert mt.cuts["rd_pulled"][:, 10].any()
    assert abs(rt[10] - 5.0) < 0.6
