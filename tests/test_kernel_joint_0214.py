"""fibra 0.2.14: joint extraction with a convolution kernel fitted on the flat
(extract.joint_model: kernel)."""
import contextlib
import io
import os
import sys
import tempfile

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
from astropy.io import fits                                    # noqa: E402
import synth_kernel as sk                                      # noqa: E402
from fibra.core import kernel as kk, glcomb as gc              # noqa: E402
from fibra.containers import Image2D                           # noqa: E402


@pytest.fixture(scope="module")
def frames():
    return sk.make()


@pytest.fixture(scope="module")
def model(frames):
    return kk.fit_flat(frames["flat"], frames["coeffs"], ncuts=3, half=8, verbose=False)


def test_kernel_follows_the_asymmetric_profile(frames, model):
    F = frames
    assert np.nanmedian(model.rms) < 0.01 and model.cuts["flagged"].size == 0
    u = model.grid
    cen = F["cen"]; mid = 0.5 * (cen[0] + cen[-1]); half = 0.5 * (cen[-1] - cen[0])
    Kt = model.trace_kernels(1)
    assert np.allclose(Kt.sum(1) / model.oversample, 1.0)
    for i in (2, 30, 57):
        side = 1 if cen[i] > mid else -1
        a = 0.35 * (abs(cen[i] - mid) / half) ** 2
        truth = sk.unit_profile(u, side, a)
        assert np.max(np.abs(Kt[i] - truth)) < 0.1 * truth.max(), i
    # the shoulder points away from the slit centre at both ends
    asy = model.asymmetry()[1]
    assert asy[0] < -0.15 and asy[-1] > 0.15 and abs(asy[30]) < 0.1


def test_kernel_extraction_amplitudes(frames, model):
    F = frames
    r = gc.extract_joint_gl(Image2D(data=F["sci"]), F["coeffs"], model, background="none",
                            verbose=False)
    assert r.header["EXTRMETH"] == "joint-kernel"
    fx = np.median(r.flux[:, 10:-10], axis=1)
    false = np.array([fx[d] / fx[b] for d, b in zip(F["dark"], F["bright"])])
    assert np.max(np.abs(false)) < 0.006, false            # a dark fibre beside a 30x brighter fibre
    ok = np.array([i for i in range(len(fx)) if i not in F["dark"] + F["bright"]])
    rel = fx[ok] / F["amps"][ok]
    assert abs(np.median(rel) - 1) < 0.01 and np.std(rel) < 0.025
    assert np.all(np.abs(fx[F["bright"]] / F["amps"][F["bright"]] - 1) < 0.01)
    assert np.all(r.var[:, 10:-10] > 0)


def test_kernel_model_round_trip(model, tmp_path):
    p = model.save(str(tmp_path / "k.npz"))
    m2 = kk.KernelModel.load(p)
    assert np.allclose(m2.kern, model.kern) and m2.reach == model.reach and len(m2) == len(model)
    dy = np.linspace(-20, 20, 81)[None, :, None] * np.ones((2, 1, 3))
    assert np.allclose(m2.profile(dy, [0, 5, 59], [10, 70]), model.profile(dy, [0, 5, 59], [10, 70]))
    with pytest.raises((ValueError, KeyError)):
        gc.GLModel.load(p)
    with pytest.raises(ValueError):
        kk.KernelModel.load(_gl_file(tmp_path))


def _gl_file(tmp_path):
    p = str(tmp_path / "gl.npz")
    np.savez(p, x0=0)
    return p


def test_pipeline_extract_joint_kernel(frames):
    from fibra.config import ReductionConfig
    from fibra.instrument import get_spectrograph
    from fibra import pipeline as pl
    from fibra.provenance import cumulative_keys
    F = frames
    nf = F["cen"].size
    with tempfile.TemporaryDirectory() as d:
        fp, sp = (os.path.join(d, n) for n in ("flat.fits", "sci.fits"))
        fits.PrimaryHDU(F["flat"].astype(np.float32)).writeto(fp)
        fits.PrimaryHDU((F["sci"] + 20).astype(np.float32)).writeto(sp)
        cfg = ReductionConfig()
        cfg.instrument = "smi"
        spec = get_spectrograph("smi")
        cfg.detproc.apply_gain = False
        cfg.extract.method = "joint"
        cfg.extract.joint_model = "kernel"
        cfg.extract.trace_source = "flat"
        cfg.extract.trace_flat = fp
        cfg.extract.n_fibers_target = nf
        cfg.extract.peak_distance = 8
        cfg.extract.trace_order = 1
        cfg.extract.joint_ncuts = 3
        cfg.extract.joint_cut_half = 8
        out = os.path.join(d, "out"); os.makedirs(out)
        stages = ["detproc", "cosrem", "extract", "flatfield"]
        k1 = cumulative_keys("sci", stages, cfg)
        ctx = pl.Ctx(cfg, spec, None, out)
        ctx.load_frame(sp, "sci")
        pl._detproc(ctx)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rss = pl._extract(ctx)
        assert rss.flux.shape[0] == nf and rss.header["EXTRMETH"] == "joint-kernel"
        for f in ("joint_kernel.npz", "joint_kernel.npz.key", "joint_kernel_qa.png", "flat_rss.fits"):
            assert os.path.exists(os.path.join(out, f)), f
        flat = pl._ensure_flat_rss(ctx)
        assert flat.header["EXTRMETH"] == "joint-kernel"
        ctx2 = pl.Ctx(cfg, spec, None, out)
        ctx2.load_frame(sp, "sci"); pl._detproc(ctx2)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            pl._extract(ctx2)
        assert "reusing joint_kernel.npz" in buf.getvalue()
        cfg.extract.joint_model = "gl"
        assert cumulative_keys("sci", stages, cfg)["extract"] != k1["extract"]
        cfg.extract.joint_model = "kernel"; cfg.extract.joint_kernel_slit_order = 3
        assert cumulative_keys("sci", stages, cfg)["extract"] != k1["extract"]


def test_kernel_per_trace_and_the_pull(frames):
    """A kernel for every trace, all fitted together at a cut, pulled toward
    the slit series: a lower flat residual and amplitudes at least as good as
    the series; without the pull the flat cannot assign the light between
    neighbours and the amplitudes go wrong."""
    F = frames
    def run(**kw):
        m = kk.fit_flat(F["flat"], F["coeffs"], ncuts=3, half=8, verbose=False, **kw)
        r = gc.extract_joint_gl(Image2D(data=F["sci"]), F["coeffs"], m, background="none",
                                verbose=False)
        fx = np.median(r.flux[:, 10:-10], axis=1)
        ok = np.array([i for i in range(len(fx)) if i not in F["dark"] + F["bright"]])
        return m, float(np.std(fx[ok] / F["amps"][ok]))
    ms, ss = run(per_trace=False)
    mt, st = run(per_trace=True, trace_pull=1.0)
    m0, s0 = run(per_trace=True, trace_pull=0.0)
    assert ms.tkern is None and mt.tkern.shape == (3, 60, mt.kern.shape[-1])
    assert np.nanmedian(mt.rms) < 0.6 * np.nanmedian(ms.rms)
    assert st <= ss + 0.002 and s0 > 5 * st
