"""Trace registration from the sky lines, the profile-width check with the
per-fiber aperture table, the airmass scaling of the telluric correction, and
chip-gap masking."""
import contextlib
import io
import os
import sys
import tempfile

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from astropy.io import fits                                    # noqa: E402
import synth_glcomb as sg                                      # noqa: E402
from fibra.containers import Image2D                           # noqa: E402
from fibra.core import glcomb as gc, tracereg as tr            # noqa: E402

NF, NX = 48, 120
SKY = (25, 50, 75, 95)
SKY7 = (22, 35, 48, 61, 74, 87, 98)             # enough lines to judge a rotation


def _write(path, data):
    fits.PrimaryHDU(np.asarray(data, np.float32)).writeto(path, overwrite=True)


@pytest.fixture(scope="module")
def regframes():
    wid = np.ones(NF); wid[30] = 1.25
    F = sg.make_frames(nfib=NF, nx=NX, seed=0, line_fibre=20, flat_shift=0.6, sky_cols=SKY,
                       sky_amp=3000.0, sci_width=wid)
    m = gc.fit_flat(F["flat"], F["coeffs"], ncuts=3, half=8, wings="flat", core="gaussian",
                    verbose=False)
    return F, m


# ---------------------------------------------------------------- registration, width check
def test_registration_offset_and_widths_from_sky_lines(regframes):
    F, m = regframes
    r = tr.measure(Image2D(data=F["sci"]), F["coeffs"], m, flat_image=Image2D(data=F["flat"]))
    assert r["n_lines"] == len(SKY)
    assert abs(r["offset"] - 0.6) < 0.03, r["offset"]
    assert r["offset_err"] < 0.02
    wr = r["width_ratio"]
    assert abs(wr[30] - 1.25) < 0.03, wr[30]                      # the defocused fiber
    we = r["width_err"]
    assert np.isfinite(we[30]) and abs(wr[30] - 1.0) - 2.0 * we[30] > 0.1, we[30]   # significant
    others = np.delete(wr, [30, 10])
    assert abs(np.nanmedian(others) - 1) < 0.01
    assert np.nanpercentile(np.abs(others - 1), 90) < 0.03
    # no sky lines: nothing measured
    F0 = sg.make_frames(nfib=NF, nx=NX, seed=0, noise=False)
    r0 = tr.measure(Image2D(data=F0["sci"]), F0["coeffs"], m)
    assert r0["offset"] is None and r0["n_lines"] == 0


def test_fit_rotation_line_with_an_outlier():
    x = np.array([100., 400., 700., 1000., 1300., 1600., 1900.])
    y = 1.0 + 2e-4 * (x - 1000.0)
    y[3] += 0.8                                                    # a bad line
    f = tr.fit_rotation(x, y, 1000.0)
    assert abs(f["a"] - 1.0) < 1e-6 and abs(f["theta"] - 2e-4) < 1e-9
    assert not f["used"][3] and f["used"].sum() == 6
    assert tr.fit_rotation(x[:2], y[:2], 1000.0) is None


def test_registration_measures_a_rotation(regframes):
    """Science traces moved by 0.4 rows and rotated by 1.5 rows over the frame:
    both measured; no rotation when the traces only move."""
    F, m = regframes
    rot = 1.5 / NX
    Fr = sg.make_frames(nfib=NF, nx=NX, seed=0, line_fibre=20, flat_shift=0.4, sci_rot=rot,
                        sky_cols=SKY7, sky_amp=3000.0)
    r = tr.measure(Image2D(data=Fr["sci"]), Fr["coeffs"], m, flat_image=Image2D(data=Fr["flat"]))
    assert r["rotation_significant"], r
    assert abs(r["rotation"] - rot) < 0.15 * rot, (r["rotation"], rot)
    assert abs(r["offset0"] - 0.4) < 0.03, r["offset0"]
    assert r["x0"] == NX // 2 and len(r["columns"]) >= 5
    # the measured line puts the traces back: offsets at the line columns
    pred = r["offset0"] + r["rotation"] * (np.asarray(r["columns"]) - r["x0"])
    true = 0.4 + rot * (np.asarray(r["columns"]) - NX // 2)
    assert np.max(np.abs(pred - true)) < 0.05
    # widths are measured at the rotated traces: not biased
    assert abs(np.nanmedian(np.delete(r["width_ratio"], [10])) - 1) < 0.01
    # a pure offset with the same lines: no significant rotation
    F7 = sg.make_frames(nfib=NF, nx=NX, seed=0, line_fibre=20, flat_shift=0.4, sky_cols=SKY7, sky_amp=3000.0)
    r0 = tr.measure(Image2D(data=F7["sci"]), F7["coeffs"], m)
    assert not r0["rotation_significant"], (r0["rotation"], r0["rotation_err"])
    assert abs(r0["rotation"]) * (NX // 2) < 0.05
    # four lines are too few to judge a rotation
    r4 = tr.measure(Image2D(data=F["sci"]), F["coeffs"], m)
    assert r4["rotation"] is not None and not r4["rotation_significant"]


def test_pipeline_applies_the_rotation(regframes):
    """traceflex records the rotation, and the extraction moves the traces by
    the fitted line (TRSHIFT, TRSHROT)."""
    from fibra.instrument import get_spectrograph
    from fibra import pipeline as pl
    rot = 1.5 / NX
    Fr = sg.make_frames(nfib=NF, nx=NX, seed=0, line_fibre=20, flat_shift=0.4, sci_rot=rot,
                        sky_cols=SKY7, sky_amp=3000.0)
    with tempfile.TemporaryDirectory() as d:
        fp, sp = (os.path.join(d, n) for n in ("flat.fits", "sci.fits"))
        _write(fp, Fr["flat"]); _write(sp, Fr["sci"])
        out = os.path.join(d, "out"); os.makedirs(out)
        cfg = _reg_cfg(fp, "auto")
        with contextlib.redirect_stdout(io.StringIO()):
            pl.run_pipeline(cfg, get_spectrograph("smi"), None, [sp], ["detproc", "traceflex", "extract"], out)
        h = fits.getheader(os.path.join(out, "sci_tflex.fits"))
        assert h["TRREGAPP"] and h["TRREGRAP"] and h["TRREGRSG"]
        assert abs(h["TRREGROT"] - rot) < 0.15 * rot and abs(h["TRREGA0"] - 0.4) < 0.03
        hr = fits.getheader(os.path.join(out, "sci_rss.fits"))
        assert abs(hr["TRSHROT"] - h["TRREGROT"]) < 1e-8 and abs(hr["TRSHIFT"] - h["TRREGA0"]) < 1e-3
        assert os.path.exists(os.path.join(out, "sci_tracereg_lines.csv"))
        # the moved traces follow the rotated science traces
        co = pl._registered_coeffs(type("C", (), {"img": type("I", (), {"header": h})()})(), Fr["coeffs"])
        xs = np.arange(NX)
        moved = np.array([np.polyval(c, xs) for c in co])
        truth = Fr["cen"] + 0.4 + rot * (xs - NX // 2)[None, :]
        assert np.max(np.abs(moved - truth)) < 0.12


def test_expected_crosstalk_and_tolerable_width(regframes):
    _, m = regframes
    co = regframes[0]["coeffs"]
    j0 = tr.expected_crosstalk(m, co, method="joint", offset=0.0)
    assert np.max(np.abs(j0["leak"])) < 1e-3 and abs(j0["own"]) < 1e-9
    b0 = tr.expected_crosstalk(m, co, method="boxcar", offset=0.0, lower=-5.8, upper=5.8)
    assert 0.02 < b0["leak"][1] < 0.05                           # boxcar: the neighbours' Gaussian+wing
    j6 = tr.expected_crosstalk(m, co, method="joint", offset=0.6)
    assert tr.effect(j6) > 0.003                                  # an offset makes the joint leak
    j6w = tr.expected_crosstalk(m, co, method="joint", offset=0.0, width=1.1)
    assert tr.effect(j6w) > 0.005
    w = tr.tolerable_width(m, co, method="joint", tol=0.01)
    assert 0.005 < w < 0.2
    assert tr.effect(tr.expected_crosstalk(m, co, method="joint", width=1 + 0.8 * w)) < 0.0105


def _reg_cfg(fp, register="auto"):
    from fibra.config import ReductionConfig
    cfg = ReductionConfig()
    cfg.instrument = "smi"
    cfg.detproc.apply_gain = False
    cfg.extract.method = "joint"
    cfg.extract.trace_source = "flat"
    cfg.extract.trace_flat = fp
    cfg.extract.n_fibers_target = NF
    cfg.extract.peak_distance = 8
    cfg.extract.trace_order = 2
    cfg.extract.joint_ncuts = 3
    cfg.extract.joint_cut_half = 8
    cfg.extract.joint_core = "gaussian"
    cfg.traceflex.apply = register
    return cfg


def test_pipeline_traceflex_recorded(regframes, monkeypatch):
    from fibra.instrument import get_spectrograph
    from fibra import pipeline as pl
    F, _ = regframes
    with tempfile.TemporaryDirectory() as d:
        fp, sp = (os.path.join(d, n) for n in ("flat.fits", "sci.fits"))
        _write(fp, F["flat"]); _write(sp, F["sci"])
        out = os.path.join(d, "out"); os.makedirs(out)
        # ask: answered at the terminal
        cfg = _reg_cfg(fp, "ask")
        monkeypatch.setattr(pl, "_ask_yes_no", lambda prompt: True)
        ctx = pl.Ctx(cfg, get_spectrograph("smi"), None, out)
        ctx.load_frame(sp, "sci")
        pl._detproc(ctx)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            img = pl._traceflex(ctx)                 # before extraction
            rss = pl._extract(ctx)
        assert img.header["TRREGAPP"] is True and "TRREGOFF" in img.header
        log = buf.getvalue()
        h = rss.header
        assert abs(h["TRREGOFF"] - 0.6) < 0.05 and h["TRREGAPP"] is True
        assert h["TRREGHOW"] == "user" and h["TRREGN"] == len(SKY)
        assert h["TRREGXT"] > 0 and "TRWIDTOL" in h
        assert h["TRWIDNFL"] >= 1 and "31" in h["TRWIDFL"].split(",")
        assert "Expected from the flat model" in log and "corrected by" in log and "(user" in log
        assert "traces moved by" in log                       # extract applies the decision
        assert "trace flexure" in " ".join(str(x) for x in h.get("HISTORY", []))
        tab = open(os.path.join(out, "sci_tracereg.csv")).read()
        assert "31,1.2" in tab
        from fibra.qa import stage_metrics
        qm = stage_metrics("extract", rss)
        assert abs(qm["trace_offset"] - 0.6) < 0.05 and qm["trace_registered"] == 1.0
        # the flat keeps its own traces
        flat = pl._ensure_flat_rss(ctx)
        assert "TRREGOFF" not in flat.header
        # registered flat-fielded fluxes are better than unregistered
        cfg2 = _reg_cfg(fp, "no")
        ctx2 = pl.Ctx(cfg2, get_spectrograph("smi"), None, out)
        ctx2.load_frame(sp, "sci"); pl._detproc(ctx2)
        with contextlib.redirect_stdout(io.StringIO()):
            pl._traceflex(ctx2)
            rss2 = pl._extract(ctx2)
        assert rss2.header["TRREGAPP"] is False and rss2.header["TRREGHOW"] == "no"
        live = np.ones(NF, bool); live[[10, 30]] = False
        cc = np.r_[0:20, 30:45, 55:70, 80:90, 100:NX]
        truth = F["amp_sci"] / F["amp_flat"]
        def scat(r):
            pf = np.median(r.flux[:, cc] / flat.flux[:, cc] / truth[:, cc], axis=1)[live]
            return np.std(pf / np.median(pf))
        assert scat(rss) < scat(rss2)


def test_aperture_table_exclude(regframes):
    from fibra.core.aperture import ApertureSet
    a = ApertureSet(NF, -5, 5)
    n = a.load_text("fiber,col,centre,half\n3,-1,0,2.5\n31,exclude\n")
    assert n == 2 and a.excluded == {30} and a.at(2, 10)[1:] == (-2.5, 2.5)
    assert not a.is_uniform() and "excluded: 31" in a.summary()
    b = ApertureSet(NF, -5, 5); b.load_text(a.to_text())
    assert b.excluded == {30} and b.at(2, 10)[1:] == (-2.5, 2.5)
    from fibra.containers import RSS
    from fibra import pipeline as pl
    r = RSS(flux=np.ones((NF, 10)))
    r = pl._apply_exclusions(r, a)
    assert r.mask[30].all() and not r.mask[29].any() and r.header["EXCLFIB"] == "31"


# ---------------------------------------------------------------- telluric airmass scaling
def _telluric_case(water=1.0):
    from fibra.containers import RSS, Spectrum
    from fibra.core import telluric as ctel
    w = np.linspace(6500.0, 10100.0, 3601)
    tau = np.zeros_like(w)
    for (lo, hi), sp in zip(ctel.DEFAULT_BANDS, ctel.band_species(ctel.DEFAULT_BANDS)):
        m = (w > lo) & (w < hi)                  # absorption confined to the band window
        tau[m] += ((0.6 if sp == "O2" else 0.3) * np.sin(np.pi * (w[m] - lo) / (hi - lo)) ** 2
                   * (1 + 0.5 * np.cos(w[m] / 3.0)))
    bo, bh = 0.55, 0.60
    sp_of = np.full(w.size, "H2O", object)
    for (lo, hi), sp in zip(ctel.DEFAULT_BANDS, ctel.band_species(ctel.DEFAULT_BANDS)):
        sp_of[(w >= lo) & (w <= hi)] = sp
    beta = np.where(sp_of == "O2", bo, bh)
    T = lambda X, wf=1.0: np.exp(-tau * np.where(sp_of == "O2", 1.0, wf) * X ** beta)
    cont = 1000.0 * (1 + 0.2 * (w - 8000) / 1500)
    std = Spectrum(flux=cont * T(1.2), wavelength=w, header=fits.Header({"AIRMASS": 1.2}))
    sci_cont = 50.0 * (1 - 0.1 * (w - 8000) / 1500)
    flux = np.repeat((sci_cont * T(1.8, water))[None, :], 5, axis=0)
    rss = RSS(flux=flux, var=np.ones_like(flux), wavelength=w, header=fits.Header({"AIRMASS": 1.8}))
    return ctel, rss, std, sci_cont, w


def test_telluric_airmass_scaling():
    ctel, rss, std, sci_cont, w = _telluric_case()
    kw = dict(source="standard", std=std, fit_order=3, sky_bridge=False)
    with contextlib.redirect_stdout(io.StringIO()):
        a = ctel.correct_telluric(rss, airmass_scaling=True, **kw)
        b = ctel.correct_telluric(rss, airmass_scaling=False, **kw)
    band = np.zeros(w.size, bool)
    for lo, hi in ctel.DEFAULT_BANDS:
        band |= (w >= lo) & (w <= hi)
    ra = np.abs(a.flux[0] / sci_cont - 1)[band]
    rb = np.abs(b.flux[0] / sci_cont - 1)[band]
    assert np.percentile(ra, 99) < 0.01, np.percentile(ra, 99)
    assert np.percentile(rb, 99) > 0.05
    h = a.header
    assert h["TELASCL"] is True and h["TELXSCI"] == 1.8 and h["TELXREF"] == 1.2
    assert abs(h["TELEXO2"] - 1.5 ** 0.55) < 1e-4 and abs(h["TELEXH2O"] - 1.5 ** 0.60) < 1e-4
    assert "telluric airmass scaling" in " ".join(str(x) for x in h.get("HISTORY", []))
    assert ctel.band_species(ctel.DEFAULT_BANDS) == ["O2", "H2O", "O2", "H2O", "H2O"]


def test_telluric_fitted_water_scale():
    ctel, rss, std, sci_cont, w = _telluric_case(water=1.3)
    with contextlib.redirect_stdout(io.StringIO()):
        a = ctel.correct_telluric(rss, source="standard", std=std, fit_order=3, sky_bridge=False,
                                  fit_water=True)
    assert abs(a.header["TELWSCL"] - 1.3) < 0.05, a.header["TELWSCL"]
    m = np.zeros(w.size, bool)
    for lo, hi in ctel.DEFAULT_BANDS:
        m |= (w >= lo) & (w <= hi)
    assert np.percentile(np.abs(a.flux[0] / sci_cont - 1)[m], 99) < 0.02


# ---------------------------------------------------------------- chip gaps
def test_chip_gap_mask_in_detproc():
    from fibra.core import detproc as cdet
    raw = np.full((40, 300), 500.0)
    raw[:, 100:110] = 0.0                       # a zero-filled gap of a mosaicked frame
    raw[:, 200:206] = 0.0
    img = Image2D(data=raw, header=fits.Header({"CCDSUM": "2 2"}))
    out = cdet.process_detector(img, gain=1.0, read_noise=3.0, chip_gaps="auto", chip_gap_pad=2)
    m = out.mask
    assert m[:, 98:112].all() and m[:, 198:208].all()
    assert not m[:, 95:97].any() and not m[:, 113:197].any()
    assert out.header["CHIPGAPS"] == "98-111;198-207"
    # an instrument list in unbinned raw pixels: binning 2 and a trim offset of 10
    out = cdet.process_detector(img, gain=1.0, read_noise=3.0, trim_region=[0, 40, 10, 300],
                                chip_gaps=[[200, 219]], chip_gap_pad=1)
    assert out.mask.shape == (40, 290)
    cols = np.where(out.mask.all(axis=0))[0]
    assert cols.min() == 100 - 10 - 1 and cols.max() == 109 - 10 + 1
    # orientation: the gap columns become rows after a transpose
    out = cdet.process_detector(img, gain=1.0, read_noise=3.0, chip_gaps=[[200, 219]],
                                orient="transpose")
    assert out.mask[100:110, :].all() and not out.mask[90, :].any()


def test_chip_gap_extraction_and_wavecal_mask():
    from fibra.core import extract as cext, wavecal as wc
    from fibra.containers import RSS
    F = sg.make_frames(nfib=40, nx=200, seed=0, noise=False, line_fibre=5)
    data = F["sci"].copy()
    data[:, 90:100] = 0.0
    m = np.zeros(data.shape, bool); m[:, 88:102] = True
    img = Image2D(data=data, mask=m)
    for meth in ("boxcar", "optimal"):
        r = cext.extract_fibres(img, F["coeffs"], method=meth, lower=-5, upper=5, fwhm=8.0)
        assert r.mask is not None and r.mask[:, 88:102].all(), meth
        assert not r.mask[:, 10:80].any(), meth
    # wavecal: the mask moves with each fiber's own solution
    nf, npix = 4, 200
    rss = RSS(flux=np.ones((nf, npix)), var=np.ones((nf, npix)), mask=np.zeros((nf, npix), bool))
    rss.mask[:, 100:105] = True
    sols = {k: wc.DispSolution.fit(np.arange(npix), 5000.0 + 2.0 * (np.arange(npix) + 3.0 * k),
                                   kind="legendre", order=1, npix=npix) for k in range(nf)}
    dck = dict(w1=5000.0, dw=2.0, nw=220, log=False, flux_conserve=True, interp="linear", nsinc=21)
    om = wc.rebin_mask(rss.mask, sols, dck)
    for k in range(nf):
        bad = np.where(om[k])[0]
        # fiber k: input pixel p sits at output pixel p + 3k
        assert bad.min() >= 100 + 3 * k - 1 and bad.max() <= 104 + 3 * k + 1, (k, bad)
        assert om[k, 100 + 3 * k:105 + 3 * k].all()
    # garbage in the masked pixels does not reach the good output pixels
    rss.flux[:, 100:105] = 1e6
    f, _ = wc.dispcor(wc.fill_masked(rss.flux, rss.mask), sols, verbose=False,
                      **{k: v for k, v in dck.items()})
    good = ~om & (np.arange(220)[None, :] > 12) & (np.arange(220)[None, :] < 190)
    assert np.allclose(f[good], 1.0)


def test_chip_gap_honoured_in_flatnorm_skysub_fluxcal_telluric_cube():
    from fibra.containers import RSS, Spectrum, FiberMap
    from fibra.core import flatnorm as cfn, skysub as css, telluric as ctel, cube as ccube
    rng = np.random.default_rng(3)
    nf, npix = 30, 400
    w = 6000.0 + 2.0 * np.arange(npix)
    gap = np.zeros(npix, bool); gap[180:200] = True
    base = 1000.0 * (1 + 0.3 * np.sin(np.arange(npix) / 80.0))
    flux = base[None, :] * (0.9 + 0.2 * rng.random(nf))[:, None]
    mask = np.repeat(gap[None, :], nf, axis=0)
    bad_flux = np.where(mask, 1e5, flux)
    # flat normalisation: the fit ignores the gap
    a = cfn.normalise_flat(RSS(flux=bad_flux, mask=mask, wavelength=w), edge_cut=10, order=5)
    b = cfn.normalise_flat(RSS(flux=flux, mask=mask, wavelength=w), edge_cut=10, order=5)
    assert np.allclose(a.flux[:, ~gap], b.flux[:, ~gap], rtol=1e-9)
    # sky subtraction: identical outside the gap
    fm = FiberMap(trace=np.arange(1, nf + 1), sky_x=rng.random(nf) * 10, sky_y=rng.random(nf) * 10,
                  is_sky=np.r_[np.ones(10, bool), np.zeros(nf - 10, bool)])
    sky = 200.0 * np.exp(-0.5 * ((np.arange(npix) - 250) / 1.5) ** 2)
    s_clean = flux + sky[None, :]
    kw = dict(zoning="none", continuum_order=3, ivar_weight=False)
    ra = css.subtract_sky(RSS(flux=np.where(mask, 1e5, s_clean), mask=mask, wavelength=w,
                              fibermap=fm), fm, **kw)
    rb = css.subtract_sky(RSS(flux=s_clean, mask=mask, wavelength=w, fibermap=fm), fm, **kw)
    assert np.allclose(ra.flux[:, ~gap], rb.flux[:, ~gap], rtol=1e-6, atol=1e-6)
    # telluric continuum of the standard: the masked channels stay out
    stdf = 1000.0 * (1 + 0.1 * (w - 6400) / 400)
    s1 = Spectrum(flux=np.where(gap, 1e5, stdf), wavelength=w, mask=gap)
    s0 = Spectrum(flux=stdf, wavelength=w)
    tw1, tt1 = ctel.build_telluric_from_standard(s1, bands=((6300.0, 6340.0),), fit_order=3)
    tw0, tt0 = ctel.build_telluric_from_standard(s0, bands=((6300.0, 6340.0),), fit_order=3)
    assert np.allclose(tt1, tt0, atol=1e-6)
    # cube: a masked pixel is left out like a NaN flux
    x = np.linspace(0, 6, 30); y = np.tile([0.0, 1.0, 2.0], 10)
    fmc = FiberMap(trace=np.arange(1, nf + 1), sky_x=x, sky_y=y)
    cm = mask.copy(); cm[:, :] = False; cm[7, 50] = True
    f2 = flux.copy(); f2[7, 50] = 1e9
    c1 = ccube.rss_to_cube(RSS(flux=f2, var=np.ones_like(f2), mask=cm, wavelength=w, fibermap=fmc),
                           fmc, plate_scale=1.0, out_arcsec_per_pixel=0.5)
    f3 = flux.copy(); f3[7, 50] = np.nan
    c2 = ccube.rss_to_cube(RSS(flux=f3, var=np.ones_like(f3), wavelength=w, fibermap=fmc),
                           fmc, plate_scale=1.0, out_arcsec_per_pixel=0.5)
    assert np.allclose(c1.flux[50], c2.flux[50]) and np.nanmax(c1.flux[50]) < 1e5


def test_chip_gap_sensitivity_points(tmp_path):
    from fibra.containers import Spectrum
    from fibra.core import fluxcal as fc
    w = np.linspace(5000.0, 6000.0, 1001)
    cat = tmp_path / "cat.dat"
    np.savetxt(cat, np.c_[np.arange(5050, 5951, 50.0), np.full(19, 1.0)])
    gap = (w > 5480) & (w < 5520)
    std = Spectrum(flux=np.where(gap, 1e9, 1e4), wavelength=w, mask=gap,
                   header=fits.Header({"EXPTIME": 10.0, "AIRMASS": 1.0}))
    clean = Spectrum(flux=np.full(w.size, 1e4), wavelength=w, mask=gap,
                     header=fits.Header({"EXPTIME": 10.0, "AIRMASS": 1.0}))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        sw, ls, *_ = fc.raw_sens_points(std, catalog=str(cat), band_width=30.0)
        sw0, ls0, *_ = fc.raw_sens_points(clean, catalog=str(cat), band_width=30.0)
    assert 5500.0 not in sw and len(sw) == 18
    assert np.allclose(ls, ls0)                   # the gap's garbage never enters
    assert "masked wavelengths" in buf.getvalue()


def test_traceflex_is_a_pipeline_stage(regframes):
    """traceflex runs between cosrem and extract as a stage of its own: its
    image product carries the decision, extract reads it, a rerun reuses it."""
    from fibra.instrument import get_spectrograph
    from fibra import pipeline as pl
    from fibra.config import ReductionConfig
    assert ReductionConfig().stages[:4] == ["detproc", "cosrem", "traceflex", "extract"]
    F, _ = regframes
    with tempfile.TemporaryDirectory() as d:
        fp, sp = (os.path.join(d, n) for n in ("flat.fits", "sci.fits"))
        _write(fp, F["flat"]); _write(sp, F["sci"])
        out = os.path.join(d, "out"); os.makedirs(out)
        cfg = _reg_cfg(fp, "yes")
        stages = ["detproc", "traceflex", "extract"]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            pl.run_pipeline(cfg, get_spectrograph("smi"), None, [sp], stages, out)
        # the science frame's products (the output folder also holds flat_rss.fits)
        tf = [f for f in os.listdir(out) if f == "sci_tflex.fits"]
        rs = [f for f in os.listdir(out) if f == "sci_rss.fits"]
        assert tf and rs, os.listdir(out)
        h = fits.getheader(os.path.join(out, tf[0]))
        assert h["TRREGAPP"] is True and abs(h["TRREGOFF"] - 0.6) < 0.05
        hr = fits.getheader(os.path.join(out, rs[0]))
        assert hr["TRREGOFF"] == h["TRREGOFF"]                 # carried into the RSS
        assert "traces moved by" in buf.getvalue()
        assert abs(hr["TRSHIFT"] - h["TRREGOFF"]) < 1e-3          # the shift the extraction used


def test_cached_extraction_redone_when_trace_decision_changes(regframes, monkeypatch):
    """With traceflex.apply ask the decision can differ between runs with the
    same parameters: a cached extraction made with another trace shift is not
    reused."""
    from fibra.instrument import get_spectrograph
    from fibra import pipeline as pl
    F, _ = regframes
    with tempfile.TemporaryDirectory() as d:
        fp, sp = (os.path.join(d, n) for n in ("flat.fits", "sci.fits"))
        _write(fp, F["flat"]); _write(sp, F["sci"])
        out = os.path.join(d, "out"); os.makedirs(out)
        cfg = _reg_cfg(fp, "ask")
        stages = ["detproc", "traceflex", "extract"]
        events = []
        monkeypatch.setattr(pl, "_ask_yes_no", lambda prompt: True)
        with contextlib.redirect_stdout(io.StringIO()):
            pl.run_pipeline(cfg, get_spectrograph("smi"), None, [sp], stages, out)
        rs = "sci_rss.fits"                     # the science frame's (the folder also holds flat_rss.fits)
        assert abs(fits.getheader(os.path.join(out, rs))["TRSHIFT"] - 0.6) < 0.05
        # traceflex rerun alone with the opposite answer, then a reusing run
        monkeypatch.setattr(pl, "_ask_yes_no", lambda prompt: False)
        with contextlib.redirect_stdout(io.StringIO()):
            pl.run_pipeline(cfg, get_spectrograph("smi"), None, [sp], stages, out, only="traceflex")
            pl.run_pipeline(cfg, get_spectrograph("smi"), None, [sp], stages, out, reuse=True,
                            on_event=lambda ev, **k: events.append((ev, k)))
        assert fits.getheader(os.path.join(out, rs))["TRSHIFT"] == 0.0
        assert any(e == "warn" and "extracting again" in k.get("msg", "") for e, k in events)
        # the same answer again: the extraction is reused
        events.clear()
        with contextlib.redirect_stdout(io.StringIO()):
            pl.run_pipeline(cfg, get_spectrograph("smi"), None, [sp], stages, out, reuse=True,
                            on_event=lambda ev, **k: events.append((ev, k)))
        assert any(e == "stage_reuse" and k.get("stage") == "extract" for e, k in events)
