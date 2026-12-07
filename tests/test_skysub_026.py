"""fibra 0.2.6: sky subtraction -- averaging methods, master-sky fibers, line
model and zoning quantities, each selectable per zone."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from astropy.io import fits                                    # noqa: E402
from fibra.config import ReductionConfig                       # noqa: E402
from fibra.containers import RSS, FiberMap                    # noqa: E402
from fibra.core import skysub as csky                          # noqa: E402

N, NPIX = 60, 400


def _scene(seed=0, galaxy=True):
    """60 fibers on a line (sky_x 0..59), every 6th a sky fiber; a sky of a
    continuum plus three lines; object fibers 20-39 carry a bright galaxy."""
    rng = np.random.default_rng(seed)
    x = np.arange(NPIX, dtype=float)
    sky = 50.0 + 0.02 * x
    for c, a in ((80, 300.0), (200, 500.0), (330, 200.0)):
        sky = sky + a * np.exp(-0.5 * ((x - c) / 1.5) ** 2)
    is_sky = (np.arange(N) % 6) == 0
    gal = np.zeros(N)
    if galaxy:
        gal[20:40] = 400.0
        gal[is_sky] = 0.0
    flux = sky[None, :] + gal[:, None] + rng.normal(0, 2.0, (N, NPIX))
    var = np.full((N, NPIX), 4.0)
    tp = np.linspace(0.5, 1.5, N)
    fm = FiberMap(trace=np.arange(1, N + 1), sky_x=np.arange(N, dtype=float),
                  sky_y=np.zeros(N), core_diameter=1.0, is_sky=is_sky,
                  extra={"relative_throughput": tp, "field_zone": (np.arange(N) // 20).astype(float)})
    rss = RSS(flux=flux, var=var, wavelength=6000.0 + x, fibermap=fm, header=fits.Header())
    return rss, fm, sky, gal, is_sky


def test_default_sky_is_the_original_sigma_clipped_mean():
    rng = np.random.default_rng(3)
    st = rng.normal(10, 1, (12, 50)); v = np.full(st.shape, 1.0)
    assert np.array_equal(csky.combine_sky(st, "sigma_clip", var=v, iterations=5, sigma=3.0),
                          csky._master_sky(st, 5, 3.0, var=v))
    assert np.array_equal(csky.combine_sky(st, "sigma_clip", iterations=5, sigma=3.0),
                          csky._master_sky(st, 5, 3.0))
    rss, fm, *_ = _scene()
    a = csky.subtract_sky(rss, fm, zoning="auto", zone_by="slit", num_zones=2).flux
    b = csky.subtract_sky(rss, fm, zoning="auto", zone_by="slit", num_zones=2, sky_combine="sigma_clip",
                          master_source="zone_sky", skyline_model="fit").flux
    assert np.array_equal(a, b)


def test_averaging_methods():
    rng = np.random.default_rng(1)
    st = 10.0 + rng.normal(0, 0.1, (9, 20))
    st[0] += 1000.0                                   # a fiber full of object light
    assert np.allclose(csky.combine_sky(st, "median"), 10.0, atol=0.15)
    assert np.allclose(csky.combine_sky(st, "minmax", nlow=1, nhigh=1), 10.0, atol=0.15)
    assert np.allclose(csky.combine_sky(st, "mean"), 10.0 + 1000.0 / 9, atol=0.15)
    assert np.allclose(csky.combine_sky(st, "sigma_clip", center="median", scale="mad"), 10.0, atol=0.15)
    # a mean-centred std clip cannot reject a single outlier among 9 (the
    # outlier sits at most (N-1)/sqrt(N) = 2.67 sigma from the mean)
    assert np.allclose(csky.combine_sky(st, "sigma_clip"), 10.0 + 1000.0 / 9, atol=0.15)
    v = np.ones_like(st); v[0] = 1e6                  # the bright fiber is very noisy
    assert abs(csky.combine_sky(st, "wmean", var=v)[0] - 10.0) < 0.2
    with pytest.raises(ValueError):
        csky.combine_sky(st, "mode")
    with pytest.raises(ValueError):
        csky.combine_sky(st[:2], "minmax", nlow=1, nhigh=1)


def test_zoning_quantities():
    rss, fm, *_ = _scene()
    sky = fm.sky_mask()
    z, k = csky._resolve_zones(rss, fm, sky, None, "auto", 3, 6, zone_by="radius",
                               zone_center="0,0", zone_edges=[20, 40])
    assert k == 3 and (z[~sky] == np.clip(np.digitize(np.arange(N)[~sky], [20, 40], right=True), 0, 2)).all()
    # radius spreads the sky fibers over the zones (auto), 'own' keeps their values
    z_own, _ = csky._resolve_zones(rss, fm, sky, None, "auto", 3, 6, zone_by="radius", zone_center="0,0",
                                   zone_edges=[20, 40], zone_sky_assign="own")
    assert set(z[sky]) == {0, 1, 2} and (z_own[sky] == np.clip(np.digitize(np.arange(N)[sky], [20, 40], right=True), 0, 2)).all()
    z, k = csky._resolve_zones(rss, fm, sky, None, "auto", 3, 6, zone_by="slit")
    assert k == 3 and (np.diff(z) >= 0).all()                     # contiguous along the slit
    z, k = csky._resolve_zones(rss, fm, sky, None, "auto", 3, 6, zone_by="column", zone_column="field_zone",
                               zone_edges=[0.5, 1.5])
    assert k == 3 and (z == np.arange(N) // 20).all()
    z1, _ = csky._resolve_zones(rss, fm, sky, None, "auto", 2, 6, zone_by="throughput",
                                zone_column="relative_throughput")
    z2, _ = csky._resolve_zones(rss, fm, sky, None, "auto", 2, 6, zone_by="throughput",
                                flat=np.linspace(0.5, 1.5, N) * 1000.0)
    assert (z1 == z2).all() and (np.diff(z1) >= 0).all() and z1[0] == 0 and z1[-1] == 1
    assert abs(int((z1[~sky] == 0).sum()) - int((z1[~sky] == 1).sum())) <= 1   # equal object counts
    z, k = csky._resolve_zones(rss, fm, sky, None, "auto", 2, 6, zone_by="flux", zone_flux_window="6100:6150")
    assert (z[20:40][~sky[20:40]] == 1).all()                     # galaxy fibers are the bright zone
    with pytest.raises(ValueError):
        csky._resolve_zones(rss, fm, sky, None, "auto", 3, 6, zone_by="column", zone_column="nope")
    with pytest.raises(ValueError):
        csky._resolve_zones(rss, fm, sky, None, "radius_", 3, 6)
    with pytest.raises(ValueError):
        csky._resolve_zones(rss, fm, sky, None, "auto", 3, 6, zone_by="angle")
    # zoning is HOW (auto | none | database), zone_by is WHAT auto bins on;
    # legacy zoning values map onto them
    assert csky.normalize_zoning("radius") == ("auto", "radius")
    assert csky.normalize_zoning("auto", "input_angle") == ("auto", "nt")
    assert csky.normalize_zoning("instrument") == ("auto", "nt")
    assert csky.normalize_zoning("labels") == ("database", "nt")
    za, _ = csky._resolve_zones(rss, fm, sky, None, "slit", 3, 6)          # legacy spelling
    zb, _ = csky._resolve_zones(rss, fm, sky, None, "auto", 3, 6, zone_by="slit")
    assert (za == zb).all()
    zn, kn = csky._resolve_zones(rss, fm, sky, None, "none", 3, 6, zone_by="slit")
    assert kn == 1 and (zn == 0).all()
    with pytest.raises(ValueError):
        csky._resolve_zones(rss, fm, sky, None, "auto", 3, 6, zone_by="throughput",
                            zone_column="relative_throughput", zone_sky_assign="some")


def test_per_zone_sources_methods_and_line_models():
    rss, fm, sky_true, gal, is_sky = _scene(galaxy=True)
    edges = [19.5, 39.5]                     # zone 1 = the galaxy fibers 20-39
    base = dict(zoning="auto", zone_by="slit", zone_edges=edges, skyline_use_all=False, ivar_weight=False)
    # zone 1 averaged over ALL its fibers with a mean takes in the galaxy ...
    out_mean = csky.subtract_sky(rss, fm, **base, master_source_by_zone=[None, "zone_all", None],
                                 sky_combine_by_zone=[None, "mean", None])
    # ... a median over the same fibers is pulled up too (most are galaxy) ...
    # ... while the zone's sky fibers give the right sky
    out_sky = csky.subtract_sky(rss, fm, **base)
    obj1 = np.where(~is_sky & (np.arange(N) >= 20) & (np.arange(N) < 40))[0]
    resid_sky = np.median(out_sky.flux[obj1] - gal[obj1, None])
    resid_mean = np.median(out_mean.flux[obj1] - gal[obj1, None])
    assert abs(resid_sky) < 3 and resid_mean < -250
    h = out_mean.header
    assert h["SKYZ1"].startswith("mean/zone_all/fit/") and h["SKYZ0"].startswith("sigma_clip/zone_sky/fit/")
    # global_all over a galaxy-free frame with a median matches the sky
    rss0, fm0, *_ = _scene(galaxy=False)
    o = csky.subtract_sky(rss0, fm0, zoning="auto", zone_by="slit", num_zones=3, sky_combine="median",
                          master_source="global_all", skyline_model="average")
    assert abs(np.median(o.flux)) < 1.0 and np.std(o.flux) < 4.0
    assert o.header["SKYZ2"] == "median/global_all/average/60"
    # the line model 'average' leaves no sky-line residual on a flat-spatial sky
    o2 = csky.subtract_sky(rss0, fm0, zoning="auto", zone_by="slit", num_zones=2, skyline_model_by_zone=["average", "fit"])
    for c in (80, 200, 330):
        assert abs(np.median(o2.flux[:, c - 2:c + 3])) < 3.0
    with pytest.raises(ValueError):
        csky.subtract_sky(rss0, fm0, zoning="auto", zone_by="slit", num_zones=2, master_source_by_zone=["zone", None])


def test_config_and_choices():
    c = ReductionConfig()
    p = c.skysub
    assert (p.sky_combine, p.master_source, p.skyline_model, p.zoning, p.zone_by) == ("sigma_clip", "zone_sky", "fit", "auto", "nt")
    from fibra.gui.app import _choices_from_desc
    D = ReductionConfig._DESC
    assert _choices_from_desc(D["skysub.zoning"]) == ["auto", "none", "database"] == list(csky.ZONINGS)
    assert _choices_from_desc(D["skysub.zone_by"]) == ["nt", "radius", "throughput", "flux", "slit", "column"]
    assert _choices_from_desc(D["skysub.sky_combine"]) == list(csky.SKY_COMBINES)
    assert _choices_from_desc(D["skysub.master_source"]) == list(csky.MASTER_SOURCES)
    assert _choices_from_desc(D["skysub.skyline_model"]) == list(csky.SKYLINE_MODELS)
    for f in ("zone_by", "zone_column", "zone_center", "zone_edges", "zone_flux_window", "zone_sky_assign",
              "sky_combine_by_zone", "sky_clip_center", "sky_clip_scale", "sky_clip_combine",
              "sky_nlow", "sky_nhigh", "master_source_by_zone", "skyline_model_by_zone"):
        assert f"skysub.{f}" in D, f




def test_parameters_page_with_word_lists_per_zone(tmp_path):
    """The Parameters page of the standard target lists every section in run
    order, and per-zone lists of words or true/false build their help text
    (a list of words used to crash the page builder at skysub, so every page
    after it -- Standard-Star Correction, Paths -- was never drawn)."""
    from fibra.gui.app import ProjectSession
    c = ReductionConfig()
    s = c.skysub
    s.num_zones = 3
    s.sky_combine_by_zone = ["median", None, "sigma_clip"]
    s.master_source_by_zone = ["zone_sky", "zone_all"]
    s.skyline_model_by_zone = ["fit", "average", "fit"]
    s.skyline_use_all_by_zone = [False, True, None]
    s.skyline_order_by_zone = [1, 2, 1]
    c.active_target = "standard"
    path = str(tmp_path / "cfg.yaml")
    c.save(path)
    ses = ProjectSession(path)
    secs = ses.param_sections()
    assert secs.index("extract") < secs.index("flatnorm") < secs.index("illum") < secs.index("wavecal")
    assert secs.index("skysub") < secs.index("stdcor") and secs[-1] == "paths"
    rows = {p["key"]: p["desc"] for p in ses.params("skysub")}
    assert "[median, sigma_clip, sigma_clip]" in rows["sky_combine_by_zone"]
    assert "[zone_sky, zone_all, zone_sky]" in rows["master_source_by_zone"]
    assert "[false, true, false]" in rows["skyline_use_all_by_zone"]
    assert "[1, 2, 1]" in rows["skyline_order_by_zone"]
    for sec in secs:
        ses.params(sec)                      # every page builds


if __name__ == "__main__":
    import inspect, pathlib, tempfile
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            if "tmp_path" in inspect.signature(fn).parameters:
                with tempfile.TemporaryDirectory() as d:
                    fn(pathlib.Path(d))
            else:
                fn()
            print(name, "ok")
