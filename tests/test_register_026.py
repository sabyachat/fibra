"""fibra 0.2.6: dither offsets measured on the exposures' cubes
(fibra.core.register, `fibra offsets`, Frame Combination 'Measure from cubes')."""
import contextlib
import io
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from astropy.io import fits                                    # noqa: E402
from fibra.config import ReductionConfig                       # noqa: E402
from fibra.containers import RSS, FiberMap                    # noqa: E402
from fibra import pipeline as pl                               # noqa: E402
from fibra.core import register as reg                         # noqa: E402
from fibra.core.combine import read_offsets_rows               # noqa: E402

OFFS = [(0.0, 0.0), (0.0, 0.63), (-0.53, -0.31), (0.9, 0.4)]


def _scene(x, y):
    """Elongated exponential disk plus a compact knot that also emits a line."""
    r = np.hypot((x - 0.4) / 1.0, (y + 0.3) / 0.6)
    return 100 * np.exp(-r / 2.0), 60 * np.exp(-0.5 * ((x - 2.5) ** 2 + (y - 1.5) ** 2) / 0.8 ** 2)


@pytest.fixture(scope="module")
def dithers(tmp_path_factory):
    d = tmp_path_factory.mktemp("dithers")
    pts = []
    for j in range(-8, 9):
        for i in range(-8, 9):
            x, y = i + 0.5 * (j % 2), j * np.sqrt(3) / 2
            if np.hypot(x, y) < 7:
                pts.append((x, y))
    pts = np.array(pts)
    n = len(pts)
    with open(d / "map.csv", "w") as fh:
        fh.write("trace,sky_x,sky_y,is_sky\n")
        for t, (x, y) in enumerate(pts):
            fh.write(f"{t + 1},{x},{y},0\n")
    w = np.linspace(6000, 6400, 120)
    line = np.exp(-0.5 * ((w - 6200) / 2.0) ** 2)
    rng = np.random.default_rng(2)
    cfg = ReductionConfig()
    cfg.paths.fibermap = str(d / "map.csv")
    cfg.cube.core_diameter_arcsec = 1.0
    cfg.cube.rlim_arcsec = 1.6
    cfg.cube.show_progress = False
    fm = FiberMap(trace=np.arange(1, n + 1), sky_x=pts[:, 0], sky_y=pts[:, 1],
                  core_diameter=1.0, is_sky=np.zeros(n, bool))
    cubes = []
    for k, (ox, oy) in enumerate(OFFS):
        c, kn = _scene(pts[:, 0] + ox, pts[:, 1] + oy)       # fiber at p sees the sky at p + o_k
        flux = (c[:, None] + kn[:, None] * line[None, :] * 8) * (0.8 if k == 3 else 1.0)
        flux = flux + rng.normal(0, 0.5, flux.shape)
        rp = str(d / f"E{k}_ss.fits")
        RSS(flux=flux, var=np.full(flux.shape, 0.25), wavelength=w, fibermap=fm,
            header=fits.Header()).write(rp)
        with contextlib.redirect_stdout(io.StringIO()):
            cubes.append(pl.cube_from_rss(cfg, rp, out=str(d / f"E{k}_cube.fits")))
    xs = np.arange(-12, 12.01, 0.2)
    X, Y = np.meshgrid(xs, xs)
    c, kn = _scene(X, Y)
    fits.PrimaryHDU(c, header=fits.Header({"PIXSCALE": 0.2})).writeto(d / "ref_white.fits")
    fits.PrimaryHDU(kn, header=fits.Header({"PIXSCALE": 0.2})).writeto(d / "ref_line.fits")
    th = np.deg2rad(30.0)
    c2, _ = _scene(np.cos(th) * X - np.sin(th) * Y, np.sin(th) * X + np.cos(th) * Y)
    fits.PrimaryHDU(c2[:, ::-1], header=fits.Header({"PIXSCALE": 0.2})).writeto(d / "ref_rot.fits")
    return d, cubes, cfg


def _close(res, expect, tol):
    for r, (ex, ey) in zip(res, expect):
        assert abs(r.x_offset - ex) < tol and abs(r.y_offset - ey) < tol, \
            [(round(q.x_offset, 3), round(q.y_offset, 3)) for q in res]


def test_relative_offsets_and_flux_scale(dithers):
    d, cubes, _ = dithers
    rel = [(ox - OFFS[0][0], oy - OFFS[0][1]) for ox, oy in OFFS]
    res = reg.measure_offsets(cubes, kind="white")
    _close(res, rel, 0.03)
    assert res[0].x_offset == 0.0 and res[0].y_offset == 0.0
    assert abs(res[3].flux_scale - 1.25) < 0.03 and abs(res[1].flux_scale - 1.0) < 0.03
    _close(reg.measure_offsets(cubes, kind="line", line="6195:6205"), rel, 0.03)
    _close(reg.measure_offsets(cubes, kind="line", line="6195:6205", method="centroid",
                               radius=2.0), rel, 0.12)


def test_reference_map_gives_absolute_offsets(dithers):
    d, cubes, _ = dithers
    ref = reg.read_reference(str(d / "ref_line.fits"))
    _close(reg.measure_offsets(cubes, kind="line", line="6195:6205", reference=ref), OFFS, 0.03)
    ref = reg.read_reference(str(d / "ref_white.fits"))
    _close(reg.measure_offsets(cubes, kind="white", reference=ref), OFFS, 0.1)
    # an image turned by 30 deg and mirrored is brought back by rotation + flip
    ref = reg.read_reference(str(d / "ref_rot.fits"), rotation=30.0, flip_x=True)
    _close(reg.measure_offsets(cubes, kind="white", reference=ref), OFFS, 0.1)


def test_offsets_file_and_combine_alignment(dithers, tmp_path):
    d, cubes, cfg = dithers
    res = reg.measure_offsets(cubes, kind="line", line="6195:6205")
    p = reg.write_offsets(str(tmp_path / "offs.txt"), res, header_lines=["test"])
    rows = read_offsets_rows(p)
    assert len(rows) == 4
    for r, q in zip(res, rows):
        assert abs(r.x_offset - q.x_offset) < 1e-3 and abs(r.flux_scale - q.flux_scale) < 1e-3
    assert "E1" in open(p).read()                   # each row names its exposure
    # fibers placed at sky_x + offset put the knot of every exposure at one sky spot
    from fibra.core.combine import combine_to_rss, resolve_offsets
    rl = [RSS.read(str(d / f"E{k}_ss.fits")) for k in range(4)]
    fms = [r.fibermap for r in rl]
    offs, _ = resolve_offsets(rl, fms, method="manual", offsets_file=p)
    for k, (r, o) in enumerate(zip(rl, offs)):
        kn = np.nansum(r.flux[:, 55:65], 1) - np.nansum(r.flux[:, 20:30], 1)
        wgt = np.clip(kn, 0, None)
        cx = float(np.sum(wgt * (r.fibermap.sky_x + o.x_offset)) / wgt.sum())
        cy = float(np.sum(wgt * (r.fibermap.sky_y + o.y_offset)) / wgt.sum())
        raw = (float(np.sum(wgt * r.fibermap.sky_x) / wgt.sum()),
               float(np.sum(wgt * r.fibermap.sky_y) / wgt.sum()))
        if k == 0:
            c0, r0 = (cx, cy), raw
        # with the offsets the knot lands on a single sky spot (to within the
        # fiber sampling of a 1-arcsec pitch); without them it wanders by the dither
        assert np.hypot(cx - c0[0], cy - c0[1]) < 0.1
        if k:
            assert np.hypot(raw[0] - r0[0], raw[1] - r0[1]) > 0.4


def test_errors(dithers, tmp_path):
    d, cubes, _ = dithers
    with pytest.raises(ValueError):
        reg.measure_offsets(cubes, kind="line", line="")
    with pytest.raises(ValueError):
        reg.measure_offsets(cubes, kind="white", band="7000:7100")      # outside the cubes
    with pytest.raises(ValueError):
        reg.measure_offsets(cubes, method="peak")
    fits.PrimaryHDU(np.ones((10, 10))).writeto(tmp_path / "noscale.fits")
    with pytest.raises(ValueError):
        reg.read_reference(str(tmp_path / "noscale.fits"))              # pixel scale unknown


def test_cli(dithers, tmp_path):
    d, cubes, _ = dithers
    from fibra.cli import main
    out = str(tmp_path / "cli_offs.txt")
    argv = sys.argv
    sys.argv = ["fibra", "offsets", *cubes, "--map", "line", "--line", "6195:6205",
                "--out", out]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            main()
    finally:
        sys.argv = argv
    rows = read_offsets_rows(out)
    assert abs(rows[1].y_offset - 0.63) < 0.03 and abs(rows[2].x_offset + 0.53) < 0.03


@pytest.mark.parametrize("unit", [1.0, 1e-17, 1e12])
def test_fit_shift_in_physical_flux_units(unit):
    """0.2.12: maps in physical flux units (about 1e-17) stopped the optimiser
    at the coarse search grid (quantised offsets, zero errors, a meaningless
    amplitude); the maps are now normalised for the fit, and the amplitude is
    returned in the maps' own units."""
    sc = 0.25
    ax = np.arange(-6, 6 + 1e-9, sc)
    X, Y = np.meshgrid(ax, ax)
    def img(dx, dy, a):
        c, kn = _scene(X + dx, Y + dy)
        return a * (c + kn)
    rng = np.random.default_rng(4)
    t = img(0.0, 0.0, unit) + rng.normal(0, 0.2 * unit, X.shape)
    m = img(0.37, -0.21, 0.8 * unit) + rng.normal(0, 0.2 * unit, X.shape)
    T = reg.SkyMap(t, ax[0], ax[0], sc, np.ones(t.shape, bool))
    M = reg.SkyMap(m, ax[0], ax[0], sc, np.ones(m.shape, bool))
    dx, dy, a, b, ex, ey, corr = reg.fit_shift(M, T, max_shift=3.0)
    assert abs(dx - 0.37) < 0.02 and abs(dy + 0.21) < 0.02, (dx, dy)
    assert 0 < ex < 0.02 and 0 < ey < 0.02
    assert abs(a - 0.8) < 0.02 and abs(b) < 0.05 * unit
    assert corr > 0.99
    # a template in other units (a narrow-band image, say) gives the same shift
    T2 = reg.SkyMap(t * 3e5, ax[0], ax[0], sc, np.ones(t.shape, bool))
    dx2, dy2, a2, *_ = reg.fit_shift(M, T2, max_shift=3.0)
    assert abs(dx2 - dx) < 1e-6 and abs(dy2 - dy) < 1e-6 and abs(a2 * 3e5 - a) < 1e-6 * abs(a)
