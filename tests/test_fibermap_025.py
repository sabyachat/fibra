"""fibra 0.2.5: a changed fiber map must change the result.

1. The fiber map's content is part of the provenance key from extract on, so
   products made with an older map are never reused after the map changes.
2. A cube built from a product combined fiber by fiber (mean, median, ...)
   uses the configured fiber map, not the first input's embedded copy.
"""
import contextlib
import io
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from astropy.io import fits                                           # noqa: E402
from fibra.config import ReductionConfig                              # noqa: E402
from fibra.containers import RSS, FiberMap                           # noqa: E402
from fibra.core import combine as ccomb                               # noqa: E402
from fibra.provenance import cumulative_keys                          # noqa: E402
from fibra import pipeline as pl                                      # noqa: E402

N = 12


def _write_map(path, reverse=False):
    t = np.arange(1, N + 1)
    if reverse:
        t = N + 1 - t
    rows = sorted(zip(t, np.arange(N) * 1.0, np.zeros(N)), key=lambda r: r[0])
    with open(path, "w") as fh:
        fh.write("trace,sky_x,sky_y,is_sky\n")
        for tr, x, y in rows:
            fh.write(f"{tr},{x:.2f},{y:.2f},0\n")


def test_fibermap_rekeys_extract_and_later():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "map.csv")
        _write_map(p)
        cfg = ReductionConfig()
        cfg.paths.fibermap = p
        stages = ["detproc", "cosrem", "extract", "flatfield", "wavecal", "skysub", "cube"]
        k1 = cumulative_keys("f", stages, cfg)
        assert cumulative_keys("f", stages, cfg) == k1          # stable
        _write_map(p, reverse=True)                            # same path, new content
        k2 = cumulative_keys("f", stages, cfg)
        assert k2["detproc"] == k1["detproc"] and k2["cosrem"] == k1["cosrem"]
        assert all(k2[s] != k1[s] for s in stages[2:])
        q = os.path.join(d, "other.csv")                       # a different file
        _write_map(q)
        cfg.paths.fibermap = q
        k3 = cumulative_keys("f", stages, cfg)
        assert k3["extract"] == k1["extract"]                  # same content -> same key


def test_cube_uses_configured_map_for_row_by_row_combine():
    rng = np.random.default_rng(1)
    w = np.linspace(6600.0, 7000.0, 50)
    emb = FiberMap(trace=np.arange(1, N + 1), sky_x=np.arange(N, dtype=float),
                   sky_y=np.zeros(N), core_diameter=1.0, is_sky=np.zeros(N, bool))
    rl = []
    for _ in range(3):
        f = (np.arange(N, dtype=float) * 10.0 + 5.0)[:, None] + rng.normal(0, 0.01, (N, w.size))
        rl.append(RSS(flux=f, var=np.full(f.shape, 1e-4), wavelength=w, fibermap=emb,
                      header=fits.Header()))
    comb, _ = ccomb.combine_to_rss(rl, mode="mean")
    assert comb.header["COMBMODE"] == "mean" and comb.fibermap is not None
    with tempfile.TemporaryDirectory() as d:
        rp = os.path.join(d, "combined_rss.fits")
        comb.write(rp)
        cubes = {}
        for tag, rev in (("same", False), ("flip", True)):
            mp = os.path.join(d, f"map_{tag}.csv")
            _write_map(mp, reverse=rev)
            cfg = ReductionConfig()
            cfg.paths.fibermap = mp
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                out = pl.cube_from_rss(cfg, rp, out=os.path.join(d, f"cube_{tag}.fits"))
            assert "using the configured fiber map" in buf.getvalue(), buf.getvalue()
            cubes[tag] = np.nan_to_num(fits.getdata(out, 0))
        # the reversed map puts the bright fibers at the other end of the field
        assert not np.allclose(cubes["same"], cubes["flip"])
        prof = {k: np.nansum(v, axis=(0, 1)) for k, v in cubes.items()}
        half = prof["same"].size // 2
        assert prof["same"][half:].sum() > prof["same"][:half].sum()
        assert prof["flip"][half:].sum() < prof["flip"][:half].sum()


if __name__ == "__main__":
    test_fibermap_rekeys_extract_and_later()
    test_cube_uses_configured_map_for_row_by_row_combine()
    print("ok")
