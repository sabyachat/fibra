"""Test: is the opposite-sign sky offset per field half caused by the sky bundles'
flat-field throughput? Rescale every fiber by its sky-line flux (gray factor from the
science frame itself), rerun subtract_sky, and compare the far-fiber offsets."""
import contextlib, io, json, sys
import numpy as np
from scipy.ndimage import median_filter
import os
# Inputs of the build; set these environment variables to rebuild elsewhere.
_HERE = os.path.dirname(os.path.abspath(__file__))
FIBRA_SRC = os.environ.get("FIBRA_SRC", os.path.abspath(os.path.join(_HERE, "..", "..")))   # fibra checkout
FIBRA_PRACTICE = os.environ.get("FIBRA_PRACTICE", "fibra_practice")                       # practice data set
FIBRA_PRACTICE_MANUAL = os.environ.get("FIBRA_PRACTICE_MANUAL", os.path.join(FIBRA_SRC, "docs", "practice_manual"))        # Practice Manual project
FIBRA_USER_MANUAL = os.environ.get("FIBRA_USER_MANUAL", os.path.join(FIBRA_SRC, "docs", "user_manual"))
sys.path.insert(0, FIBRA_SRC)
from fibra.config import ReductionConfig
from fibra.containers import RSS
from fibra.core import skysub as csky, illum as cil
from fibra.instrument import get_spectrograph
os.chdir(FIBRA_PRACTICE)
cfg = ReductionConfig.load("practice.yaml"); cfg.apply_target("science"); p = cfg.skysub
rss = RSS.read("out/science/mbxgpP202604250156_flex.fits"); spec = get_spectrograph(cfg.instrument)
w = rss.wave_axis(); fm = rss.fibermap
sky = np.asarray(fm.is_sky, bool); x = np.asarray(fm.sky_x, float); y = np.asarray(fm.sky_y, float)
skymed = np.nanmedian(rss.flux[sky], 0); dev = skymed - median_filter(skymed, 51)
mad = 1.4826 * np.nanmedian(np.abs(dev - np.nanmedian(dev)))
cont = (np.abs(dev) < mad) & ((w < 6890) | (w > 6950)); line = (dev > 5 * mad) & ((w < 6890) | (w > 6950))
ha = np.nansum(rss.flux[:, (w > 6905) & (w < 6923)], 1)
k = int(np.nanargmax(np.where(sky, -np.inf, ha))); rr = np.hypot(x - x[k], y - y[k])
far = (~sky) & (rr > np.percentile(rr[~sky], 70))
sig_all = np.sqrt(np.clip(rss.var, 1e-30, None))

def run(r, nz, so):
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        out = csky.subtract_sky(r, fibermap=fm, spectrograph=spec, zoning=p.zoning, num_zones=nz,
              continuum_order=p.continuum_order, continuum_type=p.continuum_type, continuum_sigma=p.continuum_sigma,
              skyline_order=so, skyline_use_all=p.skyline_use_all, master_iterations=p.master_iterations,
              master_sigma=p.master_sigma, min_sky_per_zone=p.min_sky_per_zone, split_nt_sign=p.split_nt_sign,
              subtract_model=p.subtract_model, line_high_sigma=p.line_high_sigma, line_low_sigma=p.line_low_sigma,
              line_clip_iter=p.line_clip_iter, ivar_weight=p.ivar_weight, continuum_iters=p.continuum_iters,
              subtract_sky_continuum=p.subtract_sky_continuum, line_threshold=p.line_threshold,
              line_grow=p.line_grow, nt_per_arcsec=(p.nt_per_arcsec or None), use_sky_fibers=p.use_sky_fibers,
              n_sky_groups=p.n_sky_groups, wave_mask=csky.parse_wave_mask(p.mask))
    off = np.nanmedian(out.flux[:, cont], 1) / np.nanmedian(sig_all[:, cont], 1)
    fo = out.flux[~sky]; loc = median_filter(np.nan_to_num(fo), size=(1, 41))
    zl = (fo - loc) / sig_all[~sky]
    objline = float(np.nanmedian(np.sqrt(np.nanmean(zl[:, line] ** 2, 1))))
    return dict(left=round(float(np.nanmedian(off[far & (x < 0)])), 2), right=round(float(np.nanmedian(off[far & (x > 0)])), 2),
                objline=round(objline, 2))

g = cil.gray_from_skylines(rss, is_sky=None, nlines=5)        # every fiber, from the science's own sky lines
print("gray factors: sky L %.3f, sky R %.3f, obj L %.3f, obj R %.3f" % tuple(
    np.median(g[m]) for m in (sky & (x < 0), sky & (x > 0), (~sky) & (x < 0), (~sky) & (x > 0))))
fixed = RSS(flux=rss.flux / g[:, None], var=rss.var / g[:, None] ** 2, mask=rss.mask, wavelength=rss.wavelength,
            fibermap=fm, header=rss.header.copy())
res = {}
for lab, r in (("as delivered", rss), ("sky-line gray factors", fixed)):
    for nz in (1, 8):
        for so in (0, 1, 2):
            res[f"{lab}|{nz}|{so}"] = v = run(r, nz, so)
            print(lab, nz, so, v)
res["gray"] = {k: round(float(np.median(g[m])), 4) for k, m in (("skyL", sky & (x < 0)), ("skyR", sky & (x > 0)),
                                                              ("objL", (~sky) & (x < 0)), ("objR", (~sky) & (x > 0)))}
json.dump(res, open(os.path.join(FIBRA_USER_MANUAL, "data/skytest.json"), "w"), indent=1)

# where do each zone's sky fibers sit along the slit relative to its object fibers?
is_sky = fm.sky_mask()
zone, nzz = csky._resolve_zones(rss, fm, is_sky, spec, p.zoning, 8, p.min_sky_per_zone,
                                nt_per_arcsec=(p.nt_per_arcsec or None), n_sky_groups=p.n_sky_groups,
                                split_sign=p.split_nt_sign)
fid = np.asarray(fm.trace, int) - 1
geo = []
for z in range(nzz):
    zr = fid[zone == z]; sr = fid[(zone == z) & is_sky]
    geo.append(dict(zone=z, n_obj=int((~is_sky[zone == z]).sum()), n_sky=int(sr.size),
                    obj_rows=[int(zr.min()), int(zr.max())], sky_rows=sorted(int(v) for v in sr)))
    print(geo[-1])
res["zones8"] = geo
# skyline_use_all: fit the spatial line model across all fibers of the zone
p.skyline_use_all = True
for so in (1, 2):
    res[f"use_all|gray|8|{so}"] = v = run(fixed, 8, so); print("use_all gray 8", so, v)
    res[f"use_all|delivered|8|{so}"] = v = run(rss, 8, so); print("use_all delivered 8", so, v)
json.dump(res, open(os.path.join(FIBRA_USER_MANUAL, "data/skytest.json"), "w"), indent=1)

# keys without '|', which the manual's build uses as its format separator
_m = {"as delivered": "del", "sky-line gray factors": "gray", "use_all|gray": "allgray", "use_all|delivered": "alldel"}
_old = json.load(open(os.path.join(FIBRA_USER_MANUAL, "data/skytest.json"))); _new = {}
for _k, _v in _old.items():
    _nk = _k
    for _a, _b in sorted(_m.items(), key=lambda t: -len(t[0])):
        if _nk.startswith(_a + "|"):
            _nk = _b + _nk[len(_a):]; break
    _new[_nk.replace("|", "_")] = _v
json.dump(_new, open(os.path.join(FIBRA_USER_MANUAL, "data/skytest.json"), "w"), indent=1)
