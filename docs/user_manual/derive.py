"""Derived numbers quoted in the manual that are not a single sweep value:
noise correlation of the input frames, the sky-bundle throughput diagnosis,
and ratios of sweep values. Writes data/sw_derived.json."""
import json
import os

import numpy as np
from scipy.ndimage import median_filter

from swc import cfg, save, r, SCI, RSS, Image2D, FiberMap, DATA

C = cfg("science")
J = {n: json.load(open(os.path.join(DATA, f"sw_{n}.json"))) for n in ("cosrem", "extract")}
out = {}
out["cr_grow5_pct"] = 100.0 * J["cosrem"]["grow"]["5"] / J["cosrem"]["delivered"]["npix"]
out["cr_grow_factor"] = J["cosrem"]["grow"]["5"] / J["cosrem"]["grow"]["0"]

# pixel-noise correlation of the galaxy frame (sky-dominated part)
im = Image2D.read(SCI + "_proc.fits")
D = im.data[1000:3000, 200:1800].astype(float); V = im.var[1000:3000, 200:1800]
hp = D - median_filter(D, size=(1, 9)); m = np.abs(hp) < 20; a = hp * m
out["corr_x1"] = float(np.corrcoef(a[:, :-1].ravel(), a[:, 1:].ravel())[0, 1])
out["corr_y1"] = float(np.corrcoef(a[:-1].ravel(), a[1:].ravel())[0, 1])
for b in (1, 2, 4):
    ny, nx = (D.shape[0] // b) * b, (D.shape[1] // b) * b
    Db = D[:ny, :nx].reshape(ny // b, b, nx // b, b).sum((1, 3)); Vb = V[:ny, :nx].reshape(ny // b, b, nx // b, b).sum((1, 3))
    h = Db - median_filter(Db, size=(1, 9)); lev = median_filter(Db, size=(1, 9)); mm = (lev < 50 * b * b) & (Vb < 1e6)
    out[f"noise_ratio_bin{b}"] = float(1.4826 * np.median(np.abs(h[mm])) / np.sqrt(np.median(Vb[mm])))

# sky bundles: levels before and after the flat field, illumination factors, sky-line gray factors
fm = FiberMap.from_csv(C.paths.fibermap)
sky = np.asarray(fm.sky_mask(), bool); x = np.asarray(fm.sky_x, float); t = np.asarray(fm.trace, int) - 1
groups = {"skyL": sky & (x < 0), "skyR": sky & (x > 0), "objL": (~sky) & (x < 0), "objR": (~sky) & (x > 0)}
flex = RSS.read(SCI + "_flex.fits"); w = flex.wave_axis()
skymed = np.nanmedian(flex.flux[sky], 0); dev = skymed - median_filter(skymed, 51)
mad = 1.4826 * np.nanmedian(np.abs(dev - np.nanmedian(dev)))
cont = (np.abs(dev) < mad) & ((w < 6890) | (w > 6950)); line = (dev > 5 * mad) & ((w < 6890) | (w > 6950))
c = np.nanmedian(flex.flux[:, cont], 1)
loc = median_filter(np.nan_to_num(flex.flux), size=(1, 41)); lf = np.nansum((flex.flux - loc)[:, line], 1)
mf = np.nanmedian(RSS.read("out/science/master_flat.fits").flux, 1)
rf = np.nanmedian(RSS.read("out/science/flat_rss.fits").flux, 1)
fac = np.asarray(fm.extra[C.illum.csv_column], float)
for k, g in groups.items():
    out[f"n_{k}"] = int(g.sum())
    out[f"cont_{k}"] = float(np.median(c[t[g]]))
    out[f"linef_{k}"] = float(np.median(lf[t[g]]))
    out[f"mflat_{k}"] = float(np.median(mf[t[g]]))
    out[f"rflat_{k}"] = float(np.median(rf[t[g]]))
    out[f"illum_{k}"] = float(np.median(fac[g]))
out["cont_ratio_LR"] = out["cont_skyL"] / out["cont_skyR"]
out["line_ratio_LR"] = out["linef_skyL"] / out["linef_skyR"]
out["obj_line_ratio_LR"] = out["linef_objL"] / out["linef_objR"]
out["mflat_ratio_LR"] = out["mflat_skyL"] / out["mflat_skyR"]
# undo the flat field: sky continuum seen through the raw fibers
out["raw_cont_ratio_LR"] = out["cont_ratio_LR"] * out["mflat_ratio_LR"]
sig = np.sqrt(np.nanmedian(flex.var[:, cont], 1))
out["cont_diff_sigma"] = (out["cont_skyL"] - out["cont_skyR"]) / float(np.median(sig[t[sky]]))
A = json.load(open(os.path.join(DATA, "sw_aper.json")))
out["fwhm_rows"] = 2.3548 * A["sigma_med"]
out["n_fits"] = sum(A["flags"].values())
FX = json.load(open(os.path.join(DATA, "sw_flex.json")))
dl = [q["d"] for q in FX["per_line"] if q["d"] is not None]
out["flex_min"], out["flex_max"] = float(min(dl)), float(max(dl))
out["flex_spread"] = out["flex_max"] - out["flex_min"]
TL = json.load(open(os.path.join(DATA, "sw_tell.json")))
cv = np.array(TL["bridge"]["True"]["curve"], float)
for nm, lo, hi in (("B", 6870, 6950), ("W", 7170, 7330)):
    m_ = (cv[:, 0] > lo) & (cv[:, 0] < hi); tt = cv[m_, 1]
    out[f"tell_{nm}_n1"] = int((tt >= 1.0).sum())
    out[f"tell_{nm}_nfloor"] = int((tt <= TL["delivered"]["floor"] + 1e-9).sum())
    out[f"tell_{nm}_npix"] = int(m_.sum())
ST = json.load(open(os.path.join(DATA, "sw_std.json"))); SE = json.load(open(os.path.join(DATA, "sw_sens.json")))
dw_ = float(json.load(open(os.path.join(DATA, "sw_wave.json")))["resample"]["flux-conserving"]["dw"])
npx = SE["delivered"]["band_width"] / dw_
out["sens_band_npix"] = npx
out["sens_expect_mag"] = 2.5 / np.log(10) * 1.2533 * ST["delivered"]["noise"] / np.sqrt(npx)
out["sens_overlap"] = SE["delivered"]["band_width"] / 2.0
import yaml
# Inputs of the build; set these environment variables to rebuild elsewhere.
_HERE = os.path.dirname(os.path.abspath(__file__))
FIBRA_SRC = os.environ.get("FIBRA_SRC", os.path.abspath(os.path.join(_HERE, "..", "..")))   # fibra checkout
FIBRA_PRACTICE = os.environ.get("FIBRA_PRACTICE", "fibra_practice")                       # practice data set
FIBRA_PRACTICE_MANUAL = os.environ.get("FIBRA_PRACTICE_MANUAL", os.path.join(FIBRA_SRC, "docs", "practice_manual"))        # Practice Manual project
FIBRA_USER_MANUAL = os.environ.get("FIBRA_USER_MANUAL", os.path.join(FIBRA_SRC, "docs", "user_manual"))
_y = yaml.safe_load(open(os.path.join(FIBRA_PRACTICE, "practice.yaml")))
out["std_top_alpha"] = float(_y["stdcor"]["alpha_multiple"])
from fibra.core import cube as _cc


def _filippenko(w, X, T=7.0, P=600.0, f=8.0):
    """Filippenko (1982) refraction in arcsec, with (n-1) x 1e6 as published."""
    z = np.arccos(1.0 / X); s2 = (1e4 / w) ** 2
    n = (64.328 + 29498.1 / (146 - s2) + 255.4 / (41 - s2)) * 1e-6
    n *= P * (1 + (1.049 - 0.0157 * T) * 1e-6 * P) / (720.883 * (1 + 0.003661 * T))
    n -= (0.0624 - 0.000680 * s2) / (1 + 0.003661 * T) * f * 1e-6
    return 206265.0 * n * np.tan(z)


X_ = 1.243
z_ = np.arccos(1 / X_)
out["dar_fibra_R6580"] = float(_cc._refraction_arcsec(np.array([6580.0]), z_)[0])
out["dar_filip_R6580"] = float(_filippenko(6580.0, X_))
out["dar_fibra_practice"] = float(abs(_cc._refraction_arcsec(np.array([6580.0]), z_)[0] - _cc._refraction_arcsec(np.array([7510.0]), z_)[0]))
out["dar_filip_practice"] = float(_filippenko(6580.0, X_) - _filippenko(7510.0, X_))
out["dar_filip_blue"] = float(_filippenko(4000.0, X_) - _filippenko(7510.0, X_))
assert 25 < out["dar_filip_R6580"] < 45 and abs(out["dar_fibra_R6580"] / out["dar_filip_R6580"] - 1) < 1e-6, out
for k, v in list(out.items()):
    if isinstance(v, float):
        out[k] = r(v, 4)
assert 0.6 < out["cont_ratio_LR"] < 0.8 and 0.95 < out["raw_cont_ratio_LR"] < 1.05, out
save("derived", out)
print(json.dumps(out, indent=1))
