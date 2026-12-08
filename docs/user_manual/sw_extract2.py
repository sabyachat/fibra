"""Extraction methods compared by EMPIRICAL noise (scatter of neighbouring pixels),
and the cosmic-ray contrast test at the default fiber_width."""
import numpy as np
from types import SimpleNamespace
from scipy.ndimage import median_filter
from swc import cfg, spec, quiet, save, r, SCI, Image2D
from fibra import pipeline as pl
from fibra.core import extract as cext, cosrem as ccr
from sw_detector_lib import lacosmic_stages
C = cfg("science"); S = spec(C); ctx = SimpleNamespace(cfg=C, spec=S)
flat = pl._process_detproc(ctx, Image2D.read(C.extract.trace_flat))
with quiet():
    coeffs = cext.trace_fibres(flat, **cext.trace_params(C.extract))
sci = Image2D.read(SCI + "_tflex.fits")
# the traces moved by the trace-flexure offset, as the pipeline extracts the frame
coeffs_flat = coeffs
coeffs = pl._registered_coeffs(SimpleNamespace(img=sci), coeffs)
nx = sci.data.shape[1]; cols = slice(300, nx - 300)
def emp(rss):
    f = rss.flux[:, cols]
    hp = f - median_filter(f, size=(1, 9))
    noise = 1.4826 * np.nanmedian(np.abs(hp - np.nanmedian(hp, 1)[:, None]), 1)
    prop = np.sqrt(np.nanmedian(rss.var[:, cols], 1))
    return np.nanmedian(f, 1), noise, prop
out = {}
with quiet():
    b = cext.extract_boxcar(sci, coeffs, lower=-6.6, upper=6.6, clip_neighbours=False)
fb, nb, pb = emp(b)
out["boxcar"] = dict(flux=1.0, sn_emp=1.0, noise_over_prop=r(np.nanmedian(nb / pb)))
# measured profiles (extract.profile = flat): each fiber's Gaussian core from the flat
C.extract.method = "optimal"; C.extract.profile = "flat"
pctx = SimpleNamespace(cfg=C, spec=S, out="out/science", ext=0)
with quiet():
    PM = pl.profile_model_for(pctx, coeffs, sci.data.shape[1])
out["profile_sigma_med"] = r(float(np.median(PM["sigma"])), 3)
for lab, kw in (("optimal 8.2", dict(method="optimal", fwhm=8.2)), ("optimal 12", dict(method="optimal", fwhm=12.0)),
                ("joint 8.2", dict(method="joint", fwhm=8.2)),
                ("optimal flat", dict(method="optimal", fwhm=8.2, profile_model=PM)),
                ("joint flat", dict(method="joint", fwhm=8.2, profile_model=PM))):
    with quiet():
        o = cext.extract_fibres(sci, coeffs, lower=-6.6, upper=6.6, clip_neighbours=False, gain=S.gain,
                                read_noise=S.read_noise, **kw)
    fo, no, po = emp(o)
    out[lab] = dict(flux=r(np.nanmedian(fo / fb)), sn_emp=r(np.nanmedian((fo / no) / (fb / nb))),
                    noise_over_prop=r(np.nanmedian(no / po)))
    print(lab, out[lab])
# the joint extraction with the profile model of the flat (disc core, wings, halo)
C.extract.method = "joint"; C.extract.joint_model = "gl"
jctx = SimpleNamespace(cfg=C, spec=S, out="out/science", ext=0, name="sw_extract2")
glm = pl.joint_model_for(jctx, flat_coeffs=coeffs_flat, verbose=True)
with quiet():
    o = cext.extract_fibres(sci, coeffs, method="joint", lower=-6.6, upper=6.6, clip_neighbours=False,
                            gain=S.gain, read_noise=S.read_noise, gl_model=glm, joint_opts=pl.joint_opts(C.extract))
fo, no, po = emp(o)
out["joint gl"] = dict(flux=r(np.nanmedian(fo / fb)), sn_emp=r(np.nanmedian((fo / no) / (fb / nb))),
                       noise_over_prop=r(np.nanmedian(no / po)), core=str(glm.core))
print("joint gl", out["joint gl"])
# the same without the background of the trace-free rows, and on the flat itself
jo_nb = dict(pl.joint_opts(C.extract), background="none")
with quiet():
    o2 = cext.extract_fibres(sci, coeffs, method="joint", lower=-6.6, upper=6.6, clip_neighbours=False,
                             gain=S.gain, read_noise=S.read_noise, gl_model=glm, joint_opts=jo_nb)
f2, n2, p2 = emp(o2)
out["joint gl nobg"] = dict(flux=r(np.nanmedian(f2 / fb)), sn_emp=r(np.nanmedian((f2 / n2) / (fb / nb))))
with quiet():
    fbx = cext.extract_boxcar(flat, coeffs_flat, lower=-6.6, upper=6.6, clip_neighbours=False)
    fjt = cext.extract_fibres(flat, coeffs_flat, method="joint", lower=-6.6, upper=6.6, clip_neighbours=False,
                              gain=S.gain, read_noise=S.read_noise, gl_model=glm, joint_opts=pl.joint_opts(C.extract))
out["joint gl flat"] = dict(flux=r(float(np.nanmedian(np.nanmedian(fjt.flux[:, cols], 1) / np.nanmedian(fbx.flux[:, cols], 1)))))
out["joint gl reach"] = r(float(glm.reach), 1)
# the galaxy's light: each fiber's level minus the median of the sky fibers (sky plus any common
# pedestal), for the brightest fifth of the object fibers, relative to the boxcar's
sky = np.asarray(S.load_fibermap(C.paths.fibermap or None).is_sky, bool)
gb = fb - np.median(fb[sky])
bright = (~sky) & (gb > np.percentile(gb[~sky], 80))
for lab, fj, nj in (("joint gl", fo, no), ("joint gl nobg", f2, n2)):
    gj = fj - np.median(fj[sky])
    out[lab]["galaxy"] = r(float(np.median(gj[bright] / gb[bright])))
    out[lab]["noise"] = r(float(np.median(nj / nb)))
    out[lab]["sky_level"] = r(float(np.median(fj[sky]) / np.median(fb[sky])))
# light in the slit gaps and beyond the slit ends, as a fraction of the median trace peak (column 1023)
xc = sci.data.shape[1] // 2
cen = np.sort([np.polyval(c, xc) for c in coeffs_flat]); dsh = float(coeffs[0][-1] - coeffs_flat[0][-1])
gaps = np.where(np.diff(cen) > 1.5 * np.median(np.diff(cen)))[0]
for lab, img, sh in (("sci", sci.data, dsh), ("flat", flat.data, 0.0)):
    prof = np.nanmedian(img[:, xc - 10:xc + 11], axis=1)
    pk = np.median([prof[int(round(c + sh))] for c in cen])
    out[f"gap_{lab}_pct"] = r(100 * float(np.median([prof[int(round(0.5 * (cen[g] + cen[g + 1]) + sh))] for g in gaps])) / pk, 1)
    lo, hi = int(cen[0] + sh - 60), int(cen[-1] + sh + 60)
    out[f"end_{lab}_pct"] = r(100 * float(np.median(np.r_[prof[lo - 40:lo], prof[hi:hi + 40]])) / pk, 1)
print("galaxy light", out["joint gl"]["galaxy"], out["joint gl nobg"]["galaxy"], "noise", out["joint gl"]["noise"])
print("joint gl nobg", out["joint gl nobg"], "flat", out["joint gl flat"])
# contrast at fiber_width 3 on a crop
proc = Image2D.read(SCI + "_proc.fits").data[1500:2500, :]
snr, ratio = lacosmic_stages(proc, 3, S.read_noise)
out["contrast_fw3"] = {str(c): int(((snr > 5) & (ratio > c)).sum()) for c in (1, 2, 3, 5, 8)}
snr, ratio = lacosmic_stages(proc, 12, S.read_noise)
out["contrast_fw12"] = {str(c): int(((snr > 5) & (ratio > c)).sum()) for c in (1, 2, 3, 5, 8)}
print(out["contrast_fw3"], out["contrast_fw12"])
save("extract2", out)
