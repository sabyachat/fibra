"""Aperture loss from the flat profile, and cross-talk with the apertures used.

Synthetic frames with known Gaussian traces (and, for the cross-talk, a known
profile with wings) check that:

* the flat-profile fractions match the analytic Gaussian fractions for uniform,
  per-fiber, wavelength-varying and off-centre apertures;
* boxcar extraction + the flat-profile correction returns the fiber's Gaussian
  flux on both sides of a width change, so the step at a wavelength-section
  boundary is gone;
* cross-talk fractions from per-fiber bounds equal the uniform ones when the
  bounds are uniform, and with per-fiber widths recover each fiber's own-aperture
  flux in a packed slit;
* the pipeline sequence (cross-talk on the extracted fluxes, then the
  aperture-loss division) gives the fiber's total light, and the order matters.
"""
import os
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
from scipy.special import ndtr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fibra.containers import Image2D
from fibra.core import contamination as ct, aploss as apl, extract as cext, crosstalk as cxt
from fibra.core.aperture import ApertureSet, aperture_bounds

rng = np.random.default_rng(7)

# ---------------------------------------------------------------- 1. flat fractions
NY, NX, NF, P = 760, 900, 20, 34.0
yy = np.arange(NY, dtype=float)[:, None]
xx = np.arange(NX, dtype=float)
cen_true = 50.0 + P * np.arange(NF)                       # trace polynomial (constant)
OFF = 0.35                                                # Gaussian centre - trace
sig_true = (2.2 + 0.03 * np.arange(NF))[:, None] * (1.0 + 0.25 * xx / NX)[None, :]   # (NF, NX)
amp = 800.0 * (1.0 + 0.3 * rng.random(NF))
img = np.zeros((NY, NX))
for i in range(NF):
    img += amp[i] * np.exp(-0.5 * ((yy - cen_true[i] - OFF) / sig_true[i][None, :]) ** 2)
img += rng.normal(0, 0.5, img.shape)
coeffs = np.array([[0.0, c] for c in cen_true])
m = ct.measure(img, coeffs, ncuts=12, half=10)
assert m.y_trace is not None and np.allclose(m.y_trace, cen_true[:, None])
model = apl.flat_model(m, source="test")
assert apl.is_flat_model(model)
cols = np.arange(NX, dtype=float)


def analytic(cen, lo, hi):
    off = cen - cen_true[:, None] - OFF
    return ndtr((off + hi) / sig_true) - ndtr((off + lo) / sig_true)


ap = ApertureSet(NF, -3.0, 3.0)
ap.set_uniform(3, 0.0, -4.5, 4.5)
ap.set_uniform(7, 1.2, -3.0, 3.5)                          # off-centre aperture
for c, w in ((100, 2.5), (440, 2.5), (460, 5.0), (800, 5.0)):  # width change at ~450
    ap.set_knot(11, c, 0.0, -w, w)
cen, lo, hi = aperture_bounds(coeffs, cols, -3.0, 3.0, clip_neighbours=True, apertures=ap)
f = apl.flat_fractions(model, coeffs, cen, lo, hi)
fa = analytic(cen, lo, hi)
inner = (cols > 60) & (cols < NX - 60)                     # between the first and last cut
err = np.abs(f[:, inner] - fa[:, inner])
assert err.max() < 0.006, err.max()
print(f"flat-profile fractions vs analytic: max |diff| {err.max():.4f} "
      f"(fractions {f.min():.3f}-{f.max():.3f})")

# a saved contamination fit loads as a flat model
with tempfile.TemporaryDirectory() as td:
    pth = ct.save_measurement(m, os.path.join(td, "contamination_fits.npz"))
    mod2 = apl.load_profile_model(pth)
    assert apl.is_flat_model(mod2) and np.allclose(mod2["y_trace"], m.y_trace)

# ---------------------------------------------------------------- 2. extraction + correction
im = Image2D(data=img, var=np.abs(img) + 1.0)
aploss = dict(model=model, ee=1.0, per_wavelength="always", source="test")
rss0 = cext.extract_boxcar(im, coeffs, lower=-3.0, upper=3.0, clip_neighbours=True, apertures=ap)
rss1 = cext.extract_boxcar(im, coeffs, lower=-3.0, upper=3.0, clip_neighbours=True,
                           apertures=ap, aploss=aploss)
assert rss1.header["APLOSS"] and "flat Gaussian core" in rss1.header["APLOSDEF"]
assert rss1.aperture_bounds is not None
true_flux = amp[:, None] * sig_true * np.sqrt(2 * np.pi)
r = rss1.flux[:, inner] / true_flux[:, inner]
assert np.all(np.abs(r - 1) < 0.01), np.abs(r - 1).max()
# the step at the width change of fiber 12 (index 11): raw vs corrected
a_, b_ = slice(380, 430), slice(480, 530)
step_raw = (rss0.flux[11, b_] / true_flux[11, b_]).mean() / (rss0.flux[11, a_] / true_flux[11, a_]).mean() - 1
step_cor = (rss1.flux[11, b_] / true_flux[11, b_]).mean() / (rss1.flux[11, a_] / true_flux[11, a_]).mean() - 1
assert abs(step_raw) > 0.2 and abs(step_cor) < 0.01, (step_raw, step_cor)
assert np.allclose(rss1.var[:, inner], rss0.var[:, inner] / rss1.aperture_fraction[:, inner] ** 2)
print(f"extraction: corrected / Gaussian flux within {np.abs(r - 1).max():.4f}; step at the "
      f"width change {100 * step_raw:.1f}% raw -> {100 * step_cor:.2f}% corrected")

# optimal extraction is not corrected (boxcar only)
rss_opt = cext.extract_optimal(im, coeffs, fwhm=5.5, lower=-3.0, upper=3.0, apertures=ap,
                               aploss=aploss)
assert "APLOSS" not in rss_opt.header

# ---------------------------------------------------------------- 3. cross-talk with bounds
NY2, NX2, NF2, P2 = 330, 600, 30, 9.0
dyg = np.arange(-25.0, 25.01, 0.25)


def prof(d):                                              # Gaussian core + extended wing
    return np.exp(-0.5 * (d / 2.3) ** 2) + 0.02 / (1.0 + (d / 3.0) ** 2)


pm = prof(dyg); pm = pm / pm.max()
pmodel = dict(dy=dyg, P=np.array([[pm, pm]]), xbin_centers=np.array([150.0, 450.0]),
              pin_coeffs=np.array([[0.0, NY2 / 2.0]]), halfwidth=25)
c2 = 30.0 + P2 * np.arange(NF2)
cf2 = np.array([[0.0, c] for c in c2])
amp2 = 500.0 * (1.0 + 2.0 * rng.random(NF2))
yy2 = np.arange(NY2, dtype=float)
img2 = np.zeros((NY2, NX2))
for i in range(NF2):
    img2 += amp2[i] * prof(yy2 - c2[i])[:, None]
im2 = Image2D(data=img2, var=np.abs(img2) + 1.0)
cols2 = np.arange(NX2, dtype=float)

# (a) uniform bounds through the new path = the uniform path
r_u = cext.extract_boxcar(im2, cf2, lower=-3.5, upper=3.5, clip_neighbours=False)
x_old = cxt.apply_crosstalk(r_u, pmodel, cf2, lower=-3.5, upper=3.5, mode="solve")
x_new = cxt.apply_crosstalk(r_u, pmodel, cf2, mode="solve", bounds=r_u.aperture_bounds)
dd = np.abs(x_new.flux - x_old.flux) / np.abs(x_old.flux)
assert dd.max() < 2e-3, dd.max()
assert x_new.header["XTALKAP"] == "table" and x_old.header["XTALKAP"] == "uniform"


def own(lo, hi):                                          # integral of the profile in [lo, hi]
    d = np.linspace(lo, hi, 2001)
    return np.trapezoid(prof(d), d) if hasattr(np, "trapezoid") else np.trapz(prof(d), d)


# (b) per-fiber widths: the solve with the bounds returns each fiber's own-aperture flux
ap2 = ApertureSet(NF2, -3.5, 3.5)
for i in range(0, NF2, 3):
    ap2.set_uniform(i, 0.0, -2.5, 2.5)
for i in range(1, NF2, 3):
    ap2.set_uniform(i, 0.0, -4.4, 4.4)
r_v = cext.extract_boxcar(im2, cf2, lower=-3.5, upper=3.5, clip_neighbours=False, apertures=ap2)
cenv, lov, hiv = r_v.aperture_bounds
want = np.zeros(NF2)                       # each fiber extracted on its own (same pixel sampling)
for i in range(NF2):
    one = Image2D(data=amp2[i] * prof(yy2 - c2[i])[:, None] * np.ones((1, NX2)))
    want[i] = cext.extract_boxcar(one, cf2, lower=-3.5, upper=3.5, clip_neighbours=False,
                                  apertures=ap2).flux[i, 300]
x_tab = cxt.apply_crosstalk(r_v, pmodel, cf2, mode="solve", bounds=r_v.aperture_bounds, max_dist=40)
x_uni = cxt.apply_crosstalk(r_v, pmodel, cf2, lower=-3.5, upper=3.5, mode="solve", max_dist=40)
e_tab = np.abs(x_tab.flux[:, 300] / want - 1)[3:-3]
e_uni = np.abs(x_uni.flux[:, 300] / want - 1)[3:-3]
e_raw = np.abs(r_v.flux[:, 300] / want - 1)[3:-3]
assert e_tab.max() < 0.004 and e_uni.max() > 10 * e_tab.max(), (e_tab.max(), e_uni.max())
print(f"cross-talk with per-fiber widths: own-aperture flux recovered within {e_tab.max():.4f} "
      f"(uniform-aperture fractions {e_uni.max():.3f}, uncorrected {e_raw.max():.3f})")

# ---------------------------------------------------------------- 4. pipeline sequence
from fibra import pipeline as pl
from fibra.config import ReductionConfig

with tempfile.TemporaryDirectory() as td:
    cfg = ReductionConfig()
    pin = os.path.join(td, "pinhole.fits")
    Image2D(data=np.zeros((4, 4))).write(pin) if hasattr(Image2D, "write") else open(pin, "wb").close()
    os.utime(pin, (1, 1))                                 # older than the cached model
    cxt.save_model(pmodel, os.path.join(td, "crosstalk_model.npz"))
    cfg.crosstalk.pinhole = pin
    cfg.crosstalk.enabled = True
    cfg.crosstalk.mode = "solve"
    cfg.crosstalk.max_dist = 40.0
    ctx = SimpleNamespace(cfg=cfg, out=td, ext=0)
    ee = 0.98
    loss = dict(model=pmodel, ee=ee, per_wavelength="always", source="test")
    seq = pl._post_extract(ctx, r_v, cf2, ap2, loss)
    assert seq.header["XTALK"] and seq.header["APLOSS"]
    tot = want / seq.aperture_fraction[:, 300]   # own-aperture flux / its enclosed fraction
    e_seq = np.abs(seq.flux[:, 300] / tot - 1)[3:-3]
    # the reversed order (loss first, then cross-talk on corrected fluxes)
    rev = cext._apply_loss(r_v, cf2, lov, hiv, ap2, loss, cen=cenv)
    rev = cxt.apply_crosstalk(rev, pmodel, cf2, mode="solve", bounds=r_v.aperture_bounds,
                              max_dist=40)
    e_rev = np.abs(rev.flux[:, 300] / tot - 1)[3:-3]
    assert e_seq.max() < 0.005 and e_rev.max() > 2 * e_seq.max(), (e_seq.max(), e_rev.max())
    print(f"pipeline sequence (cross-talk, then aperture loss): total light within "
          f"{e_seq.max():.4f}; the reversed order {e_rev.max():.4f}")

print("test_aploss_flat: all checks passed")
