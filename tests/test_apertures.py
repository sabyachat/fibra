"""Variable apertures and aperture-loss correction: synthetic checks.

Run:  python tests/test_apertures.py   (from the package root)
"""
import os, sys, tempfile
import numpy as np
from scipy.special import erf
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fibra.containers import Image2D
from fibra.core import extract as cext
from fibra.core.aperture import ApertureSet, aperture_bounds, MAX_KNOTS
from fibra.core import aploss as apl
from fibra.core import crosstalk as cxt

rng = np.random.default_rng(1)
NY, NX, NFIB, PITCH, SIG = 160, 400, 8, 16.0, 2.2
cols = np.arange(NX, dtype=float)
# curved traces: y = y0 + 0.004*(x-200) + 1e-5*(x-200)^2
y0 = 20 + PITCH * np.arange(NFIB)
coeffs = np.array([[1e-5, 0.004 - 2 * 1e-5 * 200, yy + 1e-5 * 200 ** 2 - 0.004 * 200] for yy in y0])
amps = 1000.0 * (1 + 0.2 * np.arange(NFIB))
img = np.zeros((NY, NX))
rows = np.arange(NY, dtype=float)
for i, c in enumerate(coeffs):
    yc = np.polyval(c, cols)
    # pixel-integrated Gaussian (what a detector records)
    edges_lo = rows[:, None] - 0.5 - yc[None, :]; edges_hi = rows[:, None] + 0.5 - yc[None, :]
    img += amps[i] * 0.5 * (erf(edges_hi / (SIG * np.sqrt(2))) - erf(edges_lo / (SIG * np.sqrt(2))))
image = Image2D(data=img, var=np.full_like(img, 4.0), mask=np.zeros_like(img, bool))

def gauss_frac(lo, hi, s=SIG):
    return 0.5 * (erf(hi / (s * np.sqrt(2))) - erf(lo / (s * np.sqrt(2))))

# 1. a uniform ApertureSet reproduces the plain call exactly
r0 = cext.extract_boxcar(image, coeffs, lower=-4.0, upper=4.0, clip_neighbours=True)
r1 = cext.extract_boxcar(image, coeffs, lower=-4.0, upper=4.0, clip_neighbours=True,
                         apertures=ApertureSet(NFIB, -4.0, 4.0))
assert np.array_equal(r0.flux, r1.flux) and np.array_equal(r0.var, r1.var)
# and matches the analytic enclosed fraction (well-separated fibers, no clipping)
assert np.allclose(r0.flux[:, 200] / amps, gauss_frac(-4.0, 4.0), rtol=2e-2), r0.flux[:, 200] / amps

# 2. asymmetric per-fiber aperture, constant in wavelength
ap = ApertureSet(NFIB, -4.0, 4.0)
ap.set_uniform(2, 0.0, -2.0, 6.0)
r2 = cext.extract_boxcar(image, coeffs, lower=-4.0, upper=4.0, clip_neighbours=False, apertures=ap)
assert np.allclose(r2.flux[2] / amps[2], gauss_frac(-2.0, 6.0), rtol=2e-2)
assert np.array_equal(r2.flux[3], r0.flux[3])            # other fibers untouched (no clipping here)
# centre offset: +1 px shifts the window -> fraction of a shifted Gaussian
ap.set_uniform(4, 1.0, -3.0, 3.0)
r2 = cext.extract_boxcar(image, coeffs, lower=-4.0, upper=4.0, clip_neighbours=False, apertures=ap)
assert np.allclose(r2.flux[4] / amps[4], gauss_frac(-2.0, 4.0), rtol=2e-2)

# 3. wavelength-dependent knots: interpolation between columns
ap = ApertureSet(NFIB, -4.0, 4.0)
ap.set_knot(1, 100, 0.0, -2.0, 2.0)
ap.set_knot(1, 300, 0.0, -6.0, 6.0)
assert ap.varies_with_wavelength(1) and ap.n_knots(1) == 2
c, lo, hi = ap.bounds(1, np.array([0, 100, 200, 300, 399]))
assert np.allclose(lo, [-2, -2, -4, -6, -6]) and np.allclose(hi, [2, 2, 4, 6, 6])
r3 = cext.extract_boxcar(image, coeffs, lower=-4.0, upper=4.0, clip_neighbours=False, apertures=ap)
assert np.allclose(r3.flux[1, 100] / amps[1], gauss_frac(-2, 2), rtol=2e-2)
assert np.allclose(r3.flux[1, 200] / amps[1], gauss_frac(-4, 4), rtol=2e-2)
assert np.allclose(r3.flux[1, 300] / amps[1], gauss_frac(-6, 6), rtol=2e-2)
# one click: same at all wavelengths (values at column 300)
ap.flatten(1, 300)
assert not ap.varies_with_wavelength(1) and ap.at(1, 50) == (0.0, -6.0, 6.0)
# knot limit
for k in range(MAX_KNOTS):
    ap.set_knot(5, k * 7.0, 0.0, -3.0, 3.0)
try:
    ap.set_knot(5, 999.0, 0.0, -3.0, 3.0); raise SystemExit("knot limit not enforced")
except ValueError:
    pass

# 4. neighbour clipping per column: a widened aperture is cut at the midpoint
ap = ApertureSet(NFIB, -4.0, 4.0)
ap.set_uniform(3, 0.0, -12.0, 12.0)
cen, lo, hi = aperture_bounds(coeffs, cols, -4.0, 4.0, clip_neighbours=True, apertures=ap)
assert np.allclose(lo[3], -PITCH / 2) and np.allclose(hi[3], PITCH / 2)
assert np.allclose(lo[2], -4.0) and np.allclose(hi[2], 4.0)

# 5. table round trip (asymmetric + symmetric + header forms)
ap = ApertureSet(NFIB, -4.0, 4.0)
ap.set_uniform(0, 0.5, -3.0, 5.0); ap.set_knot(6, 50, 0.0, -2.5, 2.5); ap.set_knot(6, 350, -0.2, -4.5, 3.5)
with tempfile.TemporaryDirectory() as td:
    pth = os.path.join(td, "ap.csv"); ap.write(pth)
    b = ApertureSet.read(pth, NFIB, -4.0, 4.0)
    assert b.rows() == [tuple(round(v, 3) if isinstance(v, float) else v for v in r) for r in ap.rows()]
    t = ApertureSet.write(ap, os.path.join(td, "tmpl.csv"), template=True)
    c2 = ApertureSet.read(t, NFIB, -4.0, 4.0)
    assert len(c2.fibers) == NFIB                     # template lists every fiber
sym = ApertureSet(NFIB, -4.0, 4.0)
sym.load_text("fiber,col,centre,half\n2,-1,0,3.5\n7,100,0,2\n7,200,0,5\n")
assert sym.at(1, 10) == (0.0, -3.5, 3.5) and sym.at(6, 150) == (0.0, -3.5, 3.5)
bad = ApertureSet(NFIB, -4.0, 4.0)
for txt in ("1,-1,0,2,5\n", "9,-1,0,-2,2\n", "1,-1,0,-2,2\n1,100,0,-3,3\n"):
    try:
        bad.load_text(txt); raise SystemExit(f"accepted bad table {txt!r}")
    except ValueError:
        pass

# 6. aperture-loss correction from a synthetic pinhole frame (same Gaussian profile)
pin = np.zeros((NY, NX)); pin_y = [25.0, 75.0, 125.0]
for yy in pin_y:
    pin += 500.0 * np.exp(-0.5 * ((rows[:, None] - yy) / SIG) ** 2) * np.ones((1, NX))
pin += rng.normal(0, 0.3, pin.shape)
model = cxt.build_model(pin, n_traces=3, halfwidth=20, nxbins=4, trace_order=1)
a, b, F = apl.total_extent(model["P"][0, 0], model["dy"], 0.98)
assert abs(a + 2.326 * SIG) < 0.3 and abs(b - 2.326 * SIG) < 0.3, (a, b)   # 1% tails of a Gaussian
f98 = apl.enclosed_fraction(model["P"][0, 0], model["dy"], -4.0, 4.0, 0.98)
assert abs(f98 - gauss_frac(-4, 4) / 0.98) < 0.01, f98
ap = ApertureSet(NFIB, -4.0, 4.0)
ap.set_uniform(2, 0.0, -2.0, 6.0)
ap.set_knot(1, 100, 0.0, -2.0, 2.0); ap.set_knot(1, 300, 0.0, -6.0, 6.0)
loss = dict(model=model, ee=0.98, per_wavelength="auto", source="synthetic")
rc = cext.extract_boxcar(image, coeffs, lower=-4.0, upper=4.0, clip_neighbours=False,
                         apertures=ap, aploss=loss)
# after correction every fiber recovers the central 98% of its light at every column
rec = rc.flux / amps[:, None]
assert np.allclose(rec[:, 50:350], 0.98, rtol=0.02), (rec[:, 50:350].min(), rec[:, 50:350].max())
assert rc.header["APLOSS"] and abs(rc.header["APLOSSEE"] - 0.98) < 1e-9
assert rc.aperture_fraction.shape == rc.flux.shape
# the narrow-to-wide fiber got a per-wavelength fraction, the uniform fibers one value
fr = rc.aperture_fraction
assert fr[1, 100] < fr[1, 200] < fr[1, 300] and np.ptp(fr[3]) == 0.0
# variance scales as 1/f^2
assert np.allclose(rc.var[2] * fr[2] ** 2, r2.var[2] if False else cext.extract_boxcar(
    image, coeffs, lower=-4.0, upper=4.0, clip_neighbours=False, apertures=ap).var[2])
# 'never' and 'always' modes
rn = cext.extract_boxcar(image, coeffs, lower=-4.0, upper=4.0, clip_neighbours=False, apertures=ap,
                         aploss=dict(model=model, ee=0.98, per_wavelength="never"))
assert np.ptp(rn.aperture_fraction[1]) == 0.0
ra = cext.extract_boxcar(image, coeffs, lower=-4.0, upper=4.0, clip_neighbours=False, apertures=ap,
                         aploss=dict(model=model, ee=0.98, per_wavelength="always"))
assert np.allclose(ra.flux[:, 50:350] / amps[:, None], 0.98, rtol=0.02)
# optimal extraction accepts the same apertures
ro = cext.extract_optimal(image, coeffs, fwhm=SIG * 2.3548, lower=-4.0, upper=4.0,
                          clip_neighbours=False, apertures=ap, aploss=loss)
assert ro.flux.shape == rc.flux.shape and np.isfinite(ro.flux).all()
print("test_apertures: all checks passed")
