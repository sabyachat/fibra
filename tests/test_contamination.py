"""Checks of fibra.core.contamination on a synthetic flat with known Gaussian traces."""
import numpy as np
from scipy.special import ndtr

from fibra.core import contamination as ct
from fibra.core.aperture import ApertureSet

rng = np.random.default_rng(1)
NY, NX, NF, P, S, B = 700, 600, 40, 14.0, 2.6, 50.0
y = np.arange(NY, dtype=float)[:, None]
centres = 70.0 + P * np.arange(NF)
amps = 1000.0 * (1 + 0.2 * rng.standard_normal(NF))
img = np.full((NY, NX), B)
for c, a in zip(centres, amps):
    img += a * np.exp(-0.5 * ((y - c) / S) ** 2)
img += rng.normal(0, 1.0, img.shape)
coeffs = np.array([[0.0, c + 0.3] for c in centres])          # traces 0.3 px off: the fit recovers the centre

# the Paper II measurement (Gaussian + constant in +-pitch/2): neighbour light goes
# into the constant and narrows the width, so its contamination is a lower bound
m0 = ct.measure(img, coeffs, ncuts=7, half=10, plate=0.1267, deblend=0, fit="window")
assert m0.ncut == 7 and not m0.dropped, m0.dropped
assert np.all(m0.sigma < S) and np.all(m0.const > B)

m = ct.measure(img, coeffs, ncuts=7, half=10, plate=0.1267, deblend=3, fit="window")
assert m.ncut == 7 and not m.dropped, m.dropped
assert np.allclose(m.mu, centres[:, None], atol=0.05)
assert np.allclose(m.sigma, S, atol=0.05)
assert np.allclose(m.const, B, atol=3.0)
# f_core = summed Gaussian flux / all light in the cut (here the rest is the constant B)
span = (centres[-1] + P) - (centres[0] - P) + 1
fc = amps.sum() * S * np.sqrt(2 * np.pi) / (amps.sum() * S * np.sqrt(2 * np.pi) + B * span)
assert np.allclose(m.f_core, fc, atol=0.01), (m.f_core, fc)

# analytic contamination for an interior fiber, symmetric half-width w
def expect(i, w):
    own = amps[i] * (ndtr(w / S) - ndtr(-w / S))
    nb = sum(amps[j] * (ndtr((centres[i] + w - centres[j]) / S) - ndtr((centres[i] - w - centres[j]) / S))
             for j in range(max(0, i - 3), min(NF, i + 4)) if j != i)
    return nb / (own + nb), ndtr(w / S) - ndtr(-w / S)

for w in (3.0, 5.0, 7.0):
    C, E = ct.fractions(m, -w, w)
    C0, _ = ct.fractions(m0, -w, w)
    assert np.nanmedian(C0[3:-3]) < np.nanmedian(C[3:-3])               # lower bound
    for i in (5, 20, 33):
        ce, ee = expect(i, w)
        assert abs(np.median(C[i]) - ce) < 0.004, (w, i, np.median(C[i]), ce)
        assert abs(np.median(E[i]) - fc * ee) < 0.02, (w, i, np.median(E[i]), fc * ee)

widths = np.arange(1.0, 10.01, 0.25)
Cg, Eg = ct.width_grid(m, widths)
assert Cg.shape == (NF, 7, widths.size)
assert np.all(np.diff(np.nanmedian(Cg, axis=(0, 1))) >= -1e-9)       # contamination grows with width
Wq = np.full((NF, 7), 5.1)
assert np.allclose(ct.at_widths(Cg, widths, Wq), ct.fractions(m, -5.1, 5.1)[0], atol=2e-3)

# sections, auto widths, and the aperture set they write
fz, cz, se, ce_ = ct.sections(m, 4, 3, fold=True)
assert fz.min() == 0 and fz.max() == 3 and set(cz) == {0, 1, 2}
Wsec = ct.auto_widths(Cg, widths, fz, cz, 4, 3, threshold=0.05)
c5 = expect(20, Wsec[0, 0])[0]
assert c5 < 0.05 and expect(20, Wsec[0, 0] + 0.25)[0] >= 0.05 - 0.01, (Wsec[0, 0], c5)
Wsec[1, 2] = 4.0
ap = ApertureSet(NF, -5.0, 5.0)
ap.set_uniform(10, 0.4, -5.0, 5.0)                                    # an existing centre offset
n = ct.apply_to_apertures(ap, Wsec, fz, ce_)
assert n == NF
i1 = int(np.where(fz == 1)[0][0])
mid = 0.5 * (ce_[2] + ce_[3])
c_, lo, hi = ap.at(i1, mid)
assert abs(lo + 4.0) < 1e-9 and abs(hi - 4.0) < 1e-9
assert abs(ap.at(10, 300)[0] - 0.4) < 1e-9                           # centre offset kept
assert ap.n_knots(i1) == 6

# products
import tempfile, os
d = tempfile.mkdtemp()
p = ct.default_paths(d)
Cn, En = ct.fractions(m, -5.0, 5.0)
ct.write_table(m, Cn, En, np.full((NF, 7), 5.0), p["table"])
ct.write_cumulative(Cg, Eg, widths, p["cumulative"])
ct.write_sections(Wsec, Cn, En, fz, cz, se, ce_, p["sections"])
ct.save_measurement(m, p["npz"])
m2 = ct.load_measurement(p["npz"])
assert np.allclose(m2.mu, m.mu, equal_nan=True)
assert sum(1 for _ in open(p["table"])) == NF * 7 + 1
print("test_contamination: all checks passed")

# a fiber at the edge of a gap or at a slit end: one side of its +-pitch/2 window
# has no neighbour wing, the constant-background fit widens and its centre moves
# toward the gap; the straight-line-background refit (flag 1) restores both
S2 = 3.3
cg = np.concatenate([centres[:20], centres[20:] + 4 * P])              # a 4-pitch gap after fiber 20
img_g = np.full((NY + 4 * int(P), NX), B)
yg = np.arange(img_g.shape[0], dtype=float)[:, None]
for c, a in zip(cg, amps):
    img_g += a * (np.exp(-0.5 * ((yg - c) / S2) ** 2) + 0.5 * np.exp(-np.abs(yg - c) / 10.0))
img_g += rng.normal(0, 1.0, img_g.shape)
cf_g = np.array([[0.0, c + 0.3] for c in cg])
mg_off = ct.measure(img_g, cf_g, ncuts=3, half=10, fit="window", refit_ratio=None)
mg = ct.measure(img_g, cf_g, ncuts=3, half=10, fit="window", refit_ratio=1.15)
edge = [19, 39]                                                         # gap edge, slit end
assert (mg_off.flags == 0).all() and (mg.flags[edge] == 1).all() and (mg.flags[[5, 25]] == 0).all()
s_in = np.median(mg.sigma[5:15])
assert np.all(mg_off.sigma[edge] > 1.25 * s_in)                         # widened without the refit
assert np.all(np.abs(mg.sigma[edge] - s_in) < 0.15 * s_in)              # restored by it
assert np.all(np.abs(mg.mu[19] - cg[19]) < np.abs(mg_off.mu[19] - cg[19]))
assert np.nanmax(ct.fractions(mg, -6, 6)[0][[18, 20]]) <= np.nanmax(ct.fractions(mg_off, -6, 6)[0][[18, 20]])
m_sv = ct.load_measurement(ct.save_measurement(mg, "/tmp/_contam_flags_test.npz"))
assert (m_sv.flags == mg.flags).all()
print("gap-edge refit checks passed")

# --- 0.2.2: width for a chosen contamination, per-fiber widths, background ---
Cg2, _ = ct.width_grid(m, widths)
for T in (0.01, 0.03, 0.08):
    Wt = ct.width_for_target(Cg2, widths, T)
    Ct = ct.fractions(m, -Wt, Wt)[0]
    inside = (Wt > widths[0]) & (Wt < widths[-1])
    assert inside.sum() > 100 and np.allclose(Ct[inside], T, atol=0.004), (T, np.nanmax(abs(Ct[inside] - T)))
fz2, cz2, se2, ce2 = ct.sections(m, 2, 2, fold=True)
Wa = ct.auto_widths(Cg2, widths, fz2, cz2, 2, 2, 0.03)
Sc = ct.section_contamination(Cg2, widths, Wa, fz2, cz2)
assert np.all(Sc <= 0.03 + 1e-9) and np.all(Sc > 0.025), Sc        # rounded down to 0.05 px
Wpt = ct.auto_widths(Cg2, widths, fz2, cz2, 2, 2, np.array([[0.02, 0.03], [0.04, 0.05]]))
assert Wpt[0, 0] < Wpt[0, 1] and Wpt[1, 0] < Wpt[1, 1]
Wf = ct.fiber_widths(Cg2, widths, cz2, 2, 0.03)
assert Wf.shape == (NF, 2) and np.all(np.isfinite(Wf))
ap3 = ApertureSet(NF, -5.0, 5.0)
assert ct.apply_to_apertures(ap3, Wa, fz2, ce2, W_fib=Wf) == NF
for i in (0, 17, 39):
    for zl in range(2):
        c_mid = 0.5 * (ce2[zl] + ce2[zl + 1])
        assert abs(ap3.at(i, c_mid)[2] - Wf[i, zl]) < 1e-9

# background: a smooth scattered-light surface lowers the core fraction; measuring
# after subtracting it (as the extraction would) restores the clean values
yy_ = np.arange(NY, dtype=float)[:, None]; xx_ = np.arange(NX, dtype=float)[None, :]
surf = 120.0 * np.exp(-0.5 * ((yy_ - 350.0) / 220.0) ** 2) * (0.7 + 0.3 * xx_ / NX)
m_raw = ct.measure(img + surf, coeffs, ncuts=5, half=10, fit="window", deblend=3)
m_sub = ct.measure(img + surf, coeffs, ncuts=5, half=10, fit="window", deblend=3,
                   background={"mode": "surface", "image": surf})
m_cln = ct.measure(img, coeffs, ncuts=5, half=10, fit="window", deblend=3)
assert m_sub.bg_mode == "surface" and m_raw.bg_mode == "none"
assert np.all(m_raw.f_core < m_cln.f_core - 0.02)
assert np.allclose(m_sub.f_core, m_cln.f_core, atol=0.005)
assert np.allclose(m_sub.const, m_cln.const, atol=1.0)

# apall background: well-separated traces on a sloped background, sample rows
# between the traces; the fitted constant goes to ~0 and the core fraction up
P2 = 34.0; c2 = 40.0 + P2 * np.arange(18)
img2 = 30.0 + 0.08 * yy_[:NY] + np.zeros((NY, NX))
for c, a in zip(c2, amps[:18]):
    img2 = img2 + a * np.exp(-0.5 * ((yy_[:NY] - c) / S) ** 2)
img2 = img2 + rng.normal(0, 1.0, img2.shape)
cf2 = np.array([[0.0, c + 0.2] for c in c2])
class _P:                                    # an extract config block
    background = "fit"; b_sample = "-15:-11,11:15"; b_order = 1; b_function = "chebyshev"
    b_niterate = 0; b_low_reject = 3.0; b_high_reject = 3.0
spec, desc = ct.background_spec(_P, img2)
assert spec["mode"] == "fit" and "apall" in desc
m_fit = ct.measure(img2, cf2, ncuts=4, half=10, fit="window", background=spec)
m_nob = ct.measure(img2, cf2, ncuts=4, half=10, fit="window")
assert m_fit.bg_mode == "fit"
assert np.nanmax(np.abs(m_fit.const)) < 3.0 and np.nanmin(m_nob.const) > 30.0
assert np.allclose(m_fit.sigma, S, atol=0.06) and np.all(m_fit.f_core > m_nob.f_core + 0.1)
_P.background = "none"
assert ct.background_spec(_P, img2)[0] is None
m_rt = ct.load_measurement(ct.save_measurement(m_sub, "/tmp/_contam_bg_test.npz"))
assert m_rt.bg_mode == "surface"
print("width-for-contamination and background checks passed")
