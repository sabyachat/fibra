"""Synthetic frames for the kernel joint extraction: disc ⊛ Gaussian cores
with a single-sided shoulder away from the slit centre, growing to both slit
ends (as on SMI-300)."""
import numpy as np
NX, P = 120, 14.5
def unit_profile(dy, side, a, L=6.0, rd=4.5, s=1.6):
    # disc ⊛ gaussian ⊛ [(1-a) δ + a single-sided triangle toward `side`]; numeric, fine grid
    x = np.arange(-40, 40.001, 0.05)
    disc = np.where(np.abs(x) <= rd, np.sqrt(np.clip(rd**2 - x**2, 0, None)), 0.0)
    g = np.exp(-0.5 * (x / s) ** 2)
    core = np.convolve(disc, g, mode="same")
    tri = np.where((side * x >= 0) & (side * x <= L), 1 - side * x / L, 0.0)
    tri /= tri.sum(); k = (1 - a) * (np.abs(x) < 0.025) + a * tri
    k = k / k.sum()
    prof = np.convolve(core, k, mode="same"); prof /= prof.sum() * 0.05
    return np.interp(dy, x, prof, left=0, right=0)
def make(nblock=(20, 20, 20), seed=0, amps_sci=None):
    rng = np.random.default_rng(seed)
    cen, y0 = [], 60.0
    for nb in nblock:
        cen += list(y0 + P * np.arange(nb)); y0 = cen[-1] + 2.5 * P
    cen = np.array(cen); nf = cen.size; ny = int(cen[-1] + 60)
    mid = 0.5 * (cen[0] + cen[-1]); half = 0.5 * (cen[-1] - cen[0])
    y = np.arange(ny, dtype=float)
    tilt = 0.015 * (np.arange(NX) - NX / 2)            # traces slightly tilted -> phases vary
    def frame(amps):
        img = np.zeros((ny, NX))
        for i in range(nf):
            side = 1 if cen[i] > mid else -1
            a = 0.35 * (abs(cen[i] - mid) / half) ** 2
            for x in range(NX):
                img[:, x] += amps[i] * unit_profile(y - cen[i] - tilt[x], side, a)
        return img
    flat_amp = 3000 * (1 + 0.1 * rng.standard_normal(nf))
    flat = frame(flat_amp) + 30.0
    flat = rng.poisson(np.clip(flat, 0, None)).astype(float)
    coeffs = np.array([[0.015, cen[i] - 0.015 * NX / 2] for i in range(nf)])
    if amps_sci is None:
        amps_sci = np.full(nf, 200.0)
        for j in (3, 18, 25, 40, 57): amps_sci[j] = 6000.0       # bright fibres
        dark = [4, 19, 26, 41, 56]
        for j in dark: amps_sci[j] = 0.0
    sci = frame(amps_sci) + 20.0
    sci = rng.poisson(np.clip(sci, 0, None)).astype(float) - 20.0
    return dict(flat=flat, sci=sci, coeffs=coeffs, cen=cen, amps=amps_sci, flat_amp=flat_amp,
                dark=[4, 19, 26, 41, 56], bright=[3, 18, 25, 40, 57])
