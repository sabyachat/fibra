"""Synthetic fiber frames for the G+L joint-extraction tests.

The truth is generated independently of fibra.core.glcomb: the continuous
profile exp(-y^2/2s^2) + f_l/(1+(y/g)^2) is integrated over each pixel on a
sub-pixel grid, and a broad Moffat halo (Paper II, q = 0.53) is added to every
trace, so the halo is NOT in the fitted model. SMI-300-like layout: pitch ~14
rows, a 10-row gap every 25 traces, a few broad traces, curved traces, core
width rising toward the slit ends and the wavelength extremes, wing ratio
falling with wavelength."""
import numpy as np

OS = 7                      # sub-pixel samples per row


def layout(nfib=80, pitch=14.0, gap_every=25, gap=10.0, y0=60.0):
    yc = []
    y = y0
    for i in range(nfib):
        if i and i % gap_every == 0:
            y += gap
        yc.append(y)
        y += pitch
    return np.asarray(yc)


def truth_params(nfib, nx, broad=(37,), seed=1):
    """sigma, fl, gamma (nfib, nx) for the truth."""
    t = np.linspace(-1, 1, nx)[None, :]
    s = np.linspace(-1, 1, nfib)[:, None]
    sigma = 3.3 + 0.6 * s ** 2 + 0.35 * t ** 2
    sigma = np.repeat(sigma, 1, axis=0)
    for b in broad:
        sigma[b] = sigma[b] * 1.6
    fl = 0.035 - 0.008 * t + 0.004 * s ** 2 + 0 * sigma
    gamma = 12.0 + 2.0 * s ** 2 + 1.0 * t ** 2 + 0 * sigma
    return sigma, fl, gamma


def trace_centres(yc, nx):
    x = np.arange(nx)
    tilt = 1.5e-3 * (x - nx / 2)
    curv = 4e-6 * (x - nx / 2) ** 2
    return yc[:, None] + tilt[None, :] + curv[None, :]          # (nfib, nx)


def gl_cont(y, s, fl, g):
    return np.exp(-0.5 * (y / s) ** 2) + fl / (1 + (y / g) ** 2)


def render(amp, cen, sigma, fl, gamma, ny, *, halo=(0.004, 140.0, 0.53), halo_reach=None):
    """Pixel-integrated image of traces with peak amplitude ``amp`` (nfib, nx)
    of the G+L core+wing, plus the halo. Returns (img, gl_true) where gl_true
    is each trace's G+L-only image contribution sum, for diagnostics."""
    nfib, nx = amp.shape
    img = np.zeros((ny, nx))
    sub = (np.arange(OS) + 0.5) / OS - 0.5
    rows = np.arange(ny)
    fm, gm, q = halo
    halo_reach = ny if halo_reach is None else halo_reach      # the halo is not cut off
    for i in range(nfib):
        for x in range(nx):
            c = cen[i, x]
            r0 = int(max(0, np.floor(c - halo_reach))); r1 = int(min(ny, np.ceil(c + halo_reach)))
            rr = rows[r0:r1]
            yy = (rr[:, None] + sub[None, :]) - c
            prof = gl_cont(yy, sigma[i, x], fl[i, x], gamma[i, x]).mean(axis=1)
            if fm:
                prof = prof + (fm / (1 + (yy / gm) ** 2) ** q).mean(axis=1)
            img[r0:r1, x] += amp[i, x] * prof
    return img


def gl_flux_within(amp, sigma, fl, gamma, reach):
    """True G+L light within +-reach of the centre (continuous integral)."""
    from scipy.special import erf
    return amp * (sigma * np.sqrt(2 * np.pi) * erf(reach / (sigma * np.sqrt(2)))
                  + 2 * fl * gamma * np.arctan(reach / gamma))


def make_frames(nfib=80, nx=240, seed=0, noise=True, flat_level=20000.0, gain=1.0, rn=3.0,
                line_fibre=36, line_col=None, line_amp=8.0, flat_shift=0.0):
    """Returns dict with flat, science images, truth arrays and geometry.

    The science has a smooth continuum per fibre (different throughputs and
    source brightness), plus a bright emission line in ``line_fibre`` only (at
    column ``line_col``, Gaussian in x of sigma 2 px), to measure leakage into
    the neighbours. ``flat_shift`` moves the science traces relative to the
    flat (rows)."""
    rng = np.random.default_rng(seed)
    yc = layout(nfib)
    ny = int(yc[-1] + 70)
    cen = trace_centres(yc, nx)
    sigma, fl, gamma = truth_params(nfib, nx)
    x = np.arange(nx)
    lamp = 1.0 + 0.3 * np.cos(2 * np.pi * x / nx)
    thr = 0.8 + 0.4 * rng.random(nfib)
    thr[10] = 0.02                                 # a nearly dead fibre
    amp_flat = flat_level * thr[:, None] * lamp[None, :]
    src = 300.0 * (0.5 + rng.random(nfib))
    amp_sci = src[:, None] * thr[:, None] * (1.0 + 0.2 * np.sin(2 * np.pi * x / nx * 1.5))[None, :]
    line_col = nx // 2 if line_col is None else line_col
    line = line_amp * src[line_fibre] * thr[line_fibre] * np.exp(-0.5 * ((x - line_col) / 2.0) ** 2)
    amp_sci = amp_sci.copy()
    amp_sci[line_fibre] += line
    flat = render(amp_flat, cen, sigma, fl, gamma, ny) + 40.0
    sci = render(amp_sci, cen + flat_shift, sigma, fl, gamma, ny) + 15.0
    if noise:
        flat = rng.poisson(np.maximum(flat * gain, 0)) / gain + rng.normal(0, rn / gain, flat.shape)
        sci = rng.poisson(np.maximum(sci * gain, 0)) / gain + rng.normal(0, rn / gain, sci.shape)
    coeffs = np.array([np.polyfit(x, cen[i], 2) for i in range(nfib)])
    return dict(flat=flat, sci=sci, coeffs=coeffs, cen=cen, sigma=sigma, fl=fl, gamma=gamma,
                amp_flat=amp_flat, amp_sci=amp_sci, thr=thr, src=src, ny=ny, nx=nx,
                line_fibre=line_fibre, line_col=line_col, gain=gain, rn=rn)


def make_pinhole(nfib=80, nx=240, sel=(5, 17, 29, 40, 52, 64, 75), seed=3, level=8000.0,
                 noise=True, gain=1.0, rn=3.0):
    """Pinhole-like frame: only the traces ``sel`` are lit, with the truth
    profile of those slit positions (halo included)."""
    rng = np.random.default_rng(seed)
    yc = layout(nfib)
    ny = int(yc[-1] + 70)
    cen = trace_centres(yc, nx)
    sigma, fl, gamma = truth_params(nfib, nx, broad=())
    sel = np.asarray(sel)
    amp = np.zeros((nfib, nx))
    amp[sel] = level
    img = render(amp[sel], cen[sel], sigma[sel], fl[sel], gamma[sel], ny) + 30.0
    if noise:
        img = rng.poisson(np.maximum(img * gain, 0)) / gain + rng.normal(0, rn / gain, img.shape)
    x = np.arange(nx)
    pc = np.array([np.polyfit(x, cen[i], 2) for i in sel])
    return dict(img=img, coeffs=pc, sel=sel, sigma=sigma, fl=fl, gamma=gamma, ny=ny)
