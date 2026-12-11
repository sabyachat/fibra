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


def disc_core(y, s, rd, nu=401):
    """Unit-peak chord profile of a disc of radius ``rd`` convolved with a
    Gaussian of width ``s`` (direct numerical integration on ``nu`` points,
    independent of fibra's quadrature)."""
    u = np.linspace(-rd, rd, nu)
    ch = np.sqrt(np.maximum(rd * rd - u * u, 0.0))
    y = np.asarray(y, float)
    num = (ch * np.exp(-0.5 * ((y[..., None] - u) / s) ** 2)).sum(axis=-1)
    den = (ch * np.exp(-0.5 * (u / s) ** 2)).sum()
    return num / den


def render(amp, cen, sigma, fl, gamma, ny, *, halo=(0.004, 140.0, 0.53), halo_reach=None,
           rd=None):
    """Pixel-integrated image of traces with peak amplitude ``amp`` (nfib, nx)
    of the G+L core+wing, plus the halo. ``rd`` (nfib, nx): flat-topped disc
    cores of that radius instead of Gaussian cores."""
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
            if rd is None:
                prof = gl_cont(yy, sigma[i, x], fl[i, x], gamma[i, x]).mean(axis=1)
            else:
                s, r = sigma[i, x], rd[i, x]
                core = np.zeros_like(yy)
                near = np.abs(yy) < r + 8 * s
                core[near] = disc_core(yy[near], s, r)
                prof = (core + fl[i, x] / (1 + (yy / gamma[i, x]) ** 2)).mean(axis=1)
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
                line_fibre=36, line_col=None, line_amp=8.0, flat_shift=0.0, disc_rd=None,
                sky_cols=(), sky_amp=0.0, sci_width=None, sci_rot=0.0, disc_rd_trace=None):
    """Returns dict with flat, science images, truth arrays and geometry.

    The science has a smooth continuum per fibre (different throughputs and
    source brightness), plus a bright emission line in ``line_fibre`` only (at
    column ``line_col``, Gaussian in x of sigma 2 px), to measure leakage into
    the neighbours. ``flat_shift`` moves the science traces relative to the
    flat (rows); ``sci_rot`` rotates them too, by ``sci_rot`` rows per column
    about the middle column. ``disc_rd_trace`` {trace: radius}: traces whose
    disc radius differs from ``disc_rd``."""
    rng = np.random.default_rng(seed)
    yc = layout(nfib)
    ny = int(yc[-1] + 70)
    cen = trace_centres(yc, nx)
    sigma, fl, gamma = truth_params(nfib, nx)
    rd = None
    if disc_rd:                        # flat-topped cores: disc radius disc_rd, sigma ~0.4 x
        sigma = 0.4 * sigma
        rd = np.full((nfib, nx), float(disc_rd))
        for i, r in (disc_rd_trace or {}).items():
            rd[i] = float(r)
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
    for sc in sky_cols:                 # night-sky lines: in every fibre, scaled by throughput
        amp_sci += sky_amp * thr[:, None] * np.exp(-0.5 * ((x - sc) / 1.5) ** 2)[None, :]
    flat = render(amp_flat, cen, sigma, fl, gamma, ny, rd=rd) + 40.0
    sig_sci = sigma if sci_width is None else sigma * np.asarray(sci_width, float).reshape(-1, 1)
    sci = render(amp_sci, cen + flat_shift + sci_rot * (x - nx // 2)[None, :], sig_sci, fl, gamma, ny,
                 rd=rd) + 15.0
    if noise:
        flat = rng.poisson(np.maximum(flat * gain, 0)) / gain + rng.normal(0, rn / gain, flat.shape)
        sci = rng.poisson(np.maximum(sci * gain, 0)) / gain + rng.normal(0, rn / gain, sci.shape)
    coeffs = np.array([np.polyfit(x, cen[i], 2) for i in range(nfib)])
    return dict(flat=flat, sci=sci, coeffs=coeffs, cen=cen, sigma=sigma, fl=fl, gamma=gamma, rd=rd,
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


def make_disc_cut(nfib=48, seed=0, sigma=1.3, rd=5.0, fl=0.035, gamma=12.0, level=20000.0):
    """A noise-free single-column flat cut with flat-topped (disc) cores and
    the halo: returns dict(prof, cen, sigma, rd, fl, gamma, thr)."""
    rng = np.random.default_rng(seed)
    yc = layout(nfib)
    ny = int(yc[-1] + 70)
    s = np.linspace(-1, 1, nfib)
    sig = (sigma * (1 + 0.08 * s ** 2))[:, None]
    rdd = np.full((nfib, 1), rd)
    flv = (fl + 0.004 * s ** 2)[:, None]
    gam = (gamma + 1.5 * s ** 2)[:, None]
    thr = 0.8 + 0.4 * rng.random(nfib)
    thr[10] = 0.02
    img = render(level * thr[:, None], yc[:, None], sig, flv, gam, ny, rd=rdd) + 40.0
    return dict(prof=img[:, 0], cen=yc, sigma=sig[:, 0], rd=rdd[:, 0], fl=flv[:, 0],
                gamma=gam[:, 0], thr=thr)
