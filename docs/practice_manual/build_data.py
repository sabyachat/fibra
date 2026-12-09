"""Data of the fibra Practice Manual and the Reduction Studio.

Runs fibra's own functions on the practice set (MaNGA 12510-9102, SMI-300)
and on the products of a full reduction of it, and writes

  data/manual_data.json   the explorer data (images as 8-bit base64, arrays
                          as float32 base64 or lists) and the parameter table
  data/answers.json       every number the text and the exercises quote

Usage (from anywhere):

  FIBRA_PRACTICE=/path/to/fibra_practice python docs/practice_manual/build_data.py [section ...]

The practice folder must hold out/standard and out/science from
``fibra run practice.yaml --target standard`` and ``--target science``.
Sections: frames cosmic trace aper flat wave traceflex profile flex sky sens tell cube
exercises params timing answers (default: all; timing reruns the science target twice). A section's result is kept in
data/parts/<section>.json, so sections can be rebuilt one at a time.
"""
import base64
import contextlib
import glob
import io
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIBRA_SRC = os.environ.get("FIBRA_SRC", os.path.abspath(os.path.join(HERE, "..", "..")))
PRACTICE = os.path.abspath(os.environ.get("FIBRA_PRACTICE", "fibra_practice"))
sys.path.insert(0, FIBRA_SRC)

from astropy.io import fits                                         # noqa: E402
from fibra.config import ReductionConfig                            # noqa: E402
from fibra.containers import Image2D, RSS, Spectrum                 # noqa: E402
from fibra.instrument import get_spectrograph                       # noqa: E402

DATA = os.path.join(HERE, "data")
PARTS = os.path.join(DATA, "parts")
os.makedirs(PARTS, exist_ok=True)

SCI, ARC, FLAT = "mbxgpP202604250156", "mbxgpP202604250159", "mbxgpP202604250160"
STD, STD_ARC, STD_FLAT = "mbxgpP202604250165", "mbxgpP202604250166", "mbxgpP202604250167"
RAW = {SCI: "raw/science", ARC: "raw/science", FLAT: "raw/science",
       STD: "raw/standard", STD_ARC: "raw/standard", STD_FLAT: "raw/standard"}


# ---------------------------------------------------------------- helpers
def b8(a):
    return base64.b64encode(np.ascontiguousarray(a, np.uint8).tobytes()).decode()


def bf(a):
    return base64.b64encode(np.ascontiguousarray(a, np.float32).tobytes()).decode()


def bbits(m):
    return base64.b64encode(np.packbits(np.asarray(m, bool).ravel()).tobytes()).decode()


def r(v, n=4):
    return None if v is None or not np.isfinite(v) else round(float(v), n)


def rl(a, n=4):
    return [r(v, n) for v in np.asarray(a, float).ravel()]


def stretch(a, lo=None, hi=None, p=(1.0, 99.5), sqrt=True):
    a = np.asarray(a, float)
    f = a[np.isfinite(a)]
    lo = np.percentile(f, p[0]) if lo is None else lo
    hi = np.percentile(f, p[1]) if hi is None else hi
    t = np.clip((a - lo) / max(hi - lo, 1e-9), 0, 1)
    if sqrt:
        t = np.sqrt(t)
    return np.nan_to_num(255 * t).astype(np.uint8), (float(lo), float(hi))


@contextlib.contextmanager
def at_practice():
    cwd = os.getcwd()
    os.chdir(PRACTICE)
    try:
        yield
    finally:
        os.chdir(cwd)


def config(target="science"):
    with at_practice():
        c = ReductionConfig.load("practice.yaml")
        c.apply_target(target)
    return c


def raw_path(stem):
    return os.path.join(PRACTICE, RAW[stem], stem + ".fits")


def product(target, stem, suffix):
    return os.path.join(PRACTICE, "out", target, f"{stem}{suffix}.fits")


def quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


_CACHE = {}


def detproc(stem, target="science"):
    """The frame after fibra's detproc with the practice settings."""
    key = ("proc", stem)
    if key not in _CACHE:
        from fibra import pipeline as pl
        cfg = config(target)
        spec = get_spectrograph(cfg.instrument)
        ctx = pl.Ctx(cfg, spec, None, os.path.join(PRACTICE, "out", target))
        with at_practice():
            img = Image2D.read(raw_path(stem))
            _CACHE[key] = quiet(pl._process_detproc, ctx, img)
    return _CACHE[key]


def trace_coeffs(target="science"):
    key = ("trace", target)
    if key not in _CACHE:
        from fibra.core import extract as cext
        cfg = config(target)
        flat = detproc(FLAT if target == "science" else STD_FLAT, target)
        _CACHE[key] = quiet(cext.trace_fibres, flat, **cext.trace_params(cfg.extract))
    return _CACHE[key]


def save_part(name, obj):
    json.dump(obj, open(os.path.join(PARTS, name + ".json"), "w"), separators=(",", ":"))
    print(f"[data] {name}: written")


# ---------------------------------------------------------------- 1. frames
def sec_frames():
    zoom_rows, zoom_cols = (1880, 2130), (560, 1060)
    out = {}
    for key, stem in (("flat", FLAT), ("arc", ARC), ("science", SCI), ("standard", STD)):
        h = fits.getheader(raw_path(stem), 0)
        img = detproc(stem, "science" if stem in (FLAT, ARC, SCI) else "standard").data
        ny, nx = img.shape
        b = img[: ny // 8 * 8, : nx // 8 * 8].reshape(ny // 8, 8, nx // 8, 8).mean(axis=(1, 3))
        th, (lo, hi) = stretch(b)
        z = img[zoom_rows[0]:zoom_rows[1], zoom_cols[0]:zoom_cols[1]]
        zm, _ = stretch(z, lo, hi)
        out[key] = dict(object=str(h.get("OBJECT", "")), exptime=float(h.get("EXPTIME", 0)),
                        lamp=str(h.get("LAMPID", "NONE")).strip() or "NONE", file=stem + ".fits",
                        thumb=b8(th), tw=int(b.shape[1]), th=int(b.shape[0]), zoom=b8(zm),
                        zw=int(z.shape[1]), zh=int(z.shape[0]), zoom_rows=list(zoom_rows),
                        zoom_cols=list(zoom_cols), stats=dict(lo=r(lo, 2), hi=r(hi, 2)),
                        imagetyp=str(h.get("IMAGETYP", h.get("OBSTYPE", ""))).strip(),
                        airmass=r(h.get("AIRMASS", np.nan), 3))
    save_part("frames", out)


# ---------------------------------------------------------------- 2. cosmic rays
def sec_cosmic():
    from fibra.core import cosrem as ccr
    from scipy import ndimage
    cfg = config("science")
    p = cfg.cosrem
    spec = get_spectrograph(cfg.instrument)
    img = detproc(SCI)
    rows, cols, m = (1960, 2120), (950, 1250), 120
    r0, r1 = rows[0] - m, rows[1] + m
    c0, c1 = cols[0] - m, cols[1] + m
    sub = Image2D(data=img.data[r0:r1, c0:c1], var=None if img.var is None else img.var[r0:r1, c0:c1],
                  mask=None if img.mask is None else img.mask[r0:r1, c0:c1], header=img.header)
    gain = 1.0 if cfg.detproc.apply_gain else float(spec.gain)
    grid = dict(sigclip=[3.0, 4.0, 5.0, 6.0, 8.0], contrast=[1.5, 3.0, 5.0], grow=[0, 2, 5])
    masks, counts, hits = {}, {}, {}
    sl = (slice(m, m + rows[1] - rows[0]), slice(m, m + cols[1] - cols[0]))
    for s in grid["sigclip"]:
        for c in grid["contrast"]:
            for g in grid["grow"]:
                cl = quiet(ccr.clean_lacosmic, sub, gain=gain, read_noise=float(spec.read_noise),
                           sigclip=s, fiber_width=int(p.fiber_width), contrast=c, grow=g)
                mk = np.asarray(cl.mask, bool)[sl]
                if sub.mask is not None:
                    mk &= ~np.asarray(sub.mask, bool)[sl]
                key = f"{s:g}_{c:g}_{g}"
                masks[key] = bbits(mk)
                counts[key] = int(mk.sum())
                hits[key] = int(ndimage.label(mk)[1])          # side-connected groups
    cut = img.data[rows[0]:rows[1], cols[0]:cols[1]]
    im8, _ = stretch(cut, p=(1, 99.0))
    # the pipeline's own mask in the cutout
    crp = product("science", SCI, "_cr")
    pipe = None
    if os.path.exists(crp):
        cr = Image2D.read(crp)
        pm = np.asarray(cr.mask, bool)[rows[0]:rows[1], cols[0]:cols[1]]
        if img.mask is not None:
            pm &= ~np.asarray(img.mask, bool)[rows[0]:rows[1], cols[0]:cols[1]]
        pipe = int(pm.sum())
    default = dict(sigclip=float(p.sigclip), contrast=float(p.contrast), grow=int(p.grow))
    save_part("cosmic", dict(img=b8(im8), w=cut.shape[1], h=cut.shape[0], rows=list(rows),
                             cols=list(cols), grid=grid, masks=masks, counts=counts, hits=hits,
                             fiber_width=int(p.fiber_width), default=default, pipeline_count=pipe))


def cosmic_full_counts():
    """Flagged pixels on the whole galaxy frame for sigclip 3, 5 and 8 (exercise 2)."""
    from fibra.core import cosrem as ccr
    cfg = config("science")
    p = cfg.cosrem
    spec = get_spectrograph(cfg.instrument)
    img = detproc(SCI)
    gain = 1.0 if cfg.detproc.apply_gain else float(spec.gain)
    base = np.zeros(img.data.shape, bool) if img.mask is None else np.asarray(img.mask, bool)
    out = {}
    for s in (3.0, 5.0, 8.0):
        cl = quiet(ccr.clean_lacosmic, img, gain=gain, read_noise=float(spec.read_noise), sigclip=s,
                   fiber_width=int(p.fiber_width), contrast=float(p.contrast), grow=int(p.grow))
        out[f"{s:g}"] = int((np.asarray(cl.mask, bool) & ~base).sum())
    return out


# ---------------------------------------------------------------- 3. tracing
def sec_trace():
    from fibra.core import extract as cext
    cfg = config("science")
    pe = cfg.extract
    flat = detproc(FLAT).data
    ny, nx = flat.shape
    ref = int(pe.ref_column) if pe.ref_column else nx // 2
    prof = {}
    for ns in (1, 5, 11, 41):
        h = ns // 2
        prof[str(ns)] = bf(np.nansum(flat[:, ref - h:ref + h + 1], axis=1))
    co = trace_coeffs("science")
    cen = [r(np.polyval(c, ref), 2) for c in co]
    # peak counts for exercise 3
    p5 = np.nansum(flat[:, ref - 2:ref + 3], axis=1)
    lo, hi = cext._resolve_y_range(pe.y_low, pe.y_high, ny)
    counts = {}
    for prom in (30.0, 300.0, 3000.0):           # what the extraction window shows (count not pinned)
        pk = cext.detect_column_peaks(p5, target=0, y_low=pe.y_low, y_high=pe.y_high,
                                      prominence=prom, distance=float(pe.peak_distance))
        counts[f"{prom:g}"] = int(pk.size)
    save_part("trace", dict(ref_col=ref, ny=ny, profiles=prof, nsum_default=int(pe.nsum),
                            prominence_default=float(pe.peak_prominence),
                            distance_default=float(pe.peak_distance),
                            target=int(pe.n_fibers_target), centres=cen, y_low=lo, y_high=hi,
                            peak_counts=counts, nfib=len(co)))


# ---------------------------------------------------------------- 4. apertures
def sec_aper():
    from fibra.core import contamination as cct
    cfg = config("science")
    pe = cfg.extract
    flat = detproc(FLAT).data
    co = trace_coeffs("science")
    m = quiet(cct.measure, flat, co, ncuts=15, half=20, nneigh=3,
              plate=float(get_spectrograph(cfg.instrument).plate_scale))
    nf, nc = len(co), len(m.cols)
    ref = flat.shape[1] // 2
    k = int(np.argmin(np.abs(np.asarray(m.cols) - ref)))
    r0 = 1700
    prof = np.nanmedian(flat[r0:r0 + 460, int(m.cols[k]) - 20:int(m.cols[k]) + 21], axis=1)
    slit = m.fiber_slit()
    cont, encl = cct.fractions(m, float(pe.lower), float(pe.upper))
    save_part("aper", dict(cols=rl(m.cols, 1), amp=rl(m.amp, 2), mu=rl(m.mu, 3), sigma=rl(m.sigma, 4),
                           const=rl(m.const, 2), f_core=rl(m.f_core, 4), slit=rl(slit, 3), nfib=nf,
                           ncut=nc, nneigh=3, lower=float(pe.lower), upper=float(pe.upper),
                           pitch=rl(m.pitch, 3), cut=dict(k=k, col=int(m.cols[k]), r0=r0,
                                                          prof=rl(prof, 2)),
                           median_contam=r(np.nanmedian(cont), 5), median_encl=r(np.nanmedian(encl), 5),
                           contam_map=rl(np.asarray(cont, float).ravel(), 5)))



# ---------------------------------------------------------------- shared later-stage helpers
def ctx_for(target="science", **over):
    """A pipeline context with the practice configuration (``over``: 'section.key' values)."""
    from fibra import pipeline as pl
    cfg = config(target)
    for k, v in over.items():
        sec, key = k.split(".", 1)
        setattr(getattr(cfg, sec), key, v)
    spec = get_spectrograph(cfg.instrument)
    with at_practice():
        fm = spec.load_fibermap(cfg.paths.fibermap or None)
    ctx = pl.Ctx(cfg, spec, fm, os.path.join(PRACTICE, "out", target))
    stem = SCI if target == "science" else STD
    ctx.name = stem
    return ctx


def prod(target, suffix, stem=None):
    p = product(target, stem or (SCI if target == "science" else STD), suffix)
    if not os.path.exists(p):
        raise SystemExit(f"missing {p}: run the practice reduction first")
    return p


def light_model(target="science"):
    """The profile model the trace-flexure stage built (read from its cache)."""
    key = ("glm", target)
    if key not in _CACHE:
        from fibra import pipeline as pl
        ctx = ctx_for(target)
        with at_practice():
            co = trace_coeffs(target)
            joint = pl._joint_gl_on(ctx.cfg.extract)
            _CACHE[key] = quiet(pl.joint_model_for, ctx, flat_coeffs=co, verbose=False, light=not joint)
    return _CACHE[key]


def ha_flux(rss, w0=6905.0, w1=6923.0, sides=((6869.0, 6889.0), (6955.0, 6975.0))):
    """H-alpha per fiber: the window sum minus the median of the side bands, times the step."""
    w = rss.wave_axis()
    f = np.asarray(rss.flux, float)
    if rss.mask is not None:
        f = np.where(rss.mask, np.nan, f)
    win = (w > w0) & (w < w1)
    side = np.zeros_like(win)
    for a, b in sides:
        side |= (w > a) & (w < b)
    cont = np.nanmedian(f[:, side], axis=1)
    dw = float(np.median(np.diff(w)))
    return (np.nansum(f[:, win], axis=1) - cont * win.sum()) * dw, cont


# ---------------------------------------------------------------- 5. flat
def sec_flat():
    cfg = config("science")
    p = cfg.flatnorm
    fr = RSS.read(os.path.join(PRACTICE, "out", "science", "flat_rss.fits"))
    fibers = [11, 61, 122, 123, 184, 244]
    rows = [bf(np.asarray(fr.flux[f - 1], float)) for f in fibers]
    save_part("flat", dict(fibers=fibers, rows=rows, ncol=int(fr.flux.shape[1]), method=str(p.method),
                           order=int(p.order), sigma=float(p.sigma), iters=int(p.iters),
                           edge_cut=int(p.edge_cut)))


# ---------------------------------------------------------------- 6. wavelength
def _rms_median(target, order):
    from fibra.core import wavecal as cwc
    cfg = config(target)
    p = cfg.wavecal
    arc = RSS.read(os.path.join(PRACTICE, "out", target, "arc_rss.fits"))
    buf = io.StringIO()
    with at_practice(), contextlib.redirect_stdout(buf):
        cwc.calibrate(arc, arc, linelist=p.linelist, kind=p.kind, order=order, cdelt=p.cdelt,
                      cdsearch=p.cdsearch, min_snr=p.min_snr, fwhm=p.fwhm,
                      reidentify_mode=p.reidentify_mode, reidentify_window=p.reidentify_window,
                      reidentify_max_shift=p.reidentify_max_shift, reidentify_nlost=p.reidentify_nlost,
                      reidentify_trace=p.reidentify_trace, wmin=p.wmin, wmax=p.wmax,
                      identify_method=p.identify_method, cddir=int(getattr(p, "cddir", 0)),
                      ref_ap=(int(p.ref_ap) if p.ref_ap is not None and int(p.ref_ap) >= 0 else None))
    import re
    m = re.findall(r"RMS median ([0-9.]+) A", buf.getvalue())
    return float(m[-1])


def sec_wave():
    from fibra.core import wavecal as cwc
    cfg = config("science")
    p = cfg.wavecal
    arc = RSS.read(os.path.join(PRACTICE, "out", "science", "arc_rss.fits"))
    nfib, npix = arc.flux.shape
    ref = int(p.ref_ap) if p.ref_ap is not None and int(p.ref_ap) >= 0 else nfib // 2
    with at_practice():
        waves = cwc.read_linelist(p.linelist)
        sol, (mp, mw) = quiet(cwc.rascal_identify, arc.flux[ref], waves, cdelt=p.cdelt, cdsearch=p.cdsearch,
                              wmin=(p.wmin or None), wmax=(p.wmax or None), kind=p.kind, degree=p.order,
                              min_snr=p.min_snr, verbose=False)
    o = np.argsort(mp)
    w0, w1 = float(sol(0)), float(sol(npix - 1))
    atlas = [r(v, 2) for v in np.sort(waves) if w0 - 20 <= v <= w1 + 20]
    rms = {str(k): _rms_median("science", k) for k in (1, 2, 3, 5)}
    out = dict(ref_ap=ref, spec=bf(arc.flux[ref]), npix=int(npix), pix=rl(np.asarray(mp)[o], 3),
               wav=rl(np.asarray(mw)[o], 2), atlas=atlas, order=int(p.order), kind=str(p.kind),
               ref_rms=r(sol.rms, 4), rms_by_order=rms, rms_xe=_rms_median("science", int(p.order)),
               rms_ar=_rms_median("standard", int(config("standard").wavecal.order)))
    save_part("wave", out)


# ---------------------------------------------------------------- trace flexure
TF_CARDS = ("TRREGN", "TRREGOFF", "TRREGERR", "TRREGXT", "TRREGAPP", "TRREGHOW", "TRREGA0", "TRREGROT",
            "TRREGRER", "TRREGRX0", "TRREGRSG", "TRREGRAP", "TRREGRXT", "TRREGDXS", "TRWIDMED", "TRWIDTOL",
            "TRWIDNFL", "TRWIDFL")


def sec_traceflex():
    from fibra.core import tracereg as tr
    out = {}
    for target, stem in (("science", SCI), ("standard", STD)):
        h = fits.getheader(prod(target, "_tflex"), 0)
        d = {k.lower(): h.get(k) for k in TF_CARDS}
        out[target] = {k: (v if not isinstance(v, float) else float("%.5g" % v)) for k, v in d.items()}
    # per-line offsets and the expected change against the offset, from the flat model
    cfg = config("science")
    pe = cfg.extract
    glm = light_model("science")
    co = trace_coeffs("science")
    img = Image2D.read(prod("science", "_cr"))
    flat = detproc(FLAT)
    m = quiet(tr.measure, img, co, glm, nlines=int(cfg.traceflex.nlines), flat_image=flat)
    out["lines"] = dict(columns=[int(c) for c in m["columns"]], offsets=rl(m["per_column"], 4),
                        offset=r(m["offset"], 4), err=r(m["offset_err"], 4), x0=int(m["x0"]),
                        offset0=r(m["offset0"], 4), rotation=float("%.5e" % m["rotation"]),
                        rotation_err=float("%.5e" % m["rotation_err"]),
                        significant=bool(m["rotation_significant"]),
                        used=[bool(v) for v in m["line_used"]])
    old = os.path.join(PARTS, "traceflex.json")         # the curves come from the flat model alone
    if os.path.exists(old) and "curves" in json.load(open(old)) and os.environ.get("FIBRA_TF_CURVES") != "redo":
        prev = json.load(open(old))
        out.update(curves=prev["curves"], method=str(pe.method), threshold=float(cfg.traceflex.threshold),
                   width_tolerance=float(cfg.traceflex.width_tolerance), width_ratio=rl(m["width_ratio"], 4))
        save_part("traceflex", out)
        return
    wr = np.asarray(m["width_ratio"], float)
    out["width_ratio"] = rl(wr, 4)
    grid = np.round(np.arange(-2.5, 2.5001, 0.1), 3)
    curves = {}
    for meth in ("boxcar", "optimal", "joint"):
        nb, own, eff = [], [], []
        for off in grid:
            xt = tr.expected_crosstalk(glm, co, method=meth, offset=float(off),
                                       lower=float(pe.lower), upper=float(pe.upper))
            k1 = np.abs(xt["k"]) == 1
            nb.append(float(np.max(np.abs(xt["leak"][k1] - xt["leak0"][k1]))))
            own.append(float(xt["own"]))
            eff.append(tr.effect(xt))
        curves[meth] = dict(nb=rl(nb, 6), own=rl(own, 6), effect=rl(eff, 6))
    out["curves"] = dict(offsets=rl(grid, 3), **curves)
    out["method"] = str(pe.method)
    out["threshold"] = float(cfg.traceflex.threshold)
    out["width_tolerance"] = float(cfg.traceflex.width_tolerance)
    save_part("traceflex", out)


# ---------------------------------------------------------------- profile model
def sec_profile():
    from fibra.core import glcomb as gc
    cfg = config("science")
    pe = cfg.extract
    glm = light_model("science")
    cuts = glm.cuts
    flat = detproc(FLAT).data
    co = trace_coeffs("science")
    cols = np.asarray(cuts["columns"], int)
    xm = int(cols[cols.size // 2])
    half = 10
    prof = np.nanmedian(flat[:, xm - half:xm + half + 1], axis=1)
    order = np.argsort([np.polyval(c, xm) for c in co])
    cen = np.array([np.polyval(co[i], xm) for i in order])
    pitch = float(np.median(np.diff(cen)))
    s0 = gc._fwhm_sigma(prof, cen)
    fits_ = {}
    for core in ("gaussian", "disc"):
        st = gc.fit_cut_slit(prof, cen, pitch=pitch, segment=int(glm.segment), rounds=int(getattr(pe, "joint_rounds", 3)),
                             halo=bool(getattr(pe, "joint_halo", True)), sigma0=s0, core=core)
        fits_[core] = st
    # window: 9 fibers at the slit centre
    k = cen.size // 2
    y0, y1 = int(cen[k - 4] - pitch), int(cen[k + 4] + pitch)
    rows = np.arange(y0, y1 + 1)
    pk = float(np.nanmax(prof))
    def summ(st):
        return dict(model=rl(st["model"][y0:y1 + 1], 2), rms=r(st["rms"], 5),
                    sigma=r(np.nanmedian(st["sigma"]), 3), fl=r(np.median(st["fl"]), 4),
                    gamma=r(np.median(st["gamma"]), 2), fm=r(st["fm"], 5), gm=r(st["gm"], 1),
                    rd=(r(np.median(st["rd"]), 3) if st.get("rd") is not None else None))
    percut = []
    H = np.asarray(cuts.get("halo"), float)
    for ic, x in enumerate(cols):
        rd = cuts.get("slit_rd")
        percut.append(dict(x=int(x), fl=r(np.nanmedian(cuts["slit_fl"][ic]), 4),
                           gamma=r(np.nanmedian(cuts["slit_gamma"][ic]), 2),
                           sigma=r(np.nanmedian(cuts["sigma"][ic]), 3),
                           rd=None if rd is None else r(np.nanmedian(rd[ic]), 3),
                           fm=r(H[ic, 0], 5), gm=r(H[ic, 1], 1), rms=r(H[ic, 3], 5)))
    save_part("profile", dict(col=xm, rows=[int(rows[0]), int(rows[-1])], prof=rl(prof[y0:y1 + 1], 2), peak=r(pk, 2),
                              centres=rl(cen[k - 4:k + 5], 3), pitch=r(pitch, 3),
                              disc=summ(fits_["disc"]), gaussian=summ(fits_["gaussian"]),
                              core=str(glm.core), percut=percut,
                              core_auto=[str(v) if isinstance(v, (str, np.str_)) else r(float(v), 5)
                                         for v in np.atleast_1d(np.asarray(cuts.get("core_auto", []), object))]))


# ---------------------------------------------------------------- 7. wavelength flexure
def sec_flex():
    h = fits.getheader(prod("science", "_flex"), 0)
    save_part("flex", dict(FLEXSHFT=r(h.get("FLEXSHFT", np.nan), 4), FLEXNLIN=int(h.get("FLEXNLIN", 0))))


# ---------------------------------------------------------------- 8. sky
def sec_sky():
    import re
    from scipy.ndimage import median_filter
    from fibra.core import skysub as csky
    cfg = config("science")
    p = cfg.skysub
    spec = get_spectrograph(cfg.instrument)
    rss = RSS.read(prod("science", "_flex"))
    fm = rss.fibermap
    w = rss.wave_axis()
    sky = np.asarray(fm.is_sky, bool)
    sig = np.sqrt(np.clip(rss.var, 1e-30, None))
    skymed = np.nanmedian(rss.flux[sky], 0)
    dev = skymed - median_filter(skymed, 51)
    mad = 1.4826 * np.nanmedian(np.abs(dev - np.nanmedian(dev)))
    away = (w < 6890) | (w > 6950)
    line = (dev > 5 * mad) & away
    cont = (np.abs(dev) < mad) & away
    win = (w >= 6850) & (w <= 6990)
    xs, ys = np.asarray(fm.sky_x, float), np.asarray(fm.sky_y, float)
    obj = ~sky
    base = dict(zoning=p.zoning, num_zones=p.num_zones, continuum_order=p.continuum_order,
                continuum_type=p.continuum_type, continuum_sigma=p.continuum_sigma,
                skyline_order=p.skyline_order, skyline_use_all=p.skyline_use_all,
                master_iterations=p.master_iterations, master_sigma=p.master_sigma,
                min_sky_per_zone=p.min_sky_per_zone, split_nt_sign=p.split_nt_sign,
                subtract_model=p.subtract_model, line_high_sigma=p.line_high_sigma,
                line_low_sigma=p.line_low_sigma, line_clip_iter=p.line_clip_iter,
                ivar_weight=p.ivar_weight, continuum_iters=p.continuum_iters,
                subtract_sky_continuum=p.subtract_sky_continuum, line_threshold=p.line_threshold,
                line_grow=p.line_grow, nt_per_arcsec=(p.nt_per_arcsec or None),
                use_sky_fibers=p.use_sky_fibers, n_sky_groups=p.n_sky_groups,
                wave_mask=csky.parse_wave_mask(p.mask))
    # the far object fibers: the 30 % farthest from the H-alpha peak of the delivered sky subtraction
    deliv = quiet(csky.subtract_sky, rss, fibermap=fm, spectrograph=spec, **base)
    ha, _ = ha_flux(deliv)
    ha[sky] = -np.inf
    kp = int(np.argmax(ha))
    d = np.hypot(xs - xs[kp], ys - ys[kp])
    far = obj & (d >= np.percentile(d[obj], 70))
    left, right = far & (xs < 0), far & (xs > 0)

    def enc(z):
        return b8(np.clip(127.5 + 127.5 * np.clip(z / 5.0, -1, 1), 0, 255))

    settings = {}
    for nz in (1, 2, 4, 8):
        for so in (0, 1, 2):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                o = csky.subtract_sky(rss, fibermap=fm, spectrograph=spec,
                                      **{**base, "num_zones": nz, "skyline_order": so})
            aud = [(float(a), float(b)) for a, b in
                   re.findall(r"continuum residual ([0-9.]+)x photon, sky-line residual ([0-9.]+)x", buf.getvalue())]
            fo = o.flux[obj]
            loc = median_filter(np.nan_to_num(fo), size=(1, 41))
            zl = (fo - loc) / sig[obj]
            zc = o.flux / sig
            cmed = np.nanmedian(zc[:, cont], axis=1)
            settings[f"{nz}_{so}"] = dict(
                zones=len(aud), sky_cont=r(np.mean([a for a, b in aud]), 3), sky_line=r(np.mean([b for a, b in aud]), 3),
                obj_line=r(np.nanmedian(np.sqrt(np.nanmean(zl[:, line] ** 2, 1))), 3),
                obj_cont=r(np.nanmedian(np.sqrt(np.nanmean(zl[:, cont] ** 2, 1))), 3),
                obj_offset=r(np.nanmedian(cmed[far]), 3), off_left=r(np.nanmedian(cmed[left]), 3),
                off_right=r(np.nanmedian(cmed[right]), 3), audit=[[r(a, 2), r(b, 2)] for a, b in aud],
                img=enc(zc[:, win]))
    bw = rss.flux[:, win]
    med = np.nanmedian(bw)
    sc = np.nanpercentile(np.abs(bw - med), 99)
    before = b8(np.clip(127.5 + 127.5 * np.clip((bw - med) / sc, -1, 1), 0, 255))
    out = dict(wave=rl(w[win], 2), settings=settings, is_sky=[int(v) for v in sky], w0=6850.0, w1=6990.0,
               default=dict(num_zones=int(p.num_zones), skyline_order=int(p.skyline_order)), before=before,
               nfib=int(rss.flux.shape[0]), ncol=int(win.sum()), n_linecols=int(line.sum()),
               n_contcols=int(cont.sum()), n_skyL=int((sky & (xs < 0)).sum()), n_skyR=int((sky & (xs > 0)).sum()),
               ha_peak_fiber=kp + 1)
    save_part("sky", out)
    os.makedirs(os.path.join(DATA, "skyruns"), exist_ok=True)
    json.dump(out, open(os.path.join(DATA, "skyruns", "skyruns.json"), "w"), separators=(",", ":"))


# ---------------------------------------------------------------- 9. sensitivity
def _std_spectrum():
    from fibra.cli import _read_std
    return Spectrum(**_read_std(prod("standard", "_std1d")))


def sec_sens():
    from fibra.core import fluxcal as cfl
    cfg = config("science")
    P = cfg.fluxcal
    sp = _std_spectrum()
    with at_practice():
        sw, ls, wave, info = quiet(cfl.raw_sens_points, sp, catalog=P.catalog, extinction=P.extinction,
                                   telescope_diameter_m=P.telescope_diameter_m, band_width=P.band_width,
                                   catalog_scale=P.catalog_scale, catalog_units=P.catalog_units,
                                   sample_step=P.sample_step, sample_exclude=P.sample_exclude)
    rej = {}
    for order in (2, 6, 12):
        env, rj = cfl.sensfunc_fit(sw, ls, function=P.function, order=order, low_reject=P.low_reject,
                                   high_reject=P.high_reject, niter=P.niter)
        rej[str(order)] = int(rj.sum())
    save_part("sens", dict(w=rl(sw, 2), y=rl(ls, 5), function=str(P.function), order=int(P.order),
                           low=float(P.low_reject), high=float(P.high_reject), niter=int(P.niter),
                           airmass=r(info.get("airmass"), 3), exptime=r(info.get("exptime"), 1), nrej=rej))


# ---------------------------------------------------------------- 10. telluric
def sec_tell():
    from fibra.core import skysub as csky
    from fibra.core import telluric as ctel
    cfg = config("science")
    T = cfg.telluric
    sp = _std_spectrum()
    card = str(sp.header.get("SKYLINES", "") or "")
    rng = csky.parse_wave_mask(card) if card.strip() else []
    bands = [tuple(b) for b in T.bands] if getattr(T, "bands", None) else list(ctel.DEFAULT_BANDS)
    h = fits.getheader(prod("science", "_tell"), 0)
    tw, tt = ctel.build_telluric_from_standard(sp, bands=bands, fit_order=T.fit_order, floor=T.floor,
                                               sky_ranges=rng if T.sky_bridge else None)
    ts, _ = ctel.scale_transmission(tw, tt, x_sci=h.get("TELXSCI"), x_std=h.get("TELXREF"), bands=bands,
                                    beta_o2=T.beta_o2, beta_h2o=T.beta_h2o, floor=T.floor)

    def med(lo, hi, t=None):
        s = (tw >= lo) & (tw <= hi)
        return r(np.median((tt if t is None else t)[s]), 3)
    save_part("tell", dict(w=rl(sp.wavelength, 3), f=rl(sp.flux, 4), bands=[list(map(float, b)) for b in bands],
                           species=ctel.band_species(bands), fit_order=int(T.fit_order), floor=float(T.floor),
                           sky=[[r(a, 1), r(b, 1)] for a, b in rng], sky_bridge=bool(T.sky_bridge),
                           airmass_scaling=bool(T.airmass_scaling), beta_o2=float(T.beta_o2),
                           beta_h2o=float(T.beta_h2o), x_sci=r(h.get("TELXSCI", np.nan), 4),
                           x_std=r(h.get("TELXREF", np.nan), 4), ex_o2=r(h.get("TELEXO2", np.nan), 4),
                           ex_h2o=r(h.get("TELEXH2O", np.nan), 4), wscale=r(h.get("TELWSCL", np.nan), 4),
                           b_med=med(6860, 6960), w_med=med(7160, 7340), b_med_sci=med(6860, 6960, ts),
                           w_med_sci=med(7160, 7340, ts)))


# ---------------------------------------------------------------- 11. cube
def _cube_peak(tel, cfg, spec, sigma, rlim):
    from fibra import pipeline as pl
    from fibra.core import cube as ccube
    w = tel.wave_axis()
    s = (w > 6860) & (w < 6985)
    sub = RSS(flux=tel.flux[:, s], var=None if tel.var is None else tel.var[:, s],
              mask=None if tel.mask is None else tel.mask[:, s], wavelength=w[s],
              fibermap=tel.fibermap, header=tel.header.copy())
    kw = pl.cube_kwargs(cfg)
    kw.update(gaussian_sigma_arcsec=sigma, rlim_arcsec=rlim, show_progress=False, covariance=False)
    cb = quiet(ccube.rss_to_cube, sub, tel.fibermap, plate_scale=spec.plate_scale, **kw)
    c, wv = np.asarray(cb.flux, float), cb.wave_axis() if hasattr(cb, "wave_axis") else np.asarray(cb.wavelength)
    win = (wv > 6905) & (wv < 6923)
    side = ((wv > 6869) & (wv < 6889)) | ((wv > 6955) & (wv < 6975))
    ha = (np.nansum(c[win], 0) - np.nanmedian(c[side], 0) * win.sum()) * np.median(np.diff(wv))
    return float(np.round(np.nanmax(ha) / 1e-17, 1))


def sec_cube():
    from fibra.core import cube as ccube
    cfg = config("science")
    pc = cfg.cube
    spec = get_spectrograph(cfg.instrument)
    tel = RSS.read(prod("science", "_tell"))
    xs, ys = ccube.rss_aligned_xy(tel.fibermap, tel.flux.shape[0])
    skym = ccube.aligned_sky_mask(tel.fibermap, tel.flux.shape[0])
    ha, cont = ha_flux(tel)
    o = ~skym
    peaks = {f"{s:g}": _cube_peak(tel, cfg, spec, s, 3 * s) for s in (0.5, 0.7, 1.2)}
    peaks["delivered"] = _cube_peak(tel, cfg, spec, float(pc.gaussian_sigma_arcsec), float(pc.rlim_arcsec))
    save_part("cube", dict(x=rl(xs[o], 3), y=rl(ys[o], 3), ha=rl(ha[o] / 1e-17, 3), cont=rl(cont[o] / 1e-17, 4),
                           lam=6913.9, core=float(pc.core_diameter_arcsec), sigma=float(pc.gaussian_sigma_arcsec),
                           rlim=float(pc.rlim_arcsec), pix=float(pc.out_arcsec_per_pixel),
                           unit="1e-17 erg/s/cm2", peaks=peaks,
                           n_neg_right=int(np.sum((ha[o] < 0) & (xs[o] > 0)))))


# ---------------------------------------------------------------- exercises that need runs of fibra
def sec_exercises():
    import re
    import subprocess
    import tempfile
    out = {"cosmic_full": cosmic_full_counts()}
    tmp = tempfile.mkdtemp(prefix="fibra_contam_")
    res = {}
    for args in (["--width", "6.6"], ["--contamination", "5"]):
        with at_practice():
            run = subprocess.run([sys.executable, "-m", "fibra.cli", "contam", "practice.yaml", "--out", tmp] + args,
                                 capture_output=True, text=True, env={**os.environ, "PYTHONPATH": FIBRA_SRC,
                                                                      "MPLBACKEND": "Agg"})
        m = re.search(r"S1:\s+w=\s*([0-9.]+) \(\s*([0-9.]+)%\)", run.stdout)
        if not m:
            raise SystemExit("contam: no S1 line\n" + run.stdout[-2000:] + run.stderr[-2000:])
        res[args[0]] = (float(m.group(1)), float(m.group(2)))
    out["e6_contam"] = res["--width"][1]
    out["e6_width"] = res["--contamination"][0]
    save_part("exercises", out)


# ---------------------------------------------------------------- parameter table
def sec_params():
    cfg = ReductionConfig()
    out = []
    for name in cfg._SECTIONS:
        sec = getattr(cfg, name)
        ps = []
        for f in sec.__dataclass_fields__:
            v = getattr(sec, f)
            if isinstance(v, tuple):
                v = list(v)
            ps.append(dict(key=f, default=v, desc=cfg._DESC.get(f"{name}.{f}", "")))
        out.append(dict(section=name, doc=cfg._SECTION_DOC.get(name, name), params=ps))
    json.dump(out, open(os.path.join(DATA, "params.json"), "w"), indent=1, default=str)
    save_part("params", out)


# ---------------------------------------------------------------- run time of the practice reduction
def sec_timing():
    """Wall time of a science run from scratch (light profile model included) and of a run with
    the profile model already built (detector processing onwards), in a scratch copy."""
    import shutil
    import subprocess
    import tempfile
    import time
    tmp = tempfile.mkdtemp(prefix="fibra_time_")
    for d in ("raw", "support"):
        shutil.copytree(os.path.join(PRACTICE, d), os.path.join(tmp, d))
    shutil.copy(os.path.join(PRACTICE, "practice.yaml"), tmp)
    shutil.copytree(os.path.join(PRACTICE, "out", "standard"), os.path.join(tmp, "out", "standard"))
    env = {**os.environ, "PYTHONPATH": FIBRA_SRC, "MPLBACKEND": "Agg"}
    def run():
        t0 = time.time()
        subprocess.run([sys.executable, "-m", "fibra.cli", "run", "practice.yaml", "--target", "science"],
                       cwd=tmp, env=env, capture_output=True, text=True, check=True)
        return time.time() - t0
    first = run()
    keep = {f for f in os.listdir(os.path.join(tmp, "out", "science")) if f.startswith("joint_glprofile")}
    for f in os.listdir(os.path.join(tmp, "out", "science")):
        if f not in keep:
            os.remove(os.path.join(tmp, "out", "science", f))
    second = run()
    shutil.rmtree(tmp, ignore_errors=True)
    save_part("timing", dict(first_s=round(first, 1), cached_model_s=round(second, 1), ncpu=os.cpu_count()))


# ---------------------------------------------------------------- answers and the explorer data
def _part(name):
    path = os.path.join(PARTS, name + ".json")
    if not os.path.exists(path):
        raise SystemExit(f"section {name!r} not built yet (data/parts/{name}.json)")
    return json.load(open(path))


def _wave_of(pix):
    """Wavelength of a column on the reference fiber, from the identified lines (Legendre, wavecal order)."""
    from fibra.core.wavecal import DispSolution as Solution
    W = _part("wave")
    sol = Solution.fit(np.array(W["pix"]), np.array(W["wav"]), kind=W["kind"], order=W["order"], npix=W["npix"])
    return float(sol(np.atleast_1d(float(pix)))[0])


def sec_answers():
    A = {}
    fr, cr, trc, ap = _part("frames"), _part("cosmic"), _part("trace"), _part("aper")
    A["practice_mb"] = round(sum(os.path.getsize(os.path.join(dp, f)) for d in ("raw", "support")
                                 for dp, _, fs in os.walk(os.path.join(PRACTICE, d)) for f in fs) / 2 ** 20)
    A["arc_lamp"] = fr["arc"]["lamp"]
    A["sci_exptime"] = fr["science"]["exptime"]
    zc = fr["flat"]["zoom_cols"]
    A["zoom_w0"], A["zoom_w1"] = _wave_of(zc[0]), _wave_of(zc[1])
    A["cr_w0"], A["cr_w1"] = _wave_of(cr["cols"][0]), _wave_of(cr["cols"][1])
    c, h = cr["counts"], cr["hits"]
    A.update(cr_c15=c["5_1.5_0"], cr_c3=c["5_3_0"], cr_c5=c["5_5_0"], cr_g2=c["5_3_2"], cr_g5=c["5_3_5"],
             cr_groups=h["5_3_0"], cr_pipe=cr["pipeline_count"])
    same = {h[f"{s:g}_3_0"] for s in cr["grid"]["sigclip"]}
    assert len(same) == 1, f"cosmic: groups differ between sigclip values {same}"
    assert cr["pipeline_count"] == c["5_3_5"], "cosmic: the explorer does not reproduce the pipeline mask"
    ex = _part("exercises")
    A.update(ncr_3=ex["cosmic_full"]["3"], ncr_5=ex["cosmic_full"]["5"], ncr_8=ex["cosmic_full"]["8"],
             e6_contam=ex["e6_contam"], e6_width=ex["e6_width"])
    A.update(ref_col=trc["ref_col"], y_low=trc["y_low"], y_high=trc["y_high"],
             peaks_30=trc["peak_counts"]["30"], peaks_300=trc["peak_counts"]["300"],
             peaks_3000=trc["peak_counts"]["3000"])
    cen = np.sort(np.array(trc["centres"], float))
    d = np.diff(cen)
    pitch = float(np.median(d))
    A["pitch"] = pitch
    A["gaps"] = ", ".join(str(int(k) + 1) for k in np.where(d > 1.5 * pitch)[0])
    A["ap_contam_pct"] = 100 * ap["median_contam"]
    A["ap_sigma"] = float(np.nanmedian(np.array(ap["sigma"], float)))
    tf = _part("traceflex")
    s_, t_ = tf["science"], tf["standard"]
    k = tf["curves"]["offsets"].index(min(tf["curves"]["offsets"], key=lambda v: abs(v)))
    A.update(tf_off_sci=s_["trregoff"], tf_err_sci=s_["trregerr"], tf_xt_sci_pct=100 * s_["trregxt"],
             tf_n_sci=s_["trregn"], tf_off_std=t_["trregoff"], tf_err_std=t_["trregerr"], tf_n_std=t_["trregn"],
             tf_xt_std_pct=100 * t_["trregxt"],
             tf_dec_sci="corrected" if s_["trregapp"] else "not corrected",
             tf_dec_std="corrected" if t_["trregapp"] else "not corrected",
             tf_wid_med_pct=100 * abs(s_["trwidmed"] - 1), tf_wid_med=s_["trwidmed"],
             tf_nflag=s_["trwidnfl"], tf_flagged=(s_["trwidfl"] or "none").replace(",", ", "),
             tf_wtol_pct=100 * s_["trwidtol"], tf_thr_pct=100 * tf["threshold"],
             tf_nwid=int(np.sum(np.isfinite(np.array(tf["width_ratio"], float)))))
    for tag, d in (("sci", s_), ("std", t_)):
        A[f"tf_rot_{tag}"] = 1e3 * d["trregrot"]
        A[f"tf_roterr_{tag}"] = 1e3 * d["trregrer"]
        A[f"tf_rotsig_{tag}"] = abs(d["trregrot"]) / d["trregrer"]
        A[f"tf_a0_{tag}"] = d["trrega0"]
        A[f"tf_dxs_{tag}"] = d["trregdxs"]
        A[f"tf_rotxt_{tag}_pct"] = 100 * d["trregrxt"]
        A[f"tf_rotdec_{tag}"] = "significant" if d["trregrsg"] else "not significant"
    # the change at the measured offset, by method, interpolated on the curves
    g = np.array(tf["curves"]["offsets"])
    for m in ("boxcar", "optimal", "joint"):
        for q in ("nb", "own"):
            A[f"tf_{m}_{q}_pct"] = 100 * abs(float(np.interp(s_["trregoff"], g, tf["curves"][m][q])))
    pr = _part("profile")
    A.update(pf_col=pr["col"], pf_rms_disc_pct=100 * pr["disc"]["rms"], pf_rms_gauss_pct=100 * pr["gaussian"]["rms"],
             pf_rd=pr["disc"]["rd"], pf_sig=pr["disc"]["sigma"], pf_fl=pr["disc"]["fl"], pf_gam=pr["disc"]["gamma"],
             pf_core=pr["core"])
    for j, pc in enumerate(pr["percut"]):
        A[f"pf_x{j}"], A[f"pf_fl{j}"], A[f"pf_gam{j}"] = pc["x"], pc["fl"], pc["gamma"]
        A[f"pf_sig{j}"], A[f"pf_rd{j}"], A[f"pf_fm{j}"], A[f"pf_gm{j}"] = pc["sigma"], pc["rd"], pc["fm"], pc["gm"]
    W = _part("wave")
    A.update(wv_ref=W["ref_ap"] + 1, wv_nlines=len(W["pix"]), rms_xe=W["rms_xe"], rms_ar=W["rms_ar"],
             e8_rms1=W["rms_by_order"]["1"], e8_rms2=W["rms_by_order"]["2"], e8_rms5=W["rms_by_order"]["5"])
    fx = _part("flex")
    A.update(flx_shift=fx["FLEXSHFT"], flx_n=fx["FLEXNLIN"])
    sk = _part("sky")["settings"]
    for nz in (1, 2, 4, 8):
        so = sk[f"{nz}_1"]
        A.update({f"sky_{nz}_cont": so["sky_cont"], f"sky_{nz}_line": so["sky_line"], f"sky_{nz}_offl": so["off_left"],
                  f"sky_{nz}_offr": so["off_right"], f"sky_{nz}_obj": so["obj_line"]})
        for o in (0, 1, 2):
            A[f"sky_{nz}_o{o}_obj"] = sk[f"{nz}_{o}"]["obj_line"]
            A[f"sky_{nz}_o{o}_line"] = sk[f"{nz}_{o}"]["sky_line"]
    se = _part("sens")
    A["sens_rej6"] = se["nrej"]["6"]
    tl = _part("tell")
    A.update(x_sci=tl["x_sci"], x_std=tl["x_std"], ex_o2=tl["ex_o2"], ex_h2o=tl["ex_h2o"], beta_o2=tl["beta_o2"],
             beta_h2o=tl["beta_h2o"], tl_b_med=tl["b_med"], tl_w_med=tl["w_med"], tl_b_med_sci=tl["b_med_sci"],
             tl_w_med_sci=tl["w_med_sci"])
    cu = _part("cube")
    A.update(cube_05=cu["peaks"]["0.5"], cube_07=cu["peaks"]["0.7"], cube_12=cu["peaks"]["1.2"],
             cube_nneg_right=cu["n_neg_right"])
    tm = _part("timing")
    A.update(model_min=(tm["first_s"] - tm["cached_model_s"]) / 60.0, rerun_min=tm["cached_model_s"] / 60.0,
             first_min=tm["first_s"] / 60.0, ncpu=tm["ncpu"])
    A = {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in A.items()}
    json.dump(A, open(os.path.join(DATA, "answers.json"), "w"), indent=1, sort_keys=True)
    # the explorer data of the page
    names = ("frames", "cosmic", "trace", "traceflex", "profile", "aper", "flat", "wave", "flex", "sky", "sens",
             "tell", "cube")
    md = dict(explorer={n: _part(n) for n in names}, params=_part("params"))
    json.dump(md, open(os.path.join(DATA, "manual_data.json"), "w"), separators=(",", ":"))
    os.makedirs(os.path.join(DATA, "skyruns"), exist_ok=True)
    json.dump(_part("sky"), open(os.path.join(DATA, "skyruns", "skyruns.json"), "w"), separators=(",", ":"))
    # the User Manual reads these
    json.dump(dict(cube={f"{s}": dict(peak=cu["peaks"][s]) for s in ("0.5", "0.7", "1.2")},
                   traceflex=dict(science=s_, standard=t_, curves=tf["curves"], lines=tf["lines"]),
                   profile=dict(col=pr["col"], rms_gauss_pct=100 * pr["gaussian"]["rms"],
                                rms_disc_pct=100 * pr["disc"]["rms"], rd=pr["disc"]["rd"], sigma=pr["disc"]["sigma"],
                                percut=pr["percut"]),
                   telluric=dict(x_sci=tl["x_sci"], x_std=tl["x_std"], ex_o2=tl["ex_o2"], ex_h2o=tl["ex_h2o"],
                                 beta_o2=tl["beta_o2"], beta_h2o=tl["beta_h2o"]),
                   sky={k: {kk: vv for kk, vv in v.items() if kk not in ("img", "audit")} for k, v in sk.items()},
                   timing=tm),
              open(os.path.join(DATA, "expected.json"), "w"), indent=1)
    print(f"[data] answers: {len(A)} values; manual_data.json, expected.json written")

SECTIONS = {"frames": sec_frames, "cosmic": sec_cosmic, "trace": sec_trace, "aper": sec_aper,
            "flat": sec_flat, "wave": sec_wave, "traceflex": sec_traceflex, "profile": sec_profile,
            "flex": sec_flex, "sky": sec_sky, "sens": sec_sens, "tell": sec_tell, "cube": sec_cube,
            "exercises": sec_exercises, "params": sec_params,
            "timing": sec_timing, "answers": sec_answers}


def main(argv):
    names = argv or list(SECTIONS)
    for n in names:
        if n not in SECTIONS:
            raise SystemExit(f"unknown section {n!r}: {' '.join(SECTIONS)}")
        SECTIONS[n]()


if __name__ == "__main__":
    main(sys.argv[1:])
