"""
fibra.pipeline
--------------
Shared stage registry + resumable execution engine (Tier 4, steps 4.1.3-4.1.5).

This is the **single execution path** used by both the CLI and the GUI (gate G1):
every stage is a function of one shared :class:`Ctx`; the engine orders them,
decides per stage whether to *reuse* a cached product or *compute* it, refuses to
start mid-chain on a stale/missing upstream, threads provenance keys into each
product, and collects QA.  The reuse/skip *policy* lives in the pure, FITS-free
:func:`plan_execution` so it is unit-testable on its own (gate G2).
"""

from __future__ import annotations

import os
import glob
import numpy as np
from typing import Callable, Dict, List, Optional

from .provenance import ProductStore, cumulative_keys
from . import qa as _qa

# stage -> (product kind, output suffix, ctx attribute set when loaded)
STAGE_META = {
    "detproc":  ("image",    "_proc",    "img"),
    "cosrem":   ("image",    "_cr",      "img"),
    "traceflex":("image",    "_tflex",   "img"),
    "extract":  ("rss",      "_rss",     "rss"),
    "flatfield":("rss",      "_ff",      "rss"),
    "wavecal":  ("rss",      "_wcal",    "rss"),
    "flexure":  ("rss",      "_flex",    "rss"),
    "skysub":   ("rss",      "_ss",      "rss"),
    "stdcor":   ("spectrum", "_std1d",   None),   # side product, doesn't advance rss
    "fluxcal":  ("rss",      "_fluxcal", "rss"),
    "telluric": ("rss",      "_tell",    "rss"),
    "cube":     ("cube",     "_cube",    "cube"),
}


# ---------------------------------------------------------------------------
# Execution context (shared calibration + per-frame working state)
# ---------------------------------------------------------------------------
class Ctx:
    def __init__(self, cfg, spec, fm, out, *, ext=0, arc_rss=None, std_path=None):
        self.cfg, self.spec, self.fm, self.out = cfg, spec, fm, out
        self.ext = ext
        self.arc_rss = arc_rss
        self.std_path = std_path
        # shared calibration products (persist across frames)
        self.std_spec = None
        self.sens = None
        self.sens_wave = None
        self.ext_curve = None
        self.temporal_clean = {}    # frame name -> temporally CR-cleaned Image2D
        self._master_flat_saved = False   # master_flat.fits written once per run
        self._arc_rss_cache = None   # extracted arc RSS, shared across frames in a run
        self._flat_rss_cache = None  # extracted (un-normalised) flat RSS, shared across frames
        # per-frame working state
        self.name = None
        self.img = None
        self.rss = None
        self.coeffs = None
        self.cube = None
        self.master_flat = None     # normalised flat awaiting illum + science division
        self.skip_reason = None      # set by a stage to explain a None (skip) return

    def load_frame(self, path, name):
        from .containers import Image2D
        self.name = name
        self.img = Image2D.read(path, ext=self.ext)
        self.rss = None
        self.coeffs = None
        self.cube = None
        self.master_flat = None


# ---------------------------------------------------------------------------
# Stage functions (ported faithfully; they RETURN the product, engine persists)
# ---------------------------------------------------------------------------
def _process_detproc(ctx, image):
    """Apply detector pre-processing to an arbitrary image (used per-frame and for
    building the temporal stack), so cosrem always sees consistent input."""
    from .containers import Image2D
    from .core import detproc as cdet
    p = ctx.cfg.detproc
    bias = Image2D.read(p.bias_path) if p.bias_path and os.path.exists(p.bias_path) else None
    dark = Image2D.read(p.dark_path) if p.dark_path and os.path.exists(p.dark_path) else None
    bpm = (Image2D.read(p.bpm_path).data != 0) if p.bpm_path and os.path.exists(p.bpm_path) else None
    return cdet.process_detector(
        image, gain=ctx.spec.gain, read_noise=ctx.spec.read_noise,
        overscan_region=p.overscan_region, overscan_axis=p.overscan_axis,
        trim_region=p.trim_region, bias=bias, dark=dark,
        dark_exptime=(p.dark_exptime or None), bpm=bpm, apply_gain=p.apply_gain,
        orient=getattr(p, "orient", "none"), **_chip_gap_kwargs(ctx))


def _chip_gap_kwargs(ctx):
    """Chip-gap settings for detproc: ``detproc.chip_gaps`` / ``chip_gap_pad``
    when set, otherwise the instrument description."""
    p, spec = ctx.cfg.detproc, ctx.spec
    raw = str(getattr(p, "chip_gaps", "") or "").strip()
    if not raw:
        gaps = getattr(spec, "chip_gaps", None)
    elif raw.lower() in ("none", "off", "no"):
        gaps = None
    elif raw.lower() == "auto":
        gaps = "auto"
    else:
        gaps = []
        for tok in raw.replace(";", ",").split(","):
            tok = tok.strip()
            if not tok:
                continue
            a, b = tok.split("-")
            gaps.append([float(a), float(b)])
    pad = int(getattr(p, "chip_gap_pad", -1))
    if pad < 0:
        pad = int(getattr(spec, "chip_gap_pad", 2) or 0)
    return dict(chip_gaps=gaps, chip_gap_axis=int(getattr(spec, "chip_gap_axis", 1) or 1),
                chip_gap_pad=pad, binning_keyword=str(getattr(spec, "binning_keyword", "CCDSUM")))


def _detproc(ctx):
    ctx.img = _process_detproc(ctx, ctx.img)
    return ctx.img


def _profile_frame_model(ctx):
    """Wing-profile model of the frame in ``crosstalk.pinhole`` (a pinhole
    exposure or any frame with isolated traces), cached as crosstalk_model.npz
    in the output dir and rebuilt when the frame or the detection settings
    change. Returns None when no frame is set."""
    import json as _json
    cp = ctx.cfg.crosstalk
    path = (cp.pinhole or "").strip()
    if not path:
        return None
    if not os.path.exists(path):
        raise FileNotFoundError(f"crosstalk.pinhole not found: {path!r}")
    from .core import crosstalk as cxt
    cache = os.path.join(ctx.out, "crosstalk_model.npz")
    st = os.stat(path)
    key = _json.dumps([os.path.abspath(path), st.st_size, int(st.st_mtime), cp.n_traces,
                       cp.halfwidth, cp.nxbins, float(getattr(cp, "isolation", 0.0)),
                       float(getattr(cp, "isolation_ratio", 0.02))])
    kfile = cache + ".key"
    if os.path.exists(cache) and os.path.exists(kfile) and open(kfile).read() == key:
        return cxt.load_model(cache)
    if (os.path.exists(cache) and not os.path.exists(kfile)
            and os.path.getmtime(cache) >= st.st_mtime):
        # a model cached before the key file existed (fibra <= 0.2.3)
        return cxt.load_model(cache)
    from .containers import Image2D
    img = _process_detproc(ctx, Image2D.read(path, ext=ctx.ext))
    model = cxt.build_model(img.data, n_traces=cp.n_traces, halfwidth=cp.halfwidth,
                            nxbins=cp.nxbins, isolation=float(getattr(cp, "isolation", 0.0)),
                            isolation_ratio=float(getattr(cp, "isolation_ratio", 0.02)))
    try:
        os.makedirs(ctx.out, exist_ok=True)
        cxt.save_model(model, cache)
        with open(kfile, "w") as fh:
            fh.write(key)
    except Exception:
        pass
    return model


def wing_params(cfg, spec):
    """A fixed Lorentzian wing (SMI Paper II form): f_l (wing peak / core peak)
    and gamma (rows) from ``extract.wing_fl`` / ``extract.wing_gamma`` when
    set, otherwise from the instrument description (``wing_fl``,
    ``wing_gamma``). Used only by ``extract.joint_wings: fixed`` and as the
    fallback of ``profile: flat+wings`` when no flat can be fitted; by default
    the wing is fitted on the flat. Returns (f_l, gamma, source); 0 where
    neither gives a value. Pinhole data are never used."""
    p = cfg.extract
    fl_c = float(getattr(p, "wing_fl", 0.0) or 0.0)
    g_c = float(getattr(p, "wing_gamma", 0.0) or 0.0)
    fl_i = float(getattr(spec, "wing_fl", 0.0) or 0.0)
    g_i = float(getattr(spec, "wing_gamma", 0.0) or 0.0)
    fl, g = (fl_c or fl_i), (g_c or g_i)
    name = getattr(spec, "name", "instrument")
    src = ("config" if (fl_c and g_c) else
           f"{name} instrument description" if not (fl_c or g_c) else
           f"config + {name} instrument description")
    return fl, g, src


def profile_model_for(ctx, coeffs, ncol):
    """Measured cross-dispersion profiles for the optimal and legacy joint
    methods (``extract.profile``): None for ``gaussian`` (the fixed
    ``extract.fwhm``); for ``flat`` each fiber's Gaussian core per column from
    the trace flat; for ``flat+wings`` that core plus each fiber's Lorentzian
    wing (f_l, gamma) fitted on the same flat by the whole-slit model of the
    joint method (:func:`joint_model_for`, following ``extract.joint_wings``;
    the instrument description's wing only with ``joint_wings: fixed`` or when
    no flat can be fitted), in the profile's form (1 - eta) G + eta L with
    eta = f_l / (1 + f_l). Pinhole data are never used. ``ctx`` needs cfg,
    spec, out and ext."""
    p = ctx.cfg.extract
    kind = str(getattr(p, "profile", "gaussian") or "gaussian").strip().lower()
    if kind == "gaussian" or str(p.method) == "boxcar":
        return None
    if kind not in ("flat", "flat+wings"):
        raise ValueError(f"extract.profile {kind!r}: use gaussian | flat | flat+wings")
    from .core import aploss as apl
    fmodel = _flat_aploss_model(ctx, coeffs)
    S, M = apl.flat_core_tracks(fmodel, coeffs, ncol)
    nf = len(coeffs)
    pm = dict(kind=kind, sigma=S, dmu=M, eta=np.zeros(nf), gamma=np.ones(nf))
    if kind == "flat+wings":
        gm = None
        if _joint_wings_source(ctx.cfg) != "none":
            try:
                gm = joint_model_for(ctx, flat_coeffs=coeffs, verbose=True)
            except Exception as e:
                print(f"[extract] profile flat+wings: the wing could not be fitted on the flat ({e})")
                gm = None
        if gm is not None and gm.nfib != nf:
            print(f"[extract] profile flat+wings: the flat's profile model has {gm.nfib} traces, "
                  f"the trace {nf}; not used")
            gm = None
        fl, g, src = wing_params(ctx.cfg, ctx.spec)
        if gm is not None:
            cols = np.asarray(gm.cuts.get("columns", [ncol // 2]), int)
            _, _, flm, gmm = gm.params(cols)
            flt = np.median(flm, axis=1); gt = np.median(gmm, axis=1)
            pm["eta"] = flt / (1.0 + flt)
            pm["gamma"] = gt
            pm["wing_source"] = f"flat ({gm.wings} wings)"
            print(f"[extract] profile flat+wings: Lorentzian wing of every fiber from the flat "
                  f"({gm.wings} wings): f_l median {np.median(flt):.4f} (eta "
                  f"{np.median(pm['eta']):.4f}), gamma median {np.median(gt):.1f} rows")
        elif fl > 0 and g > 0:
            pm["eta"] = np.full(nf, fl / (1.0 + fl))
            pm["gamma"] = np.full(nf, g)
            print(f"[extract] profile flat+wings: Lorentzian wing f_l {fl:g} (eta {fl / (1 + fl):.4f}), "
                  f"gamma {g:g} rows, from the {src}")
        else:
            print("[extract] profile flat+wings: the instrument description gives no wing "
                  "(wing_fl / wing_gamma) and extract.wing_fl / wing_gamma are not set; "
                  "using the flat cores alone")
            pm["kind"] = "flat (no wing described)"
    print(f"[extract] profile {pm['kind']}: core sigma median {np.median(S):.2f} rows "
          f"(range {np.percentile(S, 5):.2f}-{np.percentile(S, 95):.2f})")
    return pm


def _bg_kwargs(p):
    """The extraction's background settings, shared by the science and the flat."""
    return dict(background=p.background, b_sample=p.b_sample, b_order=p.b_order,
                b_function=p.b_function, bg2d_anchors=p.bg2d_anchors, bg2d_nsum=p.bg2d_nsum,
                bg2d_slit_method=p.bg2d_slit_method, bg2d_slit_order=p.bg2d_slit_order,
                b_niterate=p.b_niterate, b_low_reject=p.b_low_reject,
                b_high_reject=p.b_high_reject)


def _joint_gl_on(p) -> bool:
    """True when the extraction is the Gaussian + Lorentzian joint fit."""
    return (str(getattr(p, "method", "")) == "joint"
            and str(getattr(p, "joint_model", "gl") or "gl").strip().lower() == "gl")


def _joint_kernel_on(p) -> bool:
    """True when the extraction is the joint fit with the flat's kernel."""
    return (str(getattr(p, "method", "")) == "joint"
            and str(getattr(p, "joint_model", "gl") or "gl").strip().lower() == "kernel")


def kernel_model_for(ctx, *, flat_img=None, flat_coeffs=None, verbose=True):
    """The kernel model of every trace (:mod:`fibra.core.kernel`), fitted on
    the trace flat (``extract.trace_flat`` or ``flatnorm.flat_path``) and
    cached in the output dir as joint_kernel.npz (rebuilt when the flat, the
    trace or a joint_kernel_* / joint_ncuts / joint_cut_half / joint_segment /
    joint_flag_resid setting changes), with a QA plot joint_kernel_qa.png.
    None when there is no flat."""
    if flat_img is None and getattr(ctx, "_kmodel", None) is not None:
        return ctx._kmodel
    import hashlib
    from .containers import Image2D
    from .core import kernel as ck
    p = ctx.cfg.extract
    path = _flat_source_path(ctx.cfg) if flat_img is None else ""
    if flat_img is None and not path:
        print("[extract] joint kernel: no flat found (extract.trace_flat or flatnorm.flat_path); "
              "the kernel cannot be fitted")
        return None
    h = hashlib.sha1()
    if path:
        st = os.stat(path)
        h.update(f"{os.path.abspath(path)}|{st.st_size}|{int(st.st_mtime)}".encode())
    else:
        h.update(np.ascontiguousarray(np.asarray(flat_img.data, np.float32)).tobytes())
    keys = ("joint_kernel_reach", "joint_kernel_oversample", "joint_kernel_slit_order",
            "joint_kernel_smooth", "joint_kernel_bg_order", "joint_kernel_per_trace",
            "joint_kernel_trace_pull", "joint_ncuts", "joint_cut_half",
            "joint_segment", "joint_flag_resid", "joint_background", "bg2d_anchors")
    h.update(repr([getattr(p, k, None) for k in keys]).encode())
    if flat_img is None:
        flat_img = _process_detproc(ctx, Image2D.read(path, ext=ctx.ext))
    if flat_coeffs is None:
        flat_coeffs = _flat_trace(ctx, flat_img)
    h.update(np.asarray(flat_coeffs, float).tobytes())
    key = h.hexdigest()[:16]
    os.makedirs(ctx.out, exist_ok=True)
    cache = os.path.join(ctx.out, "joint_kernel.npz")
    kfile = cache + ".key"
    if os.path.exists(cache) and os.path.exists(kfile) and open(kfile).read().strip() == key:
        model = ck.KernelModel.load(cache)
        if verbose:
            print(f"[extract] joint kernel: reusing {os.path.basename(cache)} ({model.summary()})")
    else:
        data = np.asarray(flat_img.data, float)
        if str(getattr(p, "joint_background", "gaps")).lower() == "surface":
            from .core.background import build_surface, parse_anchors
            anch = parse_anchors(p.bg2d_anchors)
            if anch:
                data = data - build_surface(data, anch, nsum=int(p.bg2d_nsum),
                                            method=str(p.bg2d_slit_method),
                                            order=int(p.bg2d_slit_order))
        if verbose:
            print(f"[extract] joint kernel: fitting the kernels of {len(flat_coeffs)} traces on "
                  f"{os.path.basename(path) or 'the flat'} ({int(p.joint_ncuts)} cuts)")
        model = ck.fit_flat(data, flat_coeffs, ncuts=int(p.joint_ncuts), half=int(p.joint_cut_half),
                            reach=float(getattr(p, "joint_kernel_reach", 0.0) or 0.0),
                            oversample=int(getattr(p, "joint_kernel_oversample", 2)),
                            slit_order=int(getattr(p, "joint_kernel_slit_order", 4)),
                            smooth=float(getattr(p, "joint_kernel_smooth", 0.1)),
                            bg_order=int(getattr(p, "joint_kernel_bg_order", 2)),
                            segment=int(p.joint_segment), mask=flat_img.mask,
                            read_noise=float(getattr(ctx.spec, "read_noise", 3.5) or 3.5),
                            source=path, flag_resid=float(getattr(p, "joint_flag_resid", 0.025)),
                            per_trace=bool(getattr(p, "joint_kernel_per_trace", True)),
                            trace_pull=float(getattr(p, "joint_kernel_trace_pull", 1.0)),
                            verbose=verbose)
        try:
            model.save(cache)
            with open(kfile, "w") as fh:
                fh.write(key)
            qa = ck.save_qa(model, os.path.join(ctx.out, "joint_kernel_qa.png"))
            if verbose:
                print(f"[extract] joint kernel: model -> {os.path.basename(cache)}"
                      + (f", QA -> {os.path.basename(qa)}" if qa else ""))
        except Exception as e:
            print(f"[extract] joint kernel: model not saved ({e})")
    if path:
        ctx._kmodel = model
    return model


def _joint_profile_model(ctx, **kw):
    """The joint extraction's profile model: G+L or kernel, by extract.joint_model;
    None for the legacy joint or another method."""
    p = ctx.cfg.extract
    if _joint_gl_on(p):
        return joint_model_for(ctx, **kw)
    if _joint_kernel_on(p):
        return kernel_model_for(ctx, **kw)
    return None


def joint_opts(p) -> dict:
    """Keyword options of :func:`fibra.core.glcomb.extract_joint_gl` from an
    ``extract`` config block."""
    return dict(background=str(getattr(p, "joint_background", "gaps") or "gaps").lower(),
                bg_iter=int(getattr(p, "joint_bg_iter", 2)),
                reach=float(getattr(p, "joint_reach", 0.0) or 0.0),
                shift=str(getattr(p, "joint_shift", "none") or "none").lower(),
                shift_range=float(getattr(p, "joint_shift_range", 4.0)),
                clip=float(getattr(p, "joint_clip", 0.0) or 0.0))


def _joint_wings_source(cfg) -> str:
    """auto | flat -> flat (the whole-slit model of the flat); fixed; none.
    Pinhole data are never used for the joint profile."""
    w = str(getattr(cfg.extract, "joint_wings", "auto") or "auto").strip().lower()
    if w == "auto":
        w = "flat"
    if w not in ("fixed", "flat", "none"):
        raise ValueError(f"extract.joint_wings {w!r}: use auto | flat | fixed | none "
                         f"(pinhole data are not used)")
    return w


def _flat_trace(ctx, flat_img=None):
    """Trace of the flat that calibrates the G+L profile: the run's trace when
    it is traced from that same flat, otherwise the flat traced with the same
    settings. Cached on the context."""
    if getattr(ctx, "_flat_coeffs", None) is not None:
        return ctx._flat_coeffs
    from .containers import Image2D
    from .core import extract as cext
    p = ctx.cfg.extract
    path = _flat_source_path(ctx.cfg)
    same = (p.trace_source == "flat" and p.trace_flat and path
            and os.path.abspath(p.trace_flat) == os.path.abspath(path))
    if same and getattr(ctx, "coeffs", None) is not None:
        ctx._flat_coeffs = ctx.coeffs
    else:
        if flat_img is None:
            flat_img = _process_detproc(ctx, Image2D.read(path, ext=ctx.ext))
        ctx._flat_coeffs = cext.trace_fibres(flat_img, **cext.trace_params(p))
    return ctx._flat_coeffs


def joint_model_for(ctx, *, flat_img=None, flat_coeffs=None, verbose=True, light=False):
    """The Gaussian + Lorentzian profile model of every trace (SMI Paper II),
    calibrated on the trace flat (``extract.trace_flat`` or
    ``flatnorm.flat_path``): core width and centre per trace from the flat, the
    wing from the whole-slit model of the same flat (``extract.joint_wings``;
    pinhole data are never used). Cached in the output dir as
    joint_glprofile.npz (rebuilt when the flat, the trace or a joint_* setting
    changes) with a QA plot joint_glprofile_qa.png. Returns
    None when there is no flat. ``flat_img`` / ``flat_coeffs`` override the
    configured flat (the extract window passes its own). ``light``: a lighter
    model from ``traceflex.ncuts`` cuts and a Legendre order of at most 2
    along the dispersion, cached separately as joint_glprofile_light.npz; the
    trace-flexure stage uses it when the extraction is not joint."""
    if flat_img is None and not light and getattr(ctx, "_glmodel", None) is not None:
        return ctx._glmodel
    if flat_img is None and light and getattr(ctx, "_glmodel_light", None) is not None:
        return ctx._glmodel_light
    import hashlib
    from .containers import Image2D
    from .core import glcomb as gc
    p = ctx.cfg.extract
    path = _flat_source_path(ctx.cfg) if flat_img is None else ""
    if flat_img is None and not path:
        print("[extract] joint G+L: no flat found (extract.trace_flat or flatnorm.flat_path); "
              "the profile cannot be calibrated")
        return None
    wings = _joint_wings_source(ctx.cfg)
    h = hashlib.sha1()
    if path:
        st = os.stat(path)
        h.update(f"{os.path.abspath(path)}|{st.st_size}|{int(st.st_mtime)}".encode())
    else:
        h.update(np.ascontiguousarray(np.asarray(flat_img.data, np.float32)).tobytes())
    keys = ("joint_wings", "wing_fl", "wing_gamma", "joint_segment", "joint_ncuts",
            "joint_cut_half", "joint_order", "joint_reach", "joint_wing_floor",
            "joint_background", "joint_slit_order", "joint_halo", "joint_halo_q", "joint_core",
            "joint_trace_disc", "joint_disc_cuts", "joint_disc_prior", "joint_flag_resid")
    ncuts = int(p.joint_ncuts)
    jorder = int(p.joint_order)
    if light:
        ncuts = int(getattr(getattr(ctx.cfg, "traceflex", None), "ncuts", 3) or 3)
        jorder = min(jorder, 2)
    h.update(repr([getattr(p, k, None) for k in keys] + [wings, p.bg2d_anchors,
                                                         wing_params(ctx.cfg, ctx.spec)[:2],
                                                         light, ncuts, jorder]).encode())
    if flat_img is None:
        flat_img = _process_detproc(ctx, Image2D.read(path, ext=ctx.ext))
    if flat_coeffs is None:
        flat_coeffs = _flat_trace(ctx, flat_img)
    h.update(np.asarray(flat_coeffs, float).tobytes())
    key = h.hexdigest()[:16]
    os.makedirs(ctx.out, exist_ok=True)
    cache = os.path.join(ctx.out, "joint_glprofile_light.npz" if light else "joint_glprofile.npz")
    kfile = cache + ".key"
    if os.path.exists(cache) and os.path.exists(kfile) and open(kfile).read().strip() == key:
        model = gc.GLModel.load(cache)
        if verbose:
            print(f"[extract] joint G+L: reusing {os.path.basename(cache)} ({model.summary()})")
    else:
        data = np.asarray(flat_img.data, float)
        if str(getattr(p, "joint_background", "gaps")).lower() == "surface":
            from .core.background import build_surface, parse_anchors
            anch = parse_anchors(p.bg2d_anchors)
            if anch:
                data = data - build_surface(data, anch, nsum=int(p.bg2d_nsum),
                                            method=str(p.bg2d_slit_method),
                                            order=int(p.bg2d_slit_order))
        nx = data.shape[1]
        cm = np.sort([np.polyval(c, nx // 2) for c in flat_coeffs])
        pitch = float(np.median(np.diff(cm)))
        fixed = None
        if wings == "fixed":
            fl, gam, src = wing_params(ctx.cfg, ctx.spec)
            if not (fl > 0):
                raise ValueError("extract.joint_wings fixed: no wing in the instrument description "
                                 "(wing_fl) or in extract.wing_fl")
            gam = gam if gam > 0 else pitch
            fixed = (fl, gam)
            if verbose:
                print(f"[extract] joint G+L: fixed wings f_l {fl:g}, gamma {gam:.1f} rows "
                      f"(from the {src}{'; gamma = the trace pitch' if not wing_params(ctx.cfg, ctx.spec)[1] else ''})")
        elif wings == "flat" and verbose:
            print("[extract] joint G+L: wings from the flat, with a forward model of the whole "
                  "slit at every cut (cores, Lorentzian wings, halo, one constant); the whole-slit "
                  "fit at the middle cut is in joint_glprofile_qa.png")
        if verbose:
            print(f"[extract] joint G+L: calibrating the profile of {len(flat_coeffs)} traces on "
                  f"{os.path.basename(path) or 'the flat'} ({ncuts} cuts, groups of "
                  f"{int(p.joint_segment)}, wings {wings})")
        model = gc.fit_flat(data, flat_coeffs, segment=int(p.joint_segment),
                            ncuts=ncuts, half=int(p.joint_cut_half),
                            order=jorder,
                            wings=wings,
                            fixed_wings=fixed, reach=float(p.joint_reach or 0.0),
                            wing_floor=float(p.joint_wing_floor), mask=flat_img.mask,
                            source=path, verbose=verbose,
                            slit_order=int(getattr(p, "joint_slit_order", 2)),
                            halo=bool(getattr(p, "joint_halo", True)),
                            halo_q=float(getattr(p, "joint_halo_q", 0.53)),
                            core=str(getattr(p, "joint_core", "auto") or "auto"),
                            trace_disc=bool(getattr(p, "joint_trace_disc", True)),
                            disc_cuts=int(getattr(p, "joint_disc_cuts", 5)),
                            disc_prior=float(getattr(p, "joint_disc_prior", 0.5)),
                            flag_resid=float(getattr(p, "joint_flag_resid", 0.025)))
        model.wings = wings
        try:
            model.save(cache)
            with open(kfile, "w") as fh:
                fh.write(key)
            qa = gc.save_qa(model, os.path.join(ctx.out, "joint_glprofile_light_qa.png" if light
                                                else "joint_glprofile_qa.png"))
            if verbose and qa:
                print(f"[extract] joint G+L: profile model -> {os.path.basename(cache)}, "
                      f"QA -> {os.path.basename(qa)}")
        except Exception as e:
            print(f"[extract] joint G+L: profile model not saved ({e})")
    if path:
        if light:
            ctx._glmodel_light = model
        else:
            ctx._glmodel = model
    return model


def _write_joint_diag(ctx, rss, frame):
    """Diagnostic: correlation of every trace with the next one up the slit
    (joint G+L), written beside the products as <frame>_jointcorr.fits."""
    corr = getattr(rss, "neighbour_corr", None)
    if corr is None:
        return
    try:
        from astropy.io import fits
        h = fits.Header()
        h["COMMENT"] = "fibra joint G+L: correlation of each trace with the next up the slit"
        fits.PrimaryHDU(np.asarray(corr, np.float32), header=h).writeto(
            os.path.join(ctx.out, f"{frame}_jointcorr.fits"), overwrite=True)
    except Exception:
        pass


def _apply_crosstalk(ctx, rss, bounds=None, coeffs=None):
    """Wing cross-talk correction from a pinhole frame (crosstalk.pinhole).
    The model is built once and cached as crosstalk_model.npz in the output
    dir (rebuilt when the pinhole file is newer). ``bounds`` are the apertures
    the extraction used ((cen, lo, hi) per fiber and column); the RSS must not
    yet be aperture-loss corrected. Non-fatal: a failure logs and returns the
    RSS unchanged."""
    cp = ctx.cfg.crosstalk
    path = (cp.pinhole or "").strip()
    if not getattr(cp, "enabled", True) or not path:
        return rss
    from .core import crosstalk as cxt
    try:
        if not os.path.exists(path):
            raise FileNotFoundError(f"crosstalk.pinhole not found: {path!r}")
        model = _profile_frame_model(ctx)
        return cxt.apply_crosstalk(rss, model, ctx.coeffs if coeffs is None else coeffs,
                                   lower=ctx.cfg.extract.lower,
                                   upper=ctx.cfg.extract.upper,
                                   max_dist=cp.max_dist,
                                   wing_floor=cp.wing_floor, mode=cp.mode, bounds=bounds)
    except Exception as e:
        print(f"[extract] crosstalk correction skipped: {e}")
        return rss


def _aperture_setup(ctx, coeffs):
    """The per-fiber :class:`ApertureSet` and the aperture-loss ``aploss`` dict for
    this run, built once and cached on the context. Every product extracted in
    the run (science, standard, flat, arc) goes through the same pair, so the
    correction is consistent across the chain."""
    if getattr(ctx, "_apsetup", None) is not None and ctx._apsetup[0].nfib == len(coeffs):
        return ctx._apsetup
    from .core.aperture import ApertureSet
    p = ctx.cfg.extract
    base = os.path.dirname(getattr(ctx.cfg, "_path", "") or "") or ctx.out
    apset = ApertureSet.from_config(p, len(coeffs), base_dir=base)
    if not apset.is_uniform():
        print(f"[extract] apertures: {apset.summary()}")
    aploss = None
    if bool(getattr(p, "aploss_correct", False)) and str(p.method) != "boxcar":
        print(f"[extract] aperture-loss correction not applied: it is defined for boxcar "
              f"extraction, and extract.method is '{p.method}' (flat, standard and science "
              f"are all left uncorrected so they stay consistent)")
    elif bool(getattr(p, "aploss_correct", False)):
        from .core import aploss as apl
        src = str(getattr(p, "aploss_profile", "") or "").strip()
        cp = ctx.cfg.crosstalk
        if not src:
            cache = os.path.join(ctx.out, "crosstalk_model.npz")
            src = cache if os.path.exists(cache) else (cp.pinhole or "").strip()
        if not src:
            src = "flat"
            print("[extract] aperture-loss: no pinhole profile set; using the flat profile "
                  "(extract.aploss_profile: flat)")
        if src.lower() == "flat":
            model = _flat_aploss_model(ctx, coeffs)
            src = model["source"]
        else:
            model = apl.load_profile_model(src, ext=ctx.ext, n_traces=cp.n_traces,
                                           halfwidth=cp.halfwidth, nxbins=cp.nxbins,
                                           preprocess=lambda im: _process_detproc(ctx, im),
                                           isolation=float(getattr(cp, "isolation", 0.0)),
                                           isolation_ratio=float(getattr(cp, "isolation_ratio", 0.02)))
        _illum_consistency_note(ctx)
        if apl.is_flat_model(model):
            pass
        elif not src.lower().endswith(".npz"):
            try:                                   # cache the measured profiles
                from .core import crosstalk as cxt
                cxt.save_model(model, os.path.join(ctx.out, "aploss_model.npz"))
            except Exception:
                pass
        aploss = dict(model=model, ee=float(p.aploss_ee),
                      per_wavelength=str(p.aploss_wavelength), source=src)
        if apl.is_flat_model(model):
            print(f"[extract] aperture-loss correction on: flat profile {os.path.basename(src)} "
                  f"(Gaussian core of every fiber, per column from the apertures used)")
        else:
            print(f"[extract] aperture-loss correction on: profile {os.path.basename(src)}, "
                  f"ee={p.aploss_ee:g}, per-wavelength={p.aploss_wavelength}")
    ctx._apsetup = (apset, aploss)
    return ctx._apsetup


def _flat_source_path(cfg):
    p = cfg.extract
    for cand in (p.trace_flat, cfg.flatnorm.flat_path):
        if cand and os.path.exists(cand):
            return cand
    return ""


def _flat_aploss_model(ctx, coeffs):
    """Aperture-loss model from the flat: every trace fitted in cross-cuts (after
    the extraction's background subtraction), as the contamination map does.
    Cached in the output dir as aploss_flat_fits.npz, keyed by the flat file,
    the traces and the background settings."""
    import hashlib
    from .containers import Image2D
    from .core import contamination as ct, aploss as apl
    p = ctx.cfg.extract
    path = _flat_source_path(ctx.cfg)
    if not path:
        raise FileNotFoundError("aperture-loss from the flat: no flat found (extract.trace_flat "
                                "or flatnorm.flat_path)")
    st = os.stat(path)
    h = hashlib.sha1()
    h.update(f"{os.path.abspath(path)}|{st.st_size}|{int(st.st_mtime)}|{len(coeffs)}".encode())
    h.update(np.asarray(coeffs, float).tobytes())
    h.update(repr((p.background, p.b_sample, p.b_order, p.b_function, p.b_niterate,
                   p.b_low_reject, p.b_high_reject, p.bg2d_anchors, p.bg2d_nsum,
                   p.bg2d_slit_method, p.bg2d_slit_order)).encode())
    h.update(repr(sorted(ct.fit_kwargs(p).items())).encode())
    key = h.hexdigest()[:16]
    cache = os.path.join(ctx.out, "aploss_flat_fits.npz")
    kfile = cache + ".key"
    if os.path.exists(cache) and os.path.exists(kfile) and open(kfile).read().strip() == key:
        m = ct.load_measurement(cache)
    else:
        img = _process_detproc(ctx, Image2D.read(path, ext=ctx.ext))
        bg, desc = ct.background_spec(p, img.data)
        print(f"[extract] aperture-loss: fitting the {len(coeffs)} traces of "
              f"{os.path.basename(path)} in 15 cuts, {desc}")
        m = ct.measure(img.data, coeffs, ncuts=15,
                       plate=float(getattr(ctx.spec, "plate_scale", 1.0) or 1.0), background=bg,
                       **ct.fit_kwargs(p))
        if ct.describe_fit(m):
            print(f"[extract] aperture-loss: {ct.describe_fit(m)}")
        try:
            ct.save_measurement(m, cache)
            with open(kfile, "w") as fh:
                fh.write(key)
        except Exception:
            pass
    return apl.flat_model(m, source=cache)


def _illum_consistency_note(ctx):
    """The illumination factors must not carry an aperture loss of their own."""
    if getattr(ctx, "_illum_noted", False):
        return
    ctx._illum_noted = True
    ip = getattr(ctx.cfg, "illum", None)
    if ip is None or str(getattr(ip, "source", "none")) == "none":
        return
    if ip.source == "fibermap":
        print("[illum] note: the fiber-map illumination factors were derived from an earlier "
              "extraction; if that extraction used other apertures, or no aperture-loss "
              "correction, the factors carry its aperture loss, which the correction now "
              "removes again. Re-derive them from products extracted with these apertures.")
    elif ip.source in ("flat", "flat_sky") and ip.flat_path and os.path.exists(ip.flat_path):
        try:
            from astropy.io import fits
            hdr = fits.getheader(ip.flat_path)
            if not hdr.get("APLOSS", False):
                print(f"[illum] note: {os.path.basename(ip.flat_path)} (illum.flat_path) was "
                      f"extracted without the aperture-loss correction; extract it again with "
                      f"these apertures so its throughputs do not carry the loss")
        except Exception:
            pass


def _post_extract(ctx, rss, coeffs, apset, aploss, *, crosstalk=True):
    """After a boxcar extraction: the cross-talk correction on the extracted
    fluxes (with the apertures used), then the aperture-loss division. The
    same sequence for science, standard and flat keeps the flat field and the
    sensitivity function consistent with the science."""
    b = getattr(rss, "aperture_bounds", None)
    if crosstalk:
        rss = _apply_crosstalk(ctx, rss, bounds=b, coeffs=coeffs)
    if aploss is not None and b is not None:
        from .core import extract as cext
        rss = cext._apply_loss(rss, coeffs, b[1], b[2], apset, aploss, cen=b[0])
        rss.aperture_bounds = b
    return rss


def _write_aperture_fractions(ctx, rss, frame):
    """Diagnostic: the enclosed fractions the correction divided by, per fiber
    and column, written beside the products as <frame>_apfrac.fits."""
    frac = getattr(rss, "aperture_fraction", None)
    if frac is None:
        return
    try:
        from astropy.io import fits
        h = fits.Header(); h["COMMENT"] = "fibra aperture-loss enclosed fractions (fiber, column)"
        fits.PrimaryHDU(np.asarray(frac, np.float32), header=h).writeto(
            os.path.join(ctx.out, f"{frame}_apfrac.fits"), overwrite=True)
    except Exception:
        pass


def _ensure_trace(ctx):
    """Return the fiber trace, computing it from a flat (if ``extract.trace_source
    == 'flat'``) or the current science image. Cached on the context so the arc
    and a reused-extract frame share the same trace."""
    if ctx.coeffs is not None:
        return ctx.coeffs
    from .containers import Image2D
    from .core import extract as cext
    p = ctx.cfg.extract
    if p.trace_source == "flat" and p.trace_flat and os.path.exists(p.trace_flat):
        src = Image2D.read(p.trace_flat, ext=ctx.ext)
        src = _process_detproc(ctx, src)          # same detector processing/grid as the science
    else:
        src = ctx.img
    ctx.coeffs = cext.trace_fibres(src, **cext.trace_params(p))
    return ctx.coeffs


def _ensure_arc_rss(ctx, *, rebuild=False):
    """Resolve the *extracted* arc RSS for this run, preferring an arc that has
    already been extracted over re-extracting the raw 2-D arc. Precedence:

      1. the extraction cached on the context for this run;
      2. an explicit pre-extracted arc RSS (``paths.arc`` / ``--arc``);
      3. an extracted arc product already sitting in the output dir
         (``<out>/arc_rss.fits``) -- this is what lets a part-run (e.g. wavecal
         after extract has run) reuse the extract step's output automatically.
         Skipped when ``rebuild=True`` (the extract stage forces a fresh
         extraction so the product always matches the current parameters);
      4. boxcar-extract the raw arc (``wavecal.arc_raw``) with the same
         science/flat trace as the object and save ``<out>/arc_rss.fits``.

    Returns an :class:`RSS` or ``None``. The cosrem step is deliberately skipped
    for the arc (L.A.Cosmic would clip the sharp arc emission lines).
    """
    from .containers import RSS
    if ctx._arc_rss_cache is not None:
        return ctx._arc_rss_cache
    if ctx.arc_rss is not None:                       # (2) explicit pre-extracted RSS
        ctx._arc_rss_cache = ctx.arc_rss
        return ctx._arc_rss_cache
    saved = os.path.join(ctx.out, "arc_rss.fits")
    if not rebuild and os.path.exists(saved):         # (3) reuse the extract step's product
        try:
            ctx._arc_rss_cache = RSS.read(saved)
            print(f"[arc] reusing the already-extracted arc {os.path.basename(saved)} "
                  f"(produced by the extract step; no re-extraction needed)")
            return ctx._arc_rss_cache
        except Exception:
            pass
    raw = ctx.cfg.wavecal.arc_raw                      # (4) boxcar-extract the raw arc
    if not (raw and os.path.exists(raw)):
        return None
    from .containers import Image2D
    from .core import extract as cext
    coeffs = _ensure_trace(ctx)
    arc_img = Image2D.read(raw, ext=ctx.ext)
    arc_img = _process_detproc(ctx, arc_img)          # same detector processing/grid as the object
    apset, aploss = _aperture_setup(ctx, coeffs)
    arc_rss = cext.extract_arc(arc_img, coeffs, lower=ctx.cfg.extract.lower,
                               upper=ctx.cfg.extract.upper, fibermap=ctx.fm,
                               apertures=apset, aploss=aploss)
    try:
        arc_rss.write(saved); where = f"saved -> {os.path.basename(saved)}"
    except Exception:
        where = "(arc RSS product could not be written)"
    ctx._arc_rss_cache = arc_rss
    print(f"[arc] {os.path.basename(raw)}: detproc'd + boxcar-extracted with the same trace "
          f"as the science frame, {where} (cosrem skipped -- it would clip the arc lines)")
    return arc_rss


def _ensure_flat_rss(ctx, *, rebuild=False):
    """Resolve the *extracted* (un-normalised) flat RSS, with the same
    extracted-wins-over-raw precedence as :func:`_ensure_arc_rss`:

      1. the extraction cached on the context for this run;
      2. an extracted flat product already in the output dir
         (``<out>/flat_rss.fits``), reused unless ``rebuild=True``;
      3. extract the raw flat (``flatnorm.flat_path`` / ``extract.trace_flat``)
         with the science/flat trace and save it: boxcar, or the joint G+L fit
         when the science is extracted with it.

    Returns the raw extracted flat as an :class:`RSS` or ``None``. Normalisation
    is applied later by :func:`_flat_master`.
    """
    from .containers import RSS
    if ctx._flat_rss_cache is not None:
        return ctx._flat_rss_cache
    saved = os.path.join(ctx.out, "flat_rss.fits")
    if not rebuild and os.path.exists(saved):
        try:
            ctx._flat_rss_cache = RSS.read(saved)
            print(f"[flat] reusing the already-extracted flat {os.path.basename(saved)} "
                  f"(produced by the extract step; no re-extraction needed)")
            return ctx._flat_rss_cache
        except Exception:
            pass
    path = ctx.cfg.flatnorm.flat_path or ctx.cfg.extract.trace_flat
    if not (path and os.path.exists(path)):
        return None
    from .containers import Image2D
    from .core import extract as cext
    coeffs = _ensure_trace(ctx)
    flat_img = Image2D.read(path, ext=ctx.ext)
    flat_img = _process_detproc(ctx, flat_img)        # same detector processing/grid as the object
    apset, aploss = _aperture_setup(ctx, coeffs)
    # boxcar with the science's neighbour clipping, so the flat's apertures are the
    # science's; cross-talk and aperture loss as for the science (_post_extract)
    pe = ctx.cfg.extract
    bgk = _bg_kwargs(pe) if bool(getattr(pe, "flat_background", True)) else {}
    glm = _joint_profile_model(ctx)
    how = "boxcar"
    if glm is None and str(pe.method) == "joint":
        # legacy joint: the flat is extracted with the same joint fit as the
        # science (never boxcar), so the flat field divides out the same profile
        from .core.detproc import frame_gain
        pmodel = profile_model_for(ctx, coeffs, flat_img.data.shape[1])
        flat_rss = cext.extract_joint(
            flat_img, coeffs, fwhm=pe.fwhm, neighbours=pe.neighbours,
            gain=frame_gain(flat_img, float(getattr(ctx.spec, "gain", 1.0) or 1.0)),
            read_noise=float(getattr(ctx.spec, "read_noise", 3.5) or 3.5),
            fibermap=ctx.fm, profile_model=pmodel)
        flat_rss = _post_extract(ctx, flat_rss, coeffs, apset, aploss, crosstalk=False)
        how = "legacy-joint-extracted"
    elif glm is not None:
        # the joint G+L fit for the flat too, so the flat field divides out the
        # profile normalisation; the flat's own trace when it is the calibration flat
        from .core.detproc import frame_gain
        fco = getattr(ctx, "_flat_coeffs", None)
        same = fco is not None and len(fco) == len(coeffs) and \
            os.path.abspath(path) == os.path.abspath(_flat_source_path(ctx.cfg) or path)
        opts = joint_opts(pe)
        opts["shift"] = "none" if same else "frame"
        flat_rss = cext.extract_fibres(
            flat_img, fco if same else coeffs, method="joint",
            gain=frame_gain(flat_img, float(getattr(ctx.spec, "gain", 1.0) or 1.0)),
            read_noise=float(getattr(ctx.spec, "read_noise", 3.5) or 3.5),
            saturation=pe.saturation, fibermap=ctx.fm, gl_model=glm, joint_opts=opts,
            bg2d_anchors=pe.bg2d_anchors, bg2d_nsum=pe.bg2d_nsum,
            bg2d_slit_method=pe.bg2d_slit_method, bg2d_slit_order=pe.bg2d_slit_order)
        flat_rss = _post_extract(ctx, flat_rss, coeffs, apset, aploss, crosstalk=False)
        how = "joint-kernel-extracted" if getattr(glm, "kind", "") == "kernel" else "joint-G+L-extracted"
    else:
        flat_rss = cext.extract_boxcar(flat_img, coeffs, lower=pe.lower, upper=pe.upper,
                                       clip_neighbours=bool(pe.clip_neighbours),
                                       fibermap=ctx.fm, apertures=apset, **bgk)
        if bgk.get("background", "none") != "none":
            print(f"[flat] background '{bgk['background']}' subtracted as for the science "
                  f"(extract.flat_background)")
        flat_rss = _post_extract(ctx, flat_rss, coeffs, apset, aploss)
        how = "boxcar-extracted"
    try:
        flat_rss.write(saved); where = f"saved -> {os.path.basename(saved)}"
    except Exception:
        where = "(flat RSS product could not be written)"
    ctx._flat_rss_cache = flat_rss
    print(f"[flat] {os.path.basename(path)}: detproc'd + {how} with the same traces "
          f"as the science frame, {where}")
    return flat_rss


def _cosrem(ctx):
    from .core import cosrem as ccr
    p = ctx.cfg.cosrem
    # temporal mode: use the median/MAD-cleaned image precomputed from the object stack
    if p.method == "temporal" and not getattr(ctx, "_temporal_built", False):
        ctx._temporal_built = True
        args = getattr(ctx, "_temporal_args", None)
        if args is not None:
            _build_temporal(ctx, *args)
    if p.method == "temporal" and ctx.name in ctx.temporal_clean:
        ctx.img = ctx.temporal_clean[ctx.name]
        return ctx.img
    from .core.detproc import frame_gain
    ctx.img = ccr.clean_lacosmic(ctx.img, gain=frame_gain(ctx.img, ctx.spec.gain),
                                 read_noise=ctx.spec.read_noise,
                                 sigclip=p.sigclip, fiber_width=p.fiber_width,
                                 contrast=p.contrast, grow=p.grow)
    return ctx.img


def _flat_image(ctx):
    """The detproc'd trace flat (the flat that calibrates the profile model),
    cached on the context; None when there is none."""
    if getattr(ctx, "_flat_img_cache", None) is not None:
        return ctx._flat_img_cache
    from .containers import Image2D
    path = _flat_source_path(ctx.cfg)
    if not path or not os.path.exists(path):
        return None
    ctx._flat_img_cache = _process_detproc(ctx, Image2D.read(path, ext=ctx.ext))
    return ctx._flat_img_cache


def _ask_yes_no(prompt: str):
    """True/False from the terminal; None without one (or on no answer)."""
    import sys as _sys
    try:
        if not (_sys.stdin and _sys.stdin.isatty()):
            return None
        ans = input(prompt).strip().lower()
    except (EOFError, OSError):
        return None
    if ans in ("y", "yes"):
        return True
    if ans in ("n", "no", ""):
        return False
    return None


def _traceflex(ctx):
    """Trace flexure, before extraction: the offset of this frame's traces from
    the flat traces and each fiber's profile width, measured on the sky lines
    with the profile model of the flat (:mod:`fibra.core.tracereg`). Reports
    the offset and the cross-talk the flat model predicts at that offset,
    decides (or asks) whether to correct it (``traceflex.apply``) and flags
    fibers whose width change exceeds the tolerable one. The result goes into
    the frame's header (TRREG*, TRWID*), its history and
    ``<frame>_tracereg.csv``; ``extract`` moves the science traces by the
    offset when TRREGAPP is set. The image is not resampled, and the flat
    keeps its own traces."""
    p = ctx.cfg.traceflex
    if not bool(getattr(p, "enable", True)):
        return ctx.img
    mode = str(getattr(p, "apply", "ask") or "ask").strip().lower()
    if mode not in ("ask", "auto", "yes", "no"):
        raise ValueError(f"traceflex.apply {mode!r}: use ask | auto | yes | no")
    from .core import tracereg as tr
    ctx.coeffs = _ensure_trace(ctx)
    coeffs = ctx.coeffs
    glm = getattr(ctx, "_reg_model", None)
    if glm is None:
        try:
            joint = _joint_gl_on(ctx.cfg.extract)
            print("[traceflex] profile model of the flat (built once, then cached) ...")
            glm = joint_model_for(ctx, flat_coeffs=coeffs, verbose=True, light=not joint)
        except Exception as e:
            print(f"[traceflex] no profile model of the flat ({e}); trace offset not measured")
            glm = None
    if glm is None or len(glm) != len(coeffs):
        print("[traceflex] trace offset not measured: needs the profile model of the flat "
              "(extract.trace_flat or flatnorm.flat_path, traced like the science)")
        return ctx.img
    ctx._reg_model = glm
    pe = ctx.cfg.extract
    r = tr.measure(ctx.img, coeffs, glm, nlines=int(getattr(p, "nlines", 10)),
                   flat_image=_flat_image(ctx))
    rec = dict(n_lines=r["n_lines"], offset=r["offset"], offset_err=r["offset_err"],
               applied=False, decision="none", effect=None, width_ratio=r["width_ratio"],
               width_tol=None, flagged=np.array([], int), measure=r, rot_applied=False,
               rot_effect=None, rot_dx=None)
    if r["offset"] is None:
        print(f"[traceflex] {ctx.name}: no sky lines found; trace offset and widths not measured")
        rec["decision"] = "no sky lines"
        ctx.img = _record_traceflex(ctx, ctx.img, rec)
        return ctx.img
    meth = str(pe.method)
    meth = "joint" if meth == "joint" else ("optimal" if meth == "optimal" else "boxcar")
    lo, hi = float(pe.lower), float(pe.upper)
    xt = tr.expected_crosstalk(glm, coeffs, method=meth, offset=r["offset"], lower=lo, upper=hi)
    eff = tr.effect(xt)
    rec["effect"] = eff
    err = f" +- {r['offset_err']:.3f}" if r["offset_err"] is not None else ""
    nb = np.max(np.abs(xt["leak"][np.abs(xt["k"]) == 1] - xt["leak0"][np.abs(xt["k"]) == 1]))
    print(f"[traceflex] {ctx.name}: traces offset {r['offset']:+.3f}{err} rows from the flat "
          f"(median of {r['per_column'].size} sky lines). Expected from the flat model at this "
          f"offset ({meth}): the nearest neighbours' light changes by {100 * nb:.2f}% of the "
          f"fiber's flux and its own flux by {100 * xt['own']:+.2f}%")
    # rotation: the offset changing linearly along the dispersion
    rot, sig_rot = r.get("rotation"), bool(r.get("rotation_significant"))
    eff_tot = eff
    if rot is not None:
        ny_, nx_ = np.asarray(ctx.img.data).shape
        x0 = int(r["x0"])
        span = max(x0, nx_ - 1 - x0)
        cy = np.array([np.polyval(c, x0) for c in coeffs])
        dx = abs(rot) * 0.5 * float(np.ptp(cy))
        a0 = float(r["offset0"])
        worst = max(abs(a0 - rot * x0), abs(a0 + rot * (nx_ - 1 - x0)))
        xt_r = tr.expected_crosstalk(glm, coeffs, method=meth, offset=abs(rot) * span, lower=lo, upper=hi)
        rec.update(rot_effect=tr.effect(xt_r), rot_dx=dx)
        if sig_rot:
            eff_tot = max(eff, tr.effect(tr.expected_crosstalk(glm, coeffs, method=meth, offset=worst,
                                                               lower=lo, upper=hi)))
        print(f"[traceflex] {ctx.name}: rotation {rot * 1e3:+.4f} +- {r['rotation_err'] * 1e3:.4f} rows per "
              f"1000 columns ({rot * 180 / np.pi * 3600:+.1f} arcsec) about column {x0}, "
              f"{'significant' if sig_rot else 'not significant'} "
              f"({abs(rot) / r['rotation_err'] if r['rotation_err'] else float('inf'):.1f} sigma; offset at "
              f"column {x0} {a0:+.3f} rows, scatter of the lines about the line {r['line_residual_rms']:.3f}); "
              f"at the frame ends the rotation alone moves the traces by {abs(rot) * span:.3f} rows "
              f"(expected change {100 * rec['rot_effect']:.2f}%) and the spectra along the dispersion "
              f"by up to {dx:.2f} px at the slit ends")
    thr = float(getattr(p, "threshold", 0.005))
    do, how = False, mode
    what = (f"by {r['offset0']:+.3f} rows at column {r['x0']} and a rotation of {rot * 1e3:+.4f} rows per "
            f"1000 columns" if sig_rot else f"by {r['offset']:+.3f} rows")
    if mode == "yes":
        do = True
    elif mode == "auto":
        do = eff_tot > thr
    elif mode == "ask":
        ans = _ask_yes_no(f"[traceflex] correct {ctx.name} {what}? [y/N] ")
        if ans is None:
            do, how = eff_tot > thr, "auto (no terminal to ask)"
        else:
            do, how = ans, "user"
    rec.update(applied=bool(do), decision=how, rot_applied=bool(do and sig_rot), effect_total=eff_tot)
    print(f"[traceflex] {ctx.name}: {'corrected ' + what if do else 'not corrected'} ({how}"
          f"{'; threshold %.2f%%' % (100 * thr) if how.startswith('auto') else ''})")
    # width (defocus) check: measured, not modelled; flag beyond the tolerable change
    tol = float(getattr(p, "width_tolerance", 0.01))
    wtol = tr.tolerable_width(glm, coeffs, method=meth, tol=tol, lower=lo, upper=hi)
    wr = r["width_ratio"]
    we = np.asarray(r.get("width_err", np.full(wr.shape, np.nan)), float)
    fin = np.isfinite(wr)
    # beyond the tolerable change by more than twice the measurement error
    flagged = np.where(fin & np.isfinite(we) & (np.abs(wr - 1.0) - 2.0 * we > wtol))[0]
    rec["width_err"] = we
    rec.update(width_tol=wtol, flagged=flagged)
    if not fin.any():
        print(f"[traceflex] {ctx.name}: profile widths not measured (the sky lines are too faint "
              f"in every fiber); tolerable change +-{100 * wtol:.1f}% (effect {100 * tol:.1f}% on {meth})")
        ctx.img = _record_traceflex(ctx, ctx.img, rec)
        return ctx.img
    med = float(np.nanmedian(wr))
    print(f"[traceflex] {ctx.name}: profile width / flat width median {med:.3f} over {int(fin.sum())} "
          f"fibers (median error {100 * float(np.nanmedian(we)) if np.isfinite(we).any() else float('nan'):.1f}%); "
          f"tolerable change +-{100 * wtol:.1f}% (effect {100 * tol:.1f}% on {meth}), flagged beyond it "
          f"by more than twice the error"
          + (f"; {flagged.size} fiber(s) beyond it: "
             + ", ".join(f"{i + 1} ({wr[i]:.2f})" for i in flagged[:15])
             + (" ..." if flagged.size > 15 else "")
             + " -- exclude them ('fiber, exclude') or shrink their apertures in "
               "extract.aperture_file" if flagged.size else ""))
    ctx.img = _record_traceflex(ctx, ctx.img, rec)
    return ctx.img


def _applied_shift(img):
    """The trace shift the traceflex stage asks the extraction to apply, as
    ``(a, theta, x0)``: the traces move by ``a + theta * (x - x0)`` rows at
    column x; (0, 0, 0) when none."""
    h = getattr(img, "header", None)
    try:
        if h is not None and bool(h.get("TRREGAPP", False)) and "TRREGOFF" in h:
            if bool(h.get("TRREGRAP", False)) and "TRREGA0" in h and "TRREGROT" in h:
                return float(h["TRREGA0"]), float(h["TRREGROT"]), float(h.get("TRREGRX0", 0.0))
            return float(h["TRREGOFF"]), 0.0, 0.0
    except (TypeError, ValueError):
        pass
    return 0.0, 0.0, 0.0


def _registered_coeffs(ctx, coeffs):
    """The traces to extract this frame with: the trace solution moved by the
    offset (and the rotation, when significant) the traceflex stage measured,
    when it decided to correct it. The trace polynomials get ``a - theta * x0``
    on their constant and ``theta`` on their linear coefficient."""
    a, th, x0 = _applied_shift(ctx.img)
    if a == 0.0 and th == 0.0:
        return coeffs
    out = np.asarray(coeffs, float).copy()
    if th != 0.0 and out.shape[1] < 2:
        out = np.column_stack([np.zeros(len(out)), out])
    out[:, -1] += a - th * x0
    if th != 0.0:
        out[:, -2] += th
        print(f"[extract] traces moved by {a:+.3f} rows at column {x0:.0f} and rotated by "
              f"{th * 1e3:+.4f} rows per 1000 columns (trace flexure, traceflex stage)")
    else:
        print(f"[extract] traces moved by {a:+.3f} rows (trace flexure, traceflex stage)")
    return out


def _record_traceflex(ctx, prod, rec):
    """Header cards, history line and the per-fiber QA table of the trace
    flexure measurement and width check, on ``prod`` (the frame's image)."""
    if rec is None or prod is None:
        return prod
    h = prod.header
    try:
        h["TRREGN"] = (int(rec["n_lines"]), "sky lines used for trace flexure")
        if rec["offset"] is not None:
            h["TRREGOFF"] = (round(float(rec["offset"]), 4), "trace offset from flat (rows)")
            if rec["offset_err"] is not None:
                h["TRREGERR"] = (round(float(rec["offset_err"]), 4), "trace offset error (rows)")
            h["TRREGXT"] = (round(float(rec["effect"]), 5), "expected cross-talk change")
            m = rec.get("measure") or {}
            if m.get("rotation") is not None:
                h["TRREGA0"] = (round(float(m["offset0"]), 4), "offset at TRREGRX0, line fit (rows)")
                h["TRREGROT"] = (float("%.4e" % m["rotation"]), "trace rotation (rows/col = rad)")
                h["TRREGRER"] = (float("%.4e" % m["rotation_err"]), "trace rotation error")
                h["TRREGRX0"] = (int(m["x0"]), "reference column of rotation")
                h["TRREGRSG"] = (bool(m["rotation_significant"]), "rotation significant")
                h["TRREGRAP"] = (bool(rec.get("rot_applied")), "rotation corrected")
                if rec.get("rot_effect") is not None:
                    h["TRREGRXT"] = (round(float(rec["rot_effect"]), 5), "rotation change at frame ends")
                    h["TRREGDXS"] = (round(float(rec["rot_dx"]), 4), "rotation shift along disp. (px)")
        h["TRREGAPP"] = (bool(rec["applied"]), "trace offset corrected")
        h["TRREGHOW"] = (str(rec["decision"])[:40], "trace flexure decision")
        if rec["width_tol"] is not None:
            wr = rec["width_ratio"]
            h["TRWIDMED"] = (round(float(np.nanmedian(wr)), 4), "median profile width / flat")
            h["TRWIDTOL"] = (round(float(rec["width_tol"]), 4), "tolerable width change")
            h["TRWIDNFL"] = (int(rec["flagged"].size), "fibers beyond tolerable width")
            if rec["flagged"].size:
                h["TRWIDFL"] = (",".join(str(i + 1) for i in rec["flagged"])[:50],
                                "width-flagged fibers")
    except Exception:
        pass
    off = rec["offset"]
    m = rec.get("measure") or {}
    rtxt = ""
    if off is not None and m.get("rotation") is not None:
        rtxt = (f", rotation {m['rotation'] * 1e3:+.4f} +- {m['rotation_err'] * 1e3:.4f} rows per 1000 "
                f"columns ({'corrected' if rec.get('rot_applied') else 'not corrected'})")
    prod = prod.log("trace flexure: "
                  + ("no sky lines" if off is None else
                     f"offset {off:+.3f} rows from {rec['n_lines']} sky lines{rtxt}, expected cross-talk "
                     f"change {100 * rec['effect']:.2f}%, {'corrected' if rec['applied'] else 'not corrected'}"
                     f" ({rec['decision']}); width check: {rec['flagged'].size} fiber(s) beyond "
                     f"+-{100 * (rec['width_tol'] or 0):.1f}%"))
    if off is not None:
        try:
            path = os.path.join(ctx.out, f"{ctx.name}_tracereg.csv")
            with open(path, "w") as fh:
                fh.write(f"# fibra trace flexure of {ctx.name}: offset {off:+.4f} rows, "
                         f"corrected {rec['applied']} ({rec['decision']}); tolerable width change "
                         f"{rec['width_tol']:.4f}\n")
                fh.write("fiber,width_ratio,width_err,flagged\n")
                fl = set(int(i) for i in rec["flagged"])
                we = rec.get("width_err")
                for i, w in enumerate(rec["width_ratio"]):
                    e = float(we[i]) if we is not None else float("nan")
                    fh.write(f"{i + 1},{w:.4f},{e:.4f},{int(i in fl)}\n")
        except Exception as e:
            print(f"[traceflex] QA table not written ({e})")
        try:                       # the offset at each sky line and the fitted line
            path = os.path.join(ctx.out, f"{ctx.name}_tracereg_lines.csv")
            cols, per = np.asarray(m.get("columns", [])), np.asarray(m.get("per_column", []))
            used = np.asarray(m.get("line_used", np.ones(per.size, bool)), bool)
            with open(path, "w") as fh:
                if m.get("rotation") is not None:
                    fh.write(f"# offset {m['offset0']:+.4f} rows at column {m['x0']}, rotation "
                             f"{m['rotation']:+.4e} +- {m['rotation_err']:.4e} rows per column\n")
                fh.write("column,offset,line_fit,used\n")
                for k, (c, o) in enumerate(zip(cols, per)):
                    lf = (m["offset0"] + m["rotation"] * (c - m["x0"])) if m.get("rotation") is not None else off
                    fh.write(f"{int(c)},{o:.4f},{lf:.4f},{int(used[k]) if used.size == per.size else 1}\n")
        except Exception as e:
            print(f"[traceflex] line table not written ({e})")
    return prod


def _apply_exclusions(rss, apset):
    """Mask the fibers excluded in the aperture table."""
    ex = sorted(getattr(apset, "excluded", ()) or ())
    if not ex or rss is None:
        return rss
    nf = rss.flux.shape[0]
    m = np.zeros(rss.flux.shape, bool) if rss.mask is None else np.asarray(rss.mask, bool).copy()
    ex = [i for i in ex if 0 <= i < nf]
    m[ex, :] = True
    rss.mask = m
    try:
        rss.header["EXCLFIB"] = (",".join(str(i + 1) for i in ex)[:50], "excluded fibers")
    except Exception:
        pass
    return rss.log(f"excluded fibers (aperture table): {', '.join(str(i + 1) for i in ex)}")


def _extract(ctx):
    from .core import extract as cext
    p = ctx.cfg.extract
    ctx.coeffs = _ensure_trace(ctx)
    from .core.detproc import frame_gain
    gain = frame_gain(ctx.img, float(getattr(ctx.spec, "gain", 1.0) or 1.0))
    rdnoise = float(getattr(ctx.spec, "read_noise", 3.5) or 3.5)
    apset, aploss = _aperture_setup(ctx, ctx.coeffs)
    glm = None
    if _joint_gl_on(p) or _joint_kernel_on(p):
        glm = _joint_profile_model(ctx)
        if glm is None:
            print("[extract] joint G+L / kernel needs a flat; falling back to the legacy joint "
                  "(extract.joint_model: legacy)")
        elif len(glm) != len(ctx.coeffs):
            raise ValueError(f"[extract] joint {p.joint_model}: the profile model has {len(glm)} traces, the "
                             f"science trace {len(ctx.coeffs)}; trace from the flat "
                             f"(extract.trace_source: flat) or fix the trace detection")
    pmodel = None if glm is not None else profile_model_for(ctx, ctx.coeffs, ctx.img.data.shape[1])
    sci_coeffs = _registered_coeffs(ctx, ctx.coeffs)
    ctx.rss = cext.extract_fibres(ctx.img, sci_coeffs, method=p.method, lower=p.lower,
                                  upper=p.upper, clip_neighbours=p.clip_neighbours,
                                  fwhm=p.fwhm, neighbours=p.neighbours,
                                  gain=gain, read_noise=rdnoise, profile_model=pmodel,
                                  **_bg_kwargs(p),
                                  saturation=p.saturation, clean=p.clean,
                                  lsigma=p.lsigma, usigma=p.usigma, fibermap=ctx.fm,
                                  apertures=apset, aploss=None, gl_model=glm,
                                  joint_opts=joint_opts(p) if glm is not None else None)
    # a joint extraction already removes the neighbours' light: the boxcar
    # cross-talk correction (crosstalk.pinhole) on top would remove it twice
    is_joint = str(p.method) == "joint"
    if is_joint and (ctx.cfg.crosstalk.pinhole or "").strip() and \
            getattr(ctx.cfg.crosstalk, "enabled", True) and not getattr(ctx, "_xt_noted", False):
        ctx._xt_noted = True
        print("[extract] cross-talk correction not applied to the science: the joint extraction "
              "already deconvolves the neighbours (crosstalk.pinhole is ignored)")
    ctx.rss = _post_extract(ctx, ctx.rss, sci_coeffs, apset, aploss, crosstalk=not is_joint)
    ctx.rss = _apply_exclusions(ctx.rss, apset)
    try:                           # the trace shift used, so a reused product can be checked
        a_, th_, x0_ = _applied_shift(ctx.img)
        ctx.rss.header["TRSHIFT"] = (round(a_, 4), "trace shift used (rows)")
        ctx.rss.header["TRSHROT"] = (float("%.4e" % th_), "trace rotation used (rows/col)")
        ctx.rss.header["TRSHX0"] = (int(x0_), "reference column of TRSHROT")
    except Exception:
        pass
    _write_aperture_fractions(ctx, ctx.rss, ctx.name)
    if glm is not None:
        _write_joint_diag(ctx, ctx.rss, ctx.name)
    # Extract the flat and arc with the SAME trace, so running `extract` (full or
    # part run) also produces their RSS products -- consumed by flatfield/wavecal
    # and by the wavecal preview. rebuild=True forces a fresh extraction matching
    # the current extract parameters; the cache makes it run once per run, and the
    # downstream stages then reuse the cached/saved products automatically.
    _ensure_flat_rss(ctx, rebuild=True)
    _ensure_arc_rss(ctx, rebuild=True)
    return ctx.rss


def load_identify_lines(path):
    """Parse a user identify file (``pixel  wavelength`` per line, ``#``
    comments) -> ``(pixels, wavelengths)`` float arrays, or ``None`` when the
    path is empty/missing/unreadable/too short. Pure and testable."""
    import numpy as _np
    if not path:
        return None
    try:
        arr = _np.loadtxt(str(path), ndmin=2)
    except Exception:
        return None
    if arr.ndim != 2 or arr.shape[1] < 2 or arr.shape[0] < 2:
        return None
    return arr[:, 0].astype(float), arr[:, 1].astype(float)


def _wavecal(ctx):
    from .core import wavecal as cwc
    p = ctx.cfg.wavecal
    # Arc source: prefer an arc that has already been extracted (the extract
    # step's <out>/arc_rss.fits, or an explicit paths.arc) and fall back to
    # boxcar-extracting the raw arc only when no extracted arc exists. See
    # _ensure_arc_rss for the full precedence.
    arc_rss = _ensure_arc_rss(ctx)
    if ctx.rss is None or arc_rss is None or not p.linelist:
        return None
    _res = cwc.calibrate(arc_rss, ctx.rss, linelist=p.linelist, kind=p.kind,
                            order=p.order, cdelt=p.cdelt, cdsearch=p.cdsearch,
                            min_snr=p.min_snr, fwhm=p.fwhm, reidentify_mode=p.reidentify_mode,
                            reidentify_window=p.reidentify_window,
                            reidentify_max_shift=p.reidentify_max_shift,
                            reidentify_nlost=p.reidentify_nlost,
                            reidentify_trace=p.reidentify_trace,
                            flux_conserve=p.flux_conserve, interp=p.interp,
                            output_sampling=p.output_sampling, output_w1=p.output_w1,
                            output_w2=p.output_w2, output_dw=p.output_dw,
                            output_nw=p.output_nw, nsinc=p.nsinc,
                            save_wave_ext=p.save_wave_ext,
                            wmin=p.wmin, wmax=p.wmax, identify_method=p.identify_method,
                            cddir=int(getattr(p, "cddir", 0)),
                            ref_ap=(int(p.ref_ap) if getattr(p, "ref_ap", -1) is not None
                                    and int(getattr(p, "ref_ap", -1)) >= 0 else None),
                            ref_lines=load_identify_lines(
                                getattr(p, "identify_lines", "")),
                            return_arc=bool(p.save_arc))
    if p.save_wave_ext:
        wm = getattr(_res[0] if p.save_arc else _res, "native_wavemap", None)
        if wm is not None:
            try:
                from astropy.io import fits
                h = fits.Header()
                h["COMMENT"] = "fibra: wavelength (A) of every detector pixel, per fiber (wavecal solutions)"
                fits.PrimaryHDU(np.asarray(wm, np.float64), header=h).writeto(
                    os.path.join(ctx.out, f"{ctx.name}_wavemap.fits"), overwrite=True)
            except Exception as e:
                print(f"[wavecal] wavelength map not written: {e}")
    if p.save_arc:
        ctx.rss, arc_cal = _res
        # the wavelength-calibrated ARC, on a grid identical to the science: it
        # can be combined and cubed exactly like the science to give an arc cube
        # whose WAVE axis matches by construction
        ap = os.path.join(ctx.out, "arc_rss_wcal.fits")
        os.makedirs(os.path.dirname(os.path.abspath(ap)), exist_ok=True)
        arc_cal.write(ap)
        print(f"[wavecal] wavelength-calibrated arc -> {ap} {arc_cal.flux.shape}")
    else:
        ctx.rss = _res
    return ctx.rss


def _flexure(ctx):
    from .core import flexure as cflex
    if ctx.rss is None or not ctx.cfg.flexure.enable:
        return None
    p = ctx.cfg.flexure
    is_sky = None
    if p.use_sky_only and ctx.fm is not None:
        sm = ctx.fm.sky_mask()
        is_sky = sm if sm.any() else None      # no sky fibers -> use all fibers
    try:
        ctx.rss = cflex.correct_flexure(ctx.rss, is_sky=is_sky,
                                        max_shift=p.max_shift, search=p.search,
                                        sky_lines=(list(p.sky_lines) if getattr(p, "sky_lines", None)
                                                   else cflex.DEFAULT_SKY_LINES))
        return ctx.rss
    except ValueError:
        return None


def _flat_master(ctx, flat_rss=None):
    """Build the normalised master flat in detector-pixel space: take the
    extracted flat (reused from the extract step's flat_rss.fits when present,
    else boxcar-extracted from the raw flat) and run normalise_flat on it.
    ``flat_rss`` overrides the resolved flat (used to pass the
    illumination-corrected flat in). Returns an RSS or None when no flat frame
    is configured."""
    from .core import flatnorm as cfn
    p = ctx.cfg.flatnorm
    if flat_rss is None:
        flat_rss = _ensure_flat_rss(ctx)
    if flat_rss is None:
        return None
    return cfn.normalise_flat(flat_rss, method=p.method, order=p.order, sigma=p.sigma,
                              iters=p.iters, edge_cut=p.edge_cut,
                              apply_throughput=p.apply_throughput,
                              throughput_reference=p.throughput_reference)


def _illum_correct(ctx, rss):
    """Apply the configured illumination correction to ``rss`` (the extracted
    flat in flat-field mode, or the science in legacy mode). Returns the
    corrected RSS."""
    from .containers import RSS
    from .core import illum as cil
    ip = ctx.cfg.illum
    if ip.source == "none":
        return rss
    # the extracted flat carries whatever fiber map the extraction attached,
    # which often lacks the CSV illumination column. Fall back to the run's
    # configured fiber map so source='fibermap' works on the flat as it does
    # on the science.
    if ip.source == "fibermap" and ctx.fm is not None:
        cur = getattr(getattr(rss, "fibermap", None), "extra", None) or {}
        if ip.csv_column not in cur and ip.csv_column in (getattr(ctx.fm, "extra", None) or {}):
            n_fm = len(np.atleast_1d(ctx.fm.trace))
            if n_fm == rss.flux.shape[0]:
                rss = RSS(flux=rss.flux, var=rss.var, mask=rss.mask,
                          wavelength=rss.wavelength, fibermap=ctx.fm,
                          header=rss.header.copy())
                print(f"[illum] using the configured fiber map for "
                      f"'{ip.csv_column}' (the extracted flat carried none)")
    need_flat = ip.source in ("flat", "flat_sky") or ip.model == "smooth"
    flat_rss = RSS.read(ip.flat_path) if (need_flat and ip.flat_path
                                          and os.path.exists(ip.flat_path)) else None
    sky_rss = RSS.read(ip.sky_path) if (ip.source == "flat_sky" and ip.sky_path
                                        and os.path.exists(ip.sky_path)) else None
    # illum.gray_from_sky is not applied here: the frame corrected here is the
    # extracted flat (or, in legacy mode, the science before wavelength
    # calibration); the sky-line factors are measured and applied to each
    # science frame in the skysub stage (_sky_gray)
    return cil.apply_illumination(rss, source=ip.source, column=ip.csv_column,
                                  flat_rss=flat_rss, sky_rss=sky_rss,
                                  model=ip.model,
                                  surface_order_fiber=ip.surface_order_fiber,
                                  surface_order_wave=ip.surface_order_wave,
                                  surface_sigma=ip.surface_sigma,
                                  min_throughput=ip.min_throughput,
                                  shrinkage=ip.shrinkage)


def _save_master_flat(ctx, master):
    """Write the master flat once per run as a shared diagnostic (master_flat.fits),
    NOT per object frame. Non-fatal."""
    if getattr(ctx, "_master_flat_saved", False):
        return
    try:
        master.write(os.path.join(ctx.out, "master_flat.fits"))
        ctx._master_flat_saved = True
    except Exception:
        pass


def _flatfield(ctx):
    """Fiber flat-field (one stage) performing BOTH corrections, in order:

      1. **illumination correction** of the extracted flat -- the lamp/dome does
         not illuminate the fibers the way the sky does, so the raw flat's
         fiber-to-fiber levels are corrected first (``illum.source``);
      2. **flat normalisation** -- each fiber of the corrected flat is divided by
         its own smooth continuum (removing the lamp's spectral shape) and the
         relative throughput is re-imposed, giving the master flat;
      3. the science is divided by that master flat -> the ``_ff`` product.

    Doing the illumination correction BEFORE the normalisation matters: the
    throughput profile of step 2 is derived from the per-fiber continuum fits, so
    it only describes the true on-sky fiber response if the flat has already been
    illumination-corrected. The master flat is a shared calibration intermediate
    (saved once as master_flat.fits), never a per-object product.

    With ``flatnorm.target = 'science'`` this falls back to the legacy in-place
    self-normalisation of the science (no separate flat)."""
    from .core import flatnorm as cfn
    if ctx.rss is None:
        return None
    p = ctx.cfg.flatnorm

    def _legacy():                              # self-normalise the science in place
        rss = ctx.rss
        try:
            rss = _illum_correct(ctx, rss)      # step 1 also applies in legacy mode
        except ValueError as e:
            print(f"[flatfield] WARNING: illumination correction NOT applied ({e})")
        return cfn.normalise_flat(rss, method=p.method, order=p.order, sigma=p.sigma,
                                  iters=p.iters, edge_cut=p.edge_cut,
                                  apply_throughput=p.apply_throughput,
                              throughput_reference=p.throughput_reference)

    if p.target != "flat":
        return _legacy()
    flat_rss = _ensure_flat_rss(ctx)
    if flat_rss is None:
        print("[flatfield] target=flat but no flat frame (flatnorm.flat_path / "
              "extract.trace_flat); self-normalising the science instead.")
        return _legacy()
    try:                                        # step 1: illum-correct the RAW flat
        flat_rss = _illum_correct(ctx, flat_rss)
    except ValueError as e:
        print(f"[flatfield] WARNING: illumination correction NOT applied to the "
              f"flat ({e}). The master flat will carry the lamp's illumination "
              f"pattern, so fiber-to-fiber throughput stays only partly corrected.")
    master = _flat_master(ctx, flat_rss)        # step 2: normalise the corrected flat
    _save_master_flat(ctx, master)
    try:
        return cfn.divide_by_flat(ctx.rss, master,   # step 3: divide the science -> _ff
                                  propagate_flat_var=ctx.cfg.flatnorm.propagate_flat_var)
    except ValueError as e:
        print(f"[flatfield] {e}")               # ran after wavecal -> skip rather than corrupt
        return None


def _skysub_flat(ctx):
    """Per-row throughput from the extracted flat, for zoning='throughput'
    (None when that zoning is not selected or no flat_rss.fits exists)."""
    p = ctx.cfg.skysub
    from .core import skysub as csky
    try:
        zoning, zone_by = csky.normalize_zoning(p.zoning, getattr(p, "zone_by", "nt"))
    except ValueError:
        return None
    if zoning != "auto" or zone_by != "throughput" or str(p.zone_column or "").strip():
        return None
    path = os.path.join(ctx.out, "flat_rss.fits")
    if not os.path.exists(path):
        return None
    try:
        from .containers import RSS
        f = RSS.read(path)
        n = int(np.asarray(ctx.rss.flux).shape[0])
        if int(np.asarray(f.flux).shape[0]) != n:
            print(f"[skysub] flat_rss.fits has {np.asarray(f.flux).shape[0]} rows, the "
                  f"frame {n}; not used for throughput zoning")
            return None
        return np.nanmedian(np.asarray(f.flux, float), axis=1)
    except Exception as exc:
        print(f"[skysub] flat_rss.fits unreadable for throughput zoning: {exc}")
        return None


def _sky_gray(ctx):
    """illum.gray_from_sky: per-fiber gray factors from the frame's own sky
    lines, measured on the wavelength-calibrated (and flexure-corrected)
    science and divided out (flux / g, variance / g^2) before the sky is
    subtracted, on top of the flat field and the fiber-map illumination
    correction. The sky-fiber throughput can differ from the flat's by tens of
    per cent and changes along the track; the sky continuum and the line model
    are measured on the sky fibers, so that difference would appear as a sky
    residual in every fiber. Factors and summary are recorded in the header
    (SKYGRAY, SKYGNL, SKYGSKY, SKYGOBJ, SKYGLO, SKYGHI, SKYGSCT) and in
    <frame>_skygray.csv."""
    from .core import illum as cil
    ip = ctx.cfg.illum
    if not getattr(ip, "gray_from_sky", False) or ctx.rss is None:
        return
    rss = ctx.rss
    sky = None
    if ctx.fm is not None:
        try:
            sm = np.asarray(ctx.fm.sky_mask(), bool)
            if sm.size == rss.n_fiber and sm.any():
                sky = sm
        except Exception:
            sky = None
    if sky is None and rss.fibermap is not None and getattr(rss.fibermap, "is_sky", None) is not None:
        sm = np.asarray(rss.fibermap.is_sky, bool)
        sky = sm if sm.size == rss.n_fiber and sm.any() else None
    try:
        g, cols = cil.gray_from_skylines(rss, is_sky=sky, nlines=int(ip.sky_nlines),
                                         return_lines=True)
    except Exception as e:
        print(f"[skysub] gray_from_sky skipped: {e}")
        return
    if not cols:
        print("[skysub] gray_from_sky: no sky line found; factors not applied")
        return
    w = rss.wavelength
    wl = []
    try:
        w1 = np.asarray(w, float) if w is not None else None
        if w1 is not None:
            w1 = w1 if w1.ndim == 1 else np.nanmedian(w1, axis=0)
            wl = [float(w1[c]) for c in cols]
    except Exception:
        wl = []
    ctx.rss = cil.apply_sky_gray(rss, g)
    h = ctx.rss.header
    obj = ~sky if sky is not None else np.ones(g.size, bool)
    sky_med = float(np.median(g[sky])) if sky is not None else float("nan")
    obj_med = float(np.median(g[obj])) if obj.any() else float("nan")
    with np.errstate(all="ignore"):
        sct = float(1.4826 * np.median(np.abs(g[obj] - obj_med))) if obj.any() else float("nan")
    h["SKYGRAY"] = (True, "skysub: divided by sky-line gray factors")
    h["SKYGNL"] = (len(cols), "skysub: sky lines used for the gray factors")
    if sky is not None:
        h["SKYGSKY"] = (round(sky_med, 4), "skysub: median gray factor, sky fibers")
    h["SKYGOBJ"] = (round(obj_med, 4), "skysub: median gray factor, object fibers")
    h["SKYGLO"] = (round(float(np.min(g)), 4), "skysub: smallest gray factor")
    h["SKYGHI"] = (round(float(np.max(g)), 4), "skysub: largest gray factor")
    h["SKYGSCT"] = (round(sct, 4), "skysub: robust scatter, object fibers")
    if wl:
        h["SKYGWL"] = (",".join(f"{v:.1f}" for v in wl)[:60], "skysub: gray sky lines (A)")
    try:
        path = os.path.join(ctx.out, f"{ctx.name}_skygray.csv")
        with open(path, "w") as fh:
            fh.write("fiber,factor,is_sky\n")
            for i, v in enumerate(g):
                fh.write(f"{i + 1},{v:.5f},{int(bool(sky[i])) if sky is not None else 0}\n")
    except Exception as e:
        print(f"[skysub] gray factors not written: {e}")
    blocks = ""
    if sky is not None:
        idx = np.where(sky)[0]
        runs = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
        big = [r for r in runs if r.size >= 3]
        if len(big) >= 2:
            blocks = "; sky bundles " + ", ".join(
                f"fibers {r[0] + 1}-{r[-1] + 1} {np.median(g[r]):.3f}" for r in big)
    print(f"[skysub] gray factors from {len(cols)} sky lines"
          + (f" ({', '.join(f'{v:.1f}' for v in wl)} A)" if wl else "")
          + (f": sky fibers {sky_med:.3f}" if sky is not None else ":")
          + f", object fibers {obj_med:.3f} (scatter {100 * sct:.1f}%), range "
          f"{np.min(g):.3f}-{np.max(g):.3f}{blocks}; divided out before the sky subtraction")


def _skysub(ctx):
    from .core import skysub as csky
    if ctx.rss is None:
        ctx.skip_reason = ("no extracted/wavelength-calibrated RSS available for "
                           "this frame — run the preceding stages (or check that "
                           "their cached products are in the output dir)")
        return None
    _sky_gray(ctx)
    p = ctx.cfg.skysub
    if str(getattr(p, "method", "zones")) == "sky_frame":
        from .containers import RSS
        path = (p.sky_frame or "").strip()
        if not path or not os.path.exists(path):
            ctx.skip_reason = f"skysub.method = sky_frame but skysub.sky_frame is not found: {path!r}"
            return None
        try:
            ctx.rss = csky.subtract_sky_frame(
                ctx.rss, RSS.read(path), scale_order=int(p.sky_scale_order),
                continuum_order=p.continuum_order, continuum_type=p.continuum_type,
                continuum_sigma=p.continuum_sigma, continuum_iters=p.continuum_iters,
                line_threshold=p.line_threshold, line_grow=p.line_grow,
                subtract_sky_continuum=p.subtract_sky_continuum,
                wave_mask=csky.parse_wave_mask(p.mask))
            return ctx.rss
        except ValueError as e:
            ctx.skip_reason = str(e)
            return None
    try:
        ctx.rss = csky.subtract_sky(ctx.rss, fibermap=ctx.fm, spectrograph=ctx.spec,
                                    zoning=p.zoning, num_zones=p.num_zones,
                                    continuum_order=p.continuum_order,
                                    continuum_type=p.continuum_type,
                                    continuum_sigma=p.continuum_sigma,
                                    skyline_order=p.skyline_order,
                                    skyline_use_all=p.skyline_use_all,
                                    skyline_use_all_by_zone=p.skyline_use_all_by_zone,
                                    master_iterations=p.master_iterations,
                                    master_sigma=p.master_sigma,
                                    min_sky_per_zone=p.min_sky_per_zone,
                                    split_nt_sign=p.split_nt_sign,
                                    subtract_model=p.subtract_model,
                                    line_high_sigma=p.line_high_sigma,
                                    line_low_sigma=p.line_low_sigma,
                                    line_clip_iter=p.line_clip_iter,
                                    ivar_weight=p.ivar_weight,
                                    continuum_iters=p.continuum_iters,
                                    subtract_sky_continuum=p.subtract_sky_continuum,
                                    line_threshold=p.line_threshold,
                                    line_grow=p.line_grow,
                                    continuum_order_by_zone=p.continuum_order_by_zone,
                                    skyline_order_by_zone=p.skyline_order_by_zone,
                                    nt_per_arcsec=(p.nt_per_arcsec or None),
                                    use_sky_fibers=p.use_sky_fibers,
                                    n_sky_groups=p.n_sky_groups,
                                    wave_mask=csky.parse_wave_mask(p.mask),
                                    zone_by=p.zone_by,
                                    zone_column=p.zone_column, zone_center=p.zone_center,
                                    zone_edges=p.zone_edges,
                                    zone_flux_window=p.zone_flux_window,
                                    zone_sky_assign=p.zone_sky_assign,
                                    flat=_skysub_flat(ctx),
                                    sky_combine=p.sky_combine,
                                    sky_combine_by_zone=p.sky_combine_by_zone,
                                    sky_clip_center=p.sky_clip_center,
                                    sky_clip_scale=p.sky_clip_scale,
                                    sky_clip_combine=p.sky_clip_combine,
                                    sky_nlow=p.sky_nlow, sky_nhigh=p.sky_nhigh,
                                    master_source=p.master_source,
                                    master_source_by_zone=p.master_source_by_zone,
                                    skyline_model=p.skyline_model,
                                    skyline_model_by_zone=p.skyline_model_by_zone)
        return ctx.rss
    except ValueError as e:
        ctx.skip_reason = str(e) or "sky subtraction raised ValueError"
        return None


def _stdcor(ctx):
    from .core import stdcor as cstd
    if ctx.rss is None:
        return None
    p = ctx.cfg.stdcor
    try:
        return cstd.extract_standard(ctx.rss, fibermap=ctx.fm, n_bins=p.n_bins, fix_fwhm=p.fix_fwhm,
                                     flux_estimator=p.flux_estimator,
                                     alpha_multiple=p.alpha_multiple,
                                     moffat_beta=getattr(p, "moffat_beta", 2.0))
    except (ValueError, RuntimeError):
        return None


def _fluxcal(ctx):
    from .containers import Spectrum
    from .core import fluxcal as cfx
    if ctx.rss is None:
        return None
    p = ctx.cfg.fluxcal
    if ctx.sens is None:
        if not ctx.std_path:
            ctx.skip_reason = "no standard-star 1-D spectrum (set fluxcal.standard, or pass --std)"
            return None
        if not os.path.exists(ctx.std_path):
            ctx.skip_reason = f"standard spectrum not found: {ctx.std_path}"
            return None
        if not p.catalog:
            ctx.skip_reason = "no reference catalog (set fluxcal.catalog)"
            return None
        from .cli import _read_std
        ctx.std_spec = Spectrum(**_read_std(ctx.std_path))
        ctx.sens, info = cfx.build_sensitivity(
            ctx.std_spec, catalog=p.catalog, extinction=p.extinction,
            telescope_diameter_m=p.telescope_diameter_m, function=p.function,
            order=p.order, low_reject=p.low_reject, high_reject=p.high_reject,
            niter=p.niter, band_width=p.band_width,
            catalog_scale=p.catalog_scale, catalog_units=p.catalog_units,
            sample_step=p.sample_step, sample_exclude=p.sample_exclude)
        ctx.sens_wave = info["wave"]          # standard's grid (for resampling onto science)
        ctx.ext_curve = info["extinction"]
    ctx.rss = cfx.apply_flux_calibration(ctx.rss, ctx.sens, sens_wave=ctx.sens_wave,
                                         extinction=p.extinction,
                                         telescope_area=cfx.telescope_area_cm2(
                                             p.telescope_diameter_m))
    return ctx.rss


def _telluric(ctx):
    from .containers import Spectrum
    from .core import telluric as ctel
    if ctx.rss is None:
        return None
    tp = ctx.cfg.telluric
    if tp.source == "standard" and ctx.std_spec is None:
        if ctx.std_path and os.path.exists(ctx.std_path):
            from .cli import _read_std
            ctx.std_spec = Spectrum(**_read_std(ctx.std_path))
        else:
            return None
    try:
        ctx.rss = ctel.correct_telluric(ctx.rss, source=tp.source, std=ctx.std_spec,
                                        transmission_path=tp.transmission_path,
                                        fit_order=tp.fit_order, floor=tp.floor,
                                        sky_bridge=tp.sky_bridge,
                                        airmass_scaling=bool(getattr(tp, "airmass_scaling", True)),
                                        beta_o2=float(getattr(tp, "beta_o2", 0.55)),
                                        beta_h2o=float(getattr(tp, "beta_h2o", 0.60)),
                                        fit_water=bool(getattr(tp, "fit_water", False)),
                                        airmass_keyword=str(getattr(tp, "airmass_keyword", "AIRMASS")),
                                        file_airmass=float(getattr(tp, "file_airmass", 0.0) or 0.0),
                                        bands=([tuple(b) for b in tp.bands] if getattr(tp, "bands", None)
                                               else ctel.DEFAULT_BANDS))
        return ctx.rss
    except ValueError:
        return None


def cube_kwargs(cfg):
    """The full :func:`fibra.core.cube.rss_to_cube` keyword set for this config's
    ``cube`` section — one place, shared by the chain stage, the single-RSS
    build, and the combine hook. ``x_min == x_max`` (same for y) means
    automatic extent."""
    p = cfg.cube
    def _lim(a, b):
        a, b = float(a), float(b)
        return (None, None) if a == b else (a, b)
    xmn, xmx = _lim(getattr(p, "x_min", 0.0), getattr(p, "x_max", 0.0))
    ymn, ymx = _lim(getattr(p, "y_min", 0.0), getattr(p, "y_max", 0.0))
    return dict(out_arcsec_per_pixel=p.out_arcsec_per_pixel,
                pixel_shape=str(getattr(p, "pixel_shape", "rectangle")),
                core_diameter_arcsec=p.core_diameter_arcsec, method=p.method,
                gaussian_sigma_arcsec=p.gaussian_sigma_arcsec,
                rlim_arcsec=p.rlim_arcsec,
                objects_only=bool(getattr(p, "objects_only", True)),
                x_min=xmn, x_max=xmx, y_min=ymn, y_max=ymx,
                dar_correct=p.dar_correct, parallactic_angle=p.parallactic_angle,
                ref_wave=(p.ref_wave or None),
                dar_temperature=getattr(p, "dar_temperature", 7.0),
                dar_pressure=getattr(p, "dar_pressure", 600.0),
                dar_water_vapour=getattr(p, "dar_water_vapour", 8.0),
                covariance=p.covariance,
                celestial_wcs=p.celestial_wcs, position_angle=p.position_angle)


def _cube(ctx):
    from .core import cube as ccube
    if ctx.rss is None or ctx.fm is None:
        return None
    ctx.cube = ccube.rss_to_cube(ctx.rss, ctx.fm, plate_scale=ctx.spec.plate_scale,
                                 show_progress=bool(getattr(ctx.cfg.cube, "show_progress", True)),
                                 **cube_kwargs(ctx.cfg))
    return ctx.cube


STAGE_FUNCS: Dict[str, Callable] = {
    "detproc": _detproc, "cosrem": _cosrem, "extract": _extract, "wavecal": _wavecal,
    "flexure": _flexure, "flatfield": _flatfield, "skysub": _skysub, "traceflex": _traceflex,
    "stdcor": _stdcor, "fluxcal": _fluxcal, "telluric": _telluric, "cube": _cube,
}


# ---------------------------------------------------------------------------
# Pure policy: what to do for each stage (testable without any FITS I/O)
# ---------------------------------------------------------------------------
def plan_execution(stages, store, keys, frame, *, from_stage=None, only=None,
                   reuse=False, force=False):
    """Decide, per stage, whether to compute or reuse, and what to seed.

    ``store`` only needs a ``.valid(frame, stage, key) -> bool`` method, so this
    is unit-testable with a trivial fake store.
    Returns ``{"actions": [(stage, "compute"|"reuse")], "seed_stage": s|None,
    "error": msg|None}``.
    """
    run_stages = [s for s in stages if s in STAGE_META]
    if only:
        if only not in run_stages:
            return {"actions": [], "seed_stage": None,
                    "error": f"--only {only!r}: not an enabled stage"}
        sub = [only]
        start_idx = run_stages.index(only)
    elif from_stage:
        if from_stage not in run_stages:
            return {"actions": [], "seed_stage": None,
                    "error": f"--from {from_stage!r}: not an enabled stage"}
        start_idx = run_stages.index(from_stage)
        sub = run_stages[start_idx:]
    else:
        start_idx = 0
        sub = run_stages

    seed_stage = run_stages[start_idx - 1] if start_idx > 0 else None
    seed_note = None
    if seed_stage is not None and not store.valid(frame, seed_stage, keys[seed_stage]):
        # The immediate predecessor has no (valid) product. Several chain stages
        # are conditional no-ops (stdcor on science frames, fluxcal without a
        # standard, telluric without bands in range), so demanding *their*
        # products would make e.g. "--only cube" on a reduction that stopped at
        # skysub impossible. Walk back to the NEAREST stage with a valid
        # product and seed from there, recording what was skipped; it is only
        # an error when nothing valid exists upstream at all.
        fallback = None
        for k in range(start_idx - 2, -1, -1):
            s = run_stages[k]
            if store.valid(frame, s, keys[s]):
                fallback = s
                break
        if fallback is not None:
            skipped = run_stages[run_stages.index(fallback) + 1:start_idx]
            seed_note = (f"seeding {sub[0]!r} from {fallback!r}: no product for "
                         f"{', '.join(repr(x) for x in skipped)}")
            seed_stage = fallback
        elif not force:
            return {"actions": [], "seed_stage": None, "seed_note": None,
                    "error": _seed_diagnosis(store, frame, seed_stage,
                                             keys[seed_stage], sub[0])}

    actions = []
    for s in sub:
        if reuse and store.valid(frame, s, keys[s]):
            actions.append((s, "reuse"))
        else:
            actions.append((s, "compute"))
    return {"actions": actions, "seed_stage": seed_stage, "seed_note": seed_note,
            "error": None}


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------
def adopt_products(cfg, frames=None, stages=None, dry_run=False):
    """Register products already present in the output folder with the index.

    Reuse is driven by an index, not by file names, so products made in another
    folder, under a different target, or before the index existed are invisible
    even when the files sit right there. This walks the folder, matches
    ``<frame><suffix>.fits`` against the known stage suffixes, and records each
    one under the CURRENT parameter key.

    That last part is an assumption, not a verification: nothing in the file
    says which settings produced it. Adopting declares "these were made with my
    current config". If they were not, later stages will silently mix settings,
    so adopt only products you know match, and re-run instead when unsure.
    """
    import glob as _g
    out = cfg.paths.output_dir or "."
    store = ProductStore(out)
    by_suffix = {suf: st for st, (_, suf, _) in STAGE_META.items() if suf}
    calib = {"arc_rss", "flat_rss", "master_flat", "_arc_preview_rss"}
    order = sorted(by_suffix, key=len, reverse=True)
    found, adopted = [], []
    for f in sorted(_g.glob(os.path.join(out, "*.fits"))):
        base = os.path.splitext(os.path.basename(f))[0]
        if base in calib:
            continue
        for suf in order:
            if base.endswith(suf):
                frame, stage = base[:-len(suf)], by_suffix[suf]
                if frame:
                    found.append((frame, stage, f))
                break
    if frames:
        want = set(frames)
        found = [t for t in found if t[0] in want]
    if stages:
        want_s = set(stages)
        found = [t for t in found if t[1] in want_s]
    if not found:
        print(f"[adopt] no recognisable products in {out!r} "
              f"(expected <frame><suffix>.fits with a known stage suffix)")
        return []
    canon = [s for s in cfg.stages if s in STAGE_META]
    keycache = {}
    for frame, stage, path in found:
        if frame not in keycache:
            keycache[frame] = cumulative_keys(frame, canon, cfg)
        key = keycache[frame].get(stage)
        if key is None:
            print(f"[adopt] skipping {os.path.basename(path)}: stage {stage!r} "
                  f"is not in this config's chain")
            continue
        was = store.get(frame, stage)
        state = ("new" if was is None
                 else "re-pointed" if was.get("path") != path
                 else "key updated" if was.get("key") != key else "already valid")
        if state == "already valid":
            continue
        adopted.append((frame, stage, path, state))
        if not dry_run:
            store.put(frame, stage, key, path)
    if dry_run:
        print(f"[adopt] DRY RUN - would adopt {len(adopted)} product(s)")
    for frame, stage, path, state in adopted:
        print(f"[adopt] {os.path.basename(path):45s} -> {frame}::{stage}  ({state})")
    if adopted and not dry_run:
        print(f"[adopt] {len(adopted)} product(s) registered under the CURRENT "
              f"parameter key. Nothing verifies they were made with these "
              f"settings -- if they were not, later stages will mix settings.")
    return adopted


def _seed_diagnosis(store, frame, stage, want_key, start):
    """Explain WHY an upstream product is unusable, not just that it is.

    'Missing or stale' covers three situations that need different fixes, and a
    file sitting in the folder looks identical in all three: the index may have
    no entry for it (produced by a different run or output folder), the entry
    may point at a file that has since moved, or the entry may be valid but
    computed with different parameters. Naming which one, and listing what the
    folder actually holds, turns a dead end into an action.
    """
    import glob as _g
    out = store.out_dir
    entry = store.get(frame, stage)
    lines = [f"cannot start at {start!r}: no usable product for the upstream "
             f"stage {stage!r} of frame {frame!r}."]
    if entry is None:
        lines.append(f"  The product index ({os.path.join(out, '_store.json')}) "
                     f"has no entry for {frame}::{stage}. Files in the folder are "
                     f"NOT picked up on name alone -- they are only reused when "
                     f"this run recorded them, so products made in a different "
                     f"output folder, under a different target, or before the "
                     f"index existed are invisible here.")
    elif not os.path.exists(entry.get("path", "")):
        lines.append(f"  The index points at {entry.get('path')!r}, which does "
                     f"not exist -- the product was moved or deleted after it "
                     f"was written.")
    elif entry.get("key") != want_key:
        lines.append(f"  {os.path.basename(entry.get('path', ''))} exists but was "
                     f"computed with DIFFERENT parameters (recorded key "
                     f"{str(entry.get('key'))[:12]}..., current "
                     f"{str(want_key)[:12]}...), so reusing it would silently "
                     f"mix settings. Re-run that stage, or pass force to accept "
                     f"the stale product.")
    present = sorted(os.path.basename(f) for f in _g.glob(os.path.join(out, "*.fits")))
    lines.append(f"  Searched {out!r} ({len(present)} FITS file(s)"
                 + (f": {', '.join(present[:6])}" + (" ..." if len(present) > 6 else "")
                    if present else " -- the folder is empty") + ").")
    known = _output_frame_prefixes(out)
    if known and frame not in known:
        lines.append(f"  Reduced frames found there: {', '.join(known[:8])}"
                     + (" ..." if len(known) > 8 else "")
                     + f". The frame being run, {frame!r}, is not among them -- "
                       f"check that the input file name matches.")
    lines.append("  Fixes: run from an earlier stage, point paths.output_dir at "
                 "the folder that holds these products, or pass force.")
    return "\n".join(lines)


def _read_product(kind, path):
    from .containers import Image2D, RSS, Cube, Spectrum
    return {"image": Image2D, "rss": RSS, "cube": Cube,
            "spectrum": Spectrum}[kind].read(path)


def _load_into_ctx(ctx, stage, store):
    """Read a cached product and set the matching ctx working attribute."""
    kind, _, attr = STAGE_META[stage]
    entry = store.get(ctx.name, stage)
    prod = _read_product(kind, entry["path"])
    if attr:
        setattr(ctx, attr, prod)
    return prod


def _persist(ctx, store, frame, stage, key, product):
    kind, suffix, _ = STAGE_META[stage]
    path = os.path.join(ctx.out, f"{frame}{suffix}.fits")
    try:
        product.header["FIBRKEY"] = key
        product.header["FIBRSTG"] = stage
    except Exception:
        pass
    product.write(path)
    store.put(frame, stage, key, path)
    return path


def _output_frame_prefixes(out):
    """Frame prefixes that already have at least one fibra product in the output
    directory (derived from the product suffixes). Used to explain a seed-missing
    error: if the frame being run isn't among them, the input frame name probably
    doesn't match what was actually reduced."""
    # Calibration products share the _rss suffix but are not science frames; never
    # report them as frame prefixes (e.g. arc_rss.fits -> spurious "arc").
    calib = {"arc_rss", "flat_rss", "master_flat", "_arc_preview_rss"}
    suffixes = sorted({suf for _, suf, _ in STAGE_META.values()}, key=len, reverse=True)
    prefixes = set()
    for f in glob.glob(os.path.join(out, "*.fits")):
        base = os.path.splitext(os.path.basename(f))[0]
        if base in calib:
            continue
        for suf in suffixes:
            if suf and base.endswith(suf):
                prefixes.add(base[:-len(suf)]); break
    return sorted(p for p in prefixes if p)


def arc_cube_from_arcs(cfg, arc_paths, *, out: str = None, attach_to: str = None,
                       offsets=None, match_grid: bool = True) -> str:
    """Build an ARC cube from wavelength-calibrated arc RSS files.

    ``arc_paths`` are ``arc_rss_wcal.fits`` products -- repeat the same file N
    times to mirror an N-exposure science combine. They are combined and cubed
    through exactly the same path as the science, so the arc cube shares the
    science cube's grid and wavelength axis by construction.

    Writes the arc cube to ``out``. With ``attach_to`` pointing at a science
    cube, the arc cube is added to that file as an ``ARC`` extension (replacing
    any existing one), giving you the arc spectrum of every spaxel alongside the
    data -- measure line widths, check the wavelength solution, or derive a
    resolution yourself, all on the science grid.

    ``match_grid`` (default True, needs ``attach_to``) forces the arc cube onto
    the science cube's EXACT grid: the arc is resampled onto the science WAVE
    axis and gridded with the science cube's spatial limits and spaxel scale.
    This matters because the science cube is rarely on the arc's native grid --
    combine harmonises wavelengths across exposures and later stages trim
    channels -- so without it the two cubes differ in shape. Set it False to
    build the arc on its own grid and see the mismatch reported instead.
    """
    from .containers import RSS, FiberMap
    from .core import combine as ccomb
    from .core import cube as ccube
    from .instrument import get_spectrograph
    from astropy.io import fits

    paths = list(arc_paths)
    if not paths:
        raise ValueError("arc_cube_from_arcs needs at least one arc RSS path")
    rss_list = [RSS.read(p) for p in paths]
    fmaps = [r.fibermap for r in rss_list]
    cand = cfg.paths.fibermap
    fm_cfg, n_cfg = None, None
    if cand and os.path.exists(str(cand)):
        fm_cfg = FiberMap.from_csv(str(cand))
        n_cfg = int(np.atleast_1d(fm_cfg.trace).size)
    for j, r in enumerate(rss_list):
        n_rows = int(np.asarray(r.flux).shape[0])
        f = fmaps[j]
        n_emb = None if f is None else int(np.atleast_1d(f.trace).size)
        if n_emb == n_rows:
            continue                                   # embedded map fits: use it
        # the embedded map is missing or inconsistent with the data (a stale
        # product carrying another setup's map). Fall back to the configured map
        # when THAT one fits the rows, and say so -- otherwise nothing can place
        # these fibers on the sky.
        if n_cfg == n_rows:
            fmaps[j] = fm_cfg
            why = ("carries no fiber map" if f is None
                   else f"carries a {n_emb}-fiber map but has {n_rows} rows "
                        f"(stale product from another setup)")
            print(f"[arc] {os.path.basename(paths[j])} {why}; using "
                  f"paths.fibermap ({os.path.basename(str(cand))}, {n_cfg} fibers) "
                  f"instead")
            continue
        detail = (f"paths.fibermap ({os.path.basename(str(cand))}) describes "
                  f"{n_cfg}" if fm_cfg is not None else "paths.fibermap is not set")
        raise ValueError(
            f"{os.path.basename(paths[j])} has {n_rows} rows but "
            + (f"its embedded fiber map describes {n_emb}, and " if f is not None
               else "")
            + detail + ". Neither map matches the data, so these arc fibers "
            f"cannot be placed on the sky. Point paths.fibermap at the fiber map "
            f"for THIS instrument ({n_rows} fibers), or re-extract the arc so it "
            f"carries a matching map.")
    if offsets is None and attach_to and os.path.exists(str(attach_to)):
        # reuse the science combine's registration so the arc fibers land in the
        # same places: zero offsets would put them on an un-dithered footprint
        # and every spaxel would mean a different patch of sky
        with fits.open(attach_to) as _h:
            _hd = _h[0].header
        got = []
        for i in range(1, len(rss_list) + 1):
            if f"XOFF{i:02d}" in _hd and f"YOFF{i:02d}" in _hd:
                got.append(ccomb.ExposureOffset(float(_hd[f"XOFF{i:02d}"]),
                                                float(_hd[f"YOFF{i:02d}"]),
                                                float(_hd.get(f"SCAL{i:02d}", 1.0))))
        if len(got) == len(rss_list):
            offsets = got
            print(f"[arc] reusing the science combine's registration: "
                  + ", ".join(f"({o.x_offset:+.2f},{o.y_offset:+.2f})" for o in offsets))
        elif len(rss_list) > 1:
            print(f"[arc] WARNING: {os.path.basename(str(attach_to))} carries no "
                  f"XOFFnn/YOFFnn cards (combined before this version), so the arc "
                  f"is built with ZERO offsets. Its spaxels will line up in shape "
                  f"but not on the sky -- pass offsets=... explicitly, or re-run "
                  f"combine to stamp them.")
    if offsets is None:
        offsets = [ccomb.ExposureOffset() for _ in rss_list]
    if len(rss_list) > 1:
        # combine the arcs the way the science was combined (COMBMODE of the
        # product they attach to, else combine.mode); a scatter combination
        # (std / mad) of the science takes the mean of the arcs
        st = ccomb.stack_settings(cfg.combine)
        if attach_to and os.path.exists(str(attach_to)):
            with fits.open(attach_to) as _h:
                _cm = _h[0].header.get("COMBMODE")
            if _cm:
                st["mode"] = str(_cm).strip().lower()
            elif st["mode"] != "append":
                st["mode"] = "append"          # a science product combined before 0.2.5 was appended
        st["mode"] = ccomb.arc_mode(st["mode"])
        arc_rss, fm_out = ccomb.combine_to_rss(rss_list, fmaps, list(offsets), **st)
    else:
        arc_rss, fm_out = rss_list[0], fmaps[0]

    spec = get_spectrograph(cfg.instrument)
    ckw = dict(cube_kwargs(cfg))
    target_wave = None
    if attach_to and match_grid:
        # The science cube is usually NOT on the arc's native grid: combine
        # harmonises wavelengths across exposures and later stages trim
        # channels, so the arc must be resampled onto the science WAVE axis and
        # gridded with the science's spatial limits. Without this the two cubes
        # differ in shape and the ARC extension cannot be attached.
        with fits.open(attach_to) as h:
            tshape = np.asarray(h[0].data).shape
            if "WAVE" in h:
                target_wave = np.asarray(h["WAVE"].data, float)
            thdr = h[0].header.copy()
        if len(tshape) != 3:
            raise ValueError(f"{attach_to} is not a cube (shape {tshape})")
        # pin the output grid to the target's shape whatever its WCS type: a
        # cube written with a celestial WCS has CTYPE1='RA---TAN', so the
        # LINEAR-inversion below does not apply to it, and the arc would
        # otherwise be sized from its own fiber extent.
        ckw["force_size"] = (int(tshape[1]), int(tshape[2]))
        if (str(thdr.get("CTYPE1", "")).upper() == "LINEAR"
                and "CDELT1" in thdr and "CDELT2" in thdr):
            # invert write_linear_wcs: CRVAL = lo + 0.5 * scale
            sx, sy = float(thdr["CDELT1"]), float(thdr["CDELT2"])
            x_lo = float(thdr["CRVAL1"]) - 0.5 * sx
            y_lo = float(thdr["CRVAL2"]) - 0.5 * sy
            ckw["x_min"] = x_lo
            ckw["x_max"] = x_lo + sx * (tshape[2] - 1)
            ckw["y_min"] = y_lo
            ckw["y_max"] = y_lo + sy * (tshape[1] - 1)
            ckw["out_arcsec_per_pixel"] = sx
            print(f"[arc] matching the science grid from {os.path.basename(attach_to)}: "
                  f"{tshape[1]}x{tshape[2]} spaxels, {sx:g}\"/spaxel (linear WCS)")
        else:
            print(f"[arc] matching the science grid from {os.path.basename(attach_to)}: "
                  f"{tshape[1]}x{tshape[2]} spaxels (size pinned; the cube's "
                  f"{str(thdr.get('CTYPE1', '?'))} WCS carries no linear limits "
                  f"to copy). Pass the SAME offsets you used for the science "
                  f"combine so the spaxels line up on the sky.")
        if target_wave is not None:
            aw = arc_rss.wave_axis()
            if aw is None:
                raise ValueError("the arc RSS has no wavelength axis to resample from")
            aw = np.asarray(aw, float)
            if aw.shape != target_wave.shape or not np.allclose(aw, target_wave):
                flux = np.asarray(arc_rss.flux, float)
                res = np.empty((flux.shape[0], target_wave.size))
                for i in range(flux.shape[0]):
                    res[i] = np.interp(target_wave, aw, flux[i],
                                       left=np.nan, right=np.nan)
                var = None
                if arc_rss.var is not None:
                    v = np.asarray(arc_rss.var, float)
                    var = np.empty_like(res)
                    for i in range(v.shape[0]):
                        var[i] = np.interp(target_wave, aw, v[i],
                                           left=np.nan, right=np.nan)
                arc_rss = RSS(flux=res, var=var, wavelength=target_wave,
                              fibermap=arc_rss.fibermap,
                              header=arc_rss.header.copy())
                print(f"[arc] resampled the arc onto the science wavelength axis: "
                      f"{aw.size} -> {target_wave.size} channels "
                      f"({target_wave[0]:.2f}-{target_wave[-1]:.2f} A)")

    arc_cube = ccube.rss_to_cube(arc_rss, fm_out, plate_scale=spec.plate_scale,
                                 show_progress=False, **ckw)
    arc_cube.header["NARC"] = (len(paths), "arc exposures combined into this cube")
    # the arc cube IS the payload, so carry it in the ARC extension too: the
    # standalone product then has the same layout as a science cube that has
    # been given an ARC extension, and no caller has to know that the primary
    # HDU happens to hold arc counts here
    arc_cube.arc = arc_cube.flux

    outp = out or (os.path.splitext(paths[0])[0] + "_arc_cube.fits")
    os.makedirs(os.path.dirname(os.path.abspath(outp)), exist_ok=True)
    arc_cube.write(outp, write_variance=cfg.cube.write_variance,
                   write_error=cfg.cube.write_error)
    print(f"[arc] arc cube -> {outp} {arc_cube.flux.shape} "
          f"({len(paths)} exposure(s) combined)")

    if attach_to:
        with fits.open(attach_to) as h:
            sci_shape = np.asarray(h[0].data).shape
            if sci_shape != arc_cube.flux.shape:
                a = arc_cube.flux.shape
                bits = []
                if sci_shape[0] != a[0]:
                    bits.append(f"wavelength {a[0]} vs {sci_shape[0]} channels")
                if sci_shape[1:] != a[1:]:
                    bits.append(f"spatial {a[1]}x{a[2]} vs "
                                f"{sci_shape[1]}x{sci_shape[2]} spaxels")
                raise ValueError(
                    f"cannot attach the ARC extension: " + "; ".join(bits) + ". "
                    f"match_grid={match_grid}: with match_grid=True the arc is "
                    f"resampled onto the science WAVE axis and gridded with the "
                    f"science cube's limits, so a remaining mismatch means the "
                    f"science cube has no WAVE extension or a non-LINEAR "
                    f"spatial WCS to copy.")
            arr = np.asarray(arc_cube.flux, float)
            if arr.ndim != 3:
                raise ValueError(f"the arc cube is {arr.ndim}-D, not a cube; "
                                 f"refusing to attach it as an ARC extension")
            had = "ARC" in [x.name for x in h]
            hdu = fits.ImageHDU(np.asarray(arc_cube.flux, float), name="ARC")
            hdu.header["BUNIT"] = ("electron", "arc lamp counts, same grid as SCI")
            hdu.header["NARC"] = (len(paths), "arc exposures combined")
            hdu.header["ARCSRC"] = (os.path.basename(outp), "arc cube written alongside")
            new = fits.HDUList([x.copy() for x in h if x.name != "ARC"] + [hdu])
            new[0].header.add_history(
                f"fibra: ARC extension from {len(paths)} arc exposure(s), "
                f"combined and cubed on the science grid")
        new.writeto(attach_to, overwrite=True)
        print(f"[arc] ARC extension attached to {attach_to}"
              + (" (replaced the existing one)" if had else ""))
    return outp


def cube_from_rss(cfg, rss_path: str, out: str = None) -> str:
    """Build a cube from **one** reduced RSS file with the config's ``cube``
    parameters (spaxel size, kernel, DAR, covariance, WCS). Fiber-map
    precedence: a COMBINED product (NCOMBINE > 1, or rows an exact multiple of
    the configured map) always uses its embedded super-sampled fiber map — it
    alone carries the per-exposure offsets; otherwise the configured
    ``paths.fibermap`` CSV wins when it covers every RSS row (by trace id),
    falling back to the embedded map with a printed warning. Writes ``<rss>_cube.fits`` next to the input
    (or ``out``) and returns the path. This backs the *Build cube from RSS…*
    button on the Cube parameter page and the ``fibra cube`` CLI command."""
    import numpy as _np
    from .containers import RSS, FiberMap
    from .core import cube as ccube
    from .instrument import get_spectrograph
    rss = RSS.read(rss_path)
    n_rows = int(rss.flux.shape[0])
    spec = get_spectrograph(cfg.instrument)

    def _covers(fm):
        fid = _np.asarray(fm.trace, int) - 1
        ok = (fid >= 0) & (fid < n_rows)
        return _np.unique(fid[ok]).size == n_rows

    fm, src = None, ""
    n_comb = int(rss.header.get("NCOMBINE", 1) or 1)
    _mode = str(rss.header.get("COMBMODE", "append")).strip().lower()
    if n_comb > 1 and _mode != "append":
        # combined fiber by fiber (mean, median, ...): the rows are still the
        # instrument's fibers, so the configured map describes them exactly.
        # The embedded map is only the first input file's copy, which may be
        # an older map -- the configured CSV wins whenever it covers the rows.
        cand_path = cfg.paths.fibermap or getattr(spec, "default_fibermap", None)
        if cand_path and os.path.exists(str(cand_path)):
            try:
                cand = FiberMap.from_csv(str(cand_path))
                if _covers(cand):
                    fm = cand
                    src = (f"configured fiber map {os.path.basename(str(cand_path))} "
                           f"({n_comb} exposures combined fiber by fiber, {_mode})")
                    print(f"[cube] combined product ({n_comb} exposures, combined fiber by "
                          f"fiber with '{_mode}'): using the configured fiber map "
                          f"{os.path.basename(str(cand_path))}")
            except Exception as exc:
                print(f"[cube] configured fiber map unreadable ({exc}); "
                      f"using the map embedded in the product")
    if fm is None and n_comb > 1 and rss.fibermap is not None and _covers(rss.fibermap):
        # a combined product's embedded map is AUTHORITATIVE: it is the
        # super-sampled concatenation carrying every exposure's offsets and
        # sky flags — a per-exposure configured CSV cannot describe it
        fm = rss.fibermap
        _cm = str(rss.header.get("COMBMODE", "append")).strip().lower()
        if _cm != "append":
            src = f"embedded fiber map ({n_rows} fibers, {n_comb} exposures combined fiber by fiber, {_cm})"
            print(f"[cube] combined product ({n_comb} exposures, combined fiber by fiber "
                  f"with '{_cm}'): using its embedded fiber map")
        else:
            src = f"embedded super-sampled fiber map ({n_rows} rows, {n_comb} exposures)"
            print(f"[cube] combined product ({n_comb} exposures): using the embedded "
                  f"super-sampled fiber map — it carries the per-exposure offsets")
    cand_path = cfg.paths.fibermap or getattr(spec, "default_fibermap", None)
    if fm is None and cand_path and os.path.exists(str(cand_path)):
        try:
            cand = FiberMap.from_csv(str(cand_path))
            if _covers(cand):
                fm, src = cand, f"configured fiber map {os.path.basename(str(cand_path))}"
            else:
                n_cand = len(_np.atleast_1d(cand.trace))
                if n_cand and n_rows > n_cand and n_rows % n_cand == 0:
                    # older combined products carry no NCOMBINE stamp: the
                    # exact-multiple row count is the tell
                    print(f"[cube] {n_rows} RSS rows = {n_rows // n_cand} x the "
                          f"configured map's {n_cand} fibers — this is a combined "
                          f"product; using its embedded super-sampled fiber map")
                else:
                    print(f"[cube] WARNING: configured fiber map ({n_cand} fibers) "
                          f"does not cover the {n_rows} RSS rows; using the map "
                          f"embedded in the product")
        except Exception as exc:
            print(f"[cube] configured fiber map unreadable ({exc}); "
                  f"using the map embedded in the product")
    if fm is None:
        fm = rss.fibermap
        src = src or "fiber map embedded in the RSS"
    if fm is None:
        raise ValueError("no usable fiber map: set paths.fibermap or use an RSS "
                         "with an embedded FIBERMAP extension")
    cube = ccube.rss_to_cube(rss, fm, plate_scale=spec.plate_scale,
                             show_progress=False, **cube_kwargs(cfg))
    outp = out or (os.path.splitext(rss_path)[0] + "_cube.fits")
    os.makedirs(os.path.dirname(os.path.abspath(outp)), exist_ok=True)
    cp = cfg.cube
    cube.write(outp, write_variance=cp.write_variance, write_error=cp.write_error)
    exts = ["SCI"]
    if cube.ivar is not None:
        exts.append("IVAR")
        if cp.write_variance:
            exts.append("VAR")
        if cp.write_error:
            exts.append("ERR")
    if getattr(cube, "arc", None) is not None:
        exts.append("ARC")
    print(f"[cube] {os.path.basename(rss_path)} ({src}) -> {outp} "
          f"cube {cube.flux.shape} [{', '.join(exts)}]")
    return outp


def reconcile_store_from_disk(store, out, frame, stages, keys):
    """Treat the output directory as the source of truth and recover products that
    sit there but are absent or mismatched in the JSON index.

    ``_persist`` stamps every product's header with ``FIBRKEY`` (its provenance
    key), so a product file is self-describing. For each stage whose index entry is
    missing/stale, if ``out/{frame}{suffix}.fits`` exists and its stamped key equals
    the current key, re-index it (point the store at the on-disk product). This lets
    a single-stage run seed from, and reuse, products written by an earlier full run
    even when ``_store.json`` was deleted, reset, copied without the index, written
    to a different directory, or simply never captured for this frame -- the exact
    "the _ff file is right there in the output dir but it says not found" case.

    Safe by construction: a product whose stamped key does NOT match (a genuinely
    stale upstream, e.g. an edited parameter) is left untouched, so the staleness
    guard in :func:`plan_execution` still fires. Returns the list of recovered
    stages (for an informational event).
    """
    recovered = []
    for s in stages:
        if s not in STAGE_META or store.valid(frame, s, keys.get(s)):
            continue
        kind, suffix, _ = STAGE_META[s]
        path = os.path.join(out, f"{frame}{suffix}.fits")
        if not os.path.exists(path):
            continue
        try:
            stamped = getattr(_read_product(kind, path), "header", {}).get("FIBRKEY")
        except Exception:
            continue
        if stamped is not None and stamped == keys.get(s):
            store.put(frame, s, keys[s], path)
            recovered.append(s)
    return recovered


def _build_temporal(ctx, cfg, frames_all, stages, emit):
    """Precompute temporally CR-cleaned images from the object stack (>=3 frames).

    Uses ``cosrem.object_frames`` if set, else all science frames. Applies the same
    detproc as the main chain so the stack is consistent, runs the median/MAD
    cleaner once, and caches one cleaned image per frame on the context.
    """
    from .containers import Image2D
    from .core import cosrem as ccr
    obj_paths = list(cfg.cosrem.object_frames) or list(frames_all)
    obj_paths = [p for p in obj_paths if os.path.exists(p)]
    if len(obj_paths) < 3:
        emit("warn", msg=f"temporal cosrem needs >=3 object frames (got {len(obj_paths)}); "
                         f"falling back to single-frame lacosmic")
        return
    do_detproc = "detproc" in stages
    imgs, names = [], []
    for pth in obj_paths:
        im = Image2D.read(pth, ext=ctx.ext)
        if do_detproc:
            im = _process_detproc(ctx, im)
        imgs.append(im)
        names.append(os.path.splitext(os.path.basename(pth))[0])
    from .core.detproc import frame_gain
    cleaned = ccr.clean_temporal(imgs, gain=frame_gain(imgs[0], ctx.spec.gain),
                                 read_noise=ctx.spec.read_noise,
                                 sigma_high=cfg.cosrem.sigma_high)
    ctx.temporal_clean = {nm: cl for nm, cl in zip(names, cleaned)}
    emit("temporal", n=len(cleaned))


def _is_flat_frame(cfg, path):
    """True when *path* is a flat exposure: the configured flat frame
    (``flatnorm.flat_path`` / ``extract.trace_flat``) or any frame the typing
    manifest lists under 'flat'. Matches the absolute path first and the
    basename second, since the manifest and the config may point at the same
    file from different directories."""
    ap, base = os.path.abspath(path), os.path.basename(path)
    for c in (getattr(cfg.flatnorm, "flat_path", "") or "",
              getattr(cfg.extract, "trace_flat", "") or ""):
        if c and (os.path.abspath(c) == ap or os.path.basename(c) == base):
            return True
    man = getattr(cfg.paths, "manifest", "") or ""
    if man and os.path.exists(man):
        try:
            from . import setup as fsetup
            flats = (fsetup.load_manifest(man).get("by_type", {}) or {}).get("flat", []) or []
        except Exception:
            flats = []
        if any(os.path.abspath(f) == ap or os.path.basename(f) == base for f in flats):
            return True
    return False


def _stages_for_frame(cfg, stages, path):
    """The stage subset this particular frame may run. In the standard
    flat-field mode (``flatnorm.target = 'flat'``) a FLAT frame is only ever a
    calibration: it must not be processed past the ``flatfield`` stage, so
    every later stage is dropped from its plan. Science frames (and the legacy
    ``target = 'science'`` mode) pass through unchanged.
    Returns ``(frame_stages, dropped)``."""
    if getattr(cfg.flatnorm, "target", "flat") != "flat" or not _is_flat_frame(cfg, path):
        return list(stages), []
    order = list(STAGE_META)                       # canonical pipeline order
    late = set(order[order.index("flatfield") + 1:])
    dropped = [s for s in stages if s in late]
    return [s for s in stages if s not in late], dropped


def run_pipeline(cfg, spec, fm, frames, stages, out, *, ext=0, arc=None, std=None,
                 from_stage=None, only=None, reuse=False, force=False, sample=None,
                 collect_qa=True, on_event=None):
    """Run the pipeline over frames with caching/resume/QA. Returns a result dict."""
    from .containers import RSS
    emit = on_event or (lambda ev, **k: None)
    os.makedirs(out, exist_ok=True)
    store = ProductStore(out)
    frames_all = list(frames)
    if sample:
        frames = list(frames)[:int(sample)]
    arc_rss = RSS.read(arc) if arc and os.path.exists(arc) else None
    ctx = Ctx(cfg, spec, fm, out, ext=ext, arc_rss=arc_rss, std_path=std)

    # temporal cosmic-ray rejection is a group operation; the stack is built
    # LAZILY on the first frame that actually EXECUTES cosrem, so a run whose
    # frames all reuse cached cosrem products (or that starts at a later stage)
    # never touches the raw object stack
    ctx._temporal_args = (cfg, frames_all, stages, emit)

    qa_records: List[dict] = []
    rss_products, fmaps = [], []

    for path in frames:
        name = os.path.splitext(os.path.basename(path))[0]
        ctx.load_frame(path, name)
        # Keys are a property of the frame + config + CANONICAL chain, not of the
        # subset being run this time. Computing them over `stages` (the run subset)
        # made a stage's cumulative key depend on where you started, so a product
        # written by a prefix run looked "stale" when seeding a mid-chain start.
        # Hash over cfg.stages (plus any stray run stage not in it) for stability.
        canon = [s for s in cfg.stages if s in STAGE_META]
        canon += [s for s in stages if s in STAGE_META and s not in canon]
        keys = cumulative_keys(name, canon, cfg)
        # The output dir is the source of truth: adopt any product sitting there
        # whose stamped key matches, even if the JSON index lost/never had it. This
        # is what lets a single-stage run find an earlier run's _ff/_rss/etc.
        for s in reconcile_store_from_disk(store, out, name, canon, keys):
            emit("stage_recovered", frame=name, stage=s)
        # In the standard flat-field mode a FLAT frame stops after flatfield:
        # anything later (wavecal, skysub, ...) is meaningless for a lamp
        # exposure and is dropped from this frame's plan.
        frame_stages, dropped = _stages_for_frame(cfg, stages, path)
        if not frame_stages or (only and only in dropped) or \
                (from_stage and from_stage in dropped):
            emit("frame_start", frame=name)
            emit("warn", msg=f"{name}: flat frame -- the standard flat-field "
                             f"mode does not process flats after flatfield; "
                             f"nothing to run for this stage selection")
            continue
        plan = plan_execution(frame_stages, store, keys, name, from_stage=from_stage,
                              only=only, reuse=reuse, force=force)
        emit("frame_start", frame=name)
        if dropped:
            emit("warn", msg=f"{name}: flat frame -- standard flat-field mode "
                             f"stops after flatfield; skipping {', '.join(dropped)}")
        if plan["error"]:
            err = plan["error"]
            # If the upstream is "missing" yet products for OTHER frame names sit in
            # the output dir, the input frame name probably doesn't match what was
            # reduced -- surface that rather than leaving the user puzzled.
            if "missing or stale" in err:
                prefixes = _output_frame_prefixes(out)
                if prefixes and name not in prefixes:
                    err += (f"  [the output dir has products for {prefixes}, but this "
                            f"frame is {name!r}; the input frame name may not match "
                            f"what was reduced]")
            emit("frame_error", frame=name, error=err)
            continue
        if plan["seed_stage"]:
            _load_into_ctx(ctx, plan["seed_stage"], store)
            if plan.get("seed_note"):
                emit("stage_seed", frame=name, note=plan["seed_note"])
        recompute = False
        for stage, action in plan["actions"]:
            if action == "reuse" and stage == "extract" and ctx.img is not None:
                # the trace-flexure decision can differ between runs with the same
                # parameters (traceflex.apply: ask, or the stage rerun alone): a
                # cached extraction made with another trace shift is not reused
                wa, wt, _ = _applied_shift(ctx.img)
                try:
                    from astropy.io import fits as _fits
                    _h = _fits.getheader(store.get(name, "extract")["path"], 0)
                    _old = (float(_h["TRSHIFT"]), float(_h.get("TRSHROT", 0.0))) if "TRSHIFT" in _h else None
                except Exception:
                    _old = None
                if _old is None or abs(_old[0] - wa) > 1e-4 or abs(_old[1] - wt) > 1e-8:
                    emit("warn", msg=f"{name}: the cached extraction used another trace shift "
                                     f"({'unknown' if _old is None else f'{_old[0]:+.4f} rows, rotation {_old[1]:+.3e}'}) "
                                     f"than the trace-flexure decision now ({wa:+.4f} rows, rotation "
                                     f"{wt:+.3e}); extracting again")
                    recompute = True
            if recompute and stage not in ("detproc", "cosrem", "traceflex"):
                action = "compute"
            if action == "reuse":
                prod = _load_into_ctx(ctx, stage, store)
                emit("stage_reuse", frame=name, stage=stage)
            else:
                ctx.skip_reason = None
                prod = STAGE_FUNCS[stage](ctx)
                if prod is None:
                    emit("stage_skip", frame=name, stage=stage, reason=ctx.skip_reason)
                    continue
                # hand the product to the NEXT stage exactly as the reuse path does
                # (_load_into_ctx). Stages that return a new object instead of
                # assigning ctx.<attr> themselves -- flatfield does -- were
                # otherwise written to disk correctly while the next stage in the
                # SAME run kept working on the previous stage's data: chaining
                # flatfield -> wavecal calibrated the un-flat-fielded RSS.
                _attr = STAGE_META[stage][2]
                if _attr:
                    setattr(ctx, _attr, prod)
                _persist(ctx, store, name, stage, keys[stage], prod)
                emit("stage_done", frame=name, stage=stage)
            if collect_qa and prod is not None:
                qa_records.append({"frame": name, "stage": stage,
                                   "metrics": _qa.stage_metrics(stage, prod)})
        if ctx.rss is not None:
            rss_products.append(ctx.rss); fmaps.append(ctx.fm)

    # combine (only on a full run, not when isolating stages)
    combined_path = None
    _cmode = str(getattr(cfg.combine, "mode", "append") or "append").strip().lower()
    if ("combine" in stages and not only and not from_stage and rss_products
            and (fm is not None or _cmode != "append")):
        from .core import combine as ccomb
        p, cb = cfg.cube, cfg.combine
        st = ccomb.stack_settings(cb)
        if st["mode"] != "append":
            # a plain combination of the spectra: no fiber map or registration
            reg_src = f"row by row, {st['mode']} (no registration)"
            crss, _cfm = ccomb.combine_to_rss(rss_products, **st)
        else:
            comb_fmaps, _astro_per, _astro_note = ccomb.apply_astrometry_safe(
                fmaps, cb.astrometry_file or "")
            offsets, reg_src = ccomb.resolve_offsets(
                rss_products, comb_fmaps, method=cb.method, offsets_file=cb.offsets_file,
                aperture_radius_pixels=cb.aperture_radius_pixels)
            if _astro_note:
                reg_src = f"{reg_src}; {_astro_note}"
            crss, _cfm = ccomb.combine_to_rss(rss_products, comb_fmaps, offsets, **st)
        combined_path = ccomb.output_path(getattr(cb, "output", ""), out)
        os.makedirs(os.path.dirname(os.path.abspath(combined_path)), exist_ok=True)
        crss.write(combined_path)
        emit("combined", rss=combined_path, path=combined_path,
             registration=reg_src)

    summary = _qa.summarize(qa_records) if collect_qa else {}
    if collect_qa:
        _qa.write_report(os.path.join(out, "qa_report.json"), qa_records, summary)
    emit("done", n_frames=len(frames))
    return {"rss_products": rss_products, "fmaps": fmaps, "qa": qa_records,
            "summary": summary, "store": store, "combined": combined_path}
