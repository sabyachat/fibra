"""
fibra.cli
------------
One driver, three verbs:

    fibra init  config.yaml [--instrument SMI]
    fibra tune  config.yaml --stage <stage> [--flat F | --arc A | --rss R | --std S]
    fibra run   config.yaml [--stage s1,s2,...] [--arc arc_rss.fits]
                               [--std std_rss.fits]

* ``tune`` launches the interactive shell for a stage; on accept it writes the
  tuned parameters back into the config (the "tune once" half). Its input (the
  flat, arc, RSS, or standard) is resolved from the project-stage selection --
  the matching config field, then the typed manifest, then a product in the
  output dir -- so supporting files chosen once are reused; the --flat/--arc/
  --rss/--std flags are OPTIONAL overrides, not required each time.
* ``run`` reads that config and processes a whole directory headlessly, threading
  variance + mask through every stage (the "batch many" half).

Full chain: detproc -> cosrem -> traceflex -> extract -> flatfield -> wavecal -> flexure ->
skysub -> stdcor -> fluxcal -> telluric -> cube -> combine.  (flatfield builds a
master flat from the flat frame and divides the science; it reads the 'flatnorm'
and 'illum' config sections.)  Stages that need extra inputs (arc for wavecal,
catalog for fluxcal, etc.) are skipped with a clear message if those
inputs are absent, so a partial run still completes.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np

from .config import ReductionConfig, write_default
from .instrument import get_spectrograph
from .containers import Image2D, RSS, FiberMap
from .core import cosrem as ccr
from .core import detproc as cdet
from .core import extract as cext
from .core import wavecal as cwc
from .core import flexure as cflex
from .core import flatnorm as cfn
from .core import illum as cil
from .core import skysub as csky
from .core import stdcor as cstd
from .core import fluxcal as cfx
from .core import telluric as ctel
from .core import cube as ccube
from .core import combine as ccomb


def _load_fibermap(cfg, spec):
    path = cfg.paths.fibermap or spec.default_fibermap
    if not path or not os.path.exists(path):
        return None
    return FiberMap.from_csv(path)


# ---------------------------------------------------------------------------
def cmd_init(args):
    print(f"[init] wrote default config to {write_default(args.config, args.instrument)}")


def cmd_fixwcs(args):
    """Repair the wavelength WCS of existing 1-D spectrum files (_std1d).

    Older files carry CRVAL1/CDELT1 inherited verbatim from the parent 2-D
    frame — stale or outright spatial values. When the file has a WAVE
    extension (every fibra std1d does) the true grid is known, so the header
    is restamped from it and the frame's axis-2 cards are removed. Files
    without a WAVE extension have no ground truth inside them; supply
    --crval/--cdelt to stamp a known-correct linear grid, otherwise they are
    skipped with a warning.
    """
    from astropy.io import fits as _fits
    from .containers import Spectrum
    for path in args.files:
        try:
            with _fits.open(path) as h:
                before = (h[0].header.get("CRVAL1"), h[0].header.get("CDELT1"),
                          h[0].header.get("CTYPE1"))
                has_wave = any((getattr(x, "name", "") or "").upper() == "WAVE"
                               for x in h)
                nflux = int(np.squeeze(np.asarray(h[0].data)).size)
            if not has_wave and args.crval is None:
                print(f"! {path}: no WAVE extension and no --crval/--cdelt given — "
                      f"cannot know the true grid, skipped")
                continue
            sp = Spectrum.read(path)
            if sp.wavelength is None or not has_wave:
                if args.crval is None or args.cdelt is None:
                    print(f"! {path}: needs both --crval and --cdelt, skipped")
                    continue
                sp.wavelength = float(args.crval) + float(args.cdelt) * np.arange(nflux)
            sp.write(path)
            with _fits.open(path) as h:
                after = (h[0].header.get("CRVAL1"), h[0].header.get("CDELT1"),
                         h[0].header.get("CTYPE1"))
            print(f"{path}: CRVAL1/CDELT1/CTYPE1 {before} -> {after}")
        except Exception as e:
            print(f"! {path}: {type(e).__name__}: {e}")


def cmd_instruments(args):
    from .instrument import list_instruments, get_spectrograph
    print("Available instruments:")
    for name in list_instruments():
        s = get_spectrograph(name)
        nt = "non-telecentric" if s.has_nontelecentricity else "telecentric"
        print(f"  {name:12s}  gain={s.gain:<4g} RN={s.read_noise:<4g} "
              f"plate={s.plate_scale:<6g} {nt}")


def cmd_setup(args):
    """Scan a directory, classify frames, and write a manifest + seeded config."""
    from . import setup as fsetup
    spec = get_spectrograph(args.instrument)
    manifest = fsetup.scan_directory(args.input_dir, spec)
    man_path = args.manifest or os.path.join(args.input_dir, "frames.yaml")
    fsetup.write_manifest(man_path, manifest)

    counts = {t: len(v) for t, v in manifest["by_type"].items() if v}
    print(f"[setup] {args.instrument}: " +
          ", ".join(f"{n} {t}" for t, n in counts.items()) or "[setup] no frames")
    print(f"[setup] manifest -> {man_path}")

    if args.config:
        cfg = ReductionConfig(instrument=args.instrument)
        cfg.apply_instrument_defaults(spec)
        cfg.paths.input_dir = args.input_dir
        cfg.paths.manifest = man_path
        cfg.save(args.config)
        print(f"[setup] config   -> {args.config} (instrument defaults applied)")


def cmd_masters(args):
    """Combine many raw frames of one type into a master calibration (master
    bias/dark/flat/arc). This is calibration *assembly*; the reduction chain then
    consumes the master via the matching config path."""
    from .config import ReductionConfig
    from .containers import Image2D
    from .core import imcombine as cic
    from . import setup as fsetup
    cfg = ReductionConfig.load(args.config)

    frames = list(args.frames or [])
    if not frames:                                   # fall back to the typing manifest
        man_path = args.manifest or cfg.paths.manifest
        if man_path and os.path.exists(man_path):
            man = fsetup.load_manifest(man_path)
            frames = sorted((man.get("by_type", {}) or {}).get(args.type, []) or [])
    if not frames:
        sys.exit(f"masters: no {args.type} frames found "
                 f"(pass --frames f1.fits f2.fits ..., or run 'fibra setup' first)")

    imgs = [Image2D.read(f, ext=args.ext) for f in frames]
    if args.detproc:                                 # bias/dark/bpm-subtract each first
        from .core import detproc as cdet
        spec = get_spectrograph(cfg.instrument)
        p = cfg.detproc
        bias = Image2D.read(p.bias_path) if p.bias_path and os.path.exists(p.bias_path) else None
        dark = Image2D.read(p.dark_path) if p.dark_path and os.path.exists(p.dark_path) else None
        bpm = (Image2D.read(p.bpm_path).data != 0) if p.bpm_path and os.path.exists(p.bpm_path) else None
        imgs = [cdet.process_detector(
                    im, gain=spec.gain, read_noise=spec.read_noise,
                    overscan_region=p.overscan_region, overscan_axis=p.overscan_axis,
                    trim_region=p.trim_region, bias=bias, dark=dark,
                    dark_exptime=(p.dark_exptime or None), bpm=bpm, apply_gain=p.apply_gain,
                    orient=getattr(p, "orient", "none"))
                for im in imgs]

    master = cic.combine_images(imgs, method=args.method, reject=args.reject,
                                sigma_low=args.sigma_low, sigma_high=args.sigma_high,
                                iters=args.maxiters, scale=args.scale, center=args.center,
                                clip_scale=args.clip_scale, clip_combine=args.clip_combine,
                                nlow=args.nlow, nhigh=args.nhigh, min_keep=args.min_keep,
                                ddof=args.ddof, sum_rescale=not args.no_sum_rescale)
    out = args.out or os.path.join(cfg.paths.output_dir, f"master_{args.type}.fits")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    master.write(out)
    print(f"[masters] {len(imgs)} {args.type} frame(s) -> {out} "
          f"(method={args.method}, reject={args.reject}, scale={args.scale})")
    if args.method in ("std", "mad"):
        print(f"[masters] note: {out} holds the per-pixel {args.method} scatter across the "
              f"frames, not a master to subtract or divide by")
    hint = {"bias": "detproc.bias_path", "dark": "detproc.dark_path",
            "flat": "flatnorm.flat_path", "arc": "paths.arc"}.get(args.type)
    if hint and args.update_config and args.method in ("std", "mad"):
        print(f"[masters] not writing {hint}: a {args.method} scatter map is not a master")
    elif hint and args.update_config:
        sec, key = hint.split(".")
        setattr(getattr(cfg, sec), key, out)
        cfg.save(args.config)
        print(f"[masters] updated {args.config}: {hint} = {out}")
    elif hint:
        print(f"[masters] to use it, set {hint}: {out} (or re-run with --update-config)")


def cmd_cube(args):
    """Grid ONE reduced RSS into a cube with the config's cube parameters —
    cube generation without running the whole chain (see also the 'Build cube
    from RSS…' button on the GUI's Cube parameter page)."""
    from .pipeline import cube_from_rss
    cfg = ReductionConfig.load(args.config)
    if args.out and len(args.rss) > 1:
        sys.exit("cube: --out only works with a single input RSS")
    failed = 0
    for rss in args.rss:                 # one cube per given RSS file
        try:
            cube_from_rss(cfg, rss, out=args.out)
        except Exception as e:
            failed += 1
            print(f"cube: {os.path.basename(rss)}: {type(e).__name__}: {e}")
    if failed:
        sys.exit(f"cube: {failed} of {len(args.rss)} file(s) failed")


def cmd_offsets(args):
    """Measure dither offsets from the per-exposure cubes and write the
    offsets file that Frame Combination (combine.offsets_file) reads."""
    from .core import register as reg
    ref = None
    if args.ref:
        ref = reg.read_reference(args.ref, ext=args.ref_ext, plane=args.ref_plane,
                                 scale=args.ref_scale, origin=args.ref_origin,
                                 rotation=args.ref_rotation, flip_x=args.ref_flip_x,
                                 kind=args.map, band=args.band, line=args.line,
                                 cont=args.cont, smooth_fwhm=args.ref_fwhm)
    try:
        res = reg.measure_offsets(args.cubes, kind=args.map, band=args.band,
                                  line=args.line, cont=args.cont, method=args.method,
                                  reference=ref, radius=args.radius,
                                  max_shift=args.max_shift,
                                  flux_scale=not args.no_scale,
                                  on_progress=lambda m: print(f"offsets: {m}"))
    except ValueError as e:
        sys.exit(f"offsets: {e}")
    what = (f"{args.map}" + (f" {args.line}" if args.map == "line" else
                             (f" {args.band}" if args.band else "")))
    hdr = [f"measured by fibra offsets: method {args.method}, map {what}",
           ("template: " + os.path.basename(args.ref)) if args.ref
           else "template: the first exposure (offsets relative to it)"]
    reg.write_offsets(args.out, res, header_lines=hdr)
    for r in res:
        e = (f"  +-({r.err_x:.3f}, {r.err_y:.3f})" if r.err_x == r.err_x else "")
        print(f"{reg.frame_of_cube(r.path):40s} {r.x_offset:+8.3f} {r.y_offset:+8.3f} "
              f"scale {r.flux_scale:6.3f}{e}")
    print(f"offsets -> {args.out}  (set combine.offsets_file to it, method manual)")


def cmd_arccube(args):
    """Build the ARC cube from wavelength-calibrated arc RSS file(s) and,
    optionally, attach it to a science cube as its ARC extension."""
    from .pipeline import arc_cube_from_arcs
    cfg = ReductionConfig.load(args.config)
    paths = list(args.arc)
    if args.n > 1 and len(paths) == 1:
        paths = paths * int(args.n)     # mirror an N-exposure science combine
    arc_cube_from_arcs(cfg, paths, out=args.out, attach_to=args.attach_to)
    return 0


def cmd_adopt(args):
    """Register products already in the output folder with the product index."""
    from .pipeline import adopt_products
    cfg = ReductionConfig.load(args.config)
    if args.output_dir:
        cfg.paths.output_dir = args.output_dir
    adopt_products(cfg, frames=args.frame or None, stages=args.stage or None,
                   dry_run=bool(args.dry_run))
    return 0


def cmd_apertures(args):
    """Write a per-fiber aperture table (one row per fiber, defaults filled in) to
    edit by hand and point ``extract.aperture_file`` at; or report the table in
    use. The fiber count comes from tracing the extract tuner's input."""
    cfg = ReductionConfig.load(args.config)
    spec = get_spectrograph(cfg.instrument)
    from .containers import Image2D
    from .core import extract as cext
    from .core.aperture import ApertureSet
    p = cfg.extract
    inp, hint = _tune_input(cfg, "extract", args, spec)
    if not inp:
        sys.exit(f"apertures: could not resolve {hint}")
    coeffs = cext.trace_fibres(Image2D.read(inp, ext=args.ext), **cext.trace_params(p))
    apset = ApertureSet.from_config(p, len(coeffs),
                                    base_dir=os.path.dirname(getattr(cfg, "_path", "") or ""))
    if args.show:
        print(apset.summary()); print(apset.to_text(template=False), end="")
        return
    out = args.out or os.path.join(cfg.paths.output_dir or ".", "apertures.csv")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    if args.symmetric:
        rows = apset.template_rows()
        with open(out, "w") as fh:
            fh.write("# fibra extraction apertures (symmetric form): fiber, col (-1 = all wavelengths), centre offset, half-width\n")
            fh.write("fiber,col,centre,half\n")
            for f, col, c, lo, hi in rows:
                fh.write(f"{f},{col:g},{c:.3f},{0.5 * (hi - lo):.3f}\n")
    else:
        apset.write(out, template=True)
    print(f"wrote {out} ({len(coeffs)} fibers; {apset.summary()})")
    if args.set:
        cfg.extract.aperture_file = out; cfg.save()
        print(f"extract.aperture_file = {out} saved to {args.config}")


def cmd_contam(args):
    """Contamination map from the flat: fit every trace in cross-cuts (after the
    extraction's background subtraction, if one is set), evaluate the
    contamination and enclosed light for slit x wavelength sections, and write
    the tables and a PNG map to the output directory. The sections' apertures
    are the current ones, ``--width`` (one half-width everywhere), or
    ``--contamination`` (each section's largest half-width below that value;
    ``--per-fiber`` gives every fiber its own). ``--apply`` writes them as
    per-fiber apertures and points extract.aperture_file at them."""
    cfg = ReductionConfig.load(args.config)
    spec = get_spectrograph(cfg.instrument)
    import numpy as _np
    from .containers import Image2D
    from .core import extract as cext
    from .core import contamination as ct
    from .core.aperture import ApertureSet
    p = cfg.extract
    inp, hint = _tune_input(cfg, "extract", args, spec)
    if not inp:
        sys.exit(f"contam: could not resolve {hint}")
    flat = Image2D.read(inp, ext=args.ext)
    coeffs = cext.trace_fibres(flat, **cext.trace_params(p))
    out = args.out or (cfg.paths.output_dir or ".")
    os.makedirs(out, exist_ok=True)
    bg, bg_desc = ct.background_spec(p, flat.data)
    print(f"[contam] fitting {len(coeffs)} traces in {args.cuts} cuts of {os.path.basename(inp)}"
          f"{' (deblending neighbours)' if args.deblend else ''}, {bg_desc}")
    fk = ct.fit_kwargs(p)
    if args.fit:
        fk["fit"] = args.fit
    m = ct.measure(flat.data, coeffs, ncuts=args.cuts, plate=float(spec.plate_scale),
                   deblend=2 if args.deblend else 0, background=bg, **fk)
    if ct.describe_fit(m):
        print(f"[contam] {ct.describe_fit(m)}")
    for c, why in m.dropped:
        print(f"[contam] dropped cut x={c}: {why}")
    if m.fit == "window" and m.flags is not None and (m.flags > 0).any():
        print(f"[contam] wide fits (>1.4x the cut's median width) refitted with a sloped "
              f"background: {int((m.flags == 1).sum())}; width limited to 1.8x: "
              f"{int((m.flags == 2).sum())}; dropped: {int((m.flags == 3).sum())}")
    widths = _np.arange(1.0, 12.0001, 0.25)
    C, E = ct.width_grid(m, widths, core_only=args.core_only)
    fold = not args.no_fold
    fz, cz, se, ce = ct.sections(m, args.slit_sections, args.lambda_sections, fold=fold)
    apset = ApertureSet.from_config(p, len(coeffs),
                                    base_dir=os.path.dirname(getattr(cfg, "_path", "") or ""))
    if (args.auto or args.apply) and args.contamination is None and args.width is None:
        args.contamination = args.threshold            # --auto (and --apply alone): as in 0.2.1
    thr = (args.contamination if args.contamination is not None else args.threshold) / 100.0
    Wfib = None
    if args.contamination is not None:
        mode = f"largest half-width with median contamination below {args.contamination:.1f}%"
        wmax = args.max_width if args.max_width else float(_np.round(0.6 * _np.median(m.pitch) * 2) / 2)
        Wsec = _np.minimum(ct.auto_widths(C, widths, fz, cz, args.slit_sections, args.lambda_sections, thr), wmax)
        mode += f", at most {wmax:g} px"
        if args.per_fiber:
            Wfib = _np.minimum(ct.fiber_widths(C, widths, cz, args.lambda_sections, thr), wmax)
            mode += ", per fiber"
    elif args.width is not None:
        mode = f"half-width {args.width:.2f} px everywhere"
        Wsec = _np.full((args.slit_sections, args.lambda_sections), float(args.width))
    else:
        mode = "current apertures (section medians)"
        Wcur = _np.array([0.5 * (apset.bounds(i, m.cols.astype(float))[2]
                                  - apset.bounds(i, m.cols.astype(float))[1]) for i in range(m.nfib)])
        Wsec = _np.full((args.slit_sections, args.lambda_sections), _np.nan)
        for zs in range(args.slit_sections):
            for zl in range(args.lambda_sections):
                v = ct.section_stats(Wcur, fz, cz, zs, zl)
                if v.size:
                    Wsec[zs, zl] = float(_np.median(v))
    Wsec[~_np.isfinite(Wsec)] = _np.nanmedian(Wsec)
    W = ct.section_width_map(Wsec, fz, cz, _np.nanmedian(Wsec))
    if Wfib is not None:
        Wf = Wfib[:, cz]
        W = _np.where(_np.isfinite(Wf), Wf, W)
    Cn, En = ct.at_widths(C, widths, W), ct.at_widths(E, widths, W)
    pth = ct.default_paths(out)
    ct.save_measurement(m, pth["npz"])
    ct.write_table(m, Cn, En, W, pth["table"])
    ct.write_cumulative(C, E, widths, pth["cumulative"])
    ct.write_sections(Wsec, Cn, En, fz, cz, se, ce, pth["sections"], fold=fold)
    try:
        from .gui.contam_gui import save_map_png
        save_map_png(m, Cn, En, W, Wsec, se, ce, pth["png"], threshold=thr, fold=fold,
                     title=f"Contamination map: {os.path.basename(inp)} ({bg_desc})")
    except Exception as e:
        print(f"[contam] map not drawn ({e}); tables written")
    print(f"[contam] {mode}; half-widths per section "
          f"(rows = slit sections from {'the centre' if fold else 'one end'}, columns = wavelength sections):")
    for zs in range(Wsec.shape[0]):
        cells = []
        for zl in range(Wsec.shape[1]):
            cv = ct.section_stats(Cn, fz, cz, zs, zl); cv = cv[_np.isfinite(cv)]
            cells.append(f"w={Wsec[zs, zl]:5.2f} ({100 * _np.median(cv):4.1f}%)" if cv.size else "   no data   ")
        print(f"   S{zs + 1}: " + "  ".join(cells))
    print("[contam] wrote " + ", ".join(pth.values()))
    if args.apply:
        if args.contamination is None and args.width is None:
            print("[contam] --apply needs --contamination or --width; nothing applied")
            return
        n = ct.apply_to_apertures(apset, Wsec, fz, ce, W_fib=Wfib)
        ap_path = os.path.join(out, "apertures_contam.csv")   # a hand-edited apertures.csv is left alone
        apset.write(ap_path)
        cfg.extract.aperture_file = ap_path; cfg.save()
        print(f"[contam] apertures of {n} fibers written to {ap_path}; extract.aperture_file saved to {args.config}")


def _tk_backend_on_macos() -> None:
    """Use matplotlib's TkAgg backend on macOS.

    The interactive windows are Tk windows: they wait on Tk modally and open Tk
    file dialogs and text editors. On macOS matplotlib defaults to its native
    Cocoa backend, and Cocoa and Tk event loops in one process can freeze a
    window and end the process. A backend chosen through MPLBACKEND is kept."""
    if sys.platform != "darwin" or os.environ.get("MPLBACKEND"):
        return
    try:
        import matplotlib
        if matplotlib.get_backend().lower() == "macosx":
            matplotlib.use("TkAgg")
    except Exception:
        pass


def cmd_glprofile(args):
    """Calibrate the Gaussian + Lorentzian profile model of the joint
    extraction (SMI Paper II) on the trace flat and write it to the output
    directory: joint_glprofile.npz (the model the extract stage reuses),
    joint_glprofile_qa.png and joint_glprofile.csv (every trace's core width,
    centre offset and wing at the cut columns)."""
    cfg = ReductionConfig.load(args.config)
    spec = get_spectrograph(cfg.instrument)
    from . import pipeline as pl
    inp, hint = _tune_input(cfg, "extract", args, spec)
    if not inp:
        sys.exit(f"glprofile: could not resolve {hint}")
    cfg.extract.trace_flat = inp
    if args.wings:
        cfg.extract.joint_wings = args.wings
    out = args.out or (cfg.paths.output_dir or ".")
    os.makedirs(out, exist_ok=True)
    ctx = pl.Ctx(cfg, spec, None, out, ext=args.ext)
    model = pl.joint_model_for(ctx)
    if model is None:
        sys.exit("glprofile: no flat")
    cols = np.asarray(model.cuts.get("columns", [model.x1 // 2]), int)
    sig, dmu, fl, gam = model.params(cols)
    rd = model.disc(cols)
    rd = np.zeros_like(sig) if rd is None else rd
    path = os.path.join(out, "joint_glprofile.csv")
    with open(path, "w") as fh:
        fh.write("# fibra joint G+L profile (SMI Paper II): per trace and cut column\n")
        fh.write(f"# {model.summary()}\n")
        fh.write(f"# core {model.core}: r_d is the disc radius of a flat-topped core (0 = Gaussian)\n")
        fh.write("trace,column,sigma,r_d,dmu,f_l,gamma\n")
        for i in range(model.nfib):
            for j, c in enumerate(cols):
                fh.write(f"{i},{c},{sig[i, j]:.4f},{rd[i, j]:.4f},{dmu[i, j]:.4f},{fl[i, j]:.5f},"
                         f"{gam[i, j]:.3f}\n")
    print(f"[glprofile] {model.summary()}")
    print(f"[glprofile] wrote {os.path.join(out, 'joint_glprofile.npz')}, "
          f"{os.path.join(out, 'joint_glprofile_qa.png')}, {path}")


def cmd_tune(args):
    _tk_backend_on_macos()
    cfg = ReductionConfig.load(args.config)
    s = args.stage
    spec = get_spectrograph(cfg.instrument)
    KNOWN = {"cosrem", "extract", "wavecal", "flatnorm", "skysub", "stdcor", "fluxcal"}
    if s not in KNOWN:
        sys.exit(f"no interactive shell for stage {s!r}")
    # Resolve the tuner's input from the project-stage selection (config field ->
    # output-dir product -> the target's frames) so supporting files -- the flat
    # and arc especially -- are NOT re-selected every time. An explicit
    # --flat/--arc/--rss/--std still wins.
    inp, hint = _tune_input(cfg, s, args, spec)
    if not inp:
        sys.exit(f"tune {s}: could not resolve {hint}")
    if s == "cosrem":
        from .gui import cosrem_gui
        cosrem_gui.launch(cfg, inp, ext=args.ext)
    elif s == "extract":
        from .gui import extract_gui
        fr = _tune_frames(cfg, spec)
        extract_gui.launch(cfg, inp, ext=args.ext, sci_path=(args.sci or (fr[0] if fr else None)))
    elif s == "wavecal":
        from .gui import wavecal_gui
        wavecal_gui.launch(cfg, inp)
    elif s == "flatnorm":
        from .gui import flatnorm_gui
        flatnorm_gui.launch(cfg, inp)
    elif s == "skysub":
        from .gui import skysub_gui
        try:                       # configured CSV wins over the RSS-embedded copy
            fm = _load_fibermap(cfg, spec)
        except Exception as exc:
            print(f"[skysub] could not load the configured fiber map ({exc}); "
                  f"using the one embedded in the RSS product")
            fm = None
        skysub_gui.launch(cfg, inp, fibermap=fm)
    elif s == "stdcor":
        from .gui import stdcor_gui
        stdcor_gui.launch(cfg, inp, fibermap=_load_fibermap(cfg, spec))
    elif s == "fluxcal":
        from .gui import fluxcal_gui
        fluxcal_gui.launch(cfg, inp)


def _select_inputs(manifest, active_target, input_dir):
    """Choose which frames to reduce for the active target.

    The standard chain reduces the standard-star frame(s); every other target
    reduces the science/object frames. Calibration frames (flat / arc / bias /
    dark) are NEVER reduced as targets: when the wanted type is empty we fall
    back only to the non-calibration frames in the manifest, never to a blind
    glob that would sweep the flat and arc into the reduction.

    Returns ``(inputs, want, fell_back)``.
    """
    cal = {"flat", "arc", "bias", "dark"}
    want = "standard" if active_target == "standard" else "science"
    if manifest is not None:
        by_type = manifest.get("by_type", {}) or {}
        inputs = sorted(by_type.get(want, []) or [])
        if inputs:
            return inputs, want, False
        nc = sorted({f for t, lst in by_type.items() if t not in cal
                     for f in (lst or [])})            # object/standard/unknown only
        return nc, want, bool(nc)
    return sorted(glob.glob(os.path.join(input_dir or ".", "*.fits"))), want, False


def _tune_manifest(cfg, spec):
    """Frame-typing manifest for tuner input resolution: the saved manifest if
    present, else an on-the-fly scan of input_dir (so calibrations stay typed)."""
    from . import setup as fsetup
    mp = cfg.paths.manifest
    if mp and os.path.exists(mp):
        return fsetup.load_manifest(mp)
    if cfg.paths.input_dir and os.path.isdir(cfg.paths.input_dir):
        try:
            return fsetup.scan_directory(cfg.paths.input_dir, spec)
        except Exception:
            return None
    return None


def _tune_frames(cfg, spec):
    """Object frames for the active target (calibrations excluded) -- the default
    a tuner should preview when the user has not passed one explicitly."""
    man = _tune_manifest(cfg, spec)
    if man is None:
        return []
    try:
        return _select_inputs(man, cfg.active_target, cfg.paths.input_dir)[0]
    except Exception:
        return []


def _product(cfg, *patterns):
    """First matching product in the output dir (name-sorted, last wins), or ''."""
    out = cfg.paths.output_dir or "."
    for pat in patterns:
        c = sorted(glob.glob(os.path.join(out, pat)))
        if c:
            return c[-1]
    return ""


def _target_product(cfg, spec, *suffixes):
    """Output product for one of the ACTIVE TARGET's own frames -- science frames in
    science mode, standard frames in standard mode -- trying each suffix in order.
    Target-aware, and never a calibration product (arc_rss/flat_rss/master_flat),
    because those are not among the target's frame names. Falls back to the newest
    non-calibration product with that suffix if no target-frame product exists."""
    out = cfg.paths.output_dir or "."
    names = [os.path.splitext(os.path.basename(f))[0] for f in _tune_frames(cfg, spec)]
    for suf in suffixes:
        for nm in names:
            p = os.path.join(out, f"{nm}{suf}.fits")
            if os.path.exists(p):
                return p
    calib = {"arc_rss", "flat_rss", "master_flat", "_arc_preview_rss"}
    for suf in suffixes:
        cand = [p for p in sorted(glob.glob(os.path.join(out, f"*{suf}.fits")))
                if os.path.splitext(os.path.basename(p))[0] not in calib]
        if cand:
            return cand[-1]
    return ""


def _prepare_arc_rss(cfg, spec):
    """Resolve an *extracted* arc RSS for the wavecal tuner from the CONFIG alone,
    so the arc chosen in the project stage is reused without re-selection: use
    ``paths.arc`` if set; else, if the extract step has already produced
    ``<out>/arc_rss.fits`` (a real run or part run), reuse that extracted arc
    automatically; else boxcar-extract ``wavecal.arc_raw`` with the configured
    trace (flat -> first target frame) to ``<out>/_arc_preview_rss.fits``.
    Mirrors the app's ``ensure_arc_for_preview``. Returns a path or ''."""
    if cfg.paths.arc and os.path.exists(cfg.paths.arc):
        return cfg.paths.arc
    out = cfg.paths.output_dir or "."
    extracted = os.path.join(out, "arc_rss.fits")        # the extract step's product
    if os.path.exists(extracted):
        print(f"[tune] reusing the already-extracted arc {extracted} from the extract step")
        return extracted
    raw = cfg.wavecal.arc_raw
    if not (raw and os.path.exists(raw)):
        from . import setup as fsetup            # else the manifest's raw arc (setup selection)
        man = _tune_manifest(cfg, spec)
        raw = (fsetup.first_of(man, "arc") if man is not None else "") or ""
    if not (raw and os.path.exists(raw)):
        return ""
    from .containers import Image2D
    from .core import extract as cext
    p = cfg.extract
    tflat = p.trace_flat or cfg.flatnorm.flat_path
    if p.trace_source == "flat" and tflat and os.path.exists(tflat):
        tsrc = Image2D.read(tflat, ext=0)
    else:
        fr = _tune_frames(cfg, spec)
        if not fr:
            return ""
        tsrc = Image2D.read(fr[0], ext=0)
    coeffs = cext.trace_fibres(tsrc, **cext.trace_params(p))
    fm = _load_fibermap(cfg, spec)
    from .core.aperture import ApertureSet
    apset = ApertureSet.from_config(p, len(coeffs),
                                    base_dir=os.path.dirname(getattr(cfg, "_path", "") or ""))
    arc_rss = cext.extract_arc(Image2D.read(raw, ext=0), coeffs, lower=p.lower,
                               upper=p.upper, fibermap=fm, apertures=apset)
    out = cfg.paths.output_dir or "."
    os.makedirs(out, exist_ok=True)
    dst = os.path.join(out, "_arc_preview_rss.fits")
    arc_rss.write(dst)
    print(f"[tune] extracted the configured raw arc -> {dst} (reusing the project-stage arc)")
    return dst


def _tune_input(cfg, stage, args, spec):
    """Resolve a tuner's input so files chosen in the project stage are reused
    rather than re-selected: an explicit --flag wins, else the matching CONFIG
    field, else the matching product in the output dir, else the first target
    frame. Returns ``(path_or_empty, human_hint)``."""
    if stage == "cosrem":
        fr = _tune_frames(cfg, spec)
        return ((args.flat or args.rss or (fr[0] if fr else "")),
                "a frame to clean (set paths.input_dir or a manifest, or pass --flat)")
    if stage == "extract":
        fr = _tune_frames(cfg, spec)
        from . import setup as fsetup
        man = _tune_manifest(cfg, spec)
        man_flat = (fsetup.first_of(man, "flat") if man is not None else "") or ""
        return ((args.flat or cfg.extract.trace_flat or cfg.flatnorm.flat_path
                 or man_flat or (fr[0] if fr else "")),
                "the trace flat (set extract.trace_flat or flatnorm.flat_path, or pass --flat)")
    if stage == "wavecal":
        return ((getattr(args, "arc", None) or _prepare_arc_rss(cfg, spec)),   # explicit --arc wins
                "an arc (set wavecal.arc_raw or paths.arc, or pass --arc)")
    if stage == "flatnorm":
        return ((args.rss or _target_product(cfg, spec, "_wcal", "_ff", "_rss")),
                "an extracted RSS for the active target (run extract first, or pass --rss)")
    if stage == "skysub":
        return ((args.rss or _target_product(cfg, spec, "_wcal", "_ff", "_rss")),
                "a wavelength-calibrated RSS for the active target -- the science frame "
                "in science mode, the standard frame in standard mode (run it through "
                "wavecal first, or pass --rss)")
    if stage == "stdcor":
        return ((args.rss or cfg.stdcor.standard_rss
                 or _target_product(cfg, spec, "_ss", "_wcal", "_rss")),
                "the sky-subtracted standard RSS (leave stdcor.standard_rss blank to "
                "auto-detect the standard's *_ss.fits, run the standard through skysub, or pass --rss)")
    if stage == "fluxcal":
        return ((args.std or cfg.fluxcal.standard or _product(cfg, "*_std1d.fits")),
                "the standard 1-D spectrum (set fluxcal.standard, or pass --std)")
    return "", f"no interactive shell for stage {stage!r}"


def cmd_run(args):
    cfg = ReductionConfig.load(args.config)
    # input-bundle selection + loose per-run overrides (transient; not written back)
    if getattr(args, "target", None):
        if args.target not in cfg.targets and args.target not in ("science", "standard"):
            sys.exit(f"unknown target {args.target!r}; saved targets: {list(cfg.targets) or '(none)'}")
        replaced = cfg.select_target(args.target)
        if replaced:
            print(f"[config] {args.target!r} is the active target of {args.config}: its top-level "
                  f"values are used, and {len(replaced)} differing value(s) in its "
                  f"targets.{args.target} snapshot are replaced:")
            for k, top, snap in replaced:
                print(f"           {k}: {top!r} (snapshot had {snap!r})")
    if getattr(args, "in_dir", None):
        cfg.paths.input_dir = args.in_dir
    if getattr(args, "flat", None):
        cfg.flatnorm.flat_path = args.flat
    if getattr(args, "out", None):
        cfg.paths.output_dir = args.out
    spec = get_spectrograph(cfg.instrument)
    os.makedirs(cfg.paths.output_dir, exist_ok=True)
    out = cfg.paths.output_dir
    stages = args.stage.split(",") if args.stage else cfg.run_stages()
    fm = _load_fibermap(cfg, spec)

    # If a frame-typing manifest exists, use it to pick science frames and to
    # default the arc / standard when not given on the command line.
    # Resolve arc / standard: explicit CLI flag, then config paths, then manifest.
    if args.arc is None and cfg.paths.arc:
        args.arc = cfg.paths.arc
    if args.std is None and cfg.fluxcal.standard:
        args.std = cfg.fluxcal.standard

    manifest = None
    man_path = args.manifest or cfg.paths.manifest
    if man_path and os.path.exists(man_path):
        from . import setup as fsetup
        manifest = fsetup.load_manifest(man_path)
        for field, path in fsetup.apply_manifest_calibrations(cfg, manifest, set_arc=(args.arc is None)):
            print(f"[run] {field} <- {os.path.basename(path)} (from manifest)")
        if args.std is None:
            args.std = fsetup.first_of(manifest, "standard")
    if manifest is None and cfg.paths.input_dir and os.path.isdir(cfg.paths.input_dir):
        # No manifest: classify on the fly so flat/arc/bias/dark are not reduced as
        # if they were targets (otherwise the fallback would glob every *.fits).
        from . import setup as fsetup
        try:
            manifest = fsetup.scan_directory(cfg.paths.input_dir, spec)
            for field, path in fsetup.apply_manifest_calibrations(cfg, manifest, set_arc=(args.arc is None)):
                print(f"[run] {field} <- {os.path.basename(path)} (auto-classified)")
            if args.std is None:
                args.std = fsetup.first_of(manifest, "standard")
            print(f"[run] no manifest; classified {len(manifest.get('frames', []))} frame(s) "
                  f"on the fly to keep calibrations out of the reduction.")
        except Exception:
            manifest = None         # classification unavailable -> last-resort glob below

    inputs, want, fell_back = _select_inputs(manifest, cfg.active_target, cfg.paths.input_dir)
    if fell_back:
        print(f"[run] no '{want}' frames in the manifest; reducing "
              f"{len(inputs)} non-calibration frame(s) instead.")
    if not inputs:
        sys.exit(f"[run] no {want} FITS found (input_dir={cfg.paths.input_dir}); "
                 f"run 'fibra setup' to classify frames, or check --target.")

    from . import pipeline as pl

    def _ev(ev, **k):
        if ev == "frame_start":
            print(f"[run] {k['frame']}")
        elif ev == "stage_done":
            print(f"    {k['stage']}")
        elif ev == "stage_reuse":
            print(f"    {k['stage']} (reused)")
        elif ev == "stage_recovered":
            print(f"    {k['stage']} (recovered from output dir)")
        elif ev == "stage_skip":
            print(f"    {k['stage']} skipped" + (f": {k['reason']}" if k.get("reason") else ""))
        elif ev == "frame_error":
            print(f"  ! {k['error']}")
        elif ev == "warn":
            print(f"  ! {k['msg']}")
        elif ev == "temporal":
            print(f"[run] temporal cosrem: cleaned {k['n']} object frames")
        elif ev == "combined":
            print(f"[run] wrote {k['path']}")

    res = pl.run_pipeline(cfg, spec, fm, inputs, stages, out, ext=args.ext,
                          arc=args.arc, std=args.std, from_stage=args.from_stage,
                          only=args.only, reuse=args.reuse, force=args.force,
                          sample=args.sample, on_event=_ev)

    flags = res["summary"].get("flags", [])
    if flags:
        print(f"[run] QA: {len(flags)} outlier flag(s):")
        for f in flags:
            print(f"    {f['frame']} {f['stage']} {f['metric']}={f['value']:.3g} "
                  f"(z={f['z']:.1f})")
    print(f"[run] done. QA report -> {os.path.join(out, 'qa_report.json')}")


def cmd_gui(args):
    """Launch the interactive workflow GUI (thin view over the engine)."""
    try:
        from .gui.app import launch_app
    except Exception as e:
        sys.exit(f"[gui] could not load the GUI ({e}). It needs a display; "
                 f"the headless engine (run/qa) works without it.")
    launch_app(args.config)


def cmd_qa(args):
    """Print the QA report (table + outlier flags) from a previous run."""
    import json
    from . import qa as fqa
    cfg = ReductionConfig.load(args.config)
    path = os.path.join(cfg.paths.output_dir, "qa_report.json")
    if not os.path.exists(path):
        sys.exit(f"[qa] no report at {path}; run the pipeline first")
    with open(path) as fh:
        rep = json.load(fh)
    print(fqa.format_table(rep["records"]))
    flags = rep.get("summary", {}).get("flags", [])
    print(f"\n[qa] {len(flags)} outlier flag(s)"
          + ("" if not flags else ":"))
    for f in flags:
        print(f"    {f['frame']} {f['stage']} {f['metric']}={f['value']:.3g} (z={f['z']:.1f})")


def _read_std(path):
    """Read a 1-D standard spectrum FITS into Spectrum kwargs. The WAVE
    extension (written by stdcor) is authoritative; header-WCS-only files
    (including log-rectified CTYPE1='LOG') remain readable, and the IVAR
    extension is carried into ``var`` so fluxcal gets the standard's errors."""
    from .containers import Spectrum
    sp = Spectrum.read(path)
    return {"flux": sp.flux, "wavelength": sp.wavelength, "var": sp.var,
            "mask": sp.mask, "header": sp.header}


# ---------------------------------------------------------------------------
def main(argv=None):
    _tk_backend_on_macos()
    ap = argparse.ArgumentParser(prog="fibra",
                                 description="Instrument-agnostic fiber-IFU reduction.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("init", help="write a default config seeded with instrument defaults")
    a.add_argument("config")
    a.add_argument("--instrument", default="SMI"); a.set_defaults(func=cmd_init)

    a = sub.add_parser("instruments", help="list available instruments")
    a.set_defaults(func=cmd_instruments)

    a = sub.add_parser("fixwcs", help="repair the wavelength WCS of existing "
                       "_std1d files (restamp CRVAL1/CDELT1 from the WAVE extension)")
    a.add_argument("files", nargs="+", help="1-D spectrum FITS files to repair in place")
    a.add_argument("--crval", type=float, default=None,
                   help="first-pixel wavelength [A] for files WITHOUT a WAVE extension")
    a.add_argument("--cdelt", type=float, default=None,
                   help="dispersion [A/pix] for files WITHOUT a WAVE extension")
    a.set_defaults(func=cmd_fixwcs)

    a = sub.add_parser("setup", help="classify frames in a directory; write manifest + config")
    a.add_argument("input_dir")
    a.add_argument("config", nargs="?", default=None)
    a.add_argument("--instrument", default="SMI")
    a.add_argument("--manifest", default=None); a.set_defaults(func=cmd_setup)

    a = sub.add_parser("masters",
                       help="combine raw frames into a master bias/dark/flat/arc")
    a.add_argument("config")
    a.add_argument("--type", required=True, choices=["bias", "dark", "flat", "arc"])
    a.add_argument("--frames", nargs="+", default=None,
                   help="explicit frame paths; if omitted, read from the manifest by type")
    a.add_argument("--out", default=None, help="output path (default: <output_dir>/master_<type>.fits)")
    a.add_argument("--method", default="median",
                   choices=["median", "mean", "wmean", "sum", "sigma_clip", "minmax", "std", "mad"],
                   help="median | mean | wmean (inverse-variance) | sum, after --reject; "
                        "sigma_clip | minmax = rejection and combination in one (kept values "
                        "combined with --clip-combine); std | mad = per-pixel scatter across "
                        "the frames, e.g. a read-noise map from biases (--reject ignored)")
    a.add_argument("--reject", default="sigclip", choices=["none", "sigclip", "minmax"],
                   help="rejection before a median/mean/wmean/sum combination "
                        "(sigclip needs 3 or more frames)")
    a.add_argument("--sigma-low", dest="sigma_low", type=float, default=3.0,
                   help="clip values below centre - sigma_low x scale")
    a.add_argument("--sigma-high", dest="sigma_high", type=float, default=3.0,
                   help="clip values above centre + sigma_high x scale")
    a.add_argument("--maxiters", type=int, default=5, help="maximum clipping rounds")
    a.add_argument("--center", default="median", choices=["median", "mean"],
                   help="centre of each clipping round")
    a.add_argument("--clip-scale", dest="clip_scale", default="auto",
                   choices=["auto", "noise", "mad", "std"],
                   help="scale of each clipping round: auto = each value's noise when every "
                        "frame has a variance, else the MAD; std cannot clip a single outlier "
                        "among fewer than about 10 frames at 3 sigma")
    a.add_argument("--clip-combine", dest="clip_combine", default="mean",
                   choices=["mean", "wmean", "median", "sum"],
                   help="how the kept values are combined for --method sigma_clip / minmax")
    a.add_argument("--nlow", type=int, default=1, help="minmax: lowest values dropped per pixel")
    a.add_argument("--nhigh", type=int, default=1, help="minmax: highest values dropped per pixel")
    a.add_argument("--min-keep", dest="min_keep", type=int, default=1,
                   help="never reject below this many values in a pixel")
    a.add_argument("--ddof", type=int, default=1, help="std: delta degrees of freedom")
    a.add_argument("--no-sum-rescale", dest="no_sum_rescale", action="store_true",
                   help="sum: do not rescale by N / n_used where values were rejected")
    a.add_argument("--scale", default="none", choices=["none", "mean", "median"],
                   help="rescale each frame to a common level first (use for flats)")
    a.add_argument("--detproc", action="store_true",
                   help="bias/dark/bpm-subtract each frame (config paths) before combining")
    a.add_argument("--update-config", action="store_true",
                   help="write the master's path into the matching config field")
    a.add_argument("--manifest", default=None)
    a.add_argument("--ext", type=int, default=0); a.set_defaults(func=cmd_masters)

    a = sub.add_parser("cube",
                       help="build a cube from ONE reduced RSS with the config's cube parameters")
    a.add_argument("config")
    a.add_argument("rss", nargs="+",
                   help="reduced RSS FITS file(s) — one cube is built per file "
                        "(e.g. a *_ss.fits product and combined_rss.fits)")
    a.add_argument("--out", default=None,
                   help="output path (default: <rss>_cube.fits beside the input)")
    a.set_defaults(func=cmd_cube)

    a = sub.add_parser("offsets",
                       help="measure dither offsets from the per-exposure cubes and "
                            "write the offsets file for Frame Combination")
    a.add_argument("cubes", nargs="+",
                   help="the exposures' cubes (<frame>_cube.fits), in the order the "
                        "exposures are combined; the first is the template unless --ref")
    a.add_argument("--out", default="combine_offsets.txt", help="offsets file to write")
    a.add_argument("--map", choices=("white", "line"), default="white",
                   help="white = white light; line = emission map (--line)")
    a.add_argument("--band", default="", help="white light: wavelength ranges lo:hi[,lo:hi] "
                                              "(blank = all)")
    a.add_argument("--line", default="", help="emission map: line window lo:hi (Angstrom)")
    a.add_argument("--cont", default="", help="emission map: continuum windows lo:hi[,lo:hi]; "
                                              "blank = beside the line window")
    a.add_argument("--method", choices=("xcorr", "centroid"), default="xcorr",
                   help="xcorr = least-squares match to the template (extended objects); "
                        "centroid = light-weighted centroid (compact objects)")
    a.add_argument("--radius", type=float, default=2.0, help="centroid radius (arcsec)")
    a.add_argument("--max-shift", type=float, default=3.0, help="xcorr search range (arcsec)")
    a.add_argument("--no-scale", action="store_true", help="write flux_scale 1 for every exposure")
    a.add_argument("--ref", default="", help="reference map of the known object (FITS image, "
                                             "or a fibra cube); offsets then place every "
                                             "exposure on its frame")
    a.add_argument("--ref-ext", default=None, help="reference HDU (index or name)")
    a.add_argument("--ref-plane", default=None, help="plane of a 3-D stack of maps")
    a.add_argument("--ref-scale", type=float, default=None, help="reference arcsec/pixel "
                                                                 "(blank = from the header)")
    a.add_argument("--ref-origin", default=None, help="reference pixel 'i,j' (0-based) at "
                                                      "x = y = 0 (blank = image centre)")
    a.add_argument("--ref-rotation", type=float, default=0.0,
                   help="deg, counter-clockwise, to turn the image onto the fiber-map axes")
    a.add_argument("--ref-flip-x", action="store_true", help="mirror the image left-right first")
    a.add_argument("--ref-fwhm", type=float, default=0.0,
                   help="blur a sharp reference to the cubes' resolution (arcsec FWHM)")
    a.set_defaults(func=cmd_offsets)

    a = sub.add_parser("arccube",
                       help="build the ARC cube from wavelength-calibrated arc "
                            "RSS file(s); optionally attach it to a science "
                            "cube as its ARC extension")
    a.add_argument("config")
    a.add_argument("arc", nargs="+",
                   help="arc_rss_wcal.fits (repeat the file, or pass -n, to "
                        "mirror an N-exposure science combine)")
    a.add_argument("-n", type=int, default=1,
                   help="repeat a single arc file this many times (default 1)")
    a.add_argument("--out", default=None,
                   help="output arc cube path (default: <arc>_arc_cube.fits)")
    a.add_argument("--attach-to", default=None, dest="attach_to",
                   help="science cube to receive the ARC extension")
    a.set_defaults(func=cmd_arccube)

    a = sub.add_parser("adopt",
                       help="register products already present in the output "
                            "folder so later stages will reuse them")
    a.add_argument("config")
    a.add_argument("--output-dir", default=None, dest="output_dir",
                   help="folder to scan (default: paths.output_dir)")
    a.add_argument("--frame", action="append", default=[],
                   help="only this frame (repeatable)")
    a.add_argument("--stage", action="append", default=[],
                   help="only this stage (repeatable)")
    a.add_argument("--dry-run", action="store_true",
                   help="list what would be adopted, change nothing")
    a.set_defaults(func=cmd_adopt)

    a = sub.add_parser("tune"); a.add_argument("config")
    a.add_argument("--stage", required=True)
    a.add_argument("--flat"); a.add_argument("--arc"); a.add_argument("--rss")
    a.add_argument("--std", help="standard-star 1-D spectrum for the fluxcal sensfunc tuner")
    a.add_argument("--sci", help="science frame for the extract tuner's Extract RSS")
    a.add_argument("--ext", type=int, default=0); a.set_defaults(func=cmd_tune)

    a = sub.add_parser("apertures", help="write a per-fiber aperture table template "
                       "(fiber, col, centre, lower, upper) to edit, or show the one in use")
    a.add_argument("config"); a.add_argument("--out", default=None, help="CSV path (default <output_dir>/apertures.csv)")
    a.add_argument("--symmetric", action="store_true", help="4-column form: fiber, col, centre, half")
    a.add_argument("--set", action="store_true", help="also point extract.aperture_file at the written file")
    a.add_argument("--show", action="store_true", help="print the apertures currently in use")
    a.add_argument("--flat"); a.add_argument("--sci"); a.add_argument("--arc"); a.add_argument("--rss"); a.add_argument("--std")
    a.add_argument("--ext", type=int, default=0); a.set_defaults(func=cmd_apertures)

    a = sub.add_parser("contam", help="contamination map from the flat: per-fiber "
                       "contamination and enclosed light over slit x wavelength sections")
    a.add_argument("config"); a.add_argument("--out", default=None, help="output folder (default paths.output_dir)")
    a.add_argument("--flat"); a.add_argument("--ext", type=int, default=0)
    a.add_argument("--sci"); a.add_argument("--arc"); a.add_argument("--rss"); a.add_argument("--std")
    a.add_argument("--cuts", type=int, default=15, help="cross-cuts along the dispersion (default 15)")
    a.add_argument("--slit-sections", type=int, default=4); a.add_argument("--lambda-sections", type=int, default=3)
    a.add_argument("--width", type=float, default=None, help="set half-width (px) in every section; the map shows the contamination it gives")
    a.add_argument("--contamination", type=float, default=None, help="set contamination (%%): each section gets the largest half-width whose median contamination stays below it")
    a.add_argument("--per-fiber", action="store_true", help="with --contamination: every fiber its own half-width per wavelength section")
    a.add_argument("--max-width", type=float, default=None, help="with --contamination: largest half-width given (px; default 0.6 x the trace pitch)")
    a.add_argument("--threshold", type=float, default=5.0, help="map colour reference in percent (default 5); also the value --auto uses")
    a.add_argument("--no-fold", action="store_true", help="slit sections over the whole slit, halves not pooled")
    a.add_argument("--fit", choices=("ee", "window"), default=None, help="fit of the flat: ee (100%% EE: fibre-free background, core and joint Gaussians) or window (Gaussian + constant in +-pitch/2); default extract.contam_fit")
    a.add_argument("--deblend", action="store_true", help="with --fit window: refit each trace after removing its neighbours' Gaussians")
    a.add_argument("--core-only", action="store_true", help="enclosed light without the wing loss (f_core = 1)")
    a.add_argument("--auto", action="store_true", help="same as --contamination <threshold>")
    a.add_argument("--apply", action="store_true", help="write the widths as <out>/apertures_contam.csv and set extract.aperture_file")
    a.set_defaults(func=cmd_contam)

    a = sub.add_parser("glprofile", help="calibrate the Gaussian + Lorentzian profile of the "
                       "joint extraction (SMI Paper II) on the trace flat; writes the model, a QA "
                       "plot and a per-trace table")
    a.add_argument("config"); a.add_argument("--out", default=None, help="output folder (default paths.output_dir)")
    a.add_argument("--flat"); a.add_argument("--ext", type=int, default=0)
    a.add_argument("--sci"); a.add_argument("--arc"); a.add_argument("--rss"); a.add_argument("--std")
    a.add_argument("--wings", default=None, choices=["auto", "flat", "fixed", "none"],
                   help="override extract.joint_wings")
    a.set_defaults(func=cmd_glprofile)

    a = sub.add_parser("run"); a.add_argument("config")
    a.add_argument("--stage", default=None)
    a.add_argument("--arc", default=None); a.add_argument("--std", default=None)
    a.add_argument("--manifest", default=None)
    a.add_argument("--target", default=None,
                   help="select a named input bundle from the config for this run "
                        "(e.g. --target standard). For the file's active_target the "
                        "top-level values are used (as in the window program); any "
                        "other target uses its own saved values")
    a.add_argument("--in", dest="in_dir", default=None,
                   help="override input_dir for this run (not persisted)")
    a.add_argument("--flat", default=None,
                   help="override the raw flat (flatnorm.flat_path) for this run")
    a.add_argument("--out", default=None,
                   help="override the output dir for this run")
    a.add_argument("--from", dest="from_stage", default=None,
                   help="resume: start at this stage, loading the cached upstream product")
    a.add_argument("--only", default=None, help="run just this one stage from cache")
    a.add_argument("--reuse", action="store_true",
                   help="reuse cached products whose provenance key still matches")
    a.add_argument("--force", action="store_true",
                   help="proceed even if a required upstream product is stale/missing")
    a.add_argument("--sample", type=int, default=None,
                   help="process only the first N frames (preview before a full run)")
    a.add_argument("--ext", type=int, default=0); a.set_defaults(func=cmd_run)

    a = sub.add_parser("qa", help="print the QA report from the last run")
    a.add_argument("config"); a.set_defaults(func=cmd_qa)

    a = sub.add_parser("gui", help="launch the interactive workflow GUI (needs a display)")
    a.add_argument("config", nargs="?", default=None); a.set_defaults(func=cmd_gui)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
