"""
fibra.config
---------------
Safe, YAML-backed configuration.  Replaces the original ``parameter.txt`` parser
that used ``eval`` (an arbitrary-code-execution hazard) with ``yaml.safe_load``.

There is one parameter block per stage.  The same object is *written* by the
interactive GUIs (on "accept") and *read* by the bulk driver, which is what lets
you tune once interactively and then batch-process headlessly with identical
parameters.

Usage
-----
    cfg = ReductionConfig.load("configs/smi.yaml")
    cfg.cosrem.sigclip                 # attribute access
    cfg.set("cosrem", "sigclip", 6.0)  # update from a GUI
    cfg.save()                         # persist back to the same path
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict, fields
from typing import Any, Optional

import yaml


# ---------------------------------------------------------------------------
# Per-stage parameter blocks.  Defaults match the original scripts.
# ---------------------------------------------------------------------------
@dataclass
class CosremParams:
    method: str = "lacosmic"      # "lacosmic" | "temporal"
    sigclip: float = 5.0
    fiber_width: int = 3
    contrast: float = 3.0
    sigma_high: float = 3.5       # temporal mode
    grow: int = 2                 # mask dilation iterations
    object_frames: list = field(default_factory=list)  # temporal: object stack (>=3)


@dataclass
class DetprocParams:
    overscan_region: Optional[list] = None   # [y0,y1,x0,x1] overscan, or null
    overscan_axis: int = 1                   # 1 = columns->row level, 0 = rows->col
    trim_region: Optional[list] = None       # [y0,y1,x0,x1] science region to keep
    bias_path: str = ""                      # master bias frame
    dark_path: str = ""                      # master dark frame
    dark_exptime: float = 0.0                # dark exptime (0 => no scaling)
    bpm_path: str = ""                       # bad-pixel mask (nonzero = bad)
    apply_gain: bool = True                  # convert ADU -> electrons
    orient: str = "none"                     # reorient raw frames into the canonical layout (dispersion along columns): none | transpose | flipx | flipy | rot90 | rot180 | rot270 (combine with '+')
    chip_gaps: str = ""                      # chip gaps to mask: blank = the instrument description | none | auto (zero-filled columns of a mosaicked frame) | 'lo-hi,lo-hi' unbinned raw-frame pixels
    chip_gap_pad: int = -1                   # pixels added on each side of every gap (-1 = the instrument description)


@dataclass
class ExtractParams:
    method: str = "boxcar"        # boxcar | optimal | joint
    lower: float = -5.0           # aperture offsets from trace centre (px)
    upper: float = 5.0
    trace_order: int = 3
    nsum: int = 5
    trace_source: str = "science"  # science = trace each frame | flat = trace once from a flat
    trace_flat: str = ""           # continuum flat to trace from when trace_source == "flat"
    ref_column: Optional[int] = None  # dispersion column to detect fibers at (None = centre)
    y_shift: float = 0.0           # spatial offset (px) applied to every aperture centre
    clip_neighbours: bool = True   # clip aperture at the neighbour midpoint so packed
                                   # fibers never overlap (matches the Tier-0 INTERACTIVE
                                   # GUI; avoids adjacent-trace cross-talk that widens the
                                   # PSF). No-op when fibers are well separated. Set False
                                   # for the Tier-0 CLI's fixed-aperture behaviour.
    fwhm: float = 3.0             # fiber profile FWHM (px) for optimal/joint
    neighbours: int = 3           # joint (legacy): adjacent fibers coupled each side (3 reaches SMI's Lorentzian wings)
    # -- IRAF apall-style trace fit control (apply to every method) --
    trace_function: str = "polynomial"  # polynomial | legendre | chebyshev (trace fit basis)
    trace_niterate: int = 0            # sigma-clip iterations on the trace fit (0 = off)
    trace_low_reject: float = 3.0      # low-side sigma for trace-fit rejection
    trace_high_reject: float = 3.0     # high-side sigma for trace-fit rejection
    # -- fiber detection: SUMMED cross-dispersion column + raw scipy find_peaks --
    n_fibers_target: int = 0           # pin the detected fiber count (0 = use however many are found)
    y_low: int = 0                     # lowest spatial row find_peaks may search (0 = whole column)
    y_high: int = 0                    # highest spatial row find_peaks may search (0 = whole column)
    trace_step: int = 0                # spacing (px) between columns where peaks are detected while tracking (0 = auto: n_steps evenly-spaced columns)
    peak_prominence: float = 0.0       # find_peaks min prominence, counts (0 = off)
    peak_distance: float = 0.0         # find_peaks minimum distance (separation) between fibers, px (0 = off)
    match_radius: float = 8.0          # nearest-peak identity/spurious-rejection radius while tracking, px (a detected peak >this far from every known fiber is ignored)
    # -- IRAF apall-style in-aperture background (method=boxcar) --
    background: str = "none"           # none | fit (subtract a fitted background under each aperture)
    b_sample: str = "-12:-8,8:12"      # background row windows as offsets from the trace, e.g. -12:-8,8:12
    b_order: int = 1                   # background polynomial order across the sampled rows
    b_function: str = "chebyshev"      # background fit family: chebyshev | legendre | polynomial
    # -- 2D scattered-light background (background = surface) --
    bg2d_ncol: int = 5                 # wavelength columns sampled for the surface (5-7 typical)
    bg2d_nsum: int = 11                # columns median-combined per sampled wavelength
    bg2d_snap: int = 10                # snap-to-local-minimum half-width (px) when picking anchors
    bg2d_nauto: int = 24               # anchors the auto-seed places along the slit
    bg2d_slit_method: str = "spline3"  # slit-direction fit: spline3 | chebyshev | legendre | polynomial | linear
    bg2d_slit_order: int = 4           # order for the polynomial slit fits (ignored by spline3/linear)
    bg2d_anchors: str = ""             # picked anchors, "col:y1,y2;col:y1,y2" (written by the surface window)
    b_niterate: int = 0                # sigma-clip iterations on the background fit (0 = off)
    b_low_reject: float = 3.0          # low-side sigma for background rejection
    b_high_reject: float = 3.0         # high-side sigma for background rejection
    # -- IRAF apall-style cleaning / saturation --
    clean: bool = False                # method=optimal: reject deviant profile pixels (Horne) + re-extract
    lsigma: float = 4.0                # clean low-side sigma (optimal)
    usigma: float = 4.0                # clean high-side sigma (optimal)
    saturation: float = 0.0            # mask pixels at/above this level out of the sum (0 = off)
    # -- per-fiber apertures (written by the extract tuner; blank = lower/upper on every fiber) --
    aperture_file: str = ""            # CSV of per-fiber apertures: fiber, col (-1 = all wavelengths), centre offset, lower, upper  (or fiber, col, centre, half for symmetric); up to 50 wavelength knots per fiber
    # -- aperture-loss correction from a pinhole profile (applied at extraction to science, standard, flat and arc) --
    contam_fit: str = "ee"             # contamination / aperture-loss fits on the flat: ee (fibre-free background, core Gaussians, joint refit) | window (Gaussian + constant in +-pitch/2, SMI Paper II)
    contam_accept: float = 0.1         # ee: acceptance limit on |log10(data/model)| within +-pitch/2 of every trace
    contam_free_dist: float = 0.0      # ee: rows farther than this from every trace (px) are fibre-free and set the background; 0 = 0.8 x pitch
    aploss_correct: bool = False       # divide every extracted spectrum by the fraction of the fiber's light its aperture enclosed
    aploss_profile: str = ""           # pinhole frame (FITS), saved pinhole model (.npz), flat fits (contamination_fits.npz) or 'flat' (fit the trace flat); blank = crosstalk.pinhole / its cached model, else 'flat'
    aploss_ee: float = 0.98            # enclosed-energy fraction of the pinhole profile that defines the fiber's total light
    aploss_wavelength: str = "auto"    # auto = per wavelength only for fibers whose aperture varies with wavelength | always | never
    # -- profile of the optimal and joint methods; background of the flat --
    profile: str = "gaussian"          # optimal / legacy joint: gaussian = fixed fwhm | flat = each fiber's Gaussian core per column from the flat | flat+wings = that core plus the Lorentzian wing of the instrument description
    flat_background: bool = True       # subtract the science's background (background / b_* / bg2d_*) from the flat too
    # -- joint extraction: Gaussian + Lorentzian comb (SMI Paper II) --
    joint_model: str = "gl"            # gl = G+L profile calibrated on the flat (Paper II) | kernel = a sampled convolution kernel fitted on the flat, stored, and used with free amplitudes on the science | legacy = the 0.2.6 joint (extract.profile / fwhm, +-neighbours)
    joint_kernel_reach: float = 0.0    # kernel: half-extent of the kernel (rows); 0 = the median trace spacing
    joint_kernel_oversample: int = 2   # kernel: samples per row
    joint_kernel_slit_order: int = 4   # kernel: Legendre order of the kernel's variation along the slit
    joint_kernel_smooth: float = 0.1   # kernel: weight of the second-difference penalty (relative to the data)
    joint_kernel_bg_order: int = 2     # kernel: Legendre order of the background across the flat cut while fitting the kernel
    joint_kernel_per_trace: bool = True  # kernel: a kernel for every trace at every cut, all traces fitted together, pulled toward the slit series | false = the slit series alone
    joint_kernel_trace_pull: float = 1.0 # kernel per trace: weight (relative to the data) of the pull of every trace's kernel toward the slit series; 0 = no pull (the flat cannot then assign the light between neighbours)
    joint_wings: str = "auto"          # auto = flat | flat (whole-slit model of the flat) | fixed | none
    joint_slit_order: int = 2          # wings 'flat': Legendre order of f_l and log gamma along the slit at each cut
    joint_halo: bool = True            # wings 'flat': include the Paper II scattered-light halo (Moffat) in the whole-slit model
    joint_halo_q: float = 0.53         # wings 'flat': Moffat power-law index of the halo (Paper II: 0.53)
    joint_core: str = "auto"           # wings 'flat': core of every trace -- auto (disc when it fits the flat better) | gaussian | disc (flat-topped: fibre-face disc convolved with a Gaussian)
    joint_trace_disc: bool = True      # disc core: fit the disc radius of every trace (with its centre and core width) over joint_disc_cuts adjacent cuts | false = the radius along the slit for every trace
    joint_disc_cuts: int = 5           # disc radius per trace: adjacent flat cuts (each 2 joint_cut_half + 1 columns) that share the trace's radius, centre and width
    joint_disc_prior: float = 0.5      # disc radius per trace: width (rows) of the pull toward the whole-slit radius and core width; holds a trace the flat does not constrain near them (0 = no pull)
    joint_flag_resid: float = 0.025    # flag traces whose flat residual around the trace exceeds this fraction of the peak (QA, header JNTFLAG)
    wing_fl: float = 0.0               # Lorentzian wing peak / core peak for profile flat+wings and joint fixed wings; 0 = the instrument description (SMI: 0.03)
    wing_gamma: float = 0.0            # Lorentzian wing half width (rows) for profile flat+wings and joint fixed wings; 0 = the instrument description (SMI-300: 13; set 11 for SMI-200)
    joint_segment: int = 16            # traces per group (Paper II comb fit)
    joint_ncuts: int = 9               # flat cuts for the profile calibration
    joint_cut_half: int = 10           # columns either side of a cut, median-combined
    joint_order: int = 3               # Legendre order of the profile parameters along the dispersion
    joint_reach: float = 0.0           # profile extent (rows); 0 = where it falls below joint_wing_floor of the peak
    joint_wing_floor: float = 2e-3     # automatic reach: fraction of the core peak
    joint_background: str = "gaps"     # gaps | surface | none | constant | linear | quadratic
    joint_bg_iter: int = 2             # background 'gaps': refinements
    joint_shift: str = "none"          # none | frame (fit one rigid trace offset per frame against the flat traces)
    joint_shift_range: float = 4.0     # shift 'frame': search range (rows)
    joint_clip: float = 0.0            # reject pixels more than this many sigma from the model (0 = off)


@dataclass
class IllumParams:
    source: str = "fibermap"       # fibermap | flat | flat_sky | none
    csv_column: str = "illum_correction_factor"
    flat_path: str = ""            # used when source == "flat" or "flat_sky"
    sky_path: str = ""             # sky-emission RSS, used when source == "flat_sky"
    model: str = "pointwise"       # pointwise | smooth (fitted 2-D throughput surface)
    surface_order_fiber: int = 3   # smooth model: Chebyshev order across the slit
    surface_order_wave: int = 3    # smooth model: Chebyshev order along dispersion
    surface_sigma: float = 3.0     # smooth model: sigma clip on the surface fit
    min_throughput: float = 0.0    # relative floor; fibers below are FLAGGED, not boosted (0 = off)
    shrinkage: bool = False        # Wiener t/(t^2+sigma_t^2) instead of 1/t (smooth model)
    gray_from_sky: bool = False    # divide each science frame by per-fiber gray factors from its own sky lines (in skysub, after wavecal and flexure, before the sky is subtracted)
    sky_nlines: int = 5            # how many sky lines to use when gray_from_sky


@dataclass
class CrosstalkParams:
    enabled: bool = True           # master switch; the correction also stays off while pinhole is blank
    pinhole: str = ""              # raw 2-D pinhole frame; blank = correction off
    n_traces: int = 7              # pinhole spots along the slit (= slit zones)
    halfwidth: int = 25            # +/- px of wing profile recorded per pinhole
    nxbins: int = 8                # dispersion bins for the profile (wings vary with x)
    max_dist: float = 0.0          # correction reach from each trace centre (px); 0 = auto
    wing_floor: float = 1e-3       # auto reach: where the wing falls below this x peak
    mode: str = "solve"            # solve = exact banded (I+C) solve | subtract = first order
    isolation: float = 0.0         # a trace counts as isolated with no other trace above isolation_ratio of its peak within this many rows; 0 = halfwidth
    isolation_ratio: float = 0.02  # brightness limit for neighbours of an isolated trace


@dataclass
class WavecalParams:
    linelist: str = ""             # arc line list (wavelength [intensity] per row)
    arc_raw: str = ""              # raw 2-D arc; boxcar-extracted with the science/flat trace
    identify_method: str = "rascal"  # rascal (Hough+RANSAC, most lines) | spacing (lighter vote)
    kind: str = "legendre"         # legendre | chebyshev | poly | spline3
    order: int = 3
    cdelt: float = 0.5             # approximate dispersion (A/pixel) for autoidentify
    cdsearch: float = 0.1          # +/- search on cdelt
    cddir: int = 0                 # dispersion direction: 0 try both | +1 increasing | -1 decreasing
    min_snr: float = 5.0
    fwhm: float = 4.0
    ref_ap: int = -1                # reference aperture (fiber row) whose arc solution seeds the others in reidentify; -1 => auto (middle fiber)
    identify_lines: str = ""        # user identify file (pixel  wavelength per line); when set, batch wavecal uses EXACTLY these lines — no auto-ID
    reidentify_mode: str = "refit"  # refit | shift
    reidentify_window: int = 5      # recentring window (px) per fiber in reidentify
    reidentify_max_shift: int = 60  # max cross-correlation shift searched (px)
    reidentify_nlost: int = -1      # allowed lost lines before flagging; -1 => auto
    reidentify_trace: bool = True   # step outward fiber-to-fiber (vs direct to ref)
    flux_conserve: bool = True
    interp: str = "linear"         # used when flux_conserve is False
    output_sampling: str = "linear"  # output grid: linear | log | native (no resample)
    output_w1: float = 0.0         # output start wavelength (A); 0 => auto from solutions
    output_w2: float = 0.0         # output end wavelength (A);   0 => auto
    output_dw: float = 0.0         # output dispersion (A/pixel); 0 => auto
    output_nw: int = 0             # output pixel count;          0 => auto
    nsinc: int = 21                # sinc kernel half-width (interp == sinc)
    save_wave_ext: bool = False    # also write a per-pixel wavelength extension
    save_arc: bool = True          # also write the wavelength-calibrated ARC (arc_rss_wcal.fits) on the science grid
    wmin: float = 0.0              # 0 => unset
    wmax: float = 0.0


@dataclass
class FlatnormParams:
    target: str = "flat"           # flat = build a master flat from the flat frame and divide the science by it; science = legacy self-normalise the science in place
    flat_path: str = ""            # raw 2-D flat frame to build the master flat from; blank => use extract.trace_flat
    method: str = "chebyshev"      # polynomial | chebyshev | legendre | cubicspline
    order: int = 5
    sigma: float = 3.0
    iters: int = 5
    edge_cut: int = 100
    apply_throughput: bool = True  # max-of-means spatial throughput
    throughput_reference: str = "median"   # normalise the re-imposed throughput profile by the median fiber (default; keeps the count scale, robust) | max (legacy ceiling 1.0, anchored on one fiber) | mean
    propagate_flat_var: bool = True  # add the master flat's own variance (S^2 var_f/f^4) when flat-fielding; False = legacy variance


@dataclass
class SkysubParams:
    zoning: str = "auto"                # auto | none | database  (how zones are made)
    zone_by: str = "nt"                 # nt (non-telecentricity = input angle) | radius | throughput | flux | slit | column (what auto bins on)
    num_zones: int = 4
    zone_column: str = ""               # zone_by column: fiber-map column to bin on; zone_by throughput: optional column (blank = extracted flat)
    zone_center: str = ""               # zone_by radius: "x,y" arcsec centre; blank = object-array centre
    zone_edges: list = field(default_factory=list)  # explicit zone boundaries in the coordinate's units; [] = equal object-fiber populations
    zone_flux_window: str = ""          # zone_by flux: wavelength ranges lo:hi[,lo:hi] (A) for the per-fiber median; blank = all
    zone_sky_assign: str = "auto"       # auto | own | spread: how sky fibers join coordinate zones
    continuum_order: int = 3
    continuum_order_by_zone: list = field(default_factory=list)  # [] => use continuum_order for every zone; else per-zone override (index = zone)
    continuum_type: str = "Chebyshev"   # Chebyshev | Legendre | Spline3
    continuum_sigma: float = 3.0
    continuum_iters: int = 5           # sigma-clip iterations of the per-fiber continuum fit (IRAF fit1d nit on axis=1)
    subtract_sky_continuum: bool = True  # also remove the master sky CONTINUUM; false = sky lines only (IRAF sub_skycont=no)
    skyline_order: int = 1
    skyline_order_by_zone: list = field(default_factory=list)    # [] => use skyline_order for every zone; else per-zone override (index = zone)
    skyline_use_all: bool = False       # fit sky lines on all fibers vs sky-only
    skyline_use_all_by_zone: list = field(default_factory=list)  # [] => use skyline_use_all for every zone; else per-zone override (index = zone, entries true/false or null)
    master_iterations: int = 5
    master_sigma: float = 3.0
    sky_combine: str = "sigma_clip"     # mean | wmean | median | sigma_clip | minmax (how fibers are averaged into the sky)
    sky_combine_by_zone: list = field(default_factory=list)   # per-zone override (index = zone); [] = sky_combine everywhere
    sky_clip_center: str = "mean"       # sigma_clip centre: mean | median
    sky_clip_scale: str = "std"         # sigma_clip scale: std | mad
    sky_clip_combine: str = "auto"      # survivors combined by: auto | mean | wmean | median
    sky_nlow: int = 1                   # minmax: lowest values dropped per pixel
    sky_nhigh: int = 1                  # minmax: highest values dropped per pixel
    master_source: str = "zone_sky"     # zone_sky | zone_all | global_sky | global_all (fibers averaged into the master sky continuum)
    master_source_by_zone: list = field(default_factory=list)  # per-zone override (index = zone)
    skyline_model: str = "fit"          # fit = spatial polynomial across fibers | average = a single averaged line spectrum per zone
    skyline_model_by_zone: list = field(default_factory=list)  # per-zone override (index = zone)
    min_sky_per_zone: int = 6
    nt_per_arcsec: float = 0.0          # non-telecentricity per arcsec of radial offset; 0 => use the instrument's nt_scale
    split_nt_sign: bool = False         # treat +NT and -NT as separate zone families (4 zones => 2 per side, boundary at 0)
    subtract_model: bool = True         # spatial sky-line fit only at detected line columns (model subtraction); False = legacy fit at every column
    ivar_weight: bool = True            # inverse-variance weight the continuum, spatial-line and master-sky fits; False = legacy unweighted
    line_high_sigma: float = 2.0   # spatial line fit: clip fibers ABOVE the fit by this many sigma (rejects object emission; IRAF fit1d high)
    line_low_sigma: float = 3.0    # spatial line fit: clip fibers BELOW the fit by this many sigma (IRAF fit1d low)
    line_clip_iter: int = 5        # spatial line fit clip iterations; 0 = no clipping (legacy). Engages only when the fit has >= max(8, 2*(order+2)) fibers
    line_threshold: float = 2.5         # sky-line detection: median line flux > threshold x column noise
    line_grow: int = 2                  # grow detected line columns by this many px (catch the wings)
    use_sky_fibers: bool = True         # whether the fiber map's sky fibers are used (False => one global sky)
    n_sky_groups: int = 0
    mask: str = ""                 # wavelength ranges lo:hi[,lo:hi] (A) excluded from continuum and sky-line fits
    method: str = "zones"          # zones = sky fibers, zoned model | sky_frame = subtract a scaled separate sky exposure (NIRWALS-style)
    sky_frame: str = ""            # method sky_frame: sky RSS reduced like the science up to flexure (same fibers)
    sky_scale_order: int = 2       # method sky_frame: polynomial order in wavelength of the science/sky scale factor (0 = one constant)


@dataclass
class StdcorParams:
    n_bins: int = 30
    alpha_multiple: float = 5.0         # star-fiber radius = multiple * Moffat alpha (fiber selection)
    moffat_beta: float = 2.0            # Moffat PSF power index (beta/q) for the standard-star fit; 2.0 suits most seeing-limited data, raise/lower to match your PSF wings
    fix_fwhm: bool = False              # freeze the Moffat width across wavelength to the white-light fit (single seeing FWHM); False = width free per bin
    flux_estimator: str = "aperture"    # aperture = sum the data + model aperture correction (robust) | model = analytic pi*A*alpha^2 integral (fragile when alpha drifts)
    standard_rss: str = ""              # sky-subtracted standard RSS (the skysub _ss output); blank -> auto-detect *_ss.fits in the output dir


@dataclass
class FluxcalParams:
    catalog: str = ""              # standard star catalog (wave, F_lambda*1e-17)
    extinction: str = ""           # atmospheric extinction table (wave, mag/airmass)
    standard: str = ""             # 1-D standard-star spectrum (the stdcor _std1d output); blank -> --std / manifest
    telescope_diameter_m: float = 2.0
    function: str = "spline3"      # spline3 | legendre | chebyshev
    order: int = 6
    low_reject: float = 2.5
    high_reject: float = 2.5
    niter: int = 5
    band_width: float = 30.0
    catalog_scale: float = 1e-17   # catalog column-2 -> erg/cm2/s/A (IRAF/calspec 1e-17; ESO f*.dat 1e-16)
    catalog_units: str = "flux"    # flux (column 2 x catalog_scale = F_lambda) | abmag (column 2 is an AB magnitude: IRAF onedstds, ESO m*.dat)
    sample_step: float = 0.0       # sample the standard every this many A (0 = only at the catalog's own tabulated wavelengths)
    sample_exclude: str = ""       # wavelength ranges never sampled, "lo:hi,lo:hi" (e.g. the Balmer lines of a hot standard)


@dataclass
class FlexureParams:
    enable: bool = True           # measure + remove sky-line flexure zero point
    max_shift: float = 5.0        # reject sky-line matches beyond this (A)
    search: float = 4.0           # +/- window to find each sky line (A)
    use_sky_only: bool = True     # measure on sky fibers only
    sky_lines: list = field(default_factory=list)   # night-sky ruler wavelengths (A); [] => a default optical set. Set for other wavelength regimes (UV/NIR)


@dataclass
class TraceflexParams:
    enable: bool = True            # measure the trace flexure of every on-sky frame (offset of the traces from the flat, from the sky lines) before extraction
    apply: str = "ask"             # ask (prompt when run from a terminal, else auto) | auto (correct when the expected cross-talk change exceeds threshold) | yes | no (measure and report only)
    threshold: float = 0.005       # auto: correct when the offset changes the light in a neighbour or the fiber's own flux by more than this fraction (flat model)
    nlines: int = 10               # brightest sky lines used for the offset and the widths
    width_tolerance: float = 0.01  # tolerated effect of a profile-width change on the flux or the cross-talk; sets the tolerable width change, beyond which fibers are flagged
    ncuts: int = 3                 # flat cuts of the profile model when the extraction is not joint (a joint extraction shares its own model, extract.joint_ncuts)


@dataclass
class TelluricParams:
    source: str = "standard"      # standard | file | none
    transmission_path: str = ""   # used when source: file
    fit_order: int = 5            # standard-continuum order (source: standard)
    floor: float = 0.02           # minimum transmission (avoids blow-ups)
    bands: list = field(default_factory=list)   # telluric band windows as [[lo,hi],...] (A); [] => a default optical/NIR set. Set for your wavelength range
    sky_bridge: bool = True        # bridge the transmission across skysub's detected sky-line ranges (SKYLINES header) so std sky residuals can't paint lines back into the science
    airmass_scaling: bool = True   # scale the transmission to the science airmass: T_std ** ((X_sci / X_std) ** beta)
    beta_o2: float = 0.55          # airmass power of the O2 bands (B, A; saturated cores grow slower than linearly)
    beta_h2o: float = 0.60         # airmass power of the H2O bands
    fit_water: bool = False        # fit a scale of the water exponent on the science (water vapour changes independently of airmass)
    airmass_keyword: str = "AIRMASS"   # header keyword of the airmass (falls back to AIRMASS, SECZ)
    file_airmass: float = 0.0      # source: file -- airmass of the transmission file (0 = no airmass scaling)


@dataclass
class CubeParams:
    method: str = "gaussian"      # "gaussian" (Shepard/MaNGA) | "drizzle"
    out_arcsec_per_pixel: float = 0.5
    core_diameter_arcsec: float = 1.0
    gaussian_sigma_arcsec: float = 0.7
    rlim_arcsec: float = 1.6
    dar_correct: bool = False     # register wavelength planes for DAR
    parallactic_angle: float = 0.0   # deg E of N (DAR direction)
    ref_wave: float = 0.0         # DAR reference wavelength (0 => median)
    dar_temperature: float = 7.0  # site air temperature (deg C) for the DAR refraction model
    dar_pressure: float = 600.0   # site atmospheric pressure (mm Hg) for DAR
    dar_water_vapour: float = 8.0 # site water-vapour pressure (mm Hg) for DAR
    covariance: bool = False      # compute per-channel covariance factor
    celestial_wcs: bool = False   # write RA/Dec(TAN)+wavelength WCS
    position_angle: float = 0.0   # field PA (deg) for the celestial WCS
    pixel_shape: str = "rectangle" # output spaxel lattice: rectangle | hexagon
    objects_only: bool = True     # grid object fibers only (exclude sky-flagged fibers)
    x_min: float = 0.0            # cube x lower limit (arcsec); x_min == x_max -> auto
    x_max: float = 0.0            # cube x upper limit (arcsec)
    y_min: float = 0.0            # cube y lower limit (arcsec); y_min == y_max -> auto
    y_max: float = 0.0            # cube y upper limit (arcsec)
    show_progress: bool = True    # print a spatial-reconstruction progress bar while building the cube (needs the optional 'progress' package; no-op if absent)
    write_variance: bool = True    # also write an explicit VAR extension (1/IVAR) beside IVAR
    write_error: bool = False      # also write an ERR extension (sigma = sqrt(1/IVAR))


@dataclass
class CombineParams:
    method: str = "manual"        # "manual" | "auto"
    astrometry_file: Optional[str] = None    # FITS bintable: X_arcsec, Y_arcsec
    offsets_file: Optional[str] = None        # FITS/CSV: X_offset, Y_offset, flux_scale
    aperture_radius_pixels: float = 5.0       # auto-registration photometry
    # how the exposures are combined (fibra.core.stack); 'append' = dithers with
    # registration; any other mode combines the spectra row by row, without it
    mode: str = "append"          # append | mean | wmean | median | sum | sigma_clip | minmax | std | mad
    sigma_low: float = 3.0        # sigma_clip: lower threshold
    sigma_high: float = 3.0       # sigma_clip: upper threshold
    maxiters: int = 5             # sigma_clip: maximum rounds
    clip_center: str = "median"   # sigma_clip: median | mean
    clip_scale: str = "noise"     # sigma_clip: noise | mad | std
    clip_combine: str = "mean"    # sigma_clip / minmax: mean | wmean | median | sum
    nlow: int = 1                 # minmax: lowest values rejected per pixel
    nhigh: int = 1                # minmax: highest values rejected per pixel
    min_keep: int = 1             # sigma_clip / minmax: never keep fewer values
    ddof: int = 1                 # std (and std-scaled clipping): delta degrees of freedom
    sum_rescale: bool = True      # sum: rescale by N / n_used where values were rejected
    ext: str = ""                 # FITS extension holding the spectra (index or EXTNAME); blank = automatic
    planes: str = ""              # frames of a 3-D image to use: blank/all, or e.g. "0,2" or "1-3"
    output: str = ""              # combined RSS file; blank = combined_rss.fits in paths.output_dir


@dataclass
class Paths:
    input_dir: str = "."
    output_dir: str = "./product"
    fibermap: str = ""            # CSV (or leave blank to read from instrument)
    manifest: str = ""            # frame-typing manifest from `fibra setup` (optional)
    arc: str = ""                 # extracted arc RSS for wavecal (blank -> --arc / manifest)


@dataclass
class ReductionConfig:
    instrument: str = "SMI"
    paths: Paths = field(default_factory=Paths)
    detproc: DetprocParams = field(default_factory=DetprocParams)
    cosrem: CosremParams = field(default_factory=CosremParams)
    extract: ExtractParams = field(default_factory=ExtractParams)
    wavecal: WavecalParams = field(default_factory=WavecalParams)
    flexure: FlexureParams = field(default_factory=FlexureParams)
    flatnorm: FlatnormParams = field(default_factory=FlatnormParams)
    illum: IllumParams = field(default_factory=IllumParams)
    crosstalk: CrosstalkParams = field(default_factory=CrosstalkParams)
    skysub: SkysubParams = field(default_factory=SkysubParams)
    stdcor: StdcorParams = field(default_factory=StdcorParams)
    fluxcal: FluxcalParams = field(default_factory=FluxcalParams)
    telluric: TelluricParams = field(default_factory=TelluricParams)
    cube: CubeParams = field(default_factory=CubeParams)
    combine: CombineParams = field(default_factory=CombineParams)
    traceflex: TraceflexParams = field(default_factory=TraceflexParams)
    # named input bundles that share these parameters but point at different
    # files. Each maps name -> {input_dir, output_dir, flat_path, arc_raw,
    # standard}. Selecting one rewrites those input/output fields so e.g. a
    # 'science' and a 'standard' (separate night, separate flat/arc) reduce with
    # identical methods into separate output dirs (separate product stores).
    targets: dict = field(default_factory=dict)
    active_target: str = ""        # currently selected bundle ('' = use paths.* directly)
    # stages to run in bulk, in order (the user's canonical order).
    # flatfield runs BEFORE wavecal so flat-fielding happens in detector-pixel
    # space (science and the master flat share the same grid) and the science is
    # rectified afterwards. flatfield reads the 'flatnorm' + 'illum' sections.
    stages: list = field(default_factory=lambda: [
        "detproc", "cosrem", "traceflex", "extract", "flatfield", "wavecal", "flexure",
        "skysub", "stdcor", "fluxcal", "telluric", "cube", "combine"])

    _path: Optional[str] = field(default=None, repr=False)

    # -- mapping of section name -> dataclass type
    _SECTIONS = {
        "paths": Paths, "detproc": DetprocParams, "cosrem": CosremParams,
        "traceflex": TraceflexParams, "extract": ExtractParams, "wavecal": WavecalParams,
        "flexure": FlexureParams, "flatnorm": FlatnormParams, "illum": IllumParams,
        "crosstalk": CrosstalkParams,
        "skysub": SkysubParams, "stdcor": StdcorParams, "fluxcal": FluxcalParams,
        "telluric": TelluricParams, "cube": CubeParams,
        "combine": CombineParams,
    }

    # -- a target bundles these input/output fields: target-field -> (section, key)
    _TARGET_MAP = {
        "input_dir": ("paths", "input_dir"),
        "output_dir": ("paths", "output_dir"),
        "flat_path": ("flatnorm", "flat_path"),
        "arc_raw": ("wavecal", "arc_raw"),
        "standard": ("fluxcal", "standard"),
        "extinction": ("fluxcal", "extinction"),
    }

    # -- per-target FILE/DIR fields: things that genuinely differ between a science
    #    night and a standard night, so they must NOT leak from the previously
    #    active target when you switch to one that hasn't saved its own value yet.
    #    apply_target() resets any of these the target doesn't define back to its
    #    default. NOT listed (deliberately kept across targets): shared instrument/
    #    site files -- paths.fibermap, detproc.bpm_path (static detector), wavecal.
    #    linelist, fluxcal.catalog, fluxcal.extinction (same site) -- the cross-target
    #    fluxcal.standard (the science target consumes the standard's 1-D spectrum),
    #    and ALL reduction PARAMETERS (targets share methods, differ in files).
    _TARGET_FILE_FIELDS = (
        ("paths", "input_dir"), ("paths", "output_dir"),
        ("paths", "manifest"), ("paths", "arc"),
        ("detproc", "bias_path"), ("detproc", "dark_path"),
        ("extract", "trace_flat"),
        ("flatnorm", "flat_path"),
        ("wavecal", "arc_raw"),
        ("illum", "flat_path"), ("illum", "sky_path"), ("crosstalk", "pinhole"),
        ("skysub", "sky_frame"),
        ("stdcor", "standard_rss"),
    )

    # -- one-line section headers and per-parameter descriptions, written as
    #    inline comments by save()/write_default() so every config is
    #    self-documenting and can never drift from the dataclasses above.
    _SECTION_DOC = {
        "paths": "file locations",
        "detproc": "detector pre-processing (overscan/bias/dark/gain/BPM); ORIGINATES variance",
        "cosrem": "cosmic-ray rejection; refines the mask (var originated upstream if detproc ran)",
        "traceflex": "trace flexure before extraction: offset and rotation of the traces from the flat, measured on the sky lines, and the decision to correct them; profile-width check",
        "extract": "trace + extraction to an RSS; PROPAGATES variance",
        "wavecal": "wavelength solution (needs --arc and linelist); REBINS variance",
        "flexure": "sky-line flexure zero-point check (post-wavecal)",
        "flatnorm": "flatfield step 1: normalise the FLAT frame per fiber (var /= fit^2)",
        "illum": "flatfield step 2: illumination-correct the master flat (var /= factor^2)",
        "skysub": "zoned fiber-domain sky subtraction",
        "stdcor": "standard-star extraction (2-D Moffat over fibers -> 1-D spectrum)",
        "fluxcal": "absolute flux calibration (needs --std and catalog); var x= factor^2",
        "telluric": "telluric-absorption correction; var /= T^2",
        "cube": "datacube reconstruction; THREADS inverse-variance (+DAR/covariance/WCS)",
        "combine": "register and combine exposures: append dithers into one fiber set, or combine repeats fiber by fiber",
    }
    _DESC = {
        "instrument": "registered Spectrograph (gain, read noise, plate scale, sky fibers, NT). Unknown -> GENERIC.",
        "stages": "stages to run, IN ORDER. Remove a line to skip a stage. extract precedes downstream; wavecal precedes fluxcal.",
        "paths.input_dir": "folder scanned for *.fits raw frames",
        "paths.output_dir": "all products written here (auto-created)",
        "paths.fibermap": "fiber map CSV (trace, sky_x, sky_y [, is_sky, illum_correction_factor, zone_coord]); blank -> instrument default",
        "paths.manifest": "frame-typing manifest written by `fibra setup` (optional; lets run auto-find arc/std)",
        "paths.arc": "PRE-EXTRACTED arc RSS for wavecal (blank -> --arc; a raw arc in the manifest is auto-routed to wavecal.arc_raw and extracted with the science trace instead)",
        "fluxcal.standard": "1-D standard-star spectrum (the stdcor _std1d output) used to build the sensitivity function; blank -> --std, or the manifest",
        "detproc.overscan_region": "[y0,y1,x0,x1] overscan region (end-exclusive); null = skip overscan",
        "detproc.overscan_axis": "1 = overscan columns -> per-row level | 0 = rows -> per-column",
        "detproc.trim_region": "[y0,y1,x0,x1] science region to keep after overscan; null = keep all",
        "detproc.bias_path": "master bias frame to subtract; blank = none",
        "detproc.dark_path": "master dark frame to subtract; blank = none",
        "detproc.dark_exptime": "dark exposure time for scaling; 0 = no scaling",
        "detproc.bpm_path": "bad-pixel mask (nonzero = bad); blank = none",
        "detproc.apply_gain": "convert ADU -> electrons (recommended; variance assumes electrons)",
        "detproc.orient": "reorient raw frames into the pipeline's canonical layout (dispersion along columns/x, fibers along rows/y). Use for instruments whose detector is transposed or flipped: none | transpose | flipx | flipy | rot90 | rot180 | rot270 (combine left-to-right with '+', e.g. 'transpose+flipx'). Applied after overscan/trim/bias/dark, which stay in native detector coordinates",
        "detproc.chip_gaps": "chip gaps of a mosaic detector, masked in the raw frame and carried through extraction, wavelength calibration (moved with each fiber's wavelength solution), flat normalisation, sky subtraction, sensitivity, telluric continuum and cube resampling: blank = the instrument description (chip_gaps) | none | auto = runs of zero-filled columns of a mosaicked frame | 'lo-hi,lo-hi' = unbinned raw-frame pixels along the instrument's chip_gap_axis (divided by the binning from CCDSUM)",
        "detproc.chip_gap_pad": "pixels added on each side of every chip gap (the gap edges are not clean); -1 = the instrument description (chip_gap_pad)",
        "cosrem.method": "lacosmic = single-frame Laplacian | temporal = MAD across repeats",
        "cosrem.sigclip": "detection threshold (robust sigma). lower=more aggressive, raise=safer",
        "cosrem.fiber_width": "rows of the fiber-aware background median (px); ~fiber FWHM",
        "cosrem.contrast": "Laplacian / fine-structure (M3 - M7(M3)) limit; raise to protect sharp line cores",
        "cosrem.sigma_high": "upper clip for temporal mode ONLY (ignored by lacosmic)",
        "cosrem.grow": "mask dilation iterations around each hit; 0 = hit pixel only",
        "cosrem.object_frames": "temporal mode ONLY: object frames to median-stack (>=3, same field, aligned); blank -> all science frames",
        "extract.method": "boxcar | optimal (Horne profile-weighted) | joint (cross-talk deconvolving; Gaussian + Lorentzian profiles of SMI Paper II, see extract.joint_*)",
        "extract.lower": "lower aperture edge offset from trace centre (px, negative)",
        "extract.upper": "upper aperture edge offset (px, positive). upper-lower ~ profile width",
        "extract.trace_order": "polynomial order of the trace vs dispersion; raise for curved traces",
        "extract.nsum": "dispersion columns SUMMED to build the cross-dispersion profile (same window at the reference column and while tracking); raise for faint flats",
        "extract.trace_source": "science = trace each frame from its own continuum | flat = trace once from a flat and reuse it (recommended; the arc reuses this trace too)",
        "extract.trace_flat": "continuum flat to trace from when trace_source = flat (arcs and faint frames borrow this trace)",
        "extract.ref_column": "dispersion column where fibers are first detected (blank = image centre); move it off a bad/saturated column",
        "extract.y_shift": "spatial offset in pixels applied to every aperture centre; nudge the trace up (+) or down (-)",
        "extract.clip_neighbours": "clip apertures at neighbour midpoint to limit cross-talk; OFF (default) = Tier-0 fixed +/- aperture",
        "extract.fwhm": "fiber profile FWHM (px) for optimal/joint extraction",
        "extract.neighbours": "joint (joint_model legacy): number of adjacent fibers coupled on each side; couplings beyond are left out of the normal matrix, and the SMI Lorentzian wing reaches the third neighbour, so 3 (default) for SMI data",
        "extract.trace_function": "polynomial | legendre | chebyshev (trace fit basis; legendre/chebyshev are better conditioned for curved traces)",
        "extract.trace_niterate": "sigma-clip iterations on the per-fiber trace fit (0 = no rejection)",
        "extract.trace_low_reject": "low-side sigma for trace-fit rejection (used when trace_niterate > 0)",
        "extract.trace_high_reject": "high-side sigma for trace-fit rejection (used when trace_niterate > 0)",
        "extract.n_fibers_target": "pin the detected fiber count to this many (keep the brightest N at the reference column); 0 = use however many find_peaks returns",
        "extract.y_low": "lowest spatial (cross-dispersion) row find_peaks is allowed to search; 0 = whole column. No fiber is detected below this row, so fiber-free bottom edges are ignored",
        "extract.y_high": "highest spatial (cross-dispersion) row find_peaks is allowed to search; 0 = whole column. No fiber is detected above this row, so fiber-free top edges are ignored",
        "extract.trace_step": "spacing in pixels between the dispersion columns where fibers are re-detected while tracking; smaller = more detection columns (more robust, slower). 0 = auto (n_steps evenly-spaced columns)",
        "extract.peak_prominence": "scipy find_peaks: minimum prominence on the summed column (counts) -- how far a peak must stand out from the baseline; the primary fiber-vs-noise selector. 0 = off",
        "extract.peak_distance": "scipy find_peaks: minimum distance (separation) between fibers (pixels); 0 = off",
        "extract.match_radius": "identity/spurious gate while tracking: a detected peak more than this many pixels from every known fiber is ignored (px). Larger tolerates more curvature/jitter; smaller rejects blends and cosmics more aggressively",
        "extract.background": "none | fit (apall in-aperture background: a polynomial under each aperture from the b_sample rows) | surface (a global 2D scattered-light background built from anchors picked in the fiber gaps at several wavelengths and interpolated across the frame -- better on a densely packed slit, where the gaps are too narrow for a per-aperture fit). boxcar only",
        "extract.b_sample": "background row windows as offsets from the trace centre, e.g. -12:-8,8:12 (place them in the fiber gaps)",
        "extract.b_order": "polynomial order of the in-aperture background across the sampled rows (0 = constant, 1 = linear)",
        "extract.b_function": "polynomial family for the in-aperture background fit: chebyshev (default) | legendre | polynomial (plain power series). They are equivalent in exact arithmetic, but the orthogonal families are far better conditioned once the order rises or the sample windows sit asymmetrically about the trace -- exactly when a power series starts to swing between the windows (condition number 3 vs 4277 for order 3 on -12:-8,8:12)",
        "extract.bg2d_ncol": "how many dispersion columns the 2D background is sampled at (5-7 is usually enough; scattered light varies slowly with wavelength)",
        "extract.bg2d_nsum": "columns median-combined at each sampled wavelength, so the slit profile is not photon-noise limited",
        "extract.bg2d_snap": "half-width (px) of the snap-to-local-minimum window when an anchor is picked: a click lands near a gap, not in it, so snapping puts the anchor on the actual inter-fiber floor",
        "extract.bg2d_nauto": "how many anchors the auto-seed spreads along the slit; it favours the deepest minima but forces coverage so no stretch is left unanchored",
        "extract.bg2d_slit_method": "curve fitted through one column's anchors along the slit: spline3 (follows structure between widely spaced anchors) | chebyshev | legendre | polynomial | linear (steadier when the anchors are sparse or noisy)",
        "extract.bg2d_slit_order": "order of the polynomial slit fits; ignored by spline3 and linear",
        "extract.bg2d_anchors": "the picked anchors themselves, 'col:y1,y2,...;col:y1,...'. Written by the background surface window; edit by hand only if you know the row numbers",
        "extract.b_niterate": "sigma-clip iterations on the background fit (0 = no rejection)",
        "extract.b_low_reject": "low-side sigma for background-fit rejection (used when b_niterate > 0)",
        "extract.b_high_reject": "high-side sigma for background-fit rejection (used when b_niterate > 0)",
        "extract.clean": "optimal only: reject deviant profile pixels (Horne cleaning) above usigma / below lsigma and re-extract",
        "extract.lsigma": "clean low-side rejection sigma (optimal, when clean = True)",
        "extract.usigma": "clean high-side rejection sigma (optimal, when clean = True)",
        "extract.saturation": "mask pixels at or above this level out of the sum (0 = off); boxcar and optimal",
        "extract.aperture_file": "per-fiber aperture table (CSV: fiber, col or -1, centre offset, lower, upper; or fiber, col, centre, half). Written by the extract tuner as apertures.csv; blank = lower/upper on every fiber",
        "extract.contam_fit": "fit of the flat behind the contamination map (fibra contam) and the aperture-loss profile from the flat. ee: per cut, the background is taken from the rows with no fibre light (extract.contam_free_dist from every trace: block gaps and the rows beyond the slit ends), a median per segment joined by a shape-preserving curve (PCHIP) and held at or above zero, and subtracted; a Gaussian per trace is fitted to its core (+-pitch/4, no neighbour data, no constant), and all Gaussians of a fibre block are refitted together (noise-weighted, centre within +-pitch/4, width 0.3 to pitch), so the light between fibres is shared by the neighbours' own models; the Gaussian area is then the 100% EE. window: a Gaussian plus a constant within +-pitch/2 of each trace (SMI Paper II); the window takes in neighbour light and leaves part of it to the constant",
        "extract.contam_accept": "ee: acceptance of the fit -- |log10(data/model)| below this value in every row within +-pitch/2 of a trace, the model being the Gaussians plus the background; trace-cuts above it are flagged (flag 4) and counted in the log",
        "extract.contam_free_dist": "ee: distance (px) from every trace centre beyond which a row holds no fibre light and enters the background; 0 = 0.8 x the median trace spacing of the cut. Rows farther than three spacings beyond the outer traces are not used",
        "extract.aploss_correct": "divide every boxcar-extracted spectrum (science, standard, flat, arc) by the fraction of the fiber's light its aperture enclosed, per fiber and column from the apertures actually used; cross-talk is removed before the division",
        "extract.aploss_profile": "profile for the aperture-loss correction: a pinhole exposure (FITS) or saved pinhole model (.npz), the flat fits of the contamination map (contamination_fits.npz), or 'flat' to fit the trace flat (after the extraction's background); blank = crosstalk.pinhole or its cached model, otherwise 'flat'",
        "extract.aploss_ee": "enclosed-energy fraction of the pinhole profile taken as the fiber's total light (0.98 = the central 98%)",
        "extract.aploss_wavelength": "auto = per-wavelength fractions only for fibers whose aperture varies with wavelength (one value otherwise) | always | never",
        "extract.profile": "cross-dispersion profile of the optimal method and the legacy joint: gaussian = one Gaussian of FWHM extract.fwhm for every fiber | flat = each fiber's Gaussian core (width and centre per column) fitted on the trace flat | flat+wings = that core plus each fiber's Lorentzian wing fitted on the same flat with the whole-slit model of the joint method (extract.joint_wings; the wing of the instrument description, extract.wing_fl / extract.wing_gamma, only with joint_wings fixed or when the flat fit fails); never measured on a pinhole",
        "extract.joint_kernel_reach": "joint_model kernel: half-extent of the kernel in rows; 0 = the median trace spacing. Light beyond falls to the background; a longer kernel puts light at the neighbours' positions, where the flat cannot tell it from their amplitudes away from the slit gaps and ends",
        "extract.joint_kernel_oversample": "joint_model kernel: kernel samples per row; the traces' sub-pixel phases sample the kernel between rows",
        "extract.joint_kernel_slit_order": "joint_model kernel: Legendre order of the kernel's variation along the slit (K(u; s) = sum P_m(s) K_m(u)); 3-4 follows an asymmetry that grows toward both slit ends with opposite sign",
        "extract.joint_kernel_smooth": "joint_model kernel: weight of the second-difference penalty on the kernel, relative to the data's weight; larger smooths the core more",
        "extract.joint_kernel_per_trace": "joint_model kernel: after the slit series is fitted at a cut, the kernels of all traces are fitted together in a single linear solve (the amplitudes held, then refitted; three rounds), each the series kernel plus a correction of its own, smoothed like the series and pulled toward it with weight extract.joint_kernel_trace_pull. A trace whose image differs from its neighbours' (trace 244 of SMI-300) then gets its own shape | false = the slit series for every trace",
        "extract.joint_kernel_trace_pull": "joint_model kernel per trace: weight of the pull of every trace's kernel toward the slit series, relative to the data's weight. Light at a neighbour's position cannot be told from that neighbour's amplitude in a regular comb, so without a pull (0) the kernels take the flat's noise and trade light with the neighbours (a 40% flux error in the synthetic test); larger values keep the kernels nearer the series",
        "extract.joint_kernel_bg_order": "joint_model kernel: Legendre order of the background across the flat cut, fitted together with the kernel",
        "extract.joint_model": "gl = Gaussian core + Lorentzian wing per trace (SMI Paper II), cores calibrated on the trace flat, all traces of a group solved together per column | kernel = the flat cut modelled as the trace positions (free amplitudes) convolved with a sampled kernel that varies along the slit (Legendre series) and the dispersion (cuts), fitted on the trace flat and stored as joint_kernel.npz; the science and the flat are extracted with the stored kernels, the amplitudes of all traces of a group solved together per column. Follows any profile shape, asymmetric shapes included, without a parametric form | legacy = the 0.2.6 joint (Gaussian of extract.fwhm or extract.profile, +-extract.neighbours)",
        "extract.joint_wings": "auto = flat | flat = from the flat itself: a forward model of the whole slit at every cut (Paper II Eq. 1 for every trace -- core, Lorentzian wing, scattered-light halo -- and one constant), so the wings' summed pedestal is modelled across the slit, with its fall-off at the slit ends, gaps and dead fibres, instead of being absorbed by a background| fixed = the wing of the instrument description (extract.wing_fl, extract.wing_gamma) | none = Gaussian only",
        "extract.joint_slit_order": "wings flat: Legendre order of the wing peak ratio f_l and of log gamma along the slit, per cut (smoothed along the dispersion afterwards)",
        "extract.joint_halo": "wings flat: include the scattered-light halo of Paper II (a Moffat per trace, sharing the trace's amplitude) in the whole-slit model",
        "extract.joint_halo_q": "wings flat: power-law index of the halo Moffat (Paper II: 0.53)",
        "extract.joint_trace_disc": "disc core: the whole-slit fit of every cut takes the disc radius from a smooth function along the slit; with true, the radius of every trace is then fitted together with its centre and core width over extract.joint_disc_cuts adjacent cuts, inside the whole-slit model of the cut (wings, halo and constant held), and smoothed along the dispersion like the other per-trace parameters. A fibre whose face images smaller or larger than its neighbours (at a slit end, say) then has its own radius instead of a residual that its centre and width cannot absorb | false = the radius along the slit for every trace",
        "extract.joint_disc_cuts": "disc radius per trace: number of adjacent flat cuts, each 2 x extract.joint_cut_half + 1 columns wide, that share a trace's radius, centre offset and core width (amplitudes free per cut). In a single cut the radius and the core width trade off",
        "extract.joint_disc_prior": "disc radius per trace: width (rows) of a Gaussian pull of the radius toward the whole-slit radius, and of the core width toward the whole-slit width. A trace the flat does not constrain (a weak or partly covered fibre) stays near those values; a well-constrained trace is not affected. Traces held by the pull are counted in the log and kept in the profile model (rd_pulled). 0 = no pull",
        "extract.joint_flag_resid": "QA: residual rms of the flat model around each trace (rows within half a pitch of the trace), as a fraction of the cut's peak, median over the cuts; traces above this value are listed in the log and the header of the extracted frames (JNTFLAG, JNTFLAGS; traces numbered from 1, as in extract.aperture_file) and kept in the profile model (flagged, indices from 0). The profile there is not followed by the model (an asymmetric fibre image, for instance); excluding the fiber or a small aperture are the remedies (extract.aperture_file)",
        "extract.joint_core": "wings flat: core of every trace's profile. gaussian = exp(-y^2/2 sigma^2) as in SMI Paper II | disc = flat-topped: the chord profile of the uniformly lit fibre face (a disc of radius r_d, along the slit) convolved with a Gaussian of width sigma (per trace); a Gaussian core fitted to a flat-topped profile leaves the shoulders to the wing and drives f_l toward zero | auto = both fitted at the middle cut of the flat, disc when it lowers the residual rms by more than 20%",
        "traceflex.enable": "measure the trace flexure of every on-sky frame before extraction: the offset of the traces from the flat traces at each sky emission line, with the profile model of the flat, and a straight line through these offsets along the dispersion (the offset at the middle column and the rotation, judged against its error with at least five lines); frames without sky lines are passed on unchanged",
        "traceflex.apply": "correct the measured offset (and the rotation, when significant)? ask = report them and the cross-talk expected (from the flat model) and ask (without a terminal: as auto) | auto = correct when the expected change exceeds threshold | yes = always | no = measure and report only. The correction moves the science traces used by extract by the offset, or by the fitted line when the rotation is significant (the image is not resampled); offset, rotation, expected cross-talk and decision go into the header (TRREG*), the provenance and the QA",
        "traceflex.threshold": "auto: correct when the measured offset (or, with a significant rotation, the larger offset at the frame ends) changes the light found in a neighbour, or the fiber's own flux, by more than this fraction (computed from the flat model)",
        "traceflex.nlines": "number of the brightest sky lines used to measure the trace offset, the rotation and the profile widths; a rotation is judged only with at least five lines",
        "traceflex.width_tolerance": "profile width (defocus) is not modelled: the width per fiber is measured from the same sky-line fits against the flat, and fibers whose width change has an effect on the flux or the cross-talk above this fraction (computed from the flat model), by more than twice the width's measurement error, are flagged. Mitigation per fiber in the aperture table (extract.aperture_file): a row 'fiber, exclude' masks the fiber, or a small half-width shrinks its aperture",
        "traceflex.ncuts": "cuts of the flat used for the profile model when the extraction is boxcar or optimal (joint_glprofile_light.npz, a Legendre order of at most 2 along the dispersion); a joint extraction shares its own model (extract.joint_ncuts cuts). Fewer cuts build the model faster; the offset needs only the profile near the sky lines",
        "extract.wing_fl": "Lorentzian wing of the trace profile, peak as a fraction of the core peak (SMI Paper II f_l = eta / (1 - eta)), used only with extract.joint_wings fixed (and as the fallback of profile flat+wings when the flat fit fails); 0 = the instrument description (SMI: 0.03, the Paper II demonstration value)",
        "extract.wing_gamma": "Lorentzian wing half width at half maximum (rows), used only with extract.joint_wings fixed (and as the fallback of profile flat+wings when the flat fit fails); 0 = the instrument description (SMI-300: 13; SMI-200: set 11)",
        "extract.joint_segment": "traces per group: the calibration fits each group as a comb, and the extraction solves each group with enough neighbours on either side to cover the wing reach (Paper II: 16)",
        "extract.joint_ncuts": "cross-cuts of the flat used to calibrate the gl profile (width and centre per trace, smoothed along the dispersion)",
        "extract.joint_cut_half": "columns either side of each calibration cut, median-combined",
        "extract.joint_order": "Legendre order of the gl profile parameters along the dispersion",
        "extract.joint_reach": "extent of each gl profile (rows); the extracted flux is the trace's light within +- this distance. 0 = where the profile falls below extract.joint_wing_floor of the core peak (capped at 80 rows)",
        "extract.joint_wing_floor": "automatic reach: the profile level, as a fraction of the core peak, at which the reach is set",
        "extract.joint_background": "gaps = a smooth 2D background measured on the trace-free rows (slit gaps, slit ends) from the residual of the traces model, so the wing light in the gaps is not taken for background | surface = subtract the extract.background surface (bg2d_anchors) first | none = no background | constant = a constant per group in the solve, as in the Paper II comb fit (in a packed comb it trades off with a common offset of the amplitudes; only for groups with gaps) | linear = constant plus slope per group (same caveat) | quadratic = up to curvature per group (same caveat)",
        "extract.joint_bg_iter": "background gaps: solve / measure refinements",
        "extract.joint_shift": "none = use the traces as given | frame = fit one rigid offset of all traces against the frame before the solve (trace flexure between the flat and the science, Paper II Appendix B)",
        "extract.joint_shift_range": "shift frame: search range in rows",
        "extract.joint_clip": "gl joint: reject pixels more than this many sigma from the model and solve again (0 = off; cosmic rays are normally masked by cosrem)",
        "extract.flat_background": "subtract from the flat the same background as from the science (extract.background with its b_* / bg2d_* settings), so both are measured on one baseline; false = extract the flat without background subtraction",
        "wavecal.linelist": "arc list: wavelength [intensity] per row. REQUIRED (blank -> stage skipped)",
        "wavecal.arc_raw": "raw 2-D arc frame, BOXCAR-extracted with the science/flat trace; blank -> use paths.arc (already-extracted RSS)",
        "wavecal.identify_method": "line identification: rascal = Hough seed + polynomial RANSAC (most lines, no zero-point guess) | spacing = lighter spacing-vote",
        "wavecal.kind": "legendre | chebyshev | poly | spline3 (form of w(pixel))",
        "wavecal.order": "fit order / spline knots; keep well below #identified lines",
        "wavecal.cdelt": "APPROXIMATE dispersion (A/px) seed for autoidentify (need not be exact)",
        "wavecal.cdsearch": "+/- search range (A/px) around cdelt; widen if cdelt uncertain",
        "wavecal.cddir": "dispersion direction for Auto-ID and the template overlay: 0 = try both, +1 = wavelength increases with pixel, -1 = decreases",
        "wavecal.min_snr": "min arc-line S/N; lower to use fainter lines. Also the acceptance threshold when lines are re-found in every other fiber: a line counts only if it stands this many times above that fiber's own noise, so a dead or unlit fiber is flagged instead of being fitted to noise. Faint fibers (low throughput) then solve with fewer lines and are listed in the wavecal warning; lower this (e.g. 3) to keep more of their lines at the cost of noisier centroids",
        "wavecal.fwhm": "expected arc-line FWHM (px); sets min peak separation",
        "wavecal.ref_ap": "reference aperture (fiber row index) whose arc solution seeds reidentification of all other fibers; -1 = auto (middle fiber). Set to a bright, clean fiber if the middle one is poor",
        "wavecal.identify_lines": "path to a user identify file (two columns: pixel  wavelength, written automatically when you Accept in the interactive Identify window). When set and the file exists, the batch wavecal fits the reference solution from EXACTLY these user-identified lines and runs no automatic identification; reidentify propagates only them. Clear the field to return to Auto-ID",
        "wavecal.reidentify_mode": "refit = per-fiber re-fit (best) | shift = rigid shifted reference",
        "wavecal.reidentify_window": "recentring window (px) used to refine each line per fiber",
        "wavecal.reidentify_max_shift": "max cross-correlation shift (px) searched between adjacent fibers",
        "wavecal.reidentify_nlost": "allowed lost lines per fiber before it is flagged; -1 = auto",
        "wavecal.reidentify_trace": "true = step outward fiber-to-fiber (IRAF-like) | false = reference every fiber directly",
        "wavecal.flux_conserve": "true = flux-conserving rebin (spectrophotometry) | false = interpolate",
        "wavecal.interp": "linear | poly3 | poly5 | spline3 | sinc (used ONLY when flux_conserve: false)",
        "wavecal.output_sampling": "output grid: linear | log | native (native = keep pixels, store wavelength map, no resample)",
        "wavecal.output_w1": "output start wavelength (A); 0 = auto from the solutions",
        "wavecal.output_w2": "output end wavelength (A); 0 = auto",
        "wavecal.output_dw": "output dispersion (A/pixel); 0 = auto",
        "wavecal.output_nw": "output pixel count; 0 = auto",
        "wavecal.nsinc": "sinc interpolation kernel half-width (used when interp = sinc)",
        "wavecal.save_wave_ext": "also write <frame>_wavemap.fits: every fiber's dispersion solution evaluated at every detector pixel (fibers x pixels, Angstrom), the native wavelengths before resampling",
        "wavecal.save_arc": "also write the ARC rectified onto the SAME wavelength grid as the science (<out>/arc_rss_wcal.fits), using the same solutions and the same dispcor settings. Combine and cube these exactly like the science and the arc cube's WAVE axis is the science cube's by construction -- which is how you verify the wavelength axis end to end and measure the per-spaxel LSF from arc lines",
        "wavecal.wmin": "restrict linelist to wavelength >= wmin (A); 0 = unset",
        "wavecal.wmax": "restrict linelist to wavelength <= wmax (A); 0 = unset",
        "flexure.enable": "measure + remove the sky-line wavelength zero-point shift",
        "flexure.max_shift": "reject sky-line matches beyond this offset (A)",
        "flexure.search": "+/- window to locate each reference sky line (A)",
        "flexure.use_sky_only": "measure flexure on sky fibers only (true) vs all fibers",
        "flexure.sky_lines": "night-sky emission lines used as the flexure ruler, as a YAML list of wavelengths in Angstrom. Empty = a built-in bright optical set (5577, 5890, 6300, ...). Override for UV/NIR instruments or a custom sky-line set",
        "flatnorm.propagate_flat_var": "when flat-fielding the science, also propagate the master flat's own variance term S^2*var_f/f^4 so edge fibers carry honest errors (part of the optional illumination noise fixes). false = legacy variance (science var / flat^2 only)",
        "flatnorm.target": "flat = build a master flat (illumination-correct the flat frame FIRST, then normalise it) and DIVIDE the science by it (correct fiber flat-fielding; must run before wavecal). In this standard mode a frame recognised as a FLAT (manifest type, or the configured flat path) is never processed past flatfield | science = legacy self-normalise the science in place",
        "flatnorm.flat_path": "raw 2-D flat frame used to build the master flat (extracted with the science trace); blank => use extract.trace_flat. Only used when target=flat.",
        "flatnorm.method": "polynomial | chebyshev | legendre | cubicspline (continuum basis)",
        "flatnorm.order": "continuum order / spline knots; raise to follow structured lamps",
        "flatnorm.sigma": "MAD rejection threshold while fitting the continuum",
        "flatnorm.iters": "max sigma-clip iterations",
        "flatnorm.edge_cut": "pixels masked at EACH end before fitting (detector roll-off guard)",
        "flatnorm.apply_throughput": "re-impose relative fiber throughput (max-of-means, ceiling 1.0)",
        "flatnorm.throughput_reference": "what the re-imposed per-fiber throughput profile is divided by. median (default) anchors on the typical fiber, so flat-fielding preserves the frame's count scale and no single hot fiber can shift every science count; max is the legacy ceiling-1.0 behaviour, which anchors on one (possibly outlying) fiber and multiplies every count by 1/median(profile) -- the reason flat-fielded frames came out uniformly brighter; mean is the arithmetic middle ground. Relative fiber-to-fiber correction is IDENTICAL in all three -- only the overall scale differs",
        "illum.source": "fibermap = CSV column | flat = per-fiber flat mean | flat_sky = Tier-0 Flat/Sky ratio | none = OFF. Applied INSIDE the flat-field stage, to the extracted flat BEFORE it is normalised, so the throughput profile that normalise_flat re-imposes describes the true on-sky fiber response. A missing source/column is now a loud WARNING, not a silent skip",
        "illum.csv_column": "fiber-map column read when source: fibermap",
        "illum.flat_path": "flat RSS used when source: flat (per-fiber mean) or flat_sky (central-column throughput)",
        "illum.sky_path": "sky-emission RSS used when source: flat_sky (spatial profile at the brightest airglow line)",
        "illum.model": "pointwise = legacy per-fiber scalar divide | smooth = fit a factorised t = a_f * g(x) * V(slit,x) surface to the flat and divide by that. The smooth model averages the correction over thousands of pixels, removing the sigma_t/t noise that pointwise division injects into low-throughput edge fibers, while keeping the true gradient",
        "illum.surface_order_fiber": "smooth model: Chebyshev order of the V surface across the slit (fiber direction)",
        "illum.surface_order_wave": "smooth model: Chebyshev order of the V surface along dispersion",
        "illum.surface_sigma": "smooth model: sigma-clip threshold when fitting the surface (rejects dead/deviant fibers)",
        "illum.min_throughput": "relative throughput floor (fraction of the peak fiber). Fibers below it are FLAGGED in the mask instead of being boosted -- boosting them only amplifies noise. 0 disables",
        "illum.shrinkage": "apply the Wiener form t/(t^2+sigma_t^2) instead of 1/t: identical where the model is well measured, rolls off where sigma_t ~ t (bounded variance, small book-kept flux bias). Needs model: smooth",
        "illum.gray_from_sky": "measure per-fiber gray factors on the brightest sky emission lines of each science frame (every fiber sees the same sky) and divide that frame by them (variance by the square) before the sky is subtracted, on top of the flat field and the input-illumination correction. Measured in the skysub stage, on the wavelength-calibrated and flexure-corrected frame, so every line sits at the same column in every fiber; normalised to median 1 over the fibers. Corrects a throughput of the sky fibers that differs from the flat's and changes along the track, which would otherwise appear as a sky residual in every fiber. The factors go to <frame>_skygray.csv and the header (SKYGRAY, SKYGNL, SKYGSKY, SKYGOBJ, SKYGLO, SKYGHI, SKYGSCT, SKYGWL). No extra calibration exposure needed",
        "illum.sky_nlines": "number of sky lines used by gray_from_sky (the brightest in the sky-fiber median; the factor of a fiber is the median over the lines)",
        "crosstalk.enabled": "master on/off switch for the wing cross-talk correction; even when on, nothing runs until crosstalk.pinhole is set. The correction is OPTIONAL either way",
        "crosstalk.pinhole": "raw 2-D pinhole-mask frame with isolated traces. When set, extraction is followed by a wing cross-talk correction: each pinhole trace defines a slit zone (nearest-pinhole in y, symmetric about the trace) whose measured profile gives the fraction of every fiber's flux that lands in its neighbours' apertures",
        "crosstalk.n_traces": "number of pinhole spots along the slit; each becomes one slit zone with its own wing profile",
        "crosstalk.halfwidth": "half-width in px of the recorded cross-dispersion wing profile",
        "crosstalk.nxbins": "dispersion bins the profile is measured in (wings vary along the spectrum); fractions are interpolated between bins",
        "crosstalk.max_dist": "how far from a trace centre the contamination model reaches, in px. 0 = automatic: the distance where the strongest measured wing drops below crosstalk.wing_floor of its peak",
        "crosstalk.wing_floor": "peak fraction defining the automatic reach when max_dist = 0",
        "crosstalk.mode": "solve = exact banded solve of (I+C) F_true = F_meas per column | subtract = single-pass first-order subtraction c_ij * F_j",
        "crosstalk.isolation": "rows within which an isolated trace has no other trace brighter than isolation_ratio of its peak; lets crosstalk.pinhole be any frame with some isolated traces (e.g. a bright star on a few fibers). 0 = halfwidth",
        "crosstalk.isolation_ratio": "brightness limit, relative to the trace's peak, for the neighbours of an isolated trace",
        "skysub.zoning": "auto = bin the zone_by quantity into zones (num_zones of equal object-fiber count, or zone_edges); with zone_by nt the count is capped so each zone holds min_sky_per_zone sky fibers, and a telecentric instrument or a frame without sky fibers gets a single global sky | none = a single global sky | database = the fiber map's zone_coord column taken verbatim as zone ids, one zone per id (ignores zone_by, num_zones and min_sky_per_zone). Legacy values: instrument -> auto; fibermap, labels -> database; radius, throughput, flux, slit, column -> auto with that zone_by",
        "skysub.zone_by": "nt = the instrument's non-telecentricity, i.e. the input angle of the light at each fiber (input_angle is accepted as a name for it) | radius = on-sky distance from zone_center | throughput = relative fiber throughput (zone_column, else the extracted flat, else a throughput column of the fiber map) | flux = each fiber's median flux in this frame (zone_flux_window) | slit = position along the slit (trace) | column = any numeric fiber-map column named by zone_column",
        "skysub.zone_column": "zone_by column: the fiber-map column to bin on. zone_by throughput: an optional fiber-map column to use instead of the extracted flat (blank = flat_rss.fits from the output folder, else corrected_relative_throughput / relative_throughput / throughput)",
        "skysub.zone_center": "zone_by radius: centre 'x,y' in arcsec (fiber-map sky_x, sky_y). Blank = the median position of the object fibers",
        "skysub.zone_edges": "explicit zone boundaries in the units of the zone_by quantity, ascending, e.g. [2.5, 5, 7.5] for radius in arcsec -> 4 zones. [] = num_zones zones holding equal numbers of object fibers. Used by zoning auto with zone_by radius, throughput, flux, slit or column",
        "skysub.zone_flux_window": "zone_by flux: wavelength ranges lo:hi[,lo:hi] in Angstrom over which each fiber's median flux is taken (e.g. a line-free continuum band). Blank = all wavelengths. The zones then follow this frame's own light, so they can differ between exposures",
        "skysub.zone_sky_assign": "auto = spread for zone_by radius, own for throughput, flux, slit and column | own = each sky fiber joins the zone of its own value | spread = sky fibers are ranked by value and spread evenly over the zones, so every zone has sky fibers even when the quantity means little for sky fibers parked away from the object field",
        "skysub.sky_combine": "mean = plain mean | wmean = inverse-variance weighted mean | median = median | sigma_clip = iterative clipping (master_iterations, master_sigma, sky_clip_center, sky_clip_scale), survivors combined by sky_clip_combine | minmax = drop the sky_nlow lowest and sky_nhigh highest values per pixel, then combine the rest by sky_clip_combine",
        "skysub.sky_combine_by_zone": "per-zone override of sky_combine (index = zone, null = use sky_combine), e.g. [median, sigma_clip, mean]. Written by the skysub tuner",
        "skysub.sky_clip_center": "mean = clip about the mean (the original fibra master sky) | median = clip about the median (robust when object light leaks into the fibers being averaged)",
        "skysub.sky_clip_scale": "std = standard deviation | mad = 1.4826 x median absolute deviation (robust; needs 5 or more fibers to be stable)",
        "skysub.sky_clip_combine": "auto = wmean when ivar_weight is on, else mean | mean = plain mean | wmean = inverse-variance weighted mean | median = median",
        "skysub.sky_nlow": "minmax: number of lowest values dropped at each pixel",
        "skysub.sky_nhigh": "minmax: number of highest values dropped at each pixel",
        "skysub.master_source": "zone_sky = sky fibers of the zone (all sky fibers when the zone has fewer than min_sky_per_zone) | zone_all = every fiber of the zone, sky and object | global_sky = every sky fiber, all zones | global_all = every fiber of the frame",
        "skysub.master_source_by_zone": "per-zone override of master_source (index = zone, null = use master_source), e.g. [zone_sky, zone_all]. Written by the skysub tuner",
        "skysub.skyline_model": "fit = spatial polynomial of skyline_order across the fitting fibers, so each line can change across the zone | average = a single sky-line spectrum per zone, the sky_combine average of the fitting fibers (sky fibers, or all fibers with skyline_use_all)",
        "skysub.skyline_model_by_zone": "per-zone override of skyline_model (index = zone, null = use skyline_model), e.g. [fit, average]. Written by the skysub tuner",
        "skysub.num_zones": "target number of sky zones; the effective count is capped by min(num_zones, n_sky // min_sky_per_zone). Zone edges are object-fiber percentiles, so each zone holds a similar number of object fibers (concentric non-telecentricity rings of roughly equal population); sky fibers fall into whichever zone their NT lands in. 1 (or zoning: none) = one global sky model",
        "skysub.continuum_order": "per-fiber continuum order (to isolate sky lines)",
        "skysub.continuum_order_by_zone": "per-zone continuum-order override, e.g. [3,5,4] (index = zone); empty = use continuum_order for all zones. Shown in the Parameters tab and written by the skysub tuner (per-zone).",
        "skysub.continuum_type": "Chebyshev | Legendre | Spline3",
        "skysub.continuum_sigma": "sigma-clip for the continuum fit (rejects emission)",
        "skysub.continuum_iters": "sigma-clip iterations of the per-fiber continuum fit, matching IRAF fit1d's nit on axis=1. The default 5 is usually enough; the classic scripts use 10",
        "skysub.subtract_sky_continuum": "on (default): the master sky CONTINUUM built from the sky fibers is subtracted as well as the sky lines. off: only the lines are removed and each fiber keeps its own continuum -- IRAF sub_skycont=no. The continuum term is subtracted UNSCALED, so turning it off is the honest choice when the fibers are not throughput-normalised: an unscaled continuum removes the wrong amount from a fiber whose throughput differs from the sky fibers'",
        "skysub.skyline_order": "order of the SPATIAL model of each sky line across fibers in a zone",
        "skysub.skyline_order_by_zone": "per-zone spatial sky-line-order override, e.g. [1,2,1] (index = zone); empty = use skyline_order for all zones. Shown in the Parameters tab and written by the skysub tuner (per-zone).",
        "skysub.skyline_use_all": "fit sky lines on all fibers (true) vs sky fibers only (false)",
        "skysub.skyline_use_all_by_zone": "per-zone override of skyline_use_all (index = zone, zones numbered as in the Step-1 window; null entries fall back to the scalar). [] = use the scalar for every zone. Lets e.g. an object-crowded zone fit sky lines on sky fibers only while a sparse zone uses all fibers",
        "skysub.master_iterations": "sky_combine sigma_clip: clipping iterations used when averaging fibers into the sky",
        "skysub.master_sigma": "sky_combine sigma_clip: clip threshold in units of sky_clip_scale",
        "skysub.min_sky_per_zone": "caps the zone count (effective zones = min(num_zones, n_sky // min_sky_per_zone)) and sets the sky-pooling threshold: because zone edges are object-driven, any zone holding fewer than this many sky fibers builds its master sky continuum from all sky fibers (a global pool) rather than just its own, so sky-poor zones still get a well-determined sky. Ignored when there are no sky fibers",
        "skysub.nt_per_arcsec": "non-telecentricity per arcsec of radial offset (radius->arcsec calibration for the zone coordinate). 0 = use the instrument's built-in nt_scale. Tunable from the skysub Step-1 GUI",
        "skysub.split_nt_sign": "treat the two DIRECTIONS of non-telecentricity as separate zones: the requested num_zones is divided between the negative and positive side (4 => 2 + 2; an odd count gives the extra zone to the side with more object fibers), a hard boundary sits at NT = 0 so no zone straddles it, and zones are numbered most-negative first. off = zones bin on |NT| and each zone mixes both signs",
        "skysub.subtract_model": "on: the spatial sky-line polynomial is fitted and subtracted ONLY at columns where the sky fibers show real line flux (above line_threshold x noise, grown by line_grow px) -- at pure-continuum wavelengths the line model is exactly zero, so object fibers no longer inherit a fresh noise realisation (~sigma*sqrt((order+1)/N_sky)) at every pixel. off = legacy: fit at every unmasked column",
        "skysub.ivar_weight": "on: the per-fiber continuum fits, the per-column spatial line fits and the master-sky combination are inverse-variance weighted using the propagated variance, so noisy fibers/pixels stop steering the sky model. off = legacy unweighted fits and plain clipped mean",
        "skysub.line_high_sigma": "asymmetric sigma clip for the per-column spatial line fit, HIGH side: fibers deviating above the fit by more than this are rejected and the fit repeats. Object emission is strictly positive, so a tight high clip (IRAF fit1d high=2) makes skyline_use_all=true SAFE on object fibers while sky-line flux, common to all fibers, survives",
        "skysub.line_low_sigma": "asymmetric sigma clip for the spatial line fit, LOW side (IRAF fit1d low=3): looser, so genuine sky-level scatter is kept",
        "skysub.line_clip_iter": "clip-and-refit iterations for the spatial line fit (IRAF fit1d nit). 0 disables clipping (exact legacy behaviour). Clipping only engages when the fit uses at least max(8, 2*(order+2)) fibers, so sparse sky-only fits are never destabilised",
        "skysub.line_threshold": "sky-line column detection threshold, in units of the per-column noise of the median sky (used when subtract_model is on)",
        "skysub.line_grow": "detected line columns are widened by this many pixels on each side so line wings are still corrected",
        "skysub.use_sky_fibers": "whether the fiber map's sky fibers (Type='sky') are used for zoning. False = ignore them and build one global sky model. Set from the 'sky fibers?' radio in the skysub Step-1 GUI",
        "skysub.n_sky_groups": "number of sky-fiber groups (offset bundles/clusters) to split the sky fibers into. 0 = detect automatically with friends-of-friends; a positive value forces exactly that many groups (agglomerative). Set from the '# sky groups' slider in the skysub Step-1 GUI",
        "skysub.mask": "wavelength ranges lo:hi[,lo:hi] in Angstrom excluded from the continuum and sky-line fits — chip gaps, detector defects, strong object emission. Data in masked ranges passes through unaltered by the line model",
        "skysub.method": "zones = sky model from the sky fibers, per zone | sky_frame = subtract a separate sky exposure fiber by fiber, scaled by a smooth function of wavelength measured on the sky lines (for IFUs without sky fibers, e.g. NIRWALS)",
        "skysub.sky_frame": "method sky_frame: the sky exposure's RSS, reduced like the science up to flexure (same fibers; resampled to the science grid if needed)",
        "skysub.sky_scale_order": "method sky_frame: order of the polynomial in wavelength fitted to the science/sky ratio at the sky-line columns (0 = one constant factor)",
        "stdcor.n_bins": "wavelength bins for the Moffat centroid/width tracks (ADR + seeing)",
        "stdcor.alpha_multiple": "star-fiber selection radius as a multiple of the Moffat scale-length alpha (radius = alpha_multiple x alpha). A generous value (~5) keeps the star core plus a background ring, which stabilises the per-column fit; smaller values use a tighter aperture.",
        "stdcor.moffat_beta": "Moffat PSF power index (beta/q) for the standard-star 2-D fit. 2.0 is a good default for seeing-limited data; raise for a more Gaussian core, lower for heavier wings, to match your instrument+site PSF",
        "stdcor.fix_fwhm": "freeze the Moffat width across wavelength to the white-light fit (one seeing FWHM for the whole spectrum; the ADR centroid track is still fitted per bin). False = width free per bin, following wavelength-dependent seeing",
        "stdcor.flux_estimator": "aperture (default) = per column, SUM the background-subtracted data over the star fibers and divide by the model enclosed fraction -- the fitted width only sets a few-percent correction, so alpha errors move the flux by percent. model = the analytic Moffat integral pi*A*alpha^2/(beta-1): exact when the PSF is truly the fitted Moffat but its error is unbounded in A*alpha^2 when the free width drifts (halo, fiber-aperture smearing)",
        "stdcor.standard_rss": "sky-subtracted standard RSS to extract (the skysub _ss output for the standard). Blank -> auto-detect the latest *_ss.fits in the output dir, so you normally leave it empty.",
        "fluxcal.catalog": "standard catalog: wavelength, F_lambda*1e-17. REQUIRED (blank -> skipped)",
        "fluxcal.extinction": "atmospheric extinction table (wavelength, mag/airmass); blank = none",
        "fluxcal.telescope_diameter_m": "primary mirror diameter (m) -> collecting area. SET TO YOURS.",
        "fluxcal.function": "spline3 | legendre | chebyshev (sensitivity-curve basis, log-F_nu)",
        "fluxcal.order": "sensitivity fit order / spline knots",
        "fluxcal.low_reject": "lower sigma rejection on sensitivity points (drops telluric bands)",
        "fluxcal.high_reject": "upper sigma rejection on sensitivity points",
        "fluxcal.niter": "sensitivity-fit rejection iterations",
        "fluxcal.band_width": "band (A) averaged around each catalog wavelength when sampling the std",
        "fluxcal.catalog_scale": "multiplier converting the catalog's flux column to erg/cm2/s/A. IRAF onedstds / calspec-style tables: 1e-17 (default). ESO spectrophotometric f*.dat standards: 1e-16. A wrong scale is invisible in the sensitivity fit (any constant is absorbed) and makes every science flux uniformly wrong by the same factor -- check your table's units",
        "fluxcal.catalog_units": "how to read the catalog's second column. flux: F_lambda in units of catalog_scale (ESO f*.dat, CALSPEC-style tables). abmag: AB magnitudes (IRAF onedstds, ESO m*.dat), converted with F_nu = 10^(-0.4 (m + 48.60)). Reading a magnitude table as flux gives a wrong sensitivity SHAPE, not merely a wrong scale; fibra warns when column 2 looks like magnitudes",
        "fluxcal.sample_step": "spacing (A) of the points where the standard is sampled. 0 = only at the catalog's tabulated wavelengths, so the number of points is set by the catalog file and band_width cannot increase it. >0 = sample on a regular grid, interpolating the catalog (in log F_nu) between its points -- valid only where the star's spectrum is smooth, so exclude its absorption lines with sample_exclude. Keep band_width <= sample_step so neighbouring samples stay independent",
        "fluxcal.sample_exclude": "wavelength ranges never sampled, 'lo:hi,lo:hi'. Use it for the standard's own absorption lines (the broad Balmer lines of a DA white dwarf such as EG 21) and for telluric bands, where an interpolated catalog value or the atmosphere would put structure into the sensitivity that is not the instrument's",
        "telluric.sky_bridge": "when the transmission is derived from the standard, bridge it across the sky-line wavelength ranges skysub detected (SKYLINES header card): negative sky residuals in the standard would otherwise masquerade as narrow absorption and dividing the science by them ADDS the sky lines back. false = legacy behaviour",
        "telluric.airmass_scaling": "scale the transmission from the standard's airmass to the science's, band by band: T_sci = T_std ** ((X_sci / X_std) ** beta); the optical depth of unsaturated bands scales linearly with airmass (beta 1), saturated line cores slower (beta ~0.5-0.6). Exponents go into the header (TELEXO2, TELEXH2O)",
        "telluric.beta_o2": "airmass power beta of the O2 bands (gamma, B, A)",
        "telluric.beta_h2o": "airmass power beta of the H2O bands (every band window that is not an O2 band)",
        "telluric.fit_water": "fit a scale of the water exponent on the science itself (the value that leaves the median science spectrum smoothest across each water band), since water vapour changes in time and direction independently of airmass (TELWSCL)",
        "telluric.airmass_keyword": "header keyword holding the airmass of the science and the standard (falls back to AIRMASS, then SECZ)",
        "telluric.file_airmass": "source file: airmass at which the transmission file applies (0 = the transmission is used unscaled)",
        "telluric.source": "standard = derive from the standard star | file = read transmission_path | none = OFF",
        "telluric.transmission_path": "transmission table (wavelength, T) when source: file",
        "telluric.fit_order": "standard-continuum fit order when source: standard",
        "telluric.floor": "minimum transmission used (avoids divide-by-zero blow-ups)",
        "telluric.bands": "telluric absorption band windows as a YAML list of [lo,hi] wavelength pairs in Angstrom. Empty = a built-in optical/NIR O2/H2O set. Override for your wavelength coverage",
        "cube.write_variance": "write an explicit VAR extension (= 1/IVAR) into the cube alongside IVAR. Most downstream tools look for a variance or error cube BY NAME and do not recognise inverse variance, so this is on by default",
        "cube.write_error": "also write an ERR extension (1-sigma = sqrt(1/IVAR)). Off by default -- VAR plus IVAR is usually enough",
        "cube.method": "gaussian = Shepard/MaNGA weighting (smooth) | drizzle = area overlap",
        "cube.out_arcsec_per_pixel": "output spaxel size (arcsec); smaller = finer, lower S/N each",
        "cube.core_diameter_arcsec": "fiber core diameter on sky (arcsec)",
        "cube.gaussian_sigma_arcsec": "Gaussian kernel sigma (arcsec); used only when method: gaussian",
        "cube.rlim_arcsec": "max radius (arcsec) a fiber contributes to a spaxel (~2-3x sigma)",
        "cube.dar_correct": "register wavelength planes for differential atmospheric refraction",
        "cube.parallactic_angle": "DAR direction (deg E of N)",
        "cube.ref_wave": "DAR reference wavelength (A); 0 = median of the axis",
        "cube.dar_temperature": "site air temperature (deg C) for the DAR atmospheric-refraction model (defaults suit a mid-altitude site; set to your observatory)",
        "cube.dar_pressure": "site atmospheric pressure (mm Hg) for the DAR model",
        "cube.dar_water_vapour": "site water-vapour pressure (mm Hg) for the DAR model",
        "cube.covariance": "compute the per-channel covariance factor (median stored in header)",
        "cube.celestial_wcs": "write an RA/Dec(TAN)+wavelength WCS (needs RA/DEC in header)",
        "cube.pixel_shape": "output spaxel lattice: 'rectangle' (square spaxels of out_arcsec_per_pixel) or 'hexagon' (hex lattice: odd rows staggered half a pixel, rows sqrt(3)/2 x pitch apart, each spaxel a regular hexagon with flat-to-flat = out_arcsec_per_pixel; needs method: gaussian). The header records the shape and the stagger",
        "cube.objects_only": "grid only object fibers; sky-flagged fibers sit far outside the science bundle and would only add empty spaxels. Set false to include them",
        "cube.x_min": "cube x lower limit in arcsec (fiber-map frame). Leave x_min == x_max for automatic extent from the fiber positions; fibers outside the limits are dropped",
        "cube.x_max": "cube x upper limit in arcsec; x_min == x_max -> automatic",
        "cube.y_min": "cube y lower limit in arcsec; y_min == y_max -> automatic",
        "cube.y_max": "cube y upper limit in arcsec; y_min == y_max -> automatic",
        "cube.position_angle": "field position angle (deg) for the celestial WCS",
        "cube.show_progress": "show a spatial-reconstruction progress bar while building the cube (needs the optional 'progress' package: pip install \".[progress]\"; harmlessly ignored if absent)",
        "combine.method": "manual = stack (or use offsets_file) | auto = white-light centroids",
        "combine.astrometry_file": "optional per-fiber positions overriding sky_x/sky_y for combination: FITS bintable, plain 'x y'/'trace x y' text, or a fiber-map CSV with named sky_x/sky_y[/trace] columns (non-numeric columns like Type are skipped). Blank = use each frame's attached fiber map. A missing file is NOT fatal: combine warns and falls back to the attached fiber maps",
        "combine.offsets_file": "optional FITS/CSV of per-exposure X_offset, Y_offset, flux_scale",
        "combine.aperture_radius_pixels": "photometry aperture for auto centroid registration",
        "combine.mode": "append = every fiber of every exposure becomes a row; for dithers, the cube grids them all (default) | mean = mean of the spectra, row by row (no fiber map, offsets or registration used; the exposures need the same rows) | wmean = inverse-variance weighted mean, row by row | median = median, row by row | sum = sum, row by row (inputs in counts only; spectra after fluxcal are per second, so use a mean) | sigma_clip = reject outliers, then combine the kept values with clip_combine | minmax = drop the nlow lowest and nhigh highest values, then combine with clip_combine | std = standard deviation across the exposures (a scatter map, not a flux) | mad = 1.4826 x median absolute deviation across the exposures (a robust scatter map)",
        "combine.sigma_low": "sigma_clip: reject values below centre - sigma_low x scale",
        "combine.sigma_high": "sigma_clip: reject values above centre + sigma_high x scale",
        "combine.maxiters": "sigma_clip: maximum clipping rounds (stops earlier when nothing changes; "
                            "a rejected value is never put back)",
        "combine.clip_center": "median = median of the kept values, robust (sigma_clip centre) | mean = mean of the kept values",
        "combine.clip_scale": "noise = each value's own variance, the choice for a few exposures (sigma_clip scale; needs the variances, which reduced spectra carry) | mad = 1.4826 x median absolute deviation of the kept values, robust with about 5 or more exposures (with 3 exposures it rejected 11 % of good values in a test) | std = standard deviation of the kept values; a single outlier among N values sits at most (N-1)/sqrt(N) std from the mean, so with fewer than about 10 exposures it cannot be clipped at 3 sigma",
        "combine.clip_combine": "mean = mean of the kept values (sigma_clip, minmax) | wmean = inverse-variance weighted mean of the kept values | median = median of the kept values | sum = sum of the kept values, rescaled by sum_rescale",
        "combine.nlow": "minmax: number of lowest values rejected in each pixel",
        "combine.nhigh": "minmax: number of highest values rejected in each pixel (cosmic rays)",
        "combine.min_keep": "sigma_clip / minmax: never reject below this many values in a pixel",
        "combine.ddof": "std: delta degrees of freedom (1 = sample standard deviation); also used "
                        "by std-scaled clipping",
        "combine.ext": "FITS extension holding the spectra in the files to combine, as an HDU index (0 = primary) or an EXTNAME such as SCI. Blank = automatic: the primary HDU of fibra products, otherwise the single image extension; a file with several image extensions is refused with their list (the Frame Combination dialog asks)",
        "combine.planes": "for a file whose image is 3-D (several frames stacked in a single HDU): the planes to use as frames, counted from 0, e.g. 0,2 or 1-3. Blank or all = every plane (the Frame Combination dialog asks). Each plane is a separate exposure for the row-by-row modes",
        "combine.output": "file name of the combined RSS. Blank = combined_rss.fits in paths.output_dir; a bare name (e.g. ngc1234_mean.fits) is written in paths.output_dir; a path with a folder is used as given; .fits is added when there is no extension. Its cube is <name>_cube.fits",
        "combine.sum_rescale": "sum: multiply by N / n_used where values were rejected or bad, so "
                               "every pixel is on the scale of N exposures",
    }

    # ------------------------------------------------------------------
    @staticmethod
    def _migrate_stage_order(stages):
        """Two migrations, in order:

        1. Collapse the legacy two-stage flat-field (``flatnorm`` and/or ``illum``
           in the chain) into the single ``flatfield`` stage. Those two names are
           kept only as *config sections*; ``flatfield`` reads both.
        2. Ensure ``flatfield`` runs BEFORE ``wavecal`` -- flat-fielding is a
           detector-pixel-space step, so the science and the master flat must share
           the same grid before the science is rectified.

        Idempotent; a no-op for already-correct or wavecal-less chains."""
        stages = list(stages)
        legacy = [s for s in ("flatnorm", "illum") if s in stages]
        if legacy and "flatfield" not in stages:
            pos = min(stages.index(s) for s in legacy)
            stages = [s for s in stages if s not in ("flatnorm", "illum")]
            stages.insert(pos, "flatfield")
        if "wavecal" in stages and "flatfield" in stages:
            wi, fi = stages.index("wavecal"), stages.index("flatfield")
            if fi > wi:
                stages.pop(fi)
                stages.insert(stages.index("wavecal"), "flatfield")
        return stages

    @classmethod
    def load(cls, path: str) -> "ReductionConfig":
        with open(path, "r") as f:
            raw = yaml.safe_load(f) or {}
        kw: dict[str, Any] = {}
        kw["instrument"] = raw.get("instrument", "SMI")
        raw_stages = raw.get("stages", ReductionConfig().stages)
        kw["stages"] = cls._migrate_stage_order(raw_stages)
        for name, klass in cls._SECTIONS.items():
            block = raw.get(name, {}) or {}
            valid = {f.name for f in fields(klass)}
            ref = klass()
            clean = {k: cls._coerce_value(name, k, v, getattr(ref, k, None))
                     for k, v in block.items() if k in valid}
            kw[name] = klass(**clean)
        # named input bundles: a full 'section.key' snapshot (dirs + parameters),
        # or the older input/output-only bundle. Keep only keys we recognise.
        tfields = set(cls._TARGET_MAP)
        raw_targets = raw.get("targets", {}) or {}
        def _clean_bundle(b):
            b = b or {}
            out = {}
            for k, v in b.items():
                if "." in k:
                    sec, key = k.split(".", 1)
                    klass = cls._SECTIONS.get(sec)
                    if klass is not None and any(f.name == key for f in fields(klass)):
                        out[k] = v
                elif k in tfields:
                    out[k] = v
            return out
        kw["targets"] = {str(n): _clean_bundle(b) for n, b in raw_targets.items()}
        kw["active_target"] = str(raw.get("active_target", "") or "")
        obj = cls(**kw)
        obj._path = path
        migrated = (list(kw["stages"]) != list(raw_stages))
        # back-compat: the 1-D standard spectrum moved paths.standard -> fluxcal.standard
        old_std = (raw.get("paths", {}) or {}).get("standard")
        if old_std and not obj.fluxcal.standard:
            obj.fluxcal.standard = old_std
            migrated = True
        obj._stages_migrated = migrated
        return obj

    def to_dict(self) -> dict:
        d = {"instrument": self.instrument, "stages": list(self.stages)}
        for name in self._SECTIONS:
            d[name] = asdict(getattr(self, name))
        if self.targets or self.active_target:
            d["active_target"] = self.active_target
            d["targets"] = {n: dict(b) for n, b in self.targets.items()}
        return d

    @staticmethod
    def _fmt(v) -> str:
        """Format a scalar (or simple list) as valid inline YAML."""
        if v is None:
            return "null"
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, (int, float)):
            return repr(v)
        if isinstance(v, (list, tuple)):
            return "[" + ", ".join(ReductionConfig._fmt(x) for x in v) + "]"
        s = str(v)
        if s == "":
            return "''"
        # quote anything YAML might misparse
        if (s[0] in "!&*?|>%@`#-[]{},\"' " or s[-1] == " "
                or any(c in s for c in ":#")):
            return "'" + s.replace("'", "''") + "'"
        return s

    def to_annotated_yaml(self) -> str:
        """Serialise to YAML with a header and an inline comment on every
        parameter (drawn from ``_DESC``/``_SECTION_DOC``)."""
        L = []
        L.append("# " + "=" * 75)
        L.append("# fibra configuration. Each parameter is documented inline.")
        L.append("# `fibra tune` overwrites values here; `fibra run` reads them.")
        L.append("# You may also edit by hand. See HOW_TO_RUN.md for the full reference.")
        L.append("# " + "=" * 75)
        L.append("")
        L.append(f"instrument: {self._fmt(self.instrument)}   # {self._DESC['instrument']}")
        L.append("")
        L.append(f"# {self._DESC['stages']}")
        L.append("stages:")
        for s in self.stages:
            L.append(f"  - {s}")
        for name, klass in self._SECTIONS.items():
            L.append("")
            L.append(f"# --- {self._SECTION_DOC.get(name, name)} ".ljust(78, "-"))
            L.append(f"{name}:")
            block = asdict(getattr(self, name))
            for k, v in block.items():
                desc = self._DESC.get(f"{name}.{k}", "")
                line = f"  {k}: {self._fmt(v)}"
                if desc:
                    line = f"{line}   # {desc}"
                L.append(line)
        if self.targets or self.active_target:
            L.append("")
            L.append("# --- input bundles: share the parameters above; each points at "
                     "its own ".ljust(78, "-"))
            L.append("#     frames/flat/arc and its own output_dir. Pick one to reduce "
                     "(GUI target picker".ljust(78, " "))
            L.append("#     or `fibra run cfg --target NAME`).")
            L.append(f"active_target: {self._fmt(self.active_target)}")
            if self.targets:
                L.append("targets:")
                for tname in self.targets:
                    L.append(f"  {self._fmt(tname)}:")
                    bundle = self.targets[tname]
                    for tk in bundle:
                        L.append(f"    {self._fmt(tk)}: {self._fmt(bundle[tk])}")
            else:
                L.append("targets: {}")
        return "\n".join(L) + "\n"

    def save(self, path: Optional[str] = None) -> str:
        path = path or self._path
        if path is None:
            raise ValueError("No path to save the config to.")
        # keep the active target's snapshot in step with the live config, so the
        # current dirs+parameters are what gets restored when it's reselected
        if self.active_target in ("science", "standard"):
            self.save_target(self.active_target)
        with open(path, "w") as f:
            f.write(self.to_annotated_yaml())
        self._path = path
        return path

    @staticmethod
    def _coerce_value(section: str, key: str, value, ref):
        """Coerce a config value to the type of the field's DEFAULT (``ref``).

        YAML types are not trustworthy: ``1e-16`` without a decimal point is a
        legal YAML *string*, so numeric fields written in scientific notation
        arrive as ``str`` and explode later in formatting or arithmetic. Casting
        by the default's type fixes every numeric field, present and future.
        """
        if ref is None or value is None:
            return value
        t = type(ref)
        try:
            if t is bool:
                if isinstance(value, str):
                    return value.strip().lower() in ("1", "true", "yes", "on")
                return bool(value)
            if t is int and not isinstance(value, bool):
                return int(float(value))
            if t is float:
                return float(value)
            if t is str:
                return value if isinstance(value, str) else str(value)
        except (TypeError, ValueError):
            raise ValueError(f"config: {section}.{key} expects {t.__name__}, "
                             f"got {value!r}")
        return value

    def set(self, section: str, key: str, value: Any) -> None:
        """Update one parameter (used by interactive GUIs before save())."""
        block = getattr(self, section)
        if not hasattr(block, key):
            raise KeyError(f"{section!r} has no parameter {key!r}")
        ref = getattr(type(block)(), key, None)
        setattr(block, key, self._coerce_value(section, key, value, ref))

    # -- input bundles (targets) ----------------------------------------
    def save_target(self, name: str) -> None:
        """Snapshot the FULL current state -- every input/output field AND every
        reduction parameter -- into ``targets[name]`` as a flat ``section.key``
        map, so selecting this target later restores exactly these choices."""
        snap = {}
        for sec in self._SECTIONS:
            obj = getattr(self, sec)
            for f in fields(obj):
                snap[f"{sec}.{f.name}"] = getattr(obj, f.name)
        self.targets[str(name)] = snap

    def select_target(self, name: str) -> list:
        """Make ``name`` the target of a run, with the same precedence as the
        window program. For the file's ACTIVE target the top level is
        authoritative: it is what a hand edit of the YAML changes, what the
        window shows and edits, and what ``fibra run`` without ``--target``
        uses. The target's saved snapshot is refreshed from it before it is
        applied, so a top-level edit is not silently replaced by the stale
        snapshot. Any other target is restored from its own snapshot.
        Returns ``[(section.key, used_value, snapshot_value), ...]`` for the
        snapshot values of the active target that differed and were replaced,
        so the caller can report them."""
        name = str(name)
        replaced = []
        if name == self.active_target and name in self.targets:
            bundle = self.targets[name]
            for k, v in bundle.items():
                if "." not in k:
                    continue
                sec, key = k.split(".", 1)
                obj = getattr(self, sec, None)
                if obj is None or not hasattr(obj, key):
                    continue
                ref = getattr(type(obj)(), key, None)
                try:
                    snap = self._coerce_value(sec, key, v, ref)
                except Exception:
                    snap = v
                top = getattr(obj, key)
                norm = (lambda x: list(x) if isinstance(x, (list, tuple)) else x)
                if norm(snap) != norm(top):
                    replaced.append((k, top, snap))
            self.save_target(name)
        self.apply_target(name)
        return replaced

    def run_stages(self) -> list:
        """The ordered stage list for the active target kind: 'science' drops the
        standard-star Moffat extraction (stdcor); 'standard' reduces only as far
        as the 1-D standard spectrum (through stdcor); otherwise the full list."""
        canon = list(self.stages)
        if self.active_target == "science":
            return [s for s in canon if s != "stdcor"]
        if self.active_target == "standard" and "stdcor" in canon:
            return canon[:canon.index("stdcor") + 1]
        return canon

    def apply_target(self, name: str) -> None:
        """Restore ``targets[name]`` -- its directories AND its reduction
        parameters -- into the live config and mark it active. If no bundle is
        saved yet for that name, just mark it active (so the 'science'/'standard'
        stage filter still applies and you can fill the fields in and save them).
        Any per-target FILE the bundle doesn't define (``_TARGET_FILE_FIELDS``) is
        reset to its default so it can't leak from the previously active target --
        e.g. switching from a saved 'standard' to a not-yet-saved 'science' clears
        the standard's flat/arc/trace/bias/dark/illum paths instead of carrying
        them over. Shared files (fibermap, bpm, linelist, catalog, extinction, the
        cross-target standard spectrum) and all reduction parameters are kept.
        Backward compatible with older bundles that stored only the six
        input/output fields.
        """
        bundle = self.targets.get(name) or {}
        for k, v in bundle.items():
            if "." in k:                              # full 'section.key' snapshot
                sec, key = k.split(".", 1)
                obj = getattr(self, sec, None)
                if obj is not None and hasattr(obj, key):
                    # snapshot values come straight from YAML, where 1e-17
                    # without a decimal point is a STRING; coerce them exactly
                    # as top-level values are coerced on load
                    ref = getattr(type(obj)(), key, None)
                    setattr(obj, key, self._coerce_value(sec, key, v, ref))
            elif k in self._TARGET_MAP:               # legacy input/output-only bundle
                sec, key = self._TARGET_MAP[k]
                setattr(getattr(self, sec), key, v or "")
        # a per-target FILE this target doesn't define must not be inherited from the
        # previously active target -- reset it to its default so an unsaved/partial
        # target starts clean (a full snapshot defines them all, so saved targets are
        # untouched; shared files and reduction parameters are never reset).
        legacy = {sk: short for short, sk in self._TARGET_MAP.items()}
        for sec, key in self._TARGET_FILE_FIELDS:
            short = legacy.get((sec, key))
            if f"{sec}.{key}" in bundle or (short is not None and short in bundle):
                continue                              # this target provides it
            obj = getattr(self, sec)
            default = next((f.default for f in fields(obj) if f.name == key), "")
            setattr(obj, key, default)
        self.active_target = str(name)

    def apply_instrument_defaults(self, spectrograph) -> "ReductionConfig":
        """Merge an instrument's ``defaults`` block (section -> {key: value}) into
        this config, and adopt its fiber map if the config has none. Unknown
        sections/keys are skipped so an instrument file can't corrupt the config."""
        for section, params in (getattr(spectrograph, "defaults", {}) or {}).items():
            if section not in self._SECTIONS:
                continue
            block = getattr(self, section)
            for key, value in (params or {}).items():
                if hasattr(block, key):
                    setattr(block, key, value)
        if not self.paths.fibermap and getattr(spectrograph, "default_fibermap", None):
            self.paths.fibermap = spectrograph.default_fibermap
        return self


def write_default(path: str, instrument: str = "SMI") -> str:
    """Write a default config file (handy for `fibra init`), seeded with the
    instrument's default stage parameters and fiber map."""
    from .instrument import get_spectrograph
    cfg = ReductionConfig(instrument=instrument)
    try:
        cfg.apply_instrument_defaults(get_spectrograph(instrument))
    except Exception:
        pass   # unknown instrument -> bare defaults
    return cfg.save(path)
