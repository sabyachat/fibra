# Changes

## 0.2.14 (unreleased)

- **Joint extraction with a kernel fitted on the flat**
  (`extract.joint_model: kernel`, in addition to `gl` and `legacy`). The flat
  cut at `joint_ncuts` columns is modelled as the trace positions (a delta
  function of free amplitude at each trace centre) convolved with a sampled
  kernel, plus a background polynomial (`joint_kernel_bg_order`). The kernel
  has `joint_kernel_oversample` samples per row over +-`joint_kernel_reach`
  rows (0 = the median trace spacing), unit integral per trace, and varies
  along the slit as a Legendre series of order `joint_kernel_slit_order` in
  the trace's slit position, so it follows any fibre image -- a flat-topped
  core, a shoulder on a single side -- without a parametric form. Amplitudes,
  kernel and a centre offset per trace are solved in turn by linear least
  squares, the kernel kept smooth by a second-difference penalty
  (`joint_kernel_smooth`, larger beyond half a pitch). The kernels and
  offsets are stored per cut (`joint_kernel.npz`, QA `joint_kernel_qa.png`),
  interpolated along the dispersion, and used for the science and the flat:
  at every column the amplitudes of a group of traces are the only free
  parameters of the joint solve (same backgrounds, variances and
  correlation output as `gl`; header EXTRMETH joint-kernel, JNTKORD,
  JNTKCUTS, JNTKRMS, JNTFLAG). Traces with a flat residual above
  `joint_flag_resid` are flagged. The traceflex stage keeps using the G+L
  model of the flat.
- **A kernel for every trace** (`joint_kernel_per_trace`, default true):
  after the series, the kernels of all traces are fitted together at each
  cut in a single linear solve with the amplitudes held (three rounds of
  kernels and amplitudes), each the series kernel plus its own correction,
  smoothed like the series and pulled toward it with weight
  `joint_kernel_trace_pull` (1.0). The pull makes the solve determinate: in
  the synthetic test, without it, the other fibres' fluxes scatter by 40 %.
  With it they come back within 1.2 % rms (series alone 1.4 %, G+L 1.2 %),
  false flux unchanged (0.33 %). On the SMI-300 flat the residual falls from
  0.60-0.90 % to 0.17-0.29 % of the peak and that of trace 244 from 2.6 % to
  0.65 % (no trace flagged); about 2 s for 5 cuts.
- A series along the slit rather than a kernel per slit zone: in a regular
  comb, light at a neighbour's position cannot be told from that neighbour's
  amplitude, and only the traces beside the slit gaps and at the slit ends
  constrain it; per-zone kernels put spurious bumps at +-a pitch (false
  flux of up to 29 % of a bright neighbour in a synthetic test), the series
  does not. For the same reason the kernel ends at a pitch by default.
- Synthetic test (60 fibres in three blocks, disc-convolved-Gaussian cores
  with a single-sided shoulder growing to both slit ends, a science frame with
  fibres 30 times brighter beside empty ones): false flux in the empty
  fibres at most 0.34 % of the bright neighbour (G+L joint 0.08 %), other
  fibres within 1.4 % rms of the truth (G+L 1.2 %); with
  `joint_kernel_reach` 0.7 pitch, 0.08 % and 1.3 %. The synthetic profile
  is the G+L model's own form, which is where G+L does best.
- On the SMI-300 flat (5 cuts, 244 traces) the series alone leaves 0.60-0.90 %
  of the peak, trace 244 2.6 % (flagged); the kernels carry a shoulder toward
  the slit ends; the extraction takes about 7 s per 1000 columns.

## 0.2.13 (2026-12-17)

- **100% EE fit of the flat for the contamination and the aperture loss**
  (`extract.contam_fit: ee`, the new default; `fibra contam --fit`). The
  Gaussian + constant fitted within +-pitch/2 of each trace took in
  neighbour light and left it to the constant, so the Gaussians held only
  part of the fibre's light. Per cut, with p the median gap of the trace
  polynomials, the background is now taken from the rows with no fibre light
  (farther than `contam_free_dist`, 0 = 0.8 p, from every trace: block gaps
  and up to 3 p beyond the outer traces), a median per segment joined by a
  shape-preserving cubic (PCHIP) and held at or above zero; a Gaussian (no
  constant) is fitted to every trace's core (+-p/4), and all Gaussians of a
  block are refitted together on the background-subtracted cut
  (noise-weighted, centre within +-p/4, width 0.3 to p). A trace is accepted
  where |log10(data/model)| (model = Gaussians + background) stays below
  `contam_accept` (0.1) in every row within +-p/2 (flag 4 otherwise). The
  Gaussian area is then the 100% EE, and the contamination is the
  neighbours' Gaussian light in the aperture over all Gaussian light in it.
  `contam_fit: window` keeps the SMI Paper II fit (with `--deblend`,
  `refit_ratio`); the measurement records the fit, the acceptance values,
  the segment count and the Gaussian and background shares of the light.
- On the SMI-300 flat (15 cuts, 244 traces, 12 s): 8 fibre-free segments
  per cut; every trace accepted in every cut (largest |log10(data/model)|
  0.050-0.097, median 0.008-0.053); Gaussians 67-80% of the light and
  Gaussians + background 99.7-100.0%; the 100% EE is 1.03-1.07 times the
  window fit's Gaussian over columns 2270-4070, 1.26 at column 20 and 2.61
  at column 6320, where the window's constant took most of the light;
  contamination at +-5.4 px 1.0-1.7% over columns 20-4970, rising to 5.4%
  at column 6320 (window fit 0.7-1.7%).
- The aperture-loss profile from the flat uses the same fit (its cache is
  keyed by it).

## 0.2.12 (2026-12-14)

- **Offsets from cubes in physical flux units.** The cross-correlation of
  `fibra offsets` (Frame Combination, *Measure from cubes*) fitted
  `M(x) = a T(x + d) + b` on the raw map values. On flux-calibrated cubes
  (about 1e-17 erg/s/cm2/A) the residuals were so small that the optimiser
  stopped at the coarse search grid: offsets quantised to half a spaxel, zero
  errors and flux scales of about 1e32. The map and the template (a cube or a
  reference image in other units) are now each divided by their robust
  amplitude for the fit, and `a`, `b` are returned in the maps' own units.

## 0.2.11 (2026-12-14)

- **Sky-line gray factors on the science.** `illum.gray_from_sky` measured
  its factors on the frame the flat-field stage corrects, which in the
  standard mode is the extracted flat, with no sky lines, so the option did
  nothing useful. The factors are now measured on each science frame in the
  skysub stage, after the wavelength calibration and the flexure correction
  (a line sits at the same column in every fiber), from the `sky_nlines`
  brightest lines of the sky-fiber median, normalised to median 1 over the
  fibers; the frame's flux is divided by them (variance by the square) before
  the sky is subtracted, on top of the flat field and the input-illumination
  correction. The factors go to `<frame>_skygray.csv` and the header
  (SKYGRAY, SKYGNL, SKYGSKY, SKYGOBJ, SKYGLO, SKYGHI, SKYGSCT, SKYGWL; the
  QA reads SKYGSKY, SKYGOBJ, SKYGSCT); the log gives the factor of each sky
  bundle. The option is off by default.
- On SMI-300 (1-159093, exposures 0156/0157/0158), after the flat field and
  the fiber-map illumination correction, the sky bundles need factors of
  0.88/0.94/1.01 (left) and 1.19/1.18/1.19 (right) against 1.00 for the
  object fibers; with them the median sky-line residual of the sky-fiber
  global sky falls from about 10 % to about 4.7 %, against a noise floor of
  about 3.8 %.
- The gray keys now key the skysub product and no longer the flat-field
  product. Stage revisions: flatfield 1, skysub 1.

## 0.2.10 (2026-12-10)

- **Disc radius per trace.** With the flat-topped (disc) core, the whole-slit
  fit of every flat cut takes the disc radius from a smooth function along
  the slit; a fibre whose face images smaller or larger than its neighbours
  (a fibre at a slit end, for instance) kept a residual that its centre and
  core width could not absorb. The radius of every trace is now fitted
  together with its centre offset and core width over `joint_disc_cuts`
  adjacent cuts (5; the amplitudes free per cut), inside the whole-slit model
  of the cut (wings, halo and constant held), in groups of `joint_segment`
  traces with an analytic (variable-projection) Jacobian, in two passes with
  the group edges shifted by half a group, and smoothed along the dispersion
  like the other per-trace parameters. A Gaussian pull of `joint_disc_prior`
  rows (0.5) toward the whole-slit radius and core width holds a trace the
  flat does not constrain near those values; such traces are counted in the
  log and kept in the model (`rd_pulled`). `joint_trace_disc: false` keeps
  the radius along the slit. About 4 s per cut for 244 traces.
- **Flat-residual flag.** After the calibration, the residual rms of the flat
  model around every trace (rows within half a pitch, fraction of the cut's
  peak, median over the cuts) is compared with `joint_flag_resid` (0.025);
  traces above it are listed in the log, in the model (`flagged`,
  `trace_resid`) and in the headers of the extracted frames (JNTFLAG,
  JNTFLAGS, JNTFRES; JNTDISC tells whether the radius is per trace). A
  symmetric profile does not follow a fibre image that is extended toward a
  single side; the flag points to such fibres, for exclusion or a small
  aperture in `extract.aperture_file`.
- On the SMI-300 science flat, at column 3170, the last trace of the slit
  gets a radius of 5.17 +- 0.04 rows against 5.81 from the slit function,
  and its residual falls from 2.0 % to 0.6 % of the peak; the median
  residual around the traces falls from 0.70 % to 0.61 %.
- Stage revision of extract: 6.

## 0.2.9 (2026-12-09)

- **Trace rotation.** The trace-flexure stage now measures, besides the
  offset, the rotation of the science traces against the flat: a straight
  line through the offsets measured at the individual sky lines, about the
  middle column, by least squares with iterative 3-sigma clipping; its error
  comes from the scatter of the lines about the line. A rotation is judged
  significant above 3 times its error with at least five lines. When the
  traces are corrected and the rotation is significant, the extraction moves
  them by the fitted line (constant and linear terms of the trace
  polynomials) instead of the median offset; with `auto` the decision uses
  the larger offset at the frame ends. The rotation also shifts the spectra
  along the dispersion by up to the rotation times half the slit length; this
  is reported (TRREGDXS) and not corrected. New header cards TRREGA0,
  TRREGROT, TRREGRER, TRREGRX0, TRREGRSG, TRREGRAP, TRREGRXT, TRREGDXS (also
  in the QA report), TRSHROT and TRSHX0 on the extracted RSS, and the table
  `<frame>_tracereg_lines.csv` (offset at each sky line, the fitted line,
  kept or clipped). A cached extraction made with another offset or rotation
  is extracted again. Stage revision of traceflex: 2.
- On the practice set neither frame shows a significant rotation (galaxy:
  -0.11 +- 0.10 rows per 1000 columns; standard star: +0.41 +- 0.18 from four
  lines, too few to judge).

## 0.2.8 (2026-12-07)

* Wings fitted on the flat, not taken from Paper II. `profile: flat+wings`
  (optimal, legacy joint) takes each fiber's Lorentzian wing from the
  whole-slit fit of the flat; the instrument description's wing is used only
  by `joint_wings: fixed` (and as the fallback without a flat). The whole-slit
  fit keeps the scattered-light halo term, and the log reports the features
  that constrain the wing (slit ends, gaps, dead fibres).
* Flat-topped cores (`extract.joint_core`: auto | gaussian | disc): the
  fibre-face disc (radius r_d, along the slit) convolved with a Gaussian,
  pixel-integrated by Gauss-Chebyshev quadrature, with analytic derivatives in
  the joint Levenberg-Marquardt fit. A Gaussian core fitted to a flat-topped
  profile drives f_l to zero; `auto` picks the disc when it lowers the residual
  of the flat by more than 20 %. The model file carries `c_rd` and `core`.
* Trace flexure before extraction: new stage `traceflex` between `cosrem`
  and `extract` (`fibra.core.tracereg`). It measures the offset of every
  on-sky frame's traces from the flat traces on the sky lines, computes the
  cross-talk expected at that offset from the flat model, and decides
  (`traceflex.apply`: ask | auto | yes | no) whether to correct it. The
  result is recorded in the frame's header (TRREG*), its history,
  `<frame>_tracereg.csv` and the QA table; `extract` moves the science traces
  by the offset when it was corrected (the image is not resampled) and records
  the shift it used (TRSHIFT); a cached extraction made with another shift
  than the current trace-flexure decision is extracted again. The flat
  keeps its own traces. The `flexure` stage after `wavecal` remains the
  wavelength correction.
* Profile-width check (in `traceflex`): each fibre's width against the flat from the same
  sky-line fits (differential against the flat's own cuts), the tolerable
  width change from the flat model (`width_tolerance`), and flagged fibres
  (beyond it by more than twice the width's error from its scatter over the
  sky lines).
  The aperture table accepts `fiber, exclude` rows to mask a fibre.
* Telluric airmass scaling: T_std^((X_sci/X_std)^beta) per band (`beta_o2`,
  `beta_h2o`), optional fitted water scale (`fit_water`), exponents in the
  header (TELEXO2, TELEXH2O, ...).
* Chip gaps (`detproc.chip_gaps`, instrument `chip_gaps` / `chip_gap_axis` /
  `chip_gap_pad`; SMI: auto) are masked in the raw frame. The mask now goes
  through every extraction method, through wavecal (moved with each fibre's
  wavelength solution; masked pixels interpolated before resampling so no
  kernel carries them into good pixels), and is honoured by the flat
  normalisation and division, the sky continuum and cross-fibre line fits, the
  1-D standard, the sensitivity points, the telluric continuum and the cube
  resampling. The joint profile calibration moves its cuts off masked columns.
* Stage revisions: detproc 2, wavecal 3, extract 5 (products are re-keyed).

## 0.2.7 (December 2026)

* Joint extraction with the Gaussian + Lorentzian profile of SMI Paper II
  (`extract.joint_model: gl`, the new default for `method: joint`;
  `fibra.core.glcomb`). Every trace's profile is a Gaussian core plus a
  Lorentzian near wing, integrated over each pixel. Cores (width and centre
  per trace) are fitted on the trace flat and smoothed along the dispersion.
  Wings (`extract.joint_wings`): `flat` (the default) fits
  every cut of the flat with a forward model of the whole slit -- Paper II
  Eq. 1 for every trace (core, Lorentzian wing, Moffat halo) and one constant
  -- so the wings' summed pedestal is modelled across the slit instead of being
  absorbed by a constant per group; block steps followed by a joint
  Levenberg-Marquardt fit of all parameters with an analytic Jacobian, started
  from several halo widths. `fixed`: the wing of the instrument description.
  Pinhole data are never used for the profile.
  The model is cached as `joint_glprofile.npz` with a QA plot (including the
  whole-slit fit at the middle cut); `fibra glprofile` builds it on its own
  and writes a per-trace table.
* The joint solve runs group by group with enough neighbours on either side to
  cover the wing reach, weights from the CCD variance of the full model
  (background included), and reports the diagonal of the inverse normal
  matrix as variance; `<frame>_jointcorr.fits` holds the correlation with the
  next trace. The background (`joint_background: gaps`) is measured on the
  trace-free rows from the residual of the traces model; per-group
  polynomials are available but trade off with the amplitudes in a packed
  comb. `joint_shift: frame` fits a rigid trace offset against the flat.
* The flat is extracted with the same joint fit when the science is -- the
  G+L fit, or the legacy joint for `joint_model: legacy` -- never boxcar, so
  the flat field divides out the same profile (0.2.6 always boxcar-extracted
  the flat).
* No joint extraction gets the boxcar cross-talk correction on top: with
  `extract.profile: flat+wings` (which needed `crosstalk.pinhole`) the 0.2.6
  joint removed the neighbours' light twice.
* `extract.profile: flat+wings` (optimal and legacy joint) takes the Lorentzian
  wing from the instrument description instead of fitting it on
  `crosstalk.pinhole`: new `wing_fl` / `wing_gamma` in the instrument YAML
  (SMI: f_l 0.03, γ 13 rows, SMI Paper II for SMI-300; the profile uses
  η = f_l/(1+f_l)), overridable with `extract.wing_fl` / `extract.wing_gamma`
  (SMI-200: γ 11 rows). The joint fit's `fixed` wings use the same values.
  No profile reads a pinhole frame.
* Legacy joint (`joint_model: legacy`): the variance is the diagonal of the
  inverse of the banded normal matrix (Takahashi recursion on its banded
  Cholesky factor), not 1/N_ii, which ignored the uncertainty of the
  neighbours' amplitudes; `extract.neighbours` defaults to 3, since the SMI
  Lorentzian reaches the third neighbour.
  The weights are one CCD variance per pixel from the first-guess model of all
  traces together; 0.2.6 weighted every fiber with its own model alone, which
  over-weighted its wing pixels (where the neighbour's light dominates the
  noise) and gave an asymmetric leak of up to 15 % into one neighbour.
* The extract window passes the `bg2d_*` surface settings to the extraction,
  as the batch run does.
* extract revision 4 re-keys extract and every later product.
* Python 3.10 or newer is required (3.9 has reached end of life). Published on
  PyPI as `fibra-ifu`; the package still imports as `fibra`.

## 0.2.6 (November 2026)

* Sky subtraction: the sky can be averaged with `mean`, `wmean`
  (inverse-variance), `median`, `sigma_clip` (centre `mean`|`median`, scale
  `std`|`mad`, survivors combined by `mean`|`wmean`|`median`) or `minmax`
  (`skysub.sky_combine` and `sky_clip_*`, `sky_nlow`, `sky_nhigh`), sharing the
  frame-combination engine. The default is the sigma-clipped mean of earlier
  versions, and the default output is unchanged bit for bit.
* Sky subtraction: the fibers averaged into the master sky continuum are chosen
  with `skysub.master_source`: the zone's sky fibers, all of the zone's fibers,
  all sky fibers, or all fibers of the frame.
* Sky subtraction: sky lines can be modelled with the spatial polynomial
  (`skyline_model: fit`, as before) or as a single averaged line spectrum per
  zone (`average`).
* Every choice can differ per zone: `sky_combine_by_zone`,
  `master_source_by_zone`, `skyline_model_by_zone`, next to the existing
  `skyline_use_all_by_zone` (sky or all fibers), `continuum_order_by_zone` and
  `skyline_order_by_zone`.
* Sky zones from other quantities. `skysub.zoning` stays the HOW (`auto` |
  `none` | `database`); the new `skysub.zone_by` is the WHAT that `auto` bins:
  `nt` (non-telecentricity, i.e. the input angle at the fiber; the default and
  the earlier behaviour), `radius` (from `zone_center`), `throughput` (a
  fiber-map column or the extracted flat), `flux` (the frame's own fiber fluxes
  in `zone_flux_window`), `slit` (trace position) or `column` (any numeric
  fiber-map column). Boundaries come from `zone_edges` or equal object-fiber
  counts, and `zone_sky_assign` sets how sky fibers join the zones. Legacy
  `zoning` values map onto the pair (`instrument` -> auto, `fibermap`/`labels`
  -> database).
* The skysub tuner offers all of these: Step 1 has a zoning list (auto, none,
  database) and a zone-by list, with the parameters and reports object/sky fibers per zone; Step 3 the line model and
  its average; Step 4 the average and the fibers averaged. The Step-3 preview
  now fits the sky lines against the fiber's row, as the pipeline does (it
  used the index among the fitting fibers before, which differed from the
  pipeline when sky fibers are unevenly spaced).
* Sky-subtracted products carry `SKYZONE`, `SKYNZONE` and per-zone `SKYZ<n>`
  header cards; the log names zones that fall back to all sky fibers or to all
  fibers for lack of sky fibers.
* Parameters tab: the stages are picked from a Stage list down the left side
  instead of notebook tabs, and the sections follow the run order
  (flat-field normalisation and illumination right after extraction). Every
  page is reachable at any window width.
* Fixed: a per-zone list of words (`sky_combine_by_zone: [median, ...]`) or of
  true/false values crashed the Parameters page builder at the skysub page, so
  every page after it -- Standard-Star Correction, Paths -- was never drawn.
  The per-zone help now shows the effective value of each zone for every
  per-zone list, and a page that fails to build shows its error instead of
  removing the pages after it.
* Tuner buttons act when the mouse button goes down on them, with any mouse
  button. matplotlib's Button acts only when the press and the release both
  land inside it, so a click whose pointer moved off the button before the
  release did nothing (Add, Delete, Fit in the wavecal Identify window "did
  not always react"). Every tuner window (wavecal, skysub, extract, fluxcal,
  stdcor, flatfield, background, contamination) uses the new button
  (`fibra.gui.base.PressButton`); it also clears a mouse grab left by an
  earlier lost release before acting.
* Right click on macOS: matplotlib's Tk backend swaps buttons 2 and 3 on
  macOS, but Tk 8.6.11 and later already report the right button as 3, so a
  right click arrived as the middle button and the wavecal Identify window
  ignored it (no nearest-peak mark). Right click is now recognised as button
  3 or 2, and control-click counts as a right click, in the wavecal Identify,
  background-surface and fluxcal windows (`fibra.gui.base.mouse_kind`).
* wavecal Identify: Undo button (keys u, ctrl+z, cmd+z) puts the marked
  lines back as they were before the last change -- Add, Delete, Find rest,
  Auto-ID, Adopt, a mask that dropped lines, or Load sol -- up to 100 steps.
  A fit that existed is redone on the restored lines. Add now says when it
  replaced a wavelength, and Delete says why nothing happened (no marks, or
  no line clicked first).
* Dither offsets from the exposures' cubes (`fibra.core.register`, the
  `fibra offsets` command, and *Measure from cubes…* in the Frame Combination
  window). Each cube is collapsed to a white-light map (all wavelengths or
  chosen bands) or an emission-line map (line window minus the continuum
  beside it); the maps are registered by least-squares cross-correlation
  (extended objects) or by centroid (compact objects), against the first
  exposure or against a reference map of the known object (FITS image on any
  pixel scale, with header or given scale, origin, rotation, mirror and blur;
  or a fibra cube). The result is written as an offsets file in the format
  `combine.offsets_file` reads (with uncertainty and match quality per row) and
  fills the offsets table. On synthetic dithers of 0.6-1.0 arcsec the
  cross-correlation recovers the offsets to 0.01 arcsec and the flux scale to
  1 %.
* Frame Combination window: *Load offsets file…* picks any offsets file from
  the directory tree and fills the table.
* Tests: `tests/test_skysub_026.py`, `tests/test_gui_buttons_026.py`,
  `tests/test_register_026.py`.

## 0.2.5 (November 2026)

* Frame combination methods (`fibra.core.stack.combine_stack`), shared by the
  `combine` stage, the Frame Combination dialog and `fibra masters`: `mean`,
  `wmean` (inverse-variance), `median`, `sum`, `sigma_clip` (centre median or
  mean; scale each value's own noise (default), MAD or std; `sigma_low`, `sigma_high`,
  `maxiters`, `min_keep`; the kept values combined with `clip_combine`),
  `minmax` (`nlow`, `nhigh`), and the scatter maps `std` (`ddof`) and `mad`.
  Each returns a variance, the number of frames used per pixel and the
  rejected values.
* `combine.mode` (default `append`, unchanged behaviour): any other mode is a
  plain combination of the spectra row by row (row i of the result combines
  row i of every exposure), without fiber maps, offsets, flux scales,
  astrometry or registration; the exposures only need the same number of
  rows. New keys `combine.sigma_low`, `sigma_high`, `maxiters`,
  `clip_center`, `clip_scale`, `clip_combine`, `nlow`, `nhigh`, `min_keep`,
  `ddof`, `sum_rescale`. Headers record `COMBMODE`, the
  parameters, `CMBREJ`/`CMBREJF` and `CMBNMIN`; appended products now carry
  `COMBMODE = append`. The arc cube is combined with the science product's
  `COMBMODE` (the mean for `std`/`mad`; `append` for products without it).
* Files with the spectra outside the primary HDU or with several frames:
  combining such a file failed with "IndexError: tuple index out of range"
  (the primary HDU was read even when empty). `RSS.read(path, ext=None)` now
  uses the primary HDU when it holds a 2-D image, else the single image
  extension, and refuses a file with several image extensions with their list.
  New `combine.ext` (HDU index or EXTNAME; blank = automatic) and
  `combine.planes` (for a 3-D image, the planes to use as frames: blank/all,
  or e.g. `0,2`, `1-3`); `fibra.core.combine.inspect_frames` and
  `read_exposures` read the chosen frames, with IVAR/VAR/MASK/WAVE of the same
  shape and the FIBERMAP. The Frame Combination dialog has fields for both and
  asks when a file has several image extensions or a 3-D image; `append`
  takes a single frame per file.
* `combine.output`: file name of the combined RSS (blank = `combined_rss.fits`
  in `paths.output_dir`; a bare name goes in that folder; `.fits` added when
  missing). Used by the `combine` stage and the Frame Combination dialog
  (an *Output file* field with Browse, and a question before overwriting); the
  cube picker lists and preselects it, and the arc dialog offers its
  `<name>_cube.fits`.
* Frame Combination dialog: a *Combination* menu with the parameters of the
  chosen method, saved to `combine.*`; registration and offsets are greyed out
  for every mode but `append`.
* `fibra masters`: `--method` adds `wmean`, `sigma_clip`, `minmax`, `std`,
  `mad`; `--reject` adds `minmax`; new `--maxiters`, `--center`,
  `--clip-scale`, `--clip-combine`, `--nlow`, `--nhigh`, `--min-keep`,
  `--ddof`, `--no-sum-rescale`. Defaults give the 0.2.4 result, with three
  differences: where a clipping round rejected every value of a pixel, 0.2.4
  returned the plain median of all frames and 0.2.5 keeps the `min_keep`
  values closest to the centre (as IRAF's nkeep); without input variances the
  scatter-based variance uses ddof 1 (was 0); the variance of a rescaled `sum`
  now carries the rescaling. `--method std|mad` never writes a config path.
* Memory: frames are combined in blocks of pixels. On three full SMI frames
  (4104 x 6341 pixels) `fibra masters` in 0.2.4 ran out of memory on an 8 GB
  machine; 0.2.5 finishes with a peak of about 2.3 GB.
* Wavelength identification, manual marking: a left click marks the pixel
  under the pointer exactly; a right click marks the nearest detected peak
  (the red dots), or the local maximum within two FWHM when none is detected,
  centroided as in Auto-ID (before, every click was centroided within ±5
  pixels). Clicks in zoom or pan mode no longer mark. The status line says
  which was used.
* Wavelength-calibration windows: Close (and every other button) could stop
  responding after a mouse press whose release never reached the window (for
  example released over a dialog or outside the window): matplotlib kept that
  button "grabbing" the mouse and refused every later click with "Another Axes
  already grabs mouse input". A new press now releases such a stale grab
  first, Close also acts on the pixel position of the click, and Close prints
  `[wavecal] Close` to the terminal.
* Fiber map changes now change the result. The fiber map was not part of a
  product's provenance key, so after `paths.fibermap` was pointed at another
  file, or the file was edited, every cached product still matched and
  "reuse cached (resume)" returned the old results. The content of the map
  (`paths.fibermap`, else the instrument default) is now hashed into the
  extract key, so extract and every later stage re-run; detproc and cosrem,
  which do not use the map, stay reusable. Products from earlier versions
  re-run once from extract.
* Cube from a product combined fiber by fiber (mean, median, ...): the
  configured fiber map is used whenever it covers the rows. Before, the map
  embedded in the combined file was used, which is a copy of the first input
  file's map and may be an older map. Appended products keep their embedded
  super-sampled map (it carries the exposure offsets).
* Tests: `tests/test_fibermap_025.py` (map content re-keys extract and later
  stages only; the cube of a mean-combined product follows the configured
  map). `tests/test_stack_025.py` (estimators against numpy, sigma clipping
  against astropy, min/max against a per-pixel loop, the combine modes, the
  masters defaults against 0.2.4, the config keys).

## 0.2.4 (November 2026)

* `fibra run --target NAME` for the file's `active_target` now uses the
  top-level values, as the window program and HOW_TO_RUN already described.
  Before, the target's saved snapshot replaced them, so a hand edit at the top
  level of the YAML (for example `fluxcal.band_width`) had no effect on a
  `--target science` run. Snapshot values that differ are listed in the run
  log. Other targets still run with their own saved values
  (`ReductionConfig.select_target`).
* Differential atmospheric refraction: Filippenko's (1982) dispersion term is
  (n-1) x 1e6; the code scaled it by 1e-8, so the refraction was 100 times too
  small and the cube's DAR correction had a negligible effect. Fixed; cube
  revision 1 re-keys cube products.
* Noise models in the frame's units: cosmic-ray cleaning and optimal and joint
  extraction treated the frame as ADU with the instrument gain even after
  detproc had converted it to electrons. They now use the gain that converts
  the frame to electrons (1 when `BUNIT = electron`), with the read noise in
  electrons: var = (max(D,0) g + RN^2) / g^2. Unchanged for g = 1 (SMI).
  detproc with `apply_gain: false` wrote var = D + (RN/g)^2 in ADU; the
  Poisson term is now D/g. detproc revision 1 re-keys every product.
* Cosmic rays: the fine-structure image is van Dokkum's M3 - M7(M3) of the
  background-subtracted frame, floored at 1 % of the noise. Before, it was a
  fiber_width x fiber_width median of the Laplacian, which sat at its floor for
  large fiber_width and left `cosrem.contrast` without effect. cosrem
  revision 1 re-keys cosrem and every later product.
* Profiles for optimal and joint extraction (`extract.profile`): `flat` uses
  each fiber's Gaussian core (width and centre per column) fitted on the trace
  flat, `flat+wings` adds a Lorentzian wing fitted on isolated traces; the
  fixed `extract.fwhm` Gaussian (`gaussian`) stays the default.
* The flat is extracted with the science's background subtraction
  (`extract.flat_background`, on by default); extract revision 3.
* Cross-talk and wing profiles from any frame with isolated traces
  (`crosstalk.isolation`, `crosstalk.isolation_ratio`), not only pinhole
  frames; the cached model is rebuilt when the frame or these settings change,
  and the cross-talk settings are part of the extract key.
* Sky subtraction from a separate sky exposure (`skysub.method: sky_frame`,
  `skysub.sky_frame`, `skysub.sky_scale_order`), scaled by a smooth function of
  wavelength measured on the sky lines, for IFUs without sky fibers (NIRWALS).
* `wavecal.cddir` now reaches the batch identification (spacing method), and
  `wavecal.save_wave_ext` writes `<frame>_wavemap.fits` (native wavelength of
  every pixel per fiber); both had no effect outside the wavecal window.
* `cube.use_broadcasting` removed: it had no effect since the streamed
  reconstruction (older configurations still load).
* Wavelength calibration: when the rascal identification finds no solution
  and the spacing method takes over, the run log says so and the history
  records it.

## 0.2.3 (November 2026)

* Aperture-loss correction from the flat: the contamination map's flat fits
  (every fiber's Gaussian centre and width per cross-cut, after the
  extraction's background subtraction) are an aperture-loss profile. The
  fraction is evaluated per fiber and column from the aperture the extraction
  used (table, wavelength knots, neighbour clipping, centre offset). Closing
  the contamination map switches it on with those fits (a pinhole profile, if
  set, is kept); ticking `aperture-loss corr` without a profile measures the
  flat; `extract.aploss_profile: flat`, or blank with no pinhole, makes the
  batch run do the same (cached as `aploss_flat_fits.npz`).
* Cross-talk correction with the apertures actually used (it used the
  uniform `lower`/`upper` before), run on the extracted fluxes before the
  aperture-loss division (it ran after it).
* The flat is extracted with the science's neighbour clipping and goes through
  the same cross-talk and aperture-loss sequence as the science and standard.
* The aperture-loss correction applies to boxcar extraction only; with optimal
  or joint extraction it is left off for every frame.
* Notes in the run log when the illumination factors may carry an aperture
  loss of their own (fiber-map factors, or an `illum.flat_path` RSS extracted
  without the correction).
* Provenance: the aperture-loss profile (or the flat it is measured from) is
  part of the extract key; extract revision 2 re-keys earlier products.
* Header: `APLOSDEF` (what total light the fractions refer to), `XTALK`,
  `XTALKAP`.

## 0.2.2 (November 2026)

* Contamination map, two ways to set each section's aperture: **set
  half-width** (the map shows the contamination it gives) or **set
  contamination** (the section gets the largest half-width whose median
  contamination stays below it; the map shows the half-width every fiber and
  wavelength needs). Both sliders show the selected section's values; moving
  either switches to it. **per-fiber widths** gives every fiber its own
  half-width per wavelength section; **max half-width** (default 0.6 x the
  trace pitch) limits what a contamination limit can give. **Same for all
  sections** replaces Auto.
* **Close** saves the products, applies the apertures to the extraction window,
  writes its aperture table (apertures.csv, extract.aperture_file), refreshes
  the table editor if it is open, and saves the config. **Cancel** closes
  without applying.
* The flat is measured after the extraction's background subtraction when one
  is set (2D surface, or the apall fit under every fiber).
* `fibra contam`: `--width`, `--contamination`, `--per-fiber`, `--max-width`;
  the PNG has a third panel with the aperture half-width at every fiber and
  wavelength. `--auto` keeps working as `--contamination <threshold>`.
* Extraction window: `Fiber: same at all λ` and `All: same at all λ` are one
  button, **Same aperture at all λ** (the selected fiber, or every fiber when
  none is selected), like Reset aperture(s).

## 0.2.1 (November 2026)

* Contamination map: `fibra contam` and the **Contamination map…** button in the
  extraction tuner fit every trace of the flat in cross-cuts and map the
  fraction of each aperture's light that comes from the neighbouring fibers,
  over slit position and wavelength. The slit and the wavelength range are
  split into sections; their half-widths are set by hand or by a contamination
  threshold (Auto) and written to the per-fiber apertures (two knots per
  wavelength section). Products: fit file, per-fiber table, cumulative
  curves, section table and PNG map.
* Wide fits of fibers beside a gap or at a slit end are refitted with a
  straight-line background, so they no longer put false contamination on
  their neighbours.
* Help: pages and control descriptions for the new window and command, and
  descriptions for the aperture-table editor buttons and the sky-subtraction
  'show trace' box.

## 0.2.0 (November 2026)

* Per-fiber extraction apertures: asymmetric lower/upper bounds and a centre offset
  per fiber, editable with the mouse or as a table, with up to 50 wavelength knots,
  plus the aperture-loss correction from a pinhole profile model
  (details in CHANGES_apertures.md).
* Display tab: a newly opened cube now stays on its white-light image. The
  slider's deferred callback had switched it to the brightest channel.
* macOS: the tuner windows use matplotlib's TkAgg backend instead of the native
  Cocoa backend (an explicit MPLBACKEND is kept).
* Packaging: installable wheel and source distribution, MIT license
  (copyright Sabyasachi Chattopadhyay), `[all]` extra.

## 0.1.0

* First packaged version.
