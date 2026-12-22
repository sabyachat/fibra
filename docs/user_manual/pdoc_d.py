"""Detailed parameter entries, part D: the parameters added in fibra 0.2.5 to
0.2.14 (chip gaps, trace flexure, the joint profile model, sky-combination and
zoning options, telluric airmass scaling, frame combination). Same keys as
pdoc_a."""

P = {}

# ------------------------------------------------------------------ detproc: chip gaps
P["detproc.chip_gaps"] = dict(
    acts=r"Step 5 of Section~\ref{sec:detproc}: the columns (or rows, along the instrument's \code{chip\_gap\_axis}) between the chips of a mosaic detector are set in the mask of the raw frame. The mask then travels with the data: extraction flags the fiber pixels, the wavelength calibration moves it with each fiber's solution, and the flat normalisation, sky subtraction, sensitivity points, telluric continuum and cube leave masked pixels out.",
    opts=r"blank: the instrument description (SMI: \code{auto}). \code{none}: no gap. \code{auto}: runs of zero-filled columns of a mosaicked frame. \code{lo-hi,lo-hi}: explicit ranges in unbinned raw-frame pixels, divided by the binning read from \code{CCDSUM}.",
    typical=r"\code{auto} for mosaicked SALT RSS frames; explicit ranges for a detector whose gaps are not zero-filled.",
    signs=r"Spurious emission or absorption features at fixed detector columns in every fiber, a sensitivity curve with a dip at the gap, or zeros averaged into the cube.",
    meas=r"The practice frames hold the right CCD only, so \code{auto} finds no gap (header card \code{CHIPGAPS} absent).")
P["detproc.chip_gap_pad"] = dict(
    acts=r"Pixels added on each side of every chip gap before masking, since the columns next to a gap are not clean.",
    typical=r"$-1$: the instrument description (a few pixels for SALT RSS).")

# ------------------------------------------------------------------ traceflex
P["traceflex.enable"] = dict(
    acts=r"Runs the trace-flexure stage (Section~\ref{sec:traceflex}) on every on-sky frame: the offset of the frame's traces from the flat's at each sky line, the rotation from a straight line through these offsets, and the width of each fiber's profile against the flat.",
    typical=r"On. Frames without sky lines (arcs, flats) pass unchanged.",
    meas=r"Galaxy frame: <<expected/traceflex/science/trregoff|f3>> rows from <<expected/traceflex/science/trregn|d>> lines; standard: <<expected/traceflex/standard/trregoff|f3>> rows from <<expected/traceflex/standard/trregn|d>> lines.")
P["traceflex.apply"] = dict(
    opts=r"\code{ask}: report the offset and the expected change and ask at the terminal (without a terminal, decide as \code{auto}). \code{auto}: correct when the expected change exceeds \p{threshold}. \code{yes}, \code{no}: always, never.",
    typical=r"\code{ask} for interactive work, \code{auto} for scripted and scheduled runs (the practice configuration sets \code{auto}).",
    works=r"The decision and who took it go into \code{TRREGAPP} and \code{TRREGHOW}; \code{extract} moves the science traces when \code{TRREGAPP} is set, by the median offset or, when the rotation is significant (\code{TRREGRSG}), by the fitted line (\code{TRREGRAP}). The image is never resampled.")
P["traceflex.threshold"] = dict(
    acts=r"With \code{auto}, the offset is corrected when the larger of the two changes it causes, in the light found in a neighbour and in the fiber's own flux, exceeds this fraction (computed from the flat model for the configured extraction method).",
    typical=r"0.005: an offset that moves more than half a per cent of a fiber's flux is corrected.",
    meas=r"Expected change at the galaxy's offset <<expected/traceflex/science/trregxt|f4>> (corrected); at the standard's <<expected/traceflex/standard/trregxt|f4>> (not corrected).")
P["traceflex.nlines"] = dict(
    acts=r"The number of the brightest sky lines (columns of the continuum-removed line image) at which the offset and the widths are measured; the offset is their median, and the rotation the slope of a straight line through them, judged only with at least five lines.",
    up=r"More lines lower the error of the median as long as they are bright; faint lines add scatter.",
    typical=r"10. Short exposures may show fewer usable lines (the practice standard star: <<expected/traceflex/standard/trregn|d>>).")
P["traceflex.width_tolerance"] = dict(
    acts=r"The tolerable change of a fiber's profile width is the change whose effect on its flux or on the cross-talk, from the flat model, reaches this fraction. Fibers whose measured width ratio departs from 1 by more than that, and by more than twice its measurement error (from the scatter over the line columns), are listed; widths are not modelled.",
    typical=r"0.01. Mitigation per fiber: a row \code{fiber, exclude} in \p{extract.aperture\_file}, or a narrower aperture.",
    meas=r"Galaxy frame: median width ratio <<expected/traceflex/science/trwidmed|f3>>, tolerable change $\pm$<<expected/traceflex/science/trwidtol|f3>>, <<expected/traceflex/science/trwidnfl|d>> fibers flagged.")
P["traceflex.ncuts"] = dict(
    acts=r"Cuts of the flat for the light profile model the stage uses when the extraction is not joint (cached as \code{joint\_glprofile\_light.npz}, Legendre order at most 2 along the dispersion). A joint extraction shares its own model (\p{extract.joint\_ncuts}).",
    down=r"Fewer cuts build the model faster; the offset needs the profile only near the sky lines.",
    typical=r"3.")

# ------------------------------------------------------------------ joint extraction
P["extract.joint_kernel_reach"] = dict(
    acts=r"Half-extent of the kernel in rows (\p{joint\_model} \code{kernel}); 0 means the median trace spacing.",
    up=r"Takes in more of the wing, but light at the neighbours' positions trades off against their amplitudes away from the slit gaps and ends.",
    down=r"The light beyond falls to the background.")
P["extract.joint_kernel_oversample"] = dict(acts=r"Kernel samples per row (\p{joint\_model} \code{kernel}).",
    up=r"Finer kernel; needs more sub-pixel phases among the traces, or more smoothing.")
P["extract.joint_kernel_slit_order"] = dict(acts=r"Legendre order of the kernel's variation along the slit (\p{joint\_model} \code{kernel}).",
    up=r"Follows faster changes along the slit; less of the constraint from the slit ends and gaps reaches the middle of the slit.",
    typical=r"3--4 for an asymmetry growing toward both slit ends.")
P["extract.joint_kernel_smooth"] = dict(acts=r"Weight of the second-difference penalty on the kernel, relative to the data (\p{joint\_model} \code{kernel}); the penalty grows beyond half a pitch.",
    up=r"Smoother kernel; too large rounds the core.", down=r"The kernel follows the noise and the sparse phases.")
P["extract.joint_kernel_per_trace"] = dict(acts=r"A kernel for every trace at every cut, all fitted together and pulled toward the slit series (\p{joint\_model} \code{kernel}); off: the slit series for every trace.",
    works=r"Follows a trace whose image differs from its neighbours'.")
P["extract.joint_kernel_trace_pull"] = dict(acts=r"Weight of the pull of every trace's kernel toward the slit series, relative to the data (\p{joint\_model} \code{kernel} with \p{joint\_kernel\_per\_trace}).",
    up=r"Kernels nearer the series.", down=r"Kernels follow the flat more closely; at 0 they take up its noise and trade light with their neighbours.")
P["extract.joint_kernel_bg_order"] = dict(acts=r"Legendre order of the background across the flat cut, fitted with the kernel (\p{joint\_model} \code{kernel}).")
P["extract.joint_model"] = dict(
    opts=r"\code{gl}: the profile model of Section~\ref{sec:jointgl} (core, Lorentzian wing and halo per trace, calibrated on the flat), all traces of a group solved together per column. \code{kernel}: a sampled convolution kernel fitted on the flat and stored, the amplitudes alone free on the science (Section~\ref{sec:jointkernel}). \code{legacy}: the 0.2.6 joint, a Gaussian of \p{fwhm} or the \p{profile} model with \p{neighbours} coupled fibers.",
    typical=r"\code{gl}.")
P["extract.joint_wings"] = dict(
    opts=r"\code{auto} = \code{flat}. \code{flat}: wings fitted on the flat with a forward model of the whole slit at every cut (cores, wings, halo and a single constant). \code{fixed}: the wing of the instrument description (\p{wing\_fl}, \p{wing\_gamma}). \code{none}: core only.",
    typical=r"\code{flat}. In a packed comb the wings of all traces add up to a near-constant pedestal; the slit ends, the gaps between slit blocks and dead fibers are where it changes, and the whole-slit model uses them to separate the wing from the background.",
    signs=r"A fitted $f_l$ near zero with a large $\gamma$ at a cut means the fit put the wing light into the halo (both add a near-constant pedestal); the light outside the core stays constrained.")
P["extract.joint_core"] = dict(
    opts=r"\code{gaussian}: $e^{-y^2/2\sigma^2}$, as in SMI Paper II. \code{disc}: the chord profile of a uniformly lit disc of radius $r_d$ (the fiber face) convolved with a Gaussian of width $\sigma$, Eq.~\ref{eq:disccore}. \code{auto}: both fitted at the middle cut of the flat; \code{disc} when it lowers the residual rms by more than 20\,\%.",
    typical=r"\code{auto}. A Gaussian core fitted to a flat-topped profile leaves the shoulders to the wing and drives $f_l$ toward zero.",
    meas=r"Practice flat, middle cut: residual rms <<expected/profile/rms_gauss_pct|f2>>\,\% of the peak with a Gaussian core and <<expected/profile/rms_disc_pct|f2>>\,\% with the disc core ($r_d=$ <<expected/profile/rd|f2>> rows); \code{auto} chooses the disc.")
P["extract.joint_trace_disc"] = dict(
    acts=r"Disc core: after the whole-slit fit of a cut, the disc radius of every trace is fitted with its centre offset and core width over \p{joint\_disc\_cuts} adjacent cuts, inside the whole-slit model of the cut (Section~\ref{sec:jointgl}). Off: the radius along the slit for every trace.",
    typical=r"On. A fiber whose face images smaller or larger than its neighbours, at a slit end for instance, otherwise keeps a residual that its centre and width cannot absorb.",
    signs=r"The log line \code{disc radius per trace} gives, per cut, the traces whose radius differs from the slit function by more than three errors and the largest difference.")
P["extract.joint_disc_cuts"] = dict(
    acts=r"Adjacent flat cuts, each $2\,$\p{joint\_cut\_half}$+1$ columns wide, that share a trace's radius, centre offset and core width (amplitudes free per cut).",
    up=r"Separates the radius from the core width better; the cuts span more columns, over which the profile is assumed constant.",
    down=r"In a single cut the radius and the core width trade off.",
    typical=r"5.")
P["extract.joint_disc_prior"] = dict(
    acts=r"Width in rows of a Gaussian pull of each trace's radius toward the whole-slit radius, and of its core width toward the whole-slit width. A trace the flat does not constrain stays near those values; a trace whose radius the flat measures to better than this width is hardly affected. 0: no pull.",
    typical=r"0.5.",
    signs=r"Traces held by the pull are counted in the log (\code{held near it}) and marked in the model (\code{rd\_pulled}).")
P["extract.joint_flag_resid"] = dict(
    acts=r"Limit on the residual rms of the flat model around a trace (rows within half a pitch, fraction of the cut's peak, median over the cuts); traces above it are listed in the log, the model and the headers \code{JNTFLAG}, \code{JNTFLAGS} of the extracted frames.",
    typical=r"0.025.",
    signs=r"A flagged fiber has an image the symmetric profile does not follow (extended toward a single side, for instance); exclude it or give it a small aperture in \p{aperture\_file}.")
P["extract.joint_ncuts"] = dict(
    acts=r"Cross-cuts of the flat at which the profile model is calibrated; the per-trace parameters are then smoothed along the dispersion with a Legendre series of order \p{joint\_order}.",
    up=r"Follows changes of the focus along the dispersion; each cut costs a whole-slit fit.",
    typical=r"9.")
P["extract.joint_order"] = dict(acts=r"Legendre order of the profile parameters (width, centre offset, $f_l$, $\log\gamma$, $r_d$) along the dispersion.", typical=r"3; at most \p{joint\_ncuts}$-1$.")
P["extract.joint_cut_half"] = dict(acts=r"Columns on either side of each calibration cut, median-combined into the cut's profile.", typical=r"10.")
P["extract.joint_segment"] = dict(
    acts=r"Traces per group: the calibration starts from a comb fit of each group, and the extraction solves each group with enough neighbours on either side to cover the reach of the wings.",
    typical=r"16 (SMI Paper II).")
P["extract.joint_slit_order"] = dict(acts=r"Legendre order of $f_l$ and $\log\gamma$ along the slit in the whole-slit fit of a cut.", typical=r"2.")
P["extract.joint_halo"] = dict(acts=r"Includes the scattered-light halo of SMI Paper II, a Moffat profile per trace sharing the trace's amplitude, in the whole-slit model.", typical=r"On.")
P["extract.joint_halo_q"] = dict(acts=r"Power-law index of the halo Moffat.", typical=r"0.53 (SMI Paper II).")
P["extract.joint_reach"] = dict(
    acts=r"Extent of each profile in rows; the extracted flux is the trace's light within $\pm$ this distance.",
    typical=r"0: where the median profile falls below \p{joint\_wing\_floor} of the core peak, at most 80 rows.")
P["extract.joint_wing_floor"] = dict(acts=r"The profile level, as a fraction of the core peak, that sets the automatic reach.", typical=r"0.002.")
P["extract.joint_background"] = dict(
    opts=r"\code{gaps}: a smooth 2-D background measured on the trace-free rows (slit gaps and ends) from the residual of the traces' model, so the wing light in the gaps is not taken for background. \code{surface}: the \p{background} surface subtracted first. \code{none}. \code{constant}, \code{linear}, \code{quadratic}: a polynomial per group in the solve, as in the Paper II comb fit; in a packed comb it trades off with a common offset of the amplitudes.",
    typical=r"\code{gaps}.",
    signs=r"A trace-free row whose level the traces' model leaves unexplained is diffuse light (scattered light or a bias residual) that the boxcar keeps in every fiber; \code{none} keeps it in the joint spectra too, and the sky subtraction then has to remove it.",
    meas=r"Galaxy frame: the sky fibers keep <<extract2/joint gl/sky_level|f2>> of their boxcar level with \code{gaps} and <<extract2/joint gl nobg/sky_level|f2>> with \code{none}; the galaxy's light (sky fibers' median subtracted) is <<extract2/joint gl/galaxy|f2>> and <<extract2/joint gl nobg/galaxy|f2>> times the boxcar's.")
P["extract.joint_bg_iter"] = dict(acts=r"With \code{gaps}: refinements of solve and background measurement.", typical=r"2.")
P["extract.joint_clip"] = dict(acts=r"Rejects pixels more than this many $\sigma$ from the model and solves again; 0 is off.", typical=r"0 after \code{cosrem}.")
P["extract.joint_shift"] = dict(
    opts=r"\code{none}: the traces as given. \code{frame}: a rigid offset of all traces fitted against the frame before the solve (SMI Paper II, Appendix B).",
    typical=r"\code{none}: the trace-flexure stage measures the offset before the extraction and records the decision; \code{frame} remains for frames reduced without that stage.")
P["extract.joint_shift_range"] = dict(acts=r"With \code{joint\_shift} \code{frame}: the search range in rows.", typical=r"4.")
P["extract.wing_fl"] = dict(
    acts=r"The peak of the Lorentzian wing as a fraction of the core peak, $f_l=\eta/(1-\eta)$, used only with \p{joint\_wings} \code{fixed} and as the fallback of \p{profile} \code{flat+wings} when the flat fit fails; 0 takes the instrument description.",
    typical=r"0. The SMI description carries the SMI Paper II demonstration value (0.03); the fitted wings of the flat replace it.")
P["extract.wing_gamma"] = dict(
    acts=r"The half width at half maximum of the Lorentzian wing in rows, with the same use as \p{wing\_fl}.",
    typical=r"0 (SMI-300 description: 13 rows).")

# ------------------------------------------------------------------ skysub: combination and zoning
P["skysub.sky_combine"] = dict(
    opts=r"How the master sky of a zone is formed from its fibers at each pixel: \code{mean}, \code{wmean} (inverse-variance weighted), \code{median}, \code{sigma\_clip} (iterative clipping with \p{master\_iterations}, \p{master\_sigma}, \p{sky\_clip\_center} and \p{sky\_clip\_scale}; the survivors combined by \p{sky\_clip\_combine}) or \code{minmax} (the \p{sky\_nlow} lowest and \p{sky\_nhigh} highest dropped).",
    typical=r"\code{sigma\_clip}; \code{median} or \code{minmax} for zones whose fibers may hold object light.")
P["skysub.sky_combine_by_zone"] = dict(acts=r"Per-zone override of \p{sky\_combine} (index = zone, null = the scalar); written by the sky-subtraction window.", typical=r"Empty.")
P["skysub.sky_clip_center"] = dict(opts=r"\code{mean} (the original master sky) or \code{median} (robust when object light leaks into the averaged fibers).", typical=r"\code{mean}.")
P["skysub.sky_clip_scale"] = dict(opts=r"\code{std} or \code{mad} ($1.4826\times$ the median absolute deviation; stable from about five fibers).", typical=r"\code{std}.")
P["skysub.sky_clip_combine"] = dict(opts=r"\code{auto} (\code{wmean} with \p{ivar\_weight}, else \code{mean}), \code{mean}, \code{wmean}, \code{median}.", typical=r"\code{auto}.")
P["skysub.sky_nlow"] = dict(acts=r"With \code{minmax}: lowest values dropped at each pixel.", typical=r"1.")
P["skysub.sky_nhigh"] = dict(acts=r"With \code{minmax}: highest values dropped at each pixel.", typical=r"1.")
P["skysub.master_source"] = dict(
    opts=r"The fibers that form a zone's master sky: \code{zone\_sky} (the zone's sky fibers; all sky fibers when the zone has fewer than \p{min\_sky\_per\_zone}), \code{zone\_all} (every fiber of the zone), \code{global\_sky}, \code{global\_all}.",
    typical=r"\code{zone\_sky}; \code{zone\_all} only for fields mostly empty of object light.")
P["skysub.master_source_by_zone"] = dict(acts=r"Per-zone override of \p{master\_source}.", typical=r"Empty.")
P["skysub.skyline_model"] = dict(
    opts=r"\code{fit}: a spatial polynomial of \p{skyline\_order} across the fitting fibers, so each line can change across the zone. \code{average}: a single sky-line spectrum per zone, the \p{sky\_combine} average of the fitting fibers.",
    typical=r"\code{fit}; \code{average} when a zone's sky fibers cover too few slit rows for a polynomial to be extrapolated safely to the object fibers (Section~\ref{sec:skygray}).")
P["skysub.skyline_model_by_zone"] = dict(acts=r"Per-zone override of \p{skyline\_model}.", typical=r"Empty.")
P["skysub.zone_by"] = dict(
    opts=r"The quantity the zones are drawn on with \p{zoning} \code{auto}: \code{nt} (the instrument's non-telecentricity), \code{radius} (distance from \p{zone\_center}), \code{throughput}, \code{flux} (each fiber's median flux in \p{zone\_flux\_window}), \code{slit} (position along the slit) or \code{column} (a fiber-map column named by \p{zone\_column}).",
    typical=r"\code{nt} for SALT SMI, where the sky seen by a fiber depends on its input angle.")
P["skysub.zone_center"] = dict(acts=r"With \code{zone\_by} \code{radius}: the centre \code{x,y} in arcsec; blank is the median position of the object fibers.")
P["skysub.zone_column"] = dict(acts=r"With \code{zone\_by} \code{column}: the fiber-map column binned; with \code{throughput}: an optional column used instead of the extracted flat.")
P["skysub.zone_edges"] = dict(acts=r"Explicit zone boundaries in the units of the \code{zone\_by} quantity, ascending; empty gives \p{num\_zones} zones with equal numbers of object fibers.", typical=r"Empty.")
P["skysub.zone_flux_window"] = dict(acts=r"With \code{zone\_by} \code{flux}: wavelength ranges \code{lo:hi[,lo:hi]} for each fiber's median flux; blank uses all wavelengths. The zones then follow the frame's own light and can differ between exposures.")
P["skysub.zone_sky_assign"] = dict(
    opts=r"\code{own}: each sky fiber joins the zone of its own value. \code{spread}: sky fibers ranked by value and spread over the zones, so every zone has sky fibers. \code{auto}: \code{spread} for \code{radius}, \code{own} otherwise.",
    typical=r"\code{auto}.")

# ------------------------------------------------------------------ telluric: airmass
P["telluric.airmass_scaling"] = dict(
    acts=r"Scales the transmission from the standard's airmass $X_{\rm std}$ to the science's $X_{\rm sci}$, band by band, Eq.~\ref{eq:tellscale}: $T_{\rm sci}=T_{\rm std}^{(X_{\rm sci}/X_{\rm std})^{\beta}}$. The exponents go into \code{TELEXO2} and \code{TELEXH2O}.",
    typical=r"On whenever the two airmasses differ.",
    meas=r"$X_{\rm sci}=$ <<expected/telluric/x_sci|f3>>, $X_{\rm std}=$ <<expected/telluric/x_std|f3>>: exponents <<expected/telluric/ex_o2|f4>> (O$_2$) and <<expected/telluric/ex_h2o|f4>> (H$_2$O).")
P["telluric.beta_o2"] = dict(acts=r"The airmass power $\beta$ of the O$_2$ bands ($\gamma$, B, A).", typical=r"0.55. Unsaturated bands scale linearly with airmass ($\beta=1$); saturated line cores grow more slowly.")
P["telluric.beta_h2o"] = dict(acts=r"The airmass power $\beta$ of the H$_2$O bands (every band window that is not an O$_2$ band).", typical=r"0.60.")
P["telluric.fit_water"] = dict(
    acts=r"Fits a scale of the water exponent on the science itself: the value that leaves the median science spectrum smoothest across each water band (\code{TELWSCL}), since water vapour changes in time and direction independently of airmass.",
    typical=r"Off for short sequences; on when the standard was taken hours from the science.")
P["telluric.airmass_keyword"] = dict(acts=r"Header keyword with the airmass of the science and the standard (falls back to \code{AIRMASS}, then \code{SECZ}).", typical=r"\code{AIRMASS}.")
P["telluric.file_airmass"] = dict(acts=r"With \p{source} \code{file}: the airmass at which the transmission table applies; 0 uses it unscaled.")

# ------------------------------------------------------------------ combine: row-by-row modes
P["combine.mode"] = dict(
    opts=r"\code{append}: every fiber of every exposure becomes a row and the cube grids them all (dithers). Row by row, for repeats with the same rows: \code{mean}, \code{wmean}, \code{median}, \code{sum} (inputs in counts only), \code{sigma\_clip}, \code{minmax}; \code{std} and \code{mad} give scatter maps, not fluxes.",
    typical=r"\code{append} for dithered exposures; \code{sigma\_clip} or \code{minmax} for three or more repeats.")
P["combine.output"] = dict(acts=r"File name of the combined RSS; blank is \code{combined\_rss.fits} in \p{paths.output\_dir}. Its cube is \code{<name>\_cube.fits}.")
P["combine.ext"] = dict(acts=r"FITS extension holding the spectra (index or \code{EXTNAME}); blank picks the primary HDU of fibra products or the single image extension.")
P["combine.planes"] = dict(acts=r"For a file whose image is 3-D, the planes used as frames (from 0, e.g. \code{0,2} or \code{1-3}); blank uses every plane.")
P["combine.sigma_low"] = dict(acts=r"\code{sigma\_clip}: values below centre $-$ \p{sigma\_low} $\times$ scale are rejected.", typical=r"3.")
P["combine.sigma_high"] = dict(acts=r"\code{sigma\_clip}: values above centre $+$ \p{sigma\_high} $\times$ scale are rejected.", typical=r"3.")
P["combine.maxiters"] = dict(acts=r"\code{sigma\_clip}: the largest number of clipping rounds; a rejected value is never put back.", typical=r"5.")
P["combine.clip_center"] = dict(opts=r"\code{median} (robust) or \code{mean} of the kept values.", typical=r"\code{median}.")
P["combine.clip_scale"] = dict(
    opts=r"\code{noise}: each value's own variance, the choice for few exposures. \code{mad}: robust with about five or more. \code{std}: a single outlier among $N$ values lies at most $(N-1)/\sqrt N$ standard deviations from the mean, so below about ten exposures it cannot be clipped at 3$\sigma$.",
    typical=r"\code{noise}.")
P["combine.clip_combine"] = dict(opts=r"How the kept values are combined: \code{mean}, \code{wmean}, \code{median} or \code{sum}.", typical=r"\code{mean}.")
P["combine.nlow"] = dict(acts=r"\code{minmax}: lowest values rejected per pixel.", typical=r"1.")
P["combine.nhigh"] = dict(acts=r"\code{minmax}: highest values rejected per pixel (cosmic rays).", typical=r"1.")
P["combine.min_keep"] = dict(acts=r"\code{sigma\_clip} and \code{minmax} never reject below this many values in a pixel.", typical=r"1.")
P["combine.ddof"] = dict(acts=r"Delta degrees of freedom of \code{std} and of std-scaled clipping.", typical=r"1.")
P["combine.sum_rescale"] = dict(acts=r"\code{sum}: multiplies by $N/n_{\rm used}$ where values were rejected or bad, so every pixel is on the scale of $N$ exposures.", typical=r"On.")
