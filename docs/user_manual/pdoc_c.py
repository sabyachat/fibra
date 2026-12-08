"""Detailed parameter entries, part C: sky subtraction, standard star, flux
calibration, telluric correction, cube, combination."""

P = {}

# ------------------------------------------------------------------ skysub
P["skysub.method"] = dict(
    opts=r"\code{zones}: the sky model from the sky fibers, zone by zone (Eq.~\ref{eq:skysub}). \code{sky\_frame}: a separate sky exposure subtracted fiber by fiber, scaled by $k(\lambda)$ (Eq.~\ref{eq:skyframe}).",
    typical=r"\code{zones} for IFUs with sky fibers; \code{sky\_frame} for IFUs without them, such as NIRWALS, with sky exposures taken between the science exposures.")
P["skysub.sky_frame"] = dict(acts=r"The sky exposure's RSS for \code{sky\_frame}, reduced like the science up to flexure (same fibers in the same order); it is resampled to the science grid when needed.", typical=r"The sky exposure closest in time to the science.")
P["skysub.sky_scale_order"] = dict(
    acts=r"The order of the polynomial $k(\lambda)$ fitted to the per-column science/sky ratio at the sky-line columns (\code{sky\_frame}).",
    up=r"Follows a change of the sky-line ratio with wavelength (different line families vary differently with time); with few line columns in part of the range, a high order is poorly constrained there.",
    down=r"0 scales the sky frame by a single constant.",
    typical=r"0--2.")
P["skysub.zoning"] = dict(opts=r"\code{auto}: zones on the instrument's non-telecentricity coordinate when it has such a coordinate, a single global sky otherwise. \code{none}: a single global sky. \code{instrument}: requires the coordinate. \code{database}: integer zone ids from the fiber map's \code{zone\_coord} column, used verbatim.", typical=r"\code{auto} for SMI; \code{database} when zones are defined by slit blocks.")
P["skysub.num_zones"] = dict(
    acts=r"The requested number of zones $k$, reduced to $\lfloor n_{\rm sky}/$\p{min\_sky\_per\_zone}$\rfloor$ (Eq.~\ref{eq:zones}).",
    up=r"Each zone's sky follows the field-dependent sky (resolution and throughput change with the non-telecentric tilt) more locally; each zone has fewer sky fibers, so its master continuum and line model are noisier and more sensitive to errors of single sky fibers.",
    down=r"1 is a single global sky from all sky fibers, the most robust and the least local.",
    typical=r"1--4 with a few tens of sky fibers; more when each zone keeps several sky fibers spread along the slit.",
    works=r"\p{min\_sky\_per\_zone}, \p{split\_nt\_sign}, \p{skyline\_order}, \p{skyline\_use\_all}.",
    meas=r"Line residual of object fibers (order 1): <<skyruns/1_1/obj_line|f2>> with a single zone, <<skyruns/8_1/obj_line|f2>> with eight; far-fiber continuum <<skyruns/1_1/off_left|f2>>/<<skyruns/1_1/off_right|f2>> against <<skyruns/8_1/off_left|f2>>/<<skyruns/8_1/off_right|f2>> (Section~\ref{sec:skygray}).")
P["skysub.min_sky_per_zone"] = dict(acts=r"Sky fibers required per zone: it caps the number of zones, and a zone with fewer sky fibers takes the master continuum of all sky fibers.", up=r"Fewer, better-populated zones.", typical=r"4--8; the practice value 2 allows eight zones of four or five sky fibers.")
P["skysub.split_nt_sign"] = dict(acts=r"Divides the zones between the two sides of the field, with a fixed boundary at ${\rm NT}=0$, so no zone mixes fibers whose light cones tilt in opposite directions.", typical=r"On for non-telecentric instruments whose sky bundles sit on both sides.")
P["skysub.n_sky_groups"] = dict(acts=r"The number of sky bundles for the clustering that maps sky fibers onto the zones (0 = friends-of-friends).", typical=r"The number of physical sky bundles (2 for SMI-300).")
P["skysub.nt_per_arcsec"] = dict(acts=r"Overrides the instrument's scale of the non-telecentricity coordinate. It changes the coordinate's units, not the quantile zones, unless zones are compared across configurations.", typical=r"0 (the instrument value).")
P["skysub.continuum_order"] = dict(
    acts=r"Order of each fiber's continuum fit $C_i(x)$ (step 1). The line part $r_i=F_i-C_i$ is what the line model fits; the master continuum is the mean of the sky fibers' $C_s$.",
    up=r"Follows a curved continuum; at high order the fit follows broad sky features and object absorption, which then count as continuum.",
    down=r"A low order leaves continuum curvature in $r_i$, where it reaches the line detection and the line model.",
    typical=r"2--5 over a single CCD.",
    meas=r"Line residual from <<sky/cont_order/1/obj_line|f3>> (order 1) to <<sky/cont_order/7/obj_line|f3>> (order 7), a single zone.")
P["skysub.continuum_type"] = dict(opts=r"\code{Chebyshev}, \code{Legendre} (least squares), \code{Spline3} (least-squares spline with \p{continuum\_order} interior knots).")
P["skysub.continuum_sigma"] = dict(acts=r"Rejection limit of the continuum fit, in residual standard deviations; it removes sky lines and object lines from the fit.", typical=r"2.5--3.")
P["skysub.continuum_iters"] = dict(acts=r"Rounds of fit and rejection of the continuum.", typical=r"5.")
P["skysub.continuum_order_by_zone"] = dict(acts=r"A per-zone override of \p{continuum\_order} (index = zone); empty or null entries use the scalar.")
P["skysub.subtract_sky_continuum"] = dict(acts=r"Subtracts the master sky continuum $M$; off keeps it in the product and removes only the sky lines (IRAF \code{sub\_skycont=no}).", typical=r"On after a throughput-normalising flat field; off when the fibers are not on a common throughput scale, since $M$ is subtracted without a scale factor.")
P["skysub.skyline_order"] = dict(
    acts=r"Order of the Chebyshev polynomial in slit row of the line model $L_i(x)$ (step 3), fitted per line column across the zone's sky fibers (or all fibers).",
    up=r"Follows a change of sky-line strength along the slit; with sky fibers in a few adjacent rows the polynomial is extrapolated across the zone and the residuals grow.",
    down=r"0 subtracts a single sky-line spectrum per zone.",
    typical=r"0--1 with sky fibers alone; 1--2 with \p{skyline\_use\_all}, when the fit spans the whole zone.",
    meas=r"Eight zones, sky fibers: <<skyruns/8_0/obj_line|f2>>, <<skyruns/8_1/obj_line|f2>>, <<skyruns/8_2/obj_line|f2>> for orders 0, 1, 2; all fibers: <<skytest/alldel_8_1/objline|f2>> and <<skytest/alldel_8_2/objline|f2>> for orders 1 and 2.")
P["skysub.skyline_order_by_zone"] = dict(acts=r"Per-zone override of \p{skyline\_order}.")
P["skysub.skyline_use_all"] = dict(
    acts=r"Fits the line model on all fibers of the zone, with the asymmetric clipping of \p{line\_high\_sigma}/\p{line\_low\_sigma} rejecting object emission, instead of the sky fibers alone.",
    up=r"On: the fit spans every row of the zone, so a polynomial in row is interpolated rather than extrapolated, and its noise is spread over many fibers; object emission lines that coincide with sky lines and escape the clipping bias it.",
    typical=r"On when the sky fibers sit in a few rows of each zone; off for objects with strong emission over most of the field.",
    meas=r"Line residual <<skytest/alldel_8_1/objline|f2>> (on) against <<skytest/del_8_1/objline|f2>> (off), eight zones, order 1.")
P["skysub.skyline_use_all_by_zone"] = dict(acts=r"Per-zone override of \p{skyline\_use\_all}.")
P["skysub.line_threshold"] = dict(acts=r"A column is a line column where the median line part of the fit fibers exceeds this many times its noise (step 2).", up=r"Fewer line columns; the faint wings of lines are left to the continuum.", down=r"More columns; noise columns enter and get a line model that subtracts noise.", typical=r"2--4.", meas=r"<<sky/threshold/1.5/line_cols|d>> line columns at 1.5, <<sky/threshold/10.0/line_cols|d>> at 10; the rms of the object fibers at line columns changes by less than 0.01 (<<sky/threshold/1.5/obj_line|f3>> to <<sky/threshold/10.0/obj_line|f3>>), that of the sky fibers from <<sky/threshold/1.5/sky_line|f2>> to <<sky/threshold/10.0/sky_line|f2>>.")
P["skysub.line_grow"] = dict(acts=r"Line columns are grown by this many columns on each side, to include the line wings.", typical=r"About the line HWHM in pixels (2 on the practice grid).")
P["skysub.subtract_model"] = dict(acts=r"On: the line model is fitted and subtracted only at line columns. Off: at every unmasked column, which subtracts a fresh noise realisation from every fiber at every wavelength.", typical=r"On.", meas=r"Line residual <<sky/subtract_model/true/obj_line|f3>> (on) and <<sky/subtract_model/false/obj_line|f3>> (off), a single zone.")
P["skysub.line_high_sigma"] = dict(acts=r"Upper clipping limit of the line-model fit, in residual standard deviations; it rejects fibers with object emission above the sky.", typical=r"2.")
P["skysub.line_low_sigma"] = dict(acts=r"Lower clipping limit of the line-model fit.", typical=r"3.")
P["skysub.line_clip_iter"] = dict(acts=r"Rounds of the asymmetric clipping; it engages when the fit has at least $\max(8,2(k+2))$ fibers.", typical=r"5--10.")
P["skysub.master_iterations"] = dict(acts=r"Rounds of rejection of the master continuum, a mean over the sky fibers' continuum fits.", typical=r"3--5.")
P["skysub.master_sigma"] = dict(acts=r"Rejection limit of the master continuum, in standard deviations across the sky fibers.", typical=r"3.")
P["skysub.ivar_weight"] = dict(acts=r"Weights the continuum fits, the line model and the master continuum by inverse variance.", typical=r"On.", meas=r"Sky-fiber continuum audit <<sky/ivar/false/sky_cont|f2>> without weights against <<sky/threshold/2.5/sky_cont|f2>> with them, a single zone.")
P["skysub.use_sky_fibers"] = dict(acts=r"Off ignores the sky flags: a single global sky from all fibers, which assumes the object covers few of them.")
P["skysub.mask"] = dict(acts=r"Wavelength ranges (\code{lo:hi,lo:hi}) excluded from the continuum fits and the line model; data there pass through unchanged.", typical=r"Chip gaps, detector defects, the object's brightest emission lines.")

# ------------------------------------------------------------------ stdcor
P["stdcor.alpha_multiple"] = dict(
    acts=r"The radius of the star-fiber set in units of the Moffat $\alpha$ (step 3); at least 12 fibers are used.",
    up=r"Includes more of the star's wings, more fibers with sky alone, and moves the background ring outward; the sum gains the sky noise and residuals of every added fiber, and a background error enters once per fiber.",
    down=r"Below the 12-fiber minimum it has no effect.",
    typical=r"2--5 for a well-sampled star.",
    meas=r"Flux relative to 3: <<std/alpha/5.0/rel|f3>> at 5, <<std/alpha/8.2/rel|f3>> at 8.2, <<std/alpha/12.0/rel|f3>> at 12; relative pixel noise <<std/alpha/3.0/noise|f2>>, <<std/alpha/5.0/noise|f2>>, <<std/alpha/8.2/noise|f2>>.")
P["stdcor.moffat_beta"] = dict(acts=r"The Moffat index $\beta$; it sets the wing fraction assumed by the aperture correction $\pi\alpha^2/((\beta-1)a_{\rm f})$.", up=r"Less light in the wings: smaller correction, lower flux.", typical=r"2--3; a $\beta$ that matches the star's radial profile keeps the aperture correction small.", meas=r"Flux <<std/beta/2.5/rel|f3>> at 2.5 and <<std/beta/3.5/rel|f3>> at 3.5, relative to 2.")
P["stdcor.fix_fwhm"] = dict(acts=r"A single width (the white-light $\alpha$) for all wavelengths, or a width per bin smoothed by a spline.", typical=r"Off for long ranges where the seeing changes with wavelength; on for faint stars whose per-bin widths are noisy.", meas=r"Flux factor <<std/fix/True/rel|f3>> when fixed.")
P["stdcor.n_bins"] = dict(acts=r"Wavelength bins for the centroid and width tracks.", up=r"Follows faster changes, with noisier bins.", typical=r"20--40.", meas=r"Flux factors <<std/bins/10/rel|f3>> (10 bins) and <<std/bins/60/rel|f3>> (60).")
P["stdcor.flux_estimator"] = dict(opts=r"\code{aperture}: the background-subtracted data summed over the star fibers, times a model aperture correction; a width error moves the flux through the correction only. \code{model}: the analytic integral $\pi A\alpha^2/((\beta-1)a_{\rm f})$, whose error follows any error of $A\alpha^2$.", typical=r"\code{aperture}.", meas=r"\code{model} gives <<std/est/model/rel|f3>> of the \code{aperture} flux.")
P["stdcor.standard_rss"] = dict(acts=r"The sky-subtracted standard RSS for the \code{fibra stdcor} command and window; blank finds the \code{\_ss} product.")

# ------------------------------------------------------------------ fluxcal
P["fluxcal.catalog"] = dict(acts=r"The standard's reference spectrum: wavelength and flux (or AB magnitude) per row.", typical=r"A table sampled finely enough to resolve the star's absorption lines, or sampled only between them.")
P["fluxcal.catalog_scale"] = dict(acts=r"Multiplier converting the catalogue's flux column to erg\,s$^{-1}$\,cm$^{-2}$\,\AA$^{-1}$ (\p{catalog\_units} \code{flux}).", typical=r"$10^{-16}$ for ESO \code{f*.dat} tables, $10^{-17}$ for many IRAF tables; check the table's header.", signs=r"Science fluxes uniformly off by a factor of 10.")
P["fluxcal.catalog_units"] = dict(opts=r"\code{flux}: $F_\lambda\times$\p{catalog\_scale}. \code{abmag}: AB magnitudes, converted with $F_\nu=10^{-0.4(m+48.6)}$.")
P["fluxcal.extinction"] = dict(acts=r"The extinction curve $k(\lambda)$ in mag per airmass, applied to the standard and the science at their own airmasses.", typical=r"The observatory's curve; blank applies none, which is correct only when the two airmasses are equal.")
P["fluxcal.standard"] = dict(acts=r"The 1-D standard spectrum (\code{\_std1d}) of the standard target.")
P["fluxcal.telescope_diameter_m"] = dict(acts=r"Diameter of a filled circular collecting area $\mathcal A$ used for both exposures.", typical=r"The effective diameter; for a telescope whose area changes during a track, the ratio of the two exposures' areas is not corrected.")
P["fluxcal.function"] = dict(opts=r"\code{legendre}, \code{chebyshev}: a polynomial of degree \p{order}$-1$ in $\log S$. \code{spline3}: a least-squares cubic spline with \p{order}$-1$ interior knots, which follows local structure.", typical=r"\code{legendre} over a single CCD; \code{spline3} over wide ranges.")
P["fluxcal.order"] = dict(
    acts=r"The number of polynomial coefficients (or spline pieces) of the sensitivity fit.",
    up=r"Follows finer structure of the response; at high order it follows absorption lines and telluric bands of the standard.",
    down=r"Leaves a large-scale ripple in the calibrated spectra.",
    typical=r"4--8 over a single CCD.",
    meas=r"Rms of the points about the fit <<sens/fit/legendre 2/rms_mag|mag>>, <<sens/fit/legendre 6/rms_mag|mag>>, <<sens/fit/legendre 16/rms_mag|mag>>\,mmag at orders 2, 6, 16.")
P["fluxcal.low_reject"] = dict(acts=r"Lower rejection limit of the sensitivity points, in rms units.", typical=r"2--3; telluric bands push points low.")
P["fluxcal.high_reject"] = dict(acts=r"Upper rejection limit.", typical=r"2--3.")
P["fluxcal.niter"] = dict(acts=r"Rounds of fit and rejection.", typical=r"3--5.")
P["fluxcal.band_width"] = dict(acts=r"Width in \AA{} of the band whose median gives each sensitivity point.", up=r"Lower noise per point, more blurring of structure, more overlap between neighbouring points.", typical=r"Large enough to average the standard's noise, no larger than the sample spacing when the points should be independent.", meas=r"Rms <<sens/band/10.0/rms_mag|mag>> mmag at 10\,\AA, <<sens/band/50.0/rms_mag|mag>> at 50.")
P["fluxcal.sample_step"] = dict(acts=r"Samples the standard on an own grid of this step, interpolating the catalogue in $\log F_\nu$; 0 samples at the catalogue wavelengths.", typical=r"0, or a step equal to \p{band\_width} with absorption lines excluded.")
P["fluxcal.sample_exclude"] = dict(acts=r"Wavelength ranges never sampled (\code{lo:hi,lo:hi}).", typical=r"The standard's strong absorption lines, chip gaps.")

# ------------------------------------------------------------------ telluric
P["telluric.source"] = dict(opts=r"\code{standard}: transmission from the 1-D standard. \code{file}: a transmission table. \code{none}: skip.", typical=r"\code{standard} with a bright, featureless star; \code{file} with a model or a smoothed measured transmission when the standard is faint.")
P["telluric.transmission_path"] = dict(acts=r"The table (wavelength, transmission) used with \code{file}.")
P["telluric.fit_order"] = dict(acts=r"Order of the Chebyshev continuum of the standard, fitted outside the bands; the transmission is the standard over this continuum inside the bands.", up=r"Follows the star's continuum more closely; near the bands it can bend into them.", typical=r"3--6.", meas=r"B-band median <<tell/order/2/B/0|f3>>, <<tell/order/5/B/0|f3>>, <<tell/order/8/B/0|f3>> at orders 2, 5, 8.")
P["telluric.floor"] = dict(acts=r"The transmission is limited to $[\text{\p{floor}},1]$, so the division never exceeds $1/$\p{floor}.", typical=r"0.02--0.1; a higher floor leaves the deepest band cores under-corrected and limits noise amplification there.", meas=r"<<derived/tell_B_nfloor|d>> of <<derived/tell_B_npix|d>> B-band pixels at the floor 0.02.")
P["telluric.bands"] = dict(acts=r"The band windows; the transmission is 1 outside them.", typical=r"The default O$_2$ and H$_2$O bands, narrowed to the parts that absorb at the resolution in use.")
P["telluric.sky_bridge"] = dict(acts=r"Bridges the standard's sky-line ranges (\code{SKYLINES}) inside the bands with a quadratic through the flanks.", typical=r"On when sky-subtraction residuals of the standard fall in the bands.", meas=r"B-band median <<tell/bridge/True/B/0|f3>> with the bridge, <<tell/bridge/False/B/0|f3>> without.")

# ------------------------------------------------------------------ cube
P["cube.method"] = dict(opts=r"\code{gaussian}: modified Shepard weights $e^{-r^2/2\sigma_k^2}$ out to \p{rlim\_arcsec}. \code{drizzle}: the overlap of the fiber core with each spaxel.", typical=r"\code{gaussian}.", meas=r"Point-source FWHM (seeing 1.2$''$) <<cube/method/gaussian/fwhm|f2>>$''$ (gaussian) and <<cube/method/drizzle/fwhm|f2>>$''$ (drizzle).")
P["cube.out_arcsec_per_pixel"] = dict(acts=r"The spaxel size.", up=r"Fewer spaxels, coarser sampling; the resolution is set by the kernel and the fiber pattern.", down=r"Finer sampling with more correlated neighbouring spaxels and a larger file.", typical=r"Between a third and half of the fiber pitch.", meas=r"Point-source FWHM <<cube/scale/0.25/fwhm|f2>>$''$ at 0.25$''$ and <<cube/scale/1.0/fwhm|f2>>$''$ at 1$''$.")
P["cube.gaussian_sigma_arcsec"] = dict(acts=r"The kernel width $\sigma_k$ of Eq.~\ref{eq:cube}.", up=r"Smoother images with lower noise per spaxel and a broader effective resolution.", down=r"Sharper images; below about a third of the pitch, spaxels between fibers depend on a single fiber and the image shows the fiber pattern.", typical=r"0.4--0.6 of the fiber pitch.", meas=r"Point-source FWHM (seeing 1.2$''$) <<cube/sigma/1.2_0.4/fwhm|f2>>, <<cube/sigma/1.2_0.7/fwhm|f2>>, <<cube/sigma/1.2_1.2/fwhm|f2>>$''$ at 0.4, 0.7, 1.2$''$; covariance factor <<cube/covar/0.5|f2>>--<<cube/covar/1.2|f2>>.")
P["cube.rlim_arcsec"] = dict(acts=r"The kernel cut-off radius.", down=r"Fewer fibers per spaxel, a sharper but noisier and more pattern-dependent image; below about the pitch some spaxels receive no fiber.", typical=r"About 3$\sigma_k$, at least the pitch.", meas=r"FWHM <<cube/rlim/1.0/fwhm|f2>>$''$ at 1.0$''$ and <<cube/rlim/3.0/fwhm|f2>>$''$ at 3.0$''$.")
P["cube.core_diameter_arcsec"] = dict(acts=r"The fiber core diameter on the sky; it sets $\alpha_i=1/(\pi r_{\rm core}^2)$, the conversion from fiber flux to flux per spaxel, and the drizzle footprint.", typical=r"The physical core projected on the sky (1.33$''$ for SMI-300).", signs=r"A wrong value scales every spaxel's flux by the ratio of the areas.")
P["cube.pixel_shape"] = dict(opts=r"\code{rectangle}: square spaxels. \code{hexagon}: spaxel centres on a hexagonal lattice (Gaussian kernel only); the linear WCS describes the even rows.")
P["cube.objects_only"] = dict(acts=r"Leaves sky fibers out of the grid; they sit far from the object field and would only enlarge it with empty spaxels.", typical=r"On.")
P["cube.x_min"] = dict(acts=r"Fixed grid limits in arcsec in the fiber-map frame (\p{x\_min}, \p{x\_max}, \p{y\_min}, \p{y\_max}); equal values mean automatic, fibers outside are dropped.", typical=r"Automatic; fixed limits make cubes of several exposures share a single grid.")
P["cube.x_max"] = dict(acts=r"See \p{x\_min}.")
P["cube.y_min"] = dict(acts=r"See \p{x\_min}.")
P["cube.y_max"] = dict(acts=r"See \p{x\_min}.")
P["cube.dar_correct"] = dict(acts=r"Registers the cube planes for differential atmospheric refraction (Filippenko 1982), shifting each plane along \p{parallactic\_angle}.", typical=r"On for blue ranges or high airmass; on the practice range the shift is <<derived/dar_filip_practice|f2>>$''$ at airmass <<cube/dar/airmass|f2>>, from 4000 to 7510\,\AA{} <<derived/dar_filip_blue|f2>>$''$.")
P["cube.parallactic_angle"] = dict(acts=r"Direction of the refraction offsets in degrees east of north, in the fiber-map frame.", typical=r"The parallactic angle at mid-exposure, converted to the fiber-map axes.")
P["cube.ref_wave"] = dict(acts=r"The wavelength whose plane is not shifted; 0 uses the median wavelength.")
P["cube.dar_temperature"] = dict(acts=r"Air temperature (\textdegree C) of the refraction model.", typical=r"The site value at the time of observation.")
P["cube.dar_pressure"] = dict(acts=r"Air pressure (mm Hg) of the refraction model; the refraction scales nearly in proportion.", typical=r"The site value (about 600 mm Hg at 1800 m).")
P["cube.dar_water_vapour"] = dict(acts=r"Water-vapour pressure (mm Hg); a small correction to the refraction.")
P["cube.covariance"] = dict(acts=r"Computes the covariance factor of a $3\times3$ aperture at the grid centre (\code{COVARMED}).", typical=r"On when binned spectra will be formed; their errors must be scaled by this factor.")
P["cube.celestial_wcs"] = dict(acts=r"Writes an RA/Dec tangent-plane WCS from the header's RA and Dec, rotated by \p{position\_angle}; otherwise linear offsets in arcsec.")
P["cube.position_angle"] = dict(acts=r"Rotation of the celestial WCS in degrees.")
P["cube.show_progress"] = dict(acts=r"Prints a progress bar during the reconstruction.")
P["cube.write_variance"] = dict(acts=r"Writes a \code{VAR} extension ($1/$IVAR) beside \code{IVAR}.", typical=r"On; many tools look for a variance cube by name.")
P["cube.write_error"] = dict(acts=r"Writes an \code{ERR} extension ($\sqrt{1/\mathrm{IVAR}}$).")

# ------------------------------------------------------------------ combine
P["combine.method"] = dict(opts=r"\code{manual}: offsets and scales from \p{offsets\_file}, or none. \code{auto}: white-light centroids and summed fluxes relative to the first exposure.", typical=r"\code{manual} with measured offsets; \code{auto} for a compact bright source in the field.")
P["combine.offsets_file"] = dict(acts=r"A single row \code{x\_offset y\_offset [flux\_scale]} per exposure, in arcsec and in frame order.")
P["combine.astrometry_file"] = dict(acts=r"Per-fiber positions replacing the fiber map's, shared or per exposure.")
P["combine.aperture_radius_pixels"] = dict(acts=r"Aperture of the automatic registration.")
