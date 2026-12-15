"""Detailed parameter entries, part B: flat field and illumination, wavelength
calibration, flexure."""

P = {}

# ------------------------------------------------------------------ flatnorm
P["flatnorm.target"] = dict(
    opts=r"\code{flat}: build the master flat from the flat frame and divide the science by it (steps 1--3 of Section~\ref{sec:flat}). \code{science}: legacy self-normalisation of the science, which removes the science's own spectral shape and keeps only the relative fiber throughput.",
    typical=r"\code{flat}. Without a flat frame the stage falls back to \code{science} and says so.")
P["flatnorm.flat_path"] = dict(
    acts=r"The raw flat extracted into \code{flat\_rss.fits} (with the science's trace, apertures, background and corrections). Blank uses \p{extract.trace\_flat}.",
    typical=r"A lamp flat taken with the science; a twilight or sky flat, when a single exists, has the sky's illumination and needs a smaller illumination correction.")
P["flatnorm.method"] = dict(
    opts=r"\code{chebyshev}, \code{legendre}, \code{polynomial}: least-squares fits of order \p{order}, identical in exact arithmetic. \code{cubicspline}: an interpolating spline through the flat's values at \p{order}$+2$ evenly spaced columns; it passes through those pixels, so their noise enters the fit.",
    typical=r"\code{chebyshev}.",
    meas=r"Large-scale residual <<flat/method/legendre/large|pct2>>\,\% for a Legendre fit of order 8 against <<flat/method/cubicspline/large|pct2>>\,\% for the cubic spline.")
P["flatnorm.order"] = dict(
    acts=r"Step 2: the order of each fiber's continuum fit $\hat F_i(x)$ in Eq.~\ref{eq:flatnorm}. The master flat keeps $F_i/\hat F_i$: whatever the fit does not follow stays in the master flat and is divided into the science.",
    up=r"Follows more of the lamp spectrum and the spectrograph response, so less of it is imprinted on the science; at high order the fit follows the noise and swings at the ends of the range, especially inside the excluded \p{edge\_cut} columns where it is extrapolated.",
    down=r"Leaves the lamp's spectral shape in the master flat; the science then carries the inverse of that shape, a smooth ripple common to all fibers.",
    typical=r"Enough to bring the large-scale residual close to the pixel-to-pixel noise without an edge swing; 6--10 for a lamp flat over a single CCD.",
    works=r"\p{edge\_cut}, \p{sigma}, \p{iters}.",
    meas=r"Large-scale residual <<flat/order/2/large|pct2>>\,\% at order 2, <<flat/order/8/large|pct2>>\,\% at 8, <<flat/order/16/large|pct2>>\,\% at 16; edge deviation <<flat/order/4/edge|pct>>\,\% at 4, <<flat/order/8/edge|pct>>\,\% at 8, <<flat/order/16/edge|pct>>\,\% at 16.")
P["flatnorm.sigma"] = dict(acts=r"Rejection limit of the continuum fit: points deviating from the median residual by more than \p{sigma} times $1.4826\,$MAD are excluded at the next iteration.", down=r"Rejects more points, including real structure of the lamp spectrum, which then stays in the master flat.", typical=r"3.")
P["flatnorm.iters"] = dict(acts=r"Maximum rounds of fit and rejection; the loop also stops when the kept set no longer changes.", typical=r"3--5.")
P["flatnorm.edge_cut"] = dict(
    acts=r"Columns excluded from the fit at each end; the fit is extrapolated over them.",
    up=r"Excludes more of the vignetted or low-signal ends; the extrapolation over them grows.",
    down=r"0 fits the whole range; low-signal ends then pull the fit.",
    typical=r"The width of the falling ends of the flat, a few tens to a hundred columns.",
    meas=r"Edge deviation at order 8: <<flat/edge/0/edge|pct>>\,\% with no cut, <<flat/edge/100/edge|pct>>\,\% with 100, <<flat/edge/200/edge|pct>>\,\% with 200.")
P["flatnorm.apply_throughput"] = dict(
    acts=r"Step 2: keeps the relative fiber throughput $\bar F_i/\bar F_{\rm ref}$ in the master flat (Eq.~\ref{eq:flatnorm}), so the flat field corrects fiber-to-fiber throughput as well as the pixel response.",
    down=r"Off gives a master flat of mean 1 per fiber, which corrects only the pixel response; the throughput differences then stay in the science and enter the sky subtraction.",
    typical=r"On.")
P["flatnorm.throughput_reference"] = dict(
    opts=r"\code{median}: the typical fiber keeps its counts. \code{mean}: the arithmetic mean. \code{max}: the brightest fiber is the reference, so every science count is multiplied by about the ratio of the largest to the typical throughput.",
    typical=r"\code{median}. The choice changes only the overall count scale, which the flux calibration absorbs when the standard is flat-fielded the same way.",
    meas=r"\code{FFSCALE} <<flat/ref/median/ffscale|f3>> (median), <<flat/ref/mean/ffscale|f3>> (mean), <<flat/ref/max/ffscale|f3>> (max).")
P["flatnorm.propagate_flat_var"] = dict(acts=r"Step 3: adds $F^2V_m/m^4$ to the science variance, the noise of the master flat.", typical=r"On; it matters for faint fibers of a flat with modest counts.")

# ------------------------------------------------------------------ illum
P["illum.source"] = dict(
    opts=r"\code{fibermap}: factors from the fiber-map column \p{csv\_column}. \code{flat}: each fiber's mean flux in an extracted flat divided by the largest, a pure throughput profile. \code{flat\_sky}: the relative flat level at the central column over the relative level of a sky exposure at its brightest line, $L_i/T_i$. \code{none}: no correction.",
    typical=r"\code{fibermap} with factors measured from sky emission lines for the instrument; \code{flat\_sky} when a sky exposure of the same setup exists.",
    works=r"The factors set the relative throughput of the sky fibers, from which the sky continuum is subtracted (Section~\ref{sec:skygray}).",
    signs=r"Continuum offsets of opposite sign on the two sides of the field after zoned sky subtraction; sky-line fluxes that differ between sky bundles after flat-fielding.")
P["illum.csv_column"] = dict(acts=r"The fiber-map column read with \code{fibermap}: per fiber the factor $t_i$ by which the extracted flat is divided (lamp-to-sky illumination ratio).", typical=r"\code{illum\_correction\_factor} for SMI.")
P["illum.flat_path"] = dict(acts=r"The extracted flat RSS used by \code{flat}, \code{flat\_sky} and the \code{smooth} model.", works=r"It should be extracted with the apertures and aperture-loss correction of the run; otherwise its levels carry another aperture loss, and the run prints a note.")
P["illum.sky_path"] = dict(acts=r"The extracted sky-emission RSS used by \code{flat\_sky}: its brightest sky line gives the sky illumination of each fiber.", typical=r"A twilight or blank-sky exposure of the same setup, extracted with the same trace.")
P["illum.model"] = dict(
    opts=r"\code{pointwise}: a single factor per fiber (Eq.~\ref{eq:illum}). \code{smooth}: a factorised surface $a_i\,g(x)\,V(s_i,x)$ fitted to the flat, divided pixel by pixel, with its residual scatter added to the variance.",
    typical=r"\code{pointwise} with measured factors; \code{smooth} when the illumination pattern changes with wavelength and the flat is noisy at the fiber level.")
P["illum.surface_order_fiber"] = dict(acts=r"Smooth model: Chebyshev order of the surface $V$ along the slit.", up=r"Follows finer structure of the illumination along the slit; at high order it starts to follow single fibers.", typical=r"2--4.")
P["illum.surface_order_wave"] = dict(acts=r"Smooth model: Chebyshev order of $V$ along the dispersion.", typical=r"2--4.")
P["illum.surface_sigma"] = dict(acts=r"Smooth model: rejection limit, in standard deviations of the log residual, of the surface fit (dead or deviant fibers).", typical=r"3.")
P["illum.min_throughput"] = dict(acts=r"Fibers whose median factor is below this fraction of the largest are masked instead of scaled up. 0 switches it off.", typical=r"0.1--0.3 when dead or broken fibers exist; dividing by a very small throughput multiplies their noise.")
P["illum.shrinkage"] = dict(acts=r"Smooth model: replaces $1/t$ by $t/(t^2+\sigma_t^2)$, equal to $1/t$ where the model is well determined and smaller where it is not.", typical=r"Off; on for flats with very faint fibers, accepting a small, recorded bias in their flux.")
P["illum.gray_from_sky"] = dict(
    acts=r"Divides every science frame by per-fiber gray factors measured on its own brightest sky lines (\code{gray\_from\_skylines}: line flux per fiber, normalised to median 1), in the \code{skysub} stage after the wavelength calibration and the flexure correction, before the sky is subtracted (Section~\ref{sec:skygraystage}).",
    works=r"Corrects a throughput of the sky fibers on the sky that differs from the flat's; the sky continuum and line model are measured on the sky fibers (Section~\ref{sec:skygray}).",
    typical=r"On when the sky bundles' sky-line flux differs from the object fibers' after the flat field (the log line of the factors shows it); off by default.",
    signs=r"\code{SKYGSKY} far from 1, or sky bundles with different factors in the log; a sky residual of opposite sign on the two sides of the field without it.")
P["illum.sky_nlines"] = dict(acts=r"Number of the brightest sky lines used by \p{gray\_from\_sky}; the factor is the median over them.", typical=r"5--10 isolated lines.")

# ------------------------------------------------------------------ wavecal
P["wavecal.linelist"] = dict(
    acts=r"The arc line list: wavelength and, optionally, relative intensity per row. The intensities weight the Hough vote and the RANSAC score of \code{rascal} and the zero-point vote of \code{spacing}.",
    typical=r"The list of the arc lamp used, in air wavelengths, with intensities; a list restricted to lines seen at this resolution avoids blends counted as two lines.",
    signs=r"Lines matched to blends, visible as a few residuals of a pixel or more about the fit.")
P["wavecal.arc_raw"] = dict(acts=r"The raw arc frame, extracted with the science's trace and apertures (boxcar, no background, no neighbour clipping, no cosmic-ray cleaning).", typical=r"The arc taken next to the science, so flexure between them is small.")
P["wavecal.identify_method"] = dict(
    opts=r"\code{rascal}: Hough seed plus polynomial RANSAC; needs no zero point and usually matches the most lines. \code{spacing}: a vote over trial dispersions for the zero point, lighter and less robust on sparse lists. Ignored when \p{identify\_lines} is set.",
    typical=r"\code{rascal}; when it finds no solution the stage falls back to \code{spacing} and prints a message.",
    meas=r"On the practice arc: <<wave2/ident/rascal/ref_lines|d>> lines with \code{rascal}, <<wave2/ident/spacing/ref_lines|d>> with \code{spacing}.")
P["wavecal.kind"] = dict(opts=r"\code{legendre}, \code{chebyshev}, \code{poly} (the same polynomial in different bases), \code{spline3} (a cubic spline with \p{order}$-1$ interior knots, which needs several lines per knot interval).", typical=r"\code{legendre} or \code{chebyshev}.")
P["wavecal.order"] = dict(
    acts=r"The order of the dispersion solution $\lambda(p)$ of the reference fiber (capped at a third of its matched lines) and of every per-fiber refit (not capped).",
    up=r"Follows more of the optical distortion; with $n$ lines, each added order removes a degree of freedom, and above the true complexity the fit follows centroid errors between lines.",
    down=r"Leaves systematic residuals that vary smoothly with wavelength.",
    typical=r"3--4 for a grating spectrograph over a single CCD with 10--20 lines. Judge the order by the rms scaled for the degrees of freedom, $\mathrm{rms}\sqrt{n/(n-k-1)}$, which stops falling at the adequate order.",
    meas=r"Scaled rms <<wave2/order/2/rms_dof|f3>>, <<wave2/order/3/rms_dof|f3>>, <<wave2/order/4/rms_dof|f3>>, <<wave2/order/5/rms_dof|f3>>\,\AA{} for orders 2--5; at order 6 RANSAC finds no consensus.")
P["wavecal.cdelt"] = dict(acts=r"The approximate dispersion in \AA{} per pixel; the centre of the dispersion search of both identification methods and the unit of several tolerances (match windows, rejection floors).", typical=r"From the grating equation or a previous solution, within about 10\,\%.", signs=r"Identification failures or solutions at a wrong dispersion that match many weak lines.")
P["wavecal.cdsearch"] = dict(acts=r"The half-range searched around \p{cdelt} (\AA/pixel).", up=r"Tolerates a worse \p{cdelt} but admits more wrong dispersions on a dense list.", typical=r"5--20\,\% of \p{cdelt}.")
P["wavecal.cddir"] = dict(opts=r"\code{0}: either sign of the dispersion. \code{+1}: wavelength increasing with pixel. \code{-1}: decreasing. Used by the spacing method; \code{rascal} searches positive dispersions.", typical=r"0, or the known sign to halve the search.")
P["wavecal.min_snr"] = dict(acts=r"Line detection threshold: height and prominence above $\tilde f+\text{\p{min\_snr}}\,s$; also the minimum amplitude, in units of each fiber's robust noise, for a line to count in reidentification.", down=r"Detects fainter lines, and more noise peaks and blends.", typical=r"5--10.")
P["wavecal.fwhm"] = dict(acts=r"The minimum separation in pixels of detected peaks (\code{find\_peaks} distance).", typical=r"About the arc-line FWHM in pixels.")
P["wavecal.ref_ap"] = dict(acts=r"The reference fiber (0-based row); $-1$ uses the middle fiber.", typical=r"A bright fiber near the slit centre, away from dead fibers.")
P["wavecal.identify_lines"] = dict(acts=r"A file of (pixel, wavelength) pairs on the reference fiber; when set, the reference solution is fitted to exactly these pairs and no automatic identification runs.", typical=r"Saved from an interactive Identify session; at least \p{order}$+2$ well-spread lines.")
P["wavecal.reidentify_mode"] = dict(opts=r"\code{refit}: a new solution for every fiber from its own line positions. \code{shift}: the seed solution shifted by the cross-correlation offset, which cannot follow a change of the dispersion along the slit.", typical=r"\code{refit}.", meas=r"With \code{shift}, every fiber but the reference takes the shifted solution (<<wave2/reid/shift traced/n_exact|d>> of 244).")
P["wavecal.reidentify_window"] = dict(acts=r"Half-width in pixels of the Gaussian fit that re-centres each line in a fiber.", up=r"Tolerates larger residual shifts; in a crowded spectrum it lets a neighbouring line pull the fit.", typical=r"About the line FWHM.")
P["wavecal.reidentify_max_shift"] = dict(acts=r"The largest cross-correlation shift searched between a fiber and its comparison fiber (pixels).", typical=r"A few times the largest shift between neighbouring fibers; larger values allow false correlation peaks.")
P["wavecal.reidentify_nlost"] = dict(acts=r"A fiber that loses more lines than this is flagged and takes the shifted solution. $-1$ uses a third of the reference lines (at least 3).", typical=r"$-1$.")
P["wavecal.reidentify_trace"] = dict(opts=r"On: walk outward from the reference, each fiber compared with the last fiber that solved cleanly, so a slow change along the slit is followed. Off: every fiber compared with the reference.", typical=r"On.", meas=r"Median rms <<wave2/reid/refit traced/rms_med|f3>>\,\AA{} (walk) and <<wave2/reid/refit direct/rms_med|f3>>\,\AA{} (direct).")
P["wavecal.flux_conserve"] = dict(acts=r"On: rebin by integrating each spectrum's cumulative counts between output pixel edges, which conserves the counts in every wavelength interval. Off: sample the counts per pixel at the output centres with \p{interp}.", typical=r"On.", meas=r"Flux of the OH line at 6923\,\AA{} relative to the rebin: <<wave/resample/linear/line_rel|f3>> (linear), <<wave/resample/sinc/line_rel|f3>> (sinc).")
P["wavecal.interp"] = dict(opts=r"\code{linear}, \code{poly3}, \code{poly5}, \code{spline3}, \code{sinc} (Lanczos-windowed, \p{nsinc} points). Higher-order kernels smooth the noise less and preserve line shapes better; they ring next to sharp features.", meas=r"Pixel scatter relative to the propagated error: <<wave/resample/linear/noise|f2>> (linear), <<wave/resample/spline3/noise|f2>> (spline3), <<wave/resample/sinc/noise|f2>> (sinc).")
P["wavecal.output_sampling"] = dict(opts=r"\code{linear}: uniform in \AA. \code{log}: uniform in $\log_{10}\lambda$ (constant velocity per pixel). \code{native}: no resampling; a wavelength map is attached.", typical=r"\code{linear}; \code{log} for velocity work and template fitting.")
P["wavecal.output_w1"] = dict(acts=r"Start wavelength of the output grid; 0 uses the largest blue edge of all fibers.")
P["wavecal.output_w2"] = dict(acts=r"End wavelength; 0 uses the smallest red edge of all fibers.")
P["wavecal.output_dw"] = dict(acts=r"Output step; 0 uses the median dispersion. A smaller step than the native step adds pixels and correlation without adding information.")
P["wavecal.output_nw"] = dict(acts=r"Number of output pixels; 0 derives it from the range and the step.")
P["wavecal.nsinc"] = dict(acts=r"Width of the sinc kernel in pixels (\p{interp} \code{sinc}).", typical=r"15--31.")
P["wavecal.save_wave_ext"] = dict(acts=r"Writes \code{<frame>\_wavemap.fits}: every fiber's solution evaluated at every detector pixel, the native wavelengths before resampling.", typical=r"On when the per-fiber dispersion is needed later (line-spread function studies, checks of the solutions).")
P["wavecal.save_arc"] = dict(acts=r"Writes the arc resampled with the science's solutions onto the science grid (\code{arc\_rss\_wcal.fits}).", typical=r"On; the arc cube built from it gives the line-spread function per spaxel (Section~\ref{sec:lsf}).")
P["wavecal.wmin"] = dict(acts=r"Lower end of the line list window (\AA); 0 uses the whole list.", typical=r"Slightly below the expected blue edge of the setting; it keeps the matcher on the right part of a wide list.")
P["wavecal.wmax"] = dict(acts=r"Upper end of the line list window (\AA); 0 uses the whole list.")

# ------------------------------------------------------------------ flexure
P["flexure.enable"] = dict(acts=r"Runs the stage.")
P["flexure.sky_lines"] = dict(acts=r"Catalogue wavelengths of the sky lines whose offsets are measured; the shift is their median. Empty uses nine bright optical lines.", typical=r"Bright, isolated lines inside the range, spread along it, so the median is robust and a wavelength-dependent shift shows in the per-line offsets.", meas=r"<<flex/lines/default list/n|d>> default lines fall in the practice range; the practice list has 6.")
P["flexure.search"] = dict(acts=r"Half-width in \AA{} of the window searched around each catalogue wavelength for the brightest pixel.", up=r"Finds larger shifts; a window that reaches a brighter neighbouring line measures that line.", down=r"A window smaller than the shift misses the line.", typical=r"2--3 times the expected shift, below half the distance to the next bright line.", meas=r"Shift <<flex/search/1/shift|f3>> (1\,\AA), <<flex/search/2/shift|f3>> (2), <<flex/search/4/shift|f3>> (4), <<flex/search/8/shift|f3>>\,\AA{} (8).")
P["flexure.max_shift"] = dict(acts=r"Offsets larger than this are rejected before the median.", typical=r"Somewhat less than \p{search}.")
P["flexure.use_sky_only"] = dict(acts=r"Measures on the median of the sky fibers; off uses all fibers, whose object lines can bias the centroids.", typical=r"On when sky fibers exist.")
