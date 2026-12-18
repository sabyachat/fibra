"""Detailed parameter entries, part A: paths, detector processing, cosmic rays,
tracing, extraction, apertures and cross-talk. Each entry is LaTeX (with the
build's placeholders); keys: acts, up, down, opts, typical, with, signs, meas."""

P = {}

# ------------------------------------------------------------------ paths
P["paths.input_dir"] = dict(
    acts=r"The folder scanned for raw frames (\code{*.fits}) when no explicit frame list is given; the manifest written by \code{fibra setup} records the type of every frame found there.",
    typical=r"A single folder per target and night. The practice set keeps the science and standard frames in separate folders and sets them in the two targets' bundles.",
    signs=r"A run that processes the wrong frames, or none, usually points at this folder or at a target bundle that redefines it.")
P["paths.output_dir"] = dict(
    acts=r"Every product of the run, the shared calibration products (\code{flat\_rss.fits}, \code{arc\_rss.fits}, \code{master\_flat.fits}), the caches and \code{\_store.json} are written here.",
    typical=r"A single folder per target. Two targets writing into a single folder share the cached flat and arc extractions, which is correct only when they share the trace and the apertures.",
    signs=r"Unexpected reuse of products (\code{--reuse}) from another configuration: the provenance keys protect against stale products, but a shared folder makes the index harder to read.")
P["paths.fibermap"] = dict(
    acts=r"The fiber map: per fiber its trace id, sky position (\code{sky\_x}, \code{sky\_y}, arcsec), core diameter, sky flag and optional columns (illumination factors, zone ids). Blank uses the instrument's default map.",
    typical=r"The map of the instrument and setup in use. It must describe exactly the extracted rows: a single map row per detected trace.",
    works=r"Read by the illumination correction (\p{illum.csv\_column}), sky zoning (sky flags, positions, \code{zone\_coord}), the standard-star fit and the cube.",
    signs=r"The extraction's warning that the map describes more fibers than were extracted; a cube whose image is scrambled.")
P["paths.manifest"] = dict(
    acts=r"The frame list written by \code{fibra setup} (frame types from the instrument's header rules). \code{fibra masters} reads frames by type from it.",
    typical=r"Written by \code{fibra setup}; edited by hand only to correct a mistyped frame.")
P["paths.arc"] = dict(
    acts=r"An arc that is already extracted (an RSS). When set, the wavelength calibration uses it instead of extracting \p{wavecal.arc\_raw}.",
    typical=r"Blank in most reductions, so the arc is extracted with the science's trace and apertures; set it only for an arc extracted elsewhere with the same fibers in the same order.",
    signs=r"Wavelength solutions that fail for many fibers can mean the RSS has another fiber order or count.")

# ------------------------------------------------------------------ detproc
P["detproc.overscan_region"] = dict(
    acts=r"Step 1 of Section~\ref{sec:detproc}: the region $[y_0,y_1,x_0,x_1]$ (raw-frame pixels, end exclusive) collapsed to a single bias level per row or column by the median, which is subtracted from the frame.",
    up=r"A wider strip lowers the noise of each level ($\propto 1/\sqrt{n}$ for $n$ overscan pixels per row) but can include columns affected by charge transfer from the image area.",
    typical=r"The detector's overscan columns minus a few next to the image area. Blank for frames that are already bias-subtracted, such as the PySALT-prepared SMI frames (prefix \code{mbxgp}).",
    works=r"\p{overscan\_axis} chooses rows or columns; \p{trim\_region} removes the strip afterwards.",
    signs=r"A residual bias appears as a positive floor in the troughs between fibers and in sky-free continuum of faint fibers; a level that is subtracted twice makes the troughs negative.")
P["detproc.overscan_axis"] = dict(
    opts=r"\code{1}: the overscan columns give a single level per row (serial overscan of a detector read along rows). \code{0}: overscan rows give a single level per column.",
    signs=r"The wrong axis subtracts a level that varies in the other direction: horizontal or vertical banding in the processed frame.")
P["detproc.trim_region"] = dict(
    acts=r"Step 2: cuts the frame to $[y_0,y_1,x_0,x_1]$ after the overscan subtraction. The bad-pixel map is cut the same way.",
    typical=r"The illuminated area; blank keeps the full frame.",
    works=r"Every later region refers to the trimmed frame: \p{extract.y\_low}/\p{y\_high}, \p{ref\_column}, background anchors, aperture tables.",
    signs=r"Trace windows and anchors that no longer fall on the traces after a change of the trim.")
P["detproc.bias_path"] = dict(
    acts=r"Step 3: the master bias $B$ is subtracted, $D\to D-B$, before the gain and before reorientation, so it is in ADU and in the raw orientation.",
    typical=r"A median of 10 or more bias frames (\code{fibra masters --type bias}), whose noise is then small against the read noise of a single frame.",
    works=r"The noise of the master bias is not added to the variance of Eq.~\ref{eq:var0}; with few bias frames it is a correlated error common to all frames.",
    signs=r"Fixed structure (columns, amplifier boundaries) that survives in every processed frame.")
P["detproc.dark_path"] = dict(
    acts=r"Step 3: the master dark $K$ is subtracted, scaled by $t_{\rm frame}/$\p{dark\_exptime} when that is set: $D\to D-(t_{\rm frame}/t_{\rm dark})K$.",
    typical=r"Needed for detectors with significant dark current over the science exposure time; many optical CCDs need none.",
    signs=r"Hot pixels and a smooth floor that scale with exposure time.")
P["detproc.dark_exptime"] = dict(
    acts=r"The exposure time of the master dark, $t_{\rm dark}$, used to scale it (step 3).",
    down=r"0 subtracts the dark unscaled, which is correct only when the dark and the frame have the same exposure time.",
    signs=r"A dark subtracted unscaled from a longer exposure leaves positive hot pixels; from a shorter dark, negative values.")
P["detproc.bpm_path"] = dict(
    acts=r"Step 5: nonzero pixels of the map are masked; non-finite pixels are masked as well. Masked pixels are set to 0 with infinite variance.",
    works=r"The boxcar flags every fiber pixel that summed a masked pixel; the optimal and joint methods leave masked pixels out of their fits; inverse-variance weighting downstream gives them no weight.",
    signs=r"Bad columns that show up as spikes at fixed pixels in all spectra of the affected fibers.")
P["detproc.apply_gain"] = dict(
    acts=r"Step 4: multiplies the frame by the instrument gain $g$ (e$^-$/ADU), so Eq.~\ref{eq:var0} is the Poisson variance in electrons and \code{BUNIT} is \code{electron}.",
    down=r"Off keeps ADU: the variance is then $D/g+(R/g)^2$, and the later noise models use the gain from \code{BUNIT} (fibra 0.2.4).",
    typical=r"On. Off only when the input frames are already in electrons and the instrument description gives $g=1$, or when a downstream tool expects ADU.",
    signs=r"A sky audit (Section~\ref{sec:skysub}) far from 1 at continuum columns on frames of a detector with $g\ne1$ can indicate a unit mismatch.")
P["detproc.orient"] = dict(
    acts=r"Step 6: reorients data, variance and mask into the canonical layout (dispersion along $x$, fibers along $y$).",
    opts=r"\code{none}, \code{transpose}, \code{flipx}, \code{flipy}, \code{rot90}, \code{rot180}, \code{rot270}, or several joined by \code{+}, applied left to right.",
    typical=r"\code{none} for SMI (dispersion along the columns). \code{transpose} for a detector with vertical dispersion; \code{flipx} when the wavelength must increase with $x$ for the identification.",
    signs=r"Traces found along the wrong axis, or a dispersion solution with negative slope.")

# ------------------------------------------------------------------ cosrem
P["cosrem.method"] = dict(
    opts=r"\code{lacosmic}: the single-frame Laplacian detector (Eqs.~\ref{eq:cr}--\ref{eq:crfine}). \code{temporal}: comparison of at least three aligned exposures with their pixel-wise median.",
    typical=r"\code{lacosmic} for a single exposure or exposures taken at different positions; \code{temporal} for three or more exposures at a single position, where it also catches hits too faint or too extended for the Laplacian.",
    works=r"\p{object\_frames} selects the stack for \code{temporal}; with fewer than three frames the run falls back to \code{lacosmic}.")
P["cosrem.sigclip"] = dict(
    acts=r"The first condition of Eq.~\ref{eq:cr}: the positive Laplacian $L$ of the background-subtracted frame must exceed \p{sigclip} times its noise $\sqrt{20}\,N$.",
    up=r"Fewer pixels are flagged: faint hits and the faint outer pixels of bright hits stay in the data.",
    down=r"More pixels are flagged, first the faint parts of real hits and then noise peaks and the peaks of compact real features (which \p{contrast} must then protect).",
    typical=r"4--6. The practice value 5 leaves a margin of several $\sigma$ above the noise peaks of a frame of about $10^7$ pixels.",
    works=r"\p{contrast} (the second condition), \p{grow} (how far each detection is extended), \p{fiber\_width} (through the background model and so $L$).",
    signs=r"Too high: single-pixel spikes in extracted spectra at random wavelengths. Too low: flags on arc lines, sky lines or emission-line cores, visible as holes or smoothed line peaks after the repair.",
    meas=r"Galaxy frame, before growth: <<cosrem/grid/3_3|d>> pixels at 3, <<cosrem/grid/5_3|d>> at 5, <<cosrem/grid/10_3|d>> at 10. Xe arc: <<cosrem/arc/3_3|d>>, <<cosrem/arc/5_3|d>>, <<cosrem/arc/10_3|d>>.")
P["cosrem.contrast"] = dict(
    acts=r"The second condition of Eq.~\ref{eq:cr}: $L/F>$\,\p{contrast}, with the fine-structure image $F$ of Eq.~\ref{eq:crfine}. A cosmic ray of a pixel or two is removed by the $3\times3$ median, so $F$ is small and the ratio large; a feature resolved over several pixels (a line, a trace edge, a compact source) survives the median and gives a ratio of order unity.",
    up=r"Protects more compact features; hits that sit on a bright feature, or extended hits, are missed.",
    down=r"Flags more compact real features. At 1 the test passes for nearly every candidate that meets \p{sigclip}.",
    typical=r"2--5; the default 3 keeps resolved lines of a few pixels FWHM.",
    works=r"\p{sigclip}. Before fibra 0.2.4 the fine structure was a $w\times w$ median of $L$, which sat at its floor for large \p{fiber\_width} and made this parameter inert.",
    signs=r"Flags on the cores of arc or emission lines (too low); clusters of unflagged hits on bright continuum (too high).",
    meas=r"In a 1000-row strip of the galaxy frame, at \p{sigclip}~5: <<extract2/contrast_fw12/1|d>>, <<extract2/contrast_fw12/3|d>> and <<extract2/contrast_fw12/8|d>> pixels for \p{contrast} 1, 3 and 8 (\p{fiber\_width}~12).")
P["cosrem.fiber_width"] = dict(
    acts=r"Step 1: the number of rows of the running median $B=\mathrm{median}_{w\times15}(D)$ that models the frame without the hits.",
    up=r"The median spans more of the cross-dispersion profile, so $B$ is smoother across the traces and $D-B$ keeps more of the trace profile, which enters $L$ at the trace cores and edges.",
    down=r"$B$ follows the profile of each fiber more closely; with very few rows a hit that covers several rows can pull the median up and weaken its own detection.",
    typical=r"About the fiber FWHM in rows (8 on the practice slit); the practice configuration uses 12.",
    works=r"\p{sigclip} through $L$ and $N$; in fibra 0.2.4 it no longer sets the fine-structure image.",
    meas=r"Galaxy frame, \p{sigclip}~5, \p{contrast}~3, before growth: <<cosrem/fw/3|d>> pixels at 3 rows, <<cosrem/fw/8|d>> at 8, <<cosrem/fw/12|d>> at 12 and <<cosrem/fw/20|d>> at 20.")
P["cosrem.grow"] = dict(
    acts=r"Step 6: the flags are dilated \p{grow} times with the 4-connected element; an isolated flag becomes a diamond of $2g^2+2g+1$ pixels.",
    up=r"Masks the faint halo and charge spill around hits, at the cost of replacing more good pixels by the smooth model $B$ and inflating their variance.",
    down=r"0 replaces only the detected pixels; the faint edges of hits stay in the data.",
    typical=r"1--2 for hits of a pixel or two. Larger values mostly increase the replaced area: at 5 an isolated flag covers 61 pixels.",
    works=r"The repaired pixels carry $10^3$ times their variance, so inverse-variance weights in the sky subtraction and the cube give them little weight; the boxcar sum still includes their repaired values.",
    signs=r"Too low: faint positive wings around repaired hits. Too high: smoothed, slightly biased flux over wide patches around each hit.",
    meas=r"<<cosrem/grow/0|d>> pixels at 0, <<cosrem/grow/2|d>> at 2, <<cosrem/grow/5|d>> at 5 (<<derived/cr_grow5_pct|f2>>\,\% of the frame).")
P["cosrem.sigma_high"] = dict(
    acts=r"Temporal method: a pixel is replaced when $D_k>\tilde D+$\,\p{sigma\_high}$\,\sigma$, with $\tilde D$ the median of the stack and $\sigma=1.4826\,$MAD across the stack.",
    up=r"Fewer replacements; faint hits remain.",
    down=r"More replacements, including real variations between exposures (seeing, transparency, a moving source).",
    typical=r"3--5. With three frames the MAD is a coarse estimate of $\sigma$, and a higher threshold is safer.",
    signs=r"Replaced pixels on the brightest object regions point to exposures that differ in seeing or alignment.")
P["cosrem.object_frames"] = dict(
    acts=r"The frames of the temporal stack. Empty uses all science frames of the run.",
    typical=r"Exposures of a single pointing with the same setup; at least three.",
    signs=r"A message that the run fell back to \code{lacosmic}: fewer than three frames were found.")

# ------------------------------------------------------------------ tracing
P["extract.trace_source"] = dict(
    opts=r"\code{flat}: trace the frame in \p{trace\_flat}; every product of the run (science, standard, flat, arc) uses that trace. \code{science}: trace the frame being reduced.",
    typical=r"\code{flat}. A flat gives bright, continuous traces along the whole dispersion; tracing the science works only for bright continuum objects.",
    works=r"With \code{science}, the flat and the arc of the run are extracted with the science's trace, which changes from frame to frame.",
    signs=r"Missed fibers in faint parts of a science frame, or traces that wander where the science has no continuum.")
P["extract.trace_flat"] = dict(
    acts=r"The continuum frame traced when \p{trace\_source} is \code{flat}; it is processed by \code{detproc} like the science before tracing.",
    typical=r"The flat taken with the science (the same frame as \p{flatnorm.flat\_path}), so flexure between flat and science is small.",
    signs=r"Apertures uniformly offset from the science's traces: flexure between the flat and the science; \p{y\_shift} or a flat closer in time corrects it.")
P["extract.nsum"] = dict(
    acts=r"Step 1 of Section~\ref{sec:trace}: the number of columns summed into each cross-dispersion profile, Eq.~\ref{eq:traceprof}, at the reference column and at every tracking column.",
    up=r"Raises the signal of each peak by about \p{nsum} and its noise by $\sqrt{\text{\p{nsum}}}$, so faint fibers are detected more reliably; it averages over the slope of the traces across the summed columns, which blurs the profile when traces are steep.",
    down=r"Less signal per peak, so noise peaks between fibers pass a given prominence more often.",
    typical=r"5--21 for a flat; more for faint frames.",
    works=r"\p{peak\_prominence} is in counts of the summed profile, so it scales with \p{nsum}.",
    meas=r"With prominence 3000: <<trace/count/1_3000_13|d>> peak at \p{nsum}~1, <<trace/count/5_3000_13|d>> at 5, <<trace/count/41_3000_13|d>> at 41.")
P["extract.peak_prominence"] = dict(
    acts=r"Step 2: the minimum prominence of a peak in the summed profile, in counts: the height of the peak above the higher of the two minima that separate it from higher peaks. 0 switches the selector off.",
    up=r"Rejects noise between fibers and fainter fibers; above the fainter fibers' prominence they are lost.",
    down=r"Accepts more noise peaks and splits single fibers whose profile has a dip.",
    typical=r"Between the prominence of noise peaks in the troughs and that of the faintest fiber; the counts of the practice flat at \p{nsum}~5 give a working range of a few hundred to a few thousand.",
    works=r"\p{nsum}, \p{peak\_distance}, \p{n\_fibers\_target}.",
    signs=r"The spacing report: gaps below 0.6 pitch (a fiber found twice or noise accepted), above 1.5 pitch (a fiber missed).",
    meas=r"At \p{nsum}~5: <<trace/count/5_0_13|d>> peaks with no limit, <<trace/count/5_30_13|d>> at 30, <<trace/count/5_300_13|d>> at 300, <<trace/count/5_10000_13|d>> at 10\,000 (244 fibers).")
P["extract.peak_distance"] = dict(
    acts=r"Step 2: the minimum separation of peaks in rows; of two closer peaks the lower is dropped. 0 switches it off.",
    up=r"Suppresses double detections of a single fiber; above the pitch it removes real fibers.",
    typical=r"About 0.7 of the pitch (13 on the 14.5-row practice slit).",
    signs=r"Pairs of traces closer than half the pitch in the spacing report.",
    meas=r"With no prominence limit at \p{nsum}~5: <<trace/count/5_0_0|d>> peaks without a distance limit, <<trace/count/5_0_13|d>> with 13.")
P["extract.y_low"] = dict(
    acts=r"Step 2: the lowest row searched for peaks (0 = the frame edge). Peaks outside $[$\p{y\_low}$,$\p{y\_high}$]$ are never considered.",
    typical=r"Just outside the first and last fibers, excluding fiber-free detector edges and their scattered light.",
    signs=r"Spurious traces at the frame edges.")
P["extract.y_high"] = dict(acts=r"The highest row searched (0 = the frame edge); see \p{y\_low}.")
P["extract.n_fibers_target"] = dict(
    acts=r"Step 3: when more peaks than this are found at the reference column, the brightest \p{n\_fibers\_target} are kept. 0 keeps every peak. It cannot add missed fibers.",
    typical=r"The number of fibers in the fiber map, set once detection alone finds about that number.",
    works=r"\p{peak\_prominence}, \p{peak\_distance}.",
    signs=r"A count that is right while the spacing report shows both a too-close and a too-wide gap: a single fiber missed and a single spurious peak, with every fiber between them carrying the wrong identity.")
P["extract.trace_order"] = dict(
    acts=r"Step 5: the order of the polynomial $y_i(x)$ fitted to each fiber's tracked centroids.",
    up=r"Follows more curvature of the traces; beyond the real curvature it follows centroid noise, and near the frame ends it can swing.",
    down=r"Order 1 or 2 cannot follow distorted traces; the apertures then drift off the traces at the frame ends.",
    typical=r"2--4 for most fiber spectrographs. A fiber is fitted only with more than \p{trace\_order}$+2$ tracked points.",
    works=r"\p{trace\_niterate} and the rejection limits; \p{trace\_step} sets how many points there are.",
    meas=r"Median rms of the centroids about the fit: <<trace/order/1/med|f3>> rows at order 1, <<trace/order/2/med|f3>> at 2, <<trace/order/3/med|f3>> at 3, <<trace/order/6/med|f3>> at 6.")
P["extract.trace_function"] = dict(
    opts=r"\code{polynomial}, \code{legendre}, \code{chebyshev}. The orthogonal families are fitted on a mapped domain and converted to a power series; at a given order all three describe the same curves, and the orthogonal ones are better conditioned at higher orders.",
    typical=r"Any of them at order $\le4$; \code{chebyshev} or \code{legendre} above.")
P["extract.trace_niterate"] = dict(
    acts=r"Step 5: rounds of rejection of centroids deviating by more than \p{trace\_low\_reject} or \p{trace\_high\_reject} times the residual standard deviation, before the final fit.",
    up=r"Removes centroids pulled by cosmic rays, bad columns or a neighbour's peak.",
    typical=r"0 on a clean flat; 2--3 when single centroids are disturbed.",
    signs=r"Individual traces that bend at a single column.")
P["extract.trace_low_reject"] = dict(acts=r"Lower limit of the trace rejection in units of the residual standard deviation (see \p{trace\_niterate}).", typical=r"2.5--3.")
P["extract.trace_high_reject"] = dict(acts=r"Upper limit of the trace rejection (see \p{trace\_niterate}).", typical=r"2.5--3.")
P["extract.trace_step"] = dict(
    acts=r"Step 4: the spacing in columns of the tracking columns; 0 uses 40 evenly spaced columns.",
    down=r"More tracking columns: more centroids per fiber and a better-determined trace, at proportionally more computing time.",
    up=r"Fewer columns; above about the frame width over (\p{trace\_order}$+3$), fibers may be left unfitted.",
    typical=r"0 (40 columns) for traces of moderate curvature.")
P["extract.match_radius"] = dict(
    acts=r"Step 4: the largest distance in rows between a fiber's last position and the peak it takes at the next tracking column.",
    up=r"Follows steeper or more curved traces; at more than half the pitch a fiber can take its neighbour's peak.",
    down=r"A fiber whose trace moves more than this between tracking columns is not updated there.",
    typical=r"Less than half the pitch; the default 8 suits pitches above about 16 rows, the practice slit (14.5 rows) works with it because the traces are nearly parallel to the rows.")
P["extract.ref_column"] = dict(
    acts=r"Step 3: the column where the fibers are defined (the frame centre when unset).",
    typical=r"A column where every fiber is bright, away from chip gaps and strong absorption of the lamp.",
    signs=r"Fibers missing at the reference column although present elsewhere.")
P["extract.y_shift"] = dict(
    acts=r"A rigid offset in rows added to every trace after the fit.",
    typical=r"0. A fraction of a row to a few rows to follow flexure between the trace flat and the science.",
    signs=r"The science's traces lie systematically off the aperture centres in the extraction window.")

# ------------------------------------------------------------------ extraction
P["extract.method"] = dict(
    opts=r"\code{boxcar}: the fractional-pixel sum of Eq.~\ref{eq:boxcar}; the only method with background subtraction, aperture tables, cross-talk and aperture-loss corrections. \code{optimal}: profile-weighted sum (Eq.~\ref{eq:optimal}) with a model variance. \code{joint}: all fibers of a column fitted together (Eq.~\ref{eq:joint}), separating overlapping profiles.",
    typical=r"\code{boxcar} with apertures from the contamination map. \code{optimal} when the noise outside the profile core is dominated by read noise or scattered light rather than by light that follows the profile. \code{joint} when the profiles overlap strongly and their shape is known (\p{profile}).",
    meas=r"On the galaxy frame: optimal with \p{profile} \code{flat} gives <<extract2/optimal flat/flux|f3>> of the boxcar flux at <<extract2/optimal flat/sn_emp|f3>> of its empirical signal-to-noise ratio, joint <<extract2/joint flat/flux|f3>> at <<extract2/joint flat/sn_emp|f3>>.")
P["extract.lower"] = dict(
    acts=r"The default lower bound $\ell$ of every aperture in rows from its centre (negative), used where the aperture table gives no value (Eq.~\ref{eq:boxcar}).",
    up=r"A bound closer to 0 (a narrower aperture) keeps less of the fiber's light and less of the neighbour's.",
    down=r"A wider aperture collects more of the fiber's wings and more of the neighbour's light; contamination rises steeply once the bound approaches half the pitch.",
    typical=r"From the contamination map (Section~\ref{sec:contam}), for example the width at which the contamination reaches 1--2\,\%. On the practice slit $\pm$<<aper/w_for_0.01/med|f1>> to $\pm$<<aper/w_for_0.02/med|f1>> rows; the practice configuration uses $\pm6.6$.",
    works=r"\p{upper}, \p{clip\_neighbours}, the aperture table, the aperture-loss correction (which corrects for what the aperture leaves out).",
    meas=r"Flux relative to $\pm6.6$: <<extract/width/4/flux|f3>> at $\pm4$, <<extract/width/8/flux|f3>> at $\pm8$; contamination <<aper/C/50/8|pct>>\,\% at $\pm4$, <<aper/at6.6/C|pct>>\,\% at $\pm6.6$, <<aper/C/50/24|pct>>\,\% at $\pm8$.")
P["extract.upper"] = dict(acts=r"The default upper bound $u$ of every aperture in rows from its centre (positive); see \p{lower}.", typical=r"Usually $-$\p{lower}; an asymmetric pair compensates a profile centre offset from the trace.")
P["extract.clip_neighbours"] = dict(
    acts=r"Limits each aperture bound, column by column, to the midpoint between the fiber's centre and its neighbour's (Section~\ref{sec:extract}).",
    up=r"On: apertures never overlap, so no pixel is counted for two fibers, even where traces converge or an aperture was widened by hand.",
    down=r"Off: apertures keep their width; overlapping apertures count the shared pixels in both fibers.",
    typical=r"On, unless apertures are deliberately wider than half the pitch for a test.",
    meas=r"No effect at the practice $\pm6.6$ (relative flux <<extract/clip/flux|f3>>): 6.6 is below half the 14.5-row pitch.")
P["extract.background"] = dict(
    opts=r"\code{none}: no subtraction. \code{fit}: a per-aperture, per-column polynomial through the rows in \p{b\_sample} (Eq.~\ref{eq:bgfit}). \code{surface}: a single scattered-light surface for the frame through anchors chosen in fiber gaps.",
    typical=r"\code{none} or \code{surface} on a densely packed slit, where the rows beside an aperture belong to the neighbours; \code{fit} on slits with clean gaps of several rows between fibers.",
    works=r"\p{flat\_background} applies the same treatment to the flat; the contamination map and the flat aperture-loss model fit the flat after the same subtraction.",
    signs=r"Fluxes far below expectation after a background fit.",
    meas=r"A fit through rows 9--12 leaves <<extract/bg/-12:-9,9:12/flux|f3>> of the science flux on the practice slit.")
P["extract.b_sample"] = dict(
    acts=r"The background rows of the \code{fit} mode as offsets from the rounded trace, in IRAF \code{apall} syntax (\code{-12:-8,8:12}).",
    typical=r"Rows in the gaps between fibers: beyond about $3\sigma$ of the profile and short of the neighbour's $3\sigma$. With a pitch $p$ and profile $\sigma$, the window $[3\sigma,\,p-3\sigma]$ must be non-empty; on the practice slit ($p\approx14.5$, $\sigma\approx3.5$) it is.",
    signs=r"Background estimates comparable to the fiber's own flux: the sample sits on the neighbours.")
P["extract.b_order"] = dict(
    acts=r"Order of the background polynomial across the sample rows of each column.",
    up=r"Follows a curved background between the two sides; with samples on both sides of the aperture, order 1 already follows a gradient.",
    down=r"0 subtracts the mean of the samples.",
    typical=r"0--1; higher orders extrapolate under the aperture from the edges of the sample.")
P["extract.b_function"] = dict(opts=r"\code{chebyshev}, \code{legendre}, \code{polynomial}; equivalent in exact arithmetic, the orthogonal families are better conditioned for asymmetric sample windows and higher orders.")
P["extract.b_niterate"] = dict(acts=r"Rounds of rejection of background samples deviating by more than \p{b\_low\_reject} or \p{b\_high\_reject} times the rms.", typical=r"0--3; rejection removes cosmic rays or a neighbour's wing from the sample.")
P["extract.b_low_reject"] = dict(acts=r"Lower limit of the background rejection (rms units).", typical=r"3.")
P["extract.b_high_reject"] = dict(acts=r"Upper limit of the background rejection (rms units); a lower value rejects positive contamination of the sample sooner.", typical=r"2--3.")
P["extract.bg2d_anchors"] = dict(
    acts=r"The anchor rows of the \code{surface} mode per sampled column, written by the background window. Without anchors the subtraction is skipped with a message.",
    typical=r"Anchors in the troughs between fibers at 5--10 columns across the dispersion, avoiding troughs filled by a bright neighbour's wings.")
P["extract.bg2d_nsum"] = dict(acts=r"Columns median-combined into each anchor profile of the surface.", typical=r"11; more columns lower the noise of each anchor value.")
P["extract.bg2d_slit_method"] = dict(opts=r"\code{spline3}: a cubic spline through the anchors, which follows structure between widely spaced anchors and can oscillate with noisy ones. \code{linear}: straight lines between anchors. \code{chebyshev}, \code{legendre}, \code{polynomial}: a fit of order \p{bg2d\_slit\_order}, steadier with noisy or sparse anchors.")
P["extract.bg2d_slit_order"] = dict(acts=r"Order of the polynomial curve along the slit (polynomial families only).", typical=r"2--5, at most the number of anchors minus 1.")
P["extract.bg2d_ncol"] = dict(acts=r"Background window only: the number of columns offered for anchors.", typical=r"5.")
P["extract.bg2d_snap"] = dict(acts=r"Background window only: a picked anchor moves to the nearest local minimum within this many rows.", typical=r"About half the pitch.")
P["extract.bg2d_nauto"] = dict(acts=r"Background window only: the number of anchors placed automatically per column.", typical=r"The number of clear gaps along the slit.")
P["extract.saturation"] = dict(
    acts=r"Pixels at or above this level get zero weight in the boxcar sum and flag the fiber pixel; the optimal method leaves them out. 0 switches it off.",
    typical=r"Slightly below the detector's full well or ADC limit in the units of the processed frame.",
    signs=r"Flat-topped profiles in bright arcs or flats.")
P["extract.fwhm"] = dict(
    acts=r"The FWHM in rows of the Gaussian profile of the optimal and joint methods when \p{profile} is \code{gaussian}; a single number for every fiber and column.",
    up=r"A profile wider than the true a single gives the wings more weight and includes more noise; the flux rises towards the boxcar value.",
    down=r"A narrower profile than the true profile returns too little flux: the profile model explains only part of the light.",
    typical=r"The measured profile FWHM (about 8.3 rows on the practice flat); \p{profile} \code{flat} measures it per fiber and column.",
    meas=r"Optimal flux relative to the boxcar: <<extract/method/optimal 3.0/flux|f3>> at the default 3, <<extract2/optimal 8.2/flux|f3>> at 8.2, <<extract2/optimal 12/flux|f3>> at 12.")
P["extract.profile"] = dict(
    opts=r"\code{gaussian}: a Gaussian of FWHM \p{fwhm} for every fiber. \code{flat}: each fiber's Gaussian core, its width $\sigma_i(x)$ and its centre offset from the trace, from the fits of the trace flat (the contamination-map fits, after the extraction's background subtraction). \code{flat+wings}: that core plus a Lorentzian wing, $(1-\eta)e^{-r^2/2\sigma^2}+\eta/(1+r^2/\gamma^2)$, with $\eta$ and $\gamma$ fitted on the isolated traces of \p{crosstalk.pinhole} and assigned to each fiber from the nearest of them.",
    typical=r"\code{flat} when the optimal or joint method is used; \code{flat+wings} when a frame with isolated traces exists.",
    works=r"Ignored by the boxcar. The flat fits are cached in \code{aploss\_flat\_fits.npz}; the wings use the same profile frame as the cross-talk correction.",
    meas=r"Median core $\sigma$ on the practice flat <<extract2/profile_sigma_med|f2>> rows; see \p{method} for the fluxes.")
P["extract.clean"] = dict(acts=r"Optimal method: pixels whose normalised residual from the profile model exceeds \p{usigma} or falls below $-$\p{lsigma} are dropped and the sum is repeated (up to three passes).", typical=r"On for frames with unflagged cosmic rays or bad pixels; off when \code{cosrem} has run.")
P["extract.lsigma"] = dict(acts=r"Lower rejection limit of \p{clean} (in units of the model noise).", typical=r"4.")
P["extract.usigma"] = dict(acts=r"Upper rejection limit of \p{clean}.", typical=r"4; lower values start to reject real profile deviations such as wings the model lacks.")
P["extract.neighbours"] = dict(
    acts=r"Joint method: the half-width of the band of the normal matrix, the number of neighbours on each side that a fiber's profile is coupled to.",
    up=r"Couples to more distant fibers; useful only when profiles reach beyond the next fiber (wide wings).",
    typical=r"1--2.")
P["extract.flat_background"] = dict(
    acts=r"Applies the science's background treatment (\p{background} with its \code{b\_*} or \code{bg2d\_*} settings) to the flat, so both are measured on a single baseline.",
    down=r"Off extracts the flat without background subtraction, as fibra did before 0.2.4; with a background-subtracted science the flat field then divides by fluxes that include the inter-fiber light.",
    typical=r"On.")
P["extract.aperture_file"] = dict(
    acts=r"The per-fiber aperture table (Section~\ref{sec:apertures}): centre offsets and bounds, constant or at up to 50 wavelength knots per fiber.",
    typical=r"Written by the contamination map or the extraction window; edited by hand for single fibers.",
    works=r"Its content enters the provenance key, so an edit re-runs the extraction and every later stage.")
P["extract.contam_fit"] = dict(
    opts=r"\code{ee}: background from the fiber-free rows, a Gaussian per trace on its core, all Gaussians of a block refitted together (Section~\ref{sec:contam}). \code{window}: a Gaussian plus a constant within $\pm$ half the pitch (SMI Paper~II).",
    works=r"Used by the contamination map and by the aperture-loss profile from the flat. With \code{ee} the Gaussian area is the fiber's 100\% EE; the window of \code{window} takes in neighbour light and leaves part of it to the constant, so its Gaussians hold less of the light.",
    typical=r"\code{ee}.")
P["extract.contam_accept"] = dict(
    acts=r"Acceptance of the \code{ee} fit: $|\log_{10}(\mathrm{data}/\mathrm{model})|$ below this value in every row within $\pm$ half the pitch of a trace, the model being the Gaussians plus the background; trace-cuts above it get flag 4.",
    signs=r"Flag 4 on a fiber whose image the Gaussian does not follow (a double or extended image); the log line of the fit gives the largest value.")
P["extract.contam_free_dist"] = dict(
    acts=r"Distance in rows from every trace centre beyond which a row holds no fiber light and enters the background of the \code{ee} fit; 0 means 0.8 times the pitch of the cut.",
    up=r"Fewer, purer fiber-free rows; at least three rows per segment are needed.",
    down=r"The outer tails of the Gaussians enter the background and raise it.")
P["extract.aploss_correct"] = dict(
    acts=r"Divides each boxcar flux by its enclosed fraction $f_i(x)$ (Eqs.~\ref{eq:aplossee}--\ref{eq:aplossflat}), for the science, the standard, the flat and the arc alike.",
    typical=r"On whenever the apertures differ between fibers or along the dispersion, so that every fiber is on the scale of its total light.",
    works=r"\p{aploss\_profile}, \p{aploss\_ee}; boxcar only.",
    meas=r"Flat model of the practice flat: median enclosed fraction <<aper/aploss_6.6/med|f3>> at $\pm6.6$ (10th--90th percentile <<aper/aploss_6.6/p10|f3>>--<<aper/aploss_6.6/p90|f3>>).")
P["extract.aploss_profile"] = dict(opts=r"A pinhole or isolated-trace frame (FITS), a saved profile model (\code{.npz}), the flat fits (\code{contamination\_fits.npz}), or \code{flat}. Blank uses \p{crosstalk.pinhole} (or its cached model) when set, otherwise \code{flat}.", works=r"The standard and the science must use the same source; \code{APLOSDEF} records it.")
P["extract.aploss_ee"] = dict(
    acts=r"Pinhole profile source: the enclosed-energy fraction of the measured profile that defines a fiber's total light (Eq.~\ref{eq:aplossee}).",
    up=r"A larger fraction includes more of the far wings in the total, so every enclosed fraction falls and every flux rises.",
    typical=r"0.95--0.99; the far wings are measured with the most noise.")
P["extract.aploss_wavelength"] = dict(opts=r"\code{always}: fractions per dispersion bin of the profile. \code{never}: a single fraction per fiber from the bin-averaged profile. \code{auto}: per wavelength for fibers whose aperture varies along the dispersion, a single value for the others.", typical=r"\code{auto}.")

# ------------------------------------------------------------------ crosstalk
P["crosstalk.enabled"] = dict(acts=r"Switches the cross-talk correction on or off; it also stays off while \p{pinhole} is blank.")
P["crosstalk.pinhole"] = dict(
    acts=r"The profile frame: a pinhole-mask exposure, or any frame in which some traces are isolated (for example a bright star on a few fibers whose neighbours on the slit are dark). It is processed by \code{detproc}; its isolated traces give the wing profiles of the cross-talk correction, of the \code{flat+wings} extraction profile and, when chosen, of the aperture-loss correction.",
    typical=r"A pinhole frame taken with the science setup; the model is cached as \code{crosstalk\_model.npz} and rebuilt when the frame or the detection settings change.",
    works=r"Its content and the \p{crosstalk} settings are part of the extraction's provenance key.")
P["crosstalk.n_traces"] = dict(
    acts=r"The number of isolated traces used, the brightest that pass the isolation test. Each defines a slit zone whose profile applies to the fibers nearest to it.",
    up=r"More zones follow the change of the profile along the slit more closely.",
    typical=r"All isolated traces available (7 on the SMI pinhole masks).",
    signs=r"A message that fewer isolated traces were found than requested.")
P["crosstalk.halfwidth"] = dict(
    acts=r"The half-extent in rows of the recorded profile; the profile beyond it is taken as zero.",
    up=r"Records more of the far wing, but the frame level subtracted from the profile is then estimated farther out.",
    typical=r"Two or three pitches, so the profile covers the neighbours that the correction reaches.")
P["crosstalk.nxbins"] = dict(acts=r"Dispersion bins in which the profiles are recorded; they are interpolated between bin centres.", up=r"Follows a profile that changes with wavelength, with fewer columns per bin.", typical=r"4--8.")
P["crosstalk.max_dist"] = dict(acts=r"The reach $D$ of the correction: neighbours whose traces are farther than this are not included. 0 sets it from \p{wing\_floor}.", typical=r"0, or two to three pitches.")
P["crosstalk.wing_floor"] = dict(acts=r"With \p{max\_dist}~0, the reach is where the strongest measured wing falls below this fraction of the peak.", up=r"A higher floor shortens the reach.", typical=r"$10^{-3}$.")
P["crosstalk.mode"] = dict(opts=r"\code{solve}: the banded system $(\mathbb 1+C_{\rm off})\mathbf F_{\rm true}=\mathbf F_{\rm meas}$ per column, exact for the model. \code{subtract}: $F_i-\sum_jc_{ij}F_j$, the first-order approximation, which over-subtracts by the second-order terms when $c_{ij}$ are large.", typical=r"\code{solve}.")
P["crosstalk.isolation"] = dict(
    acts=r"A trace counts as isolated when no part of the profile between half this distance and this distance from it exceeds \p{isolation\_ratio} of its peak. 0 uses \p{halfwidth}.",
    up=r"A stricter test, which a frame with few dark fibers around the lit ones may not pass.",
    typical=r"\p{halfwidth}, so the recorded profile is free of other traces.")
P["crosstalk.isolation_ratio"] = dict(acts=r"The brightness limit for the neighbours of an isolated trace, relative to its peak.", down=r"A lower limit keeps the recorded wings freer of neighbour light.", typical=r"0.01--0.05.")
