"""Content of the fibra Practice Manual (fibra 0.2.10).

Each chapter is a dict: id, num, title, stage, prose (HTML fragment), explorer
(id and caption), look (list), params (parameter keys), exercises. Exercise
checks name the answer they are graded against; ``{{key|fmt}}`` in any text
is replaced by data/answers.json (fmt: f0..f4, pct1, pct2, d, s), and a
missing value stops the build. The HTML page and the PDF are both built from
this file (build_html.py, build_pdf.py).

Markup: <p>, <code>, <em>, <strong>, <sub>, <sup>, &amp; entities; nothing else,
so the PDF converter can follow.
"""

VERSION = "0.2.10"
TITLE = "fibra Practice Manual"
SUBTITLE = "Reducing SMI-300 data of the galaxy MaNGA 12510-9102, stage by stage"

FACTS = [("Instrument", "SMI-300 · RSS · SALT"), ("Night", "2026-04-25 · PG0900 at 15.87°"),
         ("Range", "6580–7510 Å (right CCD)"), ("Fibers", "244 · 210 object, 34 sky")]

COPY_STEPS = [
    "Copy <code>practice.yaml</code> to <code>try.yaml</code>.",
    "Open <code>try.yaml</code>. Its active target is <code>science</code>, so the values at the top of the "
    "file are the ones a science run uses; the <code>targets:</code> block at the end keeps a saved copy of "
    "them, which the run refreshes (its log lists any copied value it replaced).",
]


def tryout(edits, outdir, model=True):
    """Steps for an exercise that changes settings in a copy of the configuration."""
    steps = list(COPY_STEPS)
    for block, key, value in edits:
        steps.append(f"In the <code>{block}:</code> block, change <code>{key}</code> to <code>{value}</code>.")
    steps.append(f"In the <code>paths:</code> block, change <code>output_dir</code> to <code>{outdir}</code>, "
                 f"so the run does not overwrite <code>out/science</code>." + ("" if not model else
                 f" A run in a new folder builds the "
                 f"profile model of the flat again for the trace-flexure stage (about {{{{model_min|f0}}}} minutes); "
                 f"copying <code>out/science/joint_glprofile_light.npz</code> and its <code>.key</code> file into the "
                 f"new folder first saves that time."))
    return steps


CHAPTERS = [
    # ------------------------------------------------------------------ start
    dict(id="start", num=None, title="Before you start", stage=None,
         prose=(
             "<p>This manual teaches the fibra reduction of fiber-fed IFU data with a real data set. Each "
             "chapter covers a single stage: what it does, an explorer that shows the effect of its main "
             "parameters on the practice data, the parameters themselves, and an exercise to run in fibra "
             "with the numbers you should get.</p>"
             "<p>The practice data are an SMI-300 observation with the Robert Stobie Spectrograph on SALT, "
             "taken on 2026-04-25 with the PG0900 grating at 15.87°. They contain only the right of the three "
             "CCDs (6580–7510 Å), which keeps the download to {{practice_mb|f0}} MB, and still hold the "
             "galaxy's Hα, [N II] and [S II] lines, bright OH sky lines and the telluric B band.</p>"
             "<p>The first run of each target builds the profile model of its flat for the trace-flexure "
             "stage. On the {{ncpu|d}}-core machine used to prepare this manual the model took "
             "{{model_min|f0}} minutes and the rest of the science reduction {{rerun_min|f0}} minutes; fibra keeps "
             "the model in the output folder, so later runs skip it, and a second run reuses every product whose "
             "inputs and parameters are unchanged.</p>"
             "<p>Two companion documents complete this course. The Beginner's Guide shows every window of "
             "the program and explains every control. The User Manual describes what each stage computes, "
             "with its equations and the effect of every parameter. This manual is the practice course; the "
             "guide is where to look up a window, the User Manual where to look up an algorithm or a "
             "parameter.</p>"),
         explorer=None, look=[], params=[],
         exercises=[dict(
             id="e0", title="Run the whole reduction once",
             goal="Reduce the standard star, then the galaxy, with the settings as delivered.",
             steps=["Install fibra (version 0.2.10 or later) with its window support: "
                    "<code>pip install \"fibra-ifu[gui]\"</code>. The package imports as <code>fibra</code>.",
                    "Unpack the practice archive and open a terminal in the <code>fibra_practice</code> folder. "
                    "All paths in <code>practice.yaml</code> are relative to this folder.",
                    "Run the standard star first; the science run reads its 1-D spectrum.",
                    "Run the galaxy."],
             cmds=["fibra run practice.yaml --target standard", "fibra run practice.yaml --target science"],
             checks=[dict(label="The standard run prints the wavelength-solution rms of the Ar arc "
                                "(<code>RMS median … A</code>). What value does it report?",
                          kind="number", answer="rms_ar", tol=0.005, unit="Å"),
                     dict(label="The science run reports the same for the Xe arc. What value?",
                          kind="number", answer="rms_xe", tol=0.02, unit="Å")],
             see=["<code>out/science</code> ends with <code>mbxgpP202604250156_cube.fits</code>, the data cube.",
                  "Each stage writes its own product (<code>_proc</code>, <code>_cr</code>, <code>_tflex</code>, "
                  "<code>_rss</code>, <code>_ff</code>, <code>_wcal</code>, <code>_flex</code>, <code>_ss</code>, "
                  "<code>_fluxcal</code>, <code>_tell</code>, <code>_cube</code>); a second run reuses the "
                  "products whose inputs and parameters are unchanged."])]),

    # ------------------------------------------------------------------ frames
    dict(id="frames", num="01", title="Raw frames", stage="detproc",
         prose=(
             "<p>A fiber-fed IFU arranges its fibers in a line, the pseudo-slit, at the entrance of the "
             "spectrograph. On the detector each fiber becomes a horizontal trace: the dispersion runs along "
             "the columns (wavelength increases to the right) and the 244 fibers are stacked along the "
             "rows.</p>"
             "<p>Four kinds of frame enter a reduction. The flat (a quartz lamp) lights every fiber smoothly "
             "and defines where the traces are. The arc (xenon or argon) gives emission lines of known "
             "wavelength. The science frame holds the galaxy and the night sky. The standard star sets the "
             "flux scale.</p>"
             "<p>Detector processing (<code>detproc</code>) subtracts overscan, bias and dark where they exist, "
             "applies the gain, masks the chip gaps of a mosaic detector and starts the variance of every pixel "
             "from the photon and read noise. The practice frames were already bias-subtracted and "
             "gain-corrected at SALT (the <code>mbxgp</code> prefix), and they hold the right CCD only, so "
             "detproc finds no chip gap here (<code>chip_gaps: auto</code> looks for zero-filled columns of a "
             "mosaicked frame) and only starts the variance.</p>"),
         explorer=dict(id="frames", caption=(
             "Pick a frame and move the stretch. The zoom shows rows 1880–2130 and columns 560–1060 (about "
             "{{zoom_w0|f0}}–{{zoom_w1|f0}} Å), around the galaxy's Hα.")),
         look=["The flat shows every trace with smooth brightness along the dispersion; gaps between groups "
               "of traces are gaps in the pseudo-slit.",
               "The arc shows vertical lines: each line crosses all fibers at a single wavelength.",
               "In the science frame the vertical lines are night-sky OH emission; the galaxy shows as brighter "
               "traces with a short emission feature (Hα) near the zoom centre.",
               "Small sharp dots are cosmic-ray hits (next chapter)."],
         params=["detproc.overscan_region", "detproc.bias_path", "detproc.dark_path", "detproc.apply_gain",
                 "detproc.bpm_path", "detproc.chip_gaps"],
         exercises=[dict(
             id="e1", title="Identify the frames",
             goal="Read what fibra decides each file is.",
             steps=["Open the program window on the practice configuration. The Project tab lists the frames "
                    "of the active target with the type fibra assigned from the headers (<code>IMAGETYP</code>, "
                    "<code>OBJECT</code>, <code>LAMPID</code>).",
                    "Switch the target to <code>standard</code> and compare."],
             cmds=["fibra gui practice.yaml"],
             checks=[dict(label="What lamp does the science arc use (header <code>LAMPID</code>)?",
                          kind="choice", answer="arc_lamp", options="Ar,Xe,ThAr,QTH"),
                     dict(label="Exposure time of the galaxy frame, in seconds?", kind="number",
                          answer="sci_exptime", tol=1.0, unit="s")],
             see=["The flat and arc of each target are calibration frames; only the galaxy (or the standard "
                  "star) is reduced as a target."])]),

    # ------------------------------------------------------------------ cosmic rays
    dict(id="cosmic", num="02", title="Cosmic rays", stage="cosrem",
         prose=(
             "<p>Cosmic rays leave sharp hits of a few pixels. fibra's single-frame method "
             "(<code>cosrem.method: lacosmic</code>) looks for pixels much sharper than the fiber profile: it "
             "builds a background model that follows the traces along the dispersion, takes the Laplacian of "
             "what is left, and flags pixels whose Laplacian exceeds <code>sigclip</code> times the noise and "
             "stands out by <code>contrast</code> from the local fine structure. Each hit is then grown by "
             "<code>grow</code> pixels, and its pixels are replaced by the background model and given a large "
             "variance.</p>"
             "<p>With several exposures of the same field, <code>cosrem.method: temporal</code> compares the "
             "frames pixel by pixel instead.</p>"),
         explorer=dict(id="cosmic", caption=(
             "The cutout is rows 1960–2120, columns 950–1250 of the galaxy frame (about {{cr_w0|f0}}–"
             "{{cr_w1|f0}} Å). Red pixels are flagged with the chosen settings, computed by fibra for every "
             "combination on the grid; at the delivered settings they are the same {{cr_pipe|d}} pixels the "
             "pipeline flags there.")),
         look=["On this frame the hits stand far above the noise: from sigclip 3 to 8 the cutout keeps the same "
               "{{cr_groups|d}} flagged groups at contrast 3.",
               "<code>contrast</code> decides which compact features count: with grow 0, contrast 1.5 flags "
               "{{cr_c15|d}} pixels, 3 flags {{cr_c3|d}} and 5 flags {{cr_c5|d}}. Features broader than a pixel "
               "or two survive the 3×3 median of the fine-structure image and are protected.",
               "<code>grow</code> decides how many pixels are replaced: {{cr_c3|d}} pixels with grow 0 become "
               "{{cr_g2|d}} with grow 2 and {{cr_g5|d}} with the delivered grow 5."],
         params=["cosrem.method", "cosrem.sigclip", "cosrem.contrast", "cosrem.fiber_width", "cosrem.grow"],
         exercises=[dict(
             id="e2", title="Change the detection threshold",
             goal="See how <code>sigclip</code> changes the number of flagged pixels on the whole frame.",
             steps=tryout([("cosrem", "sigclip", "3.0")], "out/try_cr3", model=False) + [
                 "Run detector processing and cosmic-ray removal only.",
                 "The count of flagged pixels is in the history of the <code>SCI</code> header of "
                 "<code>out/try_cr3/mbxgpP202604250156_cr.fits</code> (<code>n_cr=</code>). The window "
                 "<code>fibra tune practice.yaml --stage cosrem</code> shows the same count live.",
                 "Repeat with 8.0 (output folder <code>out/try_cr8</code>)."],
             cmds=["fibra run try.yaml --target science --stage detproc,cosrem"],
             checks=[dict(label="Flagged pixels with sigclip 3?", kind="number", answer="ncr_3", tol="1%", unit="px"),
                     dict(label="Flagged pixels with the delivered sigclip 5?", kind="number", answer="ncr_5",
                          tol="1%", unit="px"),
                     dict(label="Flagged pixels with sigclip 8?", kind="number", answer="ncr_8", tol="1%", unit="px")],
             see=["The counts include the grown margins, several tens of pixels per hit with "
                  "<code>grow: 5</code>; most of the change between thresholds comes from faint hits near the "
                  "noise."])]),

    # ------------------------------------------------------------------ tracing
    dict(id="trace", num="03", title="Finding the fiber traces", stage="extract",
         prose=(
             "<p>Extraction starts by finding the traces on the flat. fibra sums <code>nsum</code> columns at "
             "the reference column (the centre of the frame unless <code>ref_column</code> is set) into a "
             "cross-dispersion profile and looks for peaks in it, between the rows <code>y_low</code> and "
             "<code>y_high</code>, with two selectors: <code>peak_prominence</code>, how far a peak stands "
             "above the surrounding valleys, in counts of the summed profile; and <code>peak_distance</code>, "
             "the smallest allowed separation between two fibers, in pixels. <code>n_fibers_target</code> "
             "keeps the brightest N peaks when more are found.</p>"
             "<p>The peaks found at the reference column are then followed along the dispersion and a "
             "polynomial of order <code>trace_order</code> is fitted to each trace.</p>"
             "<p>fibra checks the spacing of the peaks it found: a gap more than 1.5 times the median pitch "
             "marks a missing fiber or a real gap in the slit; a gap under 0.6 times the pitch marks a fiber "
             "detected twice.</p>"),
         explorer=dict(id="trace", caption=(
             "The profile is the practice flat at column {{ref_col|d}}, summed over nsum columns. Peaks are "
             "found in your browser with the same rules as fibra, between rows {{y_low|d}} and {{y_high|d}}.")),
         look=["At the delivered values (nsum 5, prominence 300, distance 13) fibra finds all 244 fibers.",
               "With prominence near zero, noise between the fibers and the wings of bright fibers add peaks; "
               "the spacing check reports gaps under 0.6× the pitch.",
               "A distance above the pitch ({{pitch|f1}} px) merges neighbouring fibers.",
               "The six wide gaps that remain at the delivered values are real gaps in the SMI-300 pseudo-slit, "
               "after fibers {{gaps|s}}."],
         params=["extract.nsum", "extract.ref_column", "extract.peak_prominence", "extract.peak_distance",
                 "extract.n_fibers_target", "extract.y_low", "extract.y_high", "extract.trace_order"],
         exercises=[dict(
             id="e3", title="Detect the fibers by hand",
             goal="Find the prominence range that gives exactly 244 fibers without pinning the count.",
             steps=["Open the extraction window.",
                    "Set <code>n_fibers_target</code> to 0 so the count is not pinned.",
                    "Set <code>peak_prominence</code> to 30 and read the number of peaks; then 3000.",
                    "Confirm the same numbers in the explorer above (nsum 5, distance 13)."],
             cmds=["fibra tune practice.yaml --stage extract"],
             checks=[dict(label="Peaks found with prominence 30?", kind="number", answer="peaks_30", tol=0, unit=""),
                     dict(label="Peaks found with prominence 3000?", kind="number", answer="peaks_3000", tol=0, unit=""),
                     dict(label="Peaks found with prominence 300 (the delivered value)?", kind="number",
                          answer="peaks_300", tol=0, unit="")],
             see=["Prominence scales with <code>nsum</code>: summing 41 columns raises the profile about eight "
                  "times, so the same threshold then needs to be about eight times larger."])]),

    # ------------------------------------------------------------------ trace flexure
    dict(id="traceflex", num="04", title="Trace flexure", stage="traceflex",
         prose=(
             "<p>The science frame is taken hours after its flat, and the traces can move on the detector in "
             "between (flexure). An extraction with the flat's traces then puts its apertures slightly off "
             "the fibers, and a part of each fiber's light goes to its neighbours. The stage "
             "<code>traceflex</code>, between the cosmic rays and the extraction, measures that offset on "
             "every on-sky frame and decides whether to correct it.</p>"
             "<p>The night-sky lines are in every fiber. At a sky-line column, with the continuum along the "
             "dispersion removed, the cut across the slit shows the traces as they sit in this frame. fibra "
             "fits a rigid offset of all traces against the profile model of the flat (next chapter) at each of the "
             "<code>nlines</code> brightest lines and takes the median. A straight line through these offsets "
             "along the dispersion measures a rotation of the traces; it counts as significant above three times "
             "its error, with at least five lines, and is then corrected together with the offset.</p>"
             "<p>The consequence of the offset comes from the flat model alone: a trace of the flat profile, "
             "moved by the offset, is extracted with the unmoved apertures by the configured method, and fibra "
             "reports how much the light found in the neighbours and the fiber's own flux change. "
             "<code>traceflex.apply</code> decides: <code>ask</code> prompts at the terminal (without a "
             "terminal it decides as <code>auto</code>), <code>auto</code> corrects when the change exceeds "
             "<code>threshold</code>, <code>yes</code> and <code>no</code> always or never correct. The "
             "practice configuration sets <code>auto</code>, so the exercises give the same result for everybody. "
             "The correction moves the science traces; the image is not resampled.</p>"
             "<p>At the same sky lines fibra also measures each fiber's profile width against the flat "
             "(defocus). The width is not modelled: fibers whose width change has an effect above "
             "<code>width_tolerance</code> on their flux or on the cross-talk, by more than twice the width's "
             "measurement error, are listed, and a row <code>fiber, exclude</code> in the aperture table masks such "
             "a fiber.</p>"),
         explorer=dict(id="traceflex", caption=(
             "Top: the trace offset measured at each of the {{tf_n_sci|d}} sky lines of the galaxy frame, their "
             "median and its error, and the straight line through them (the rotation). Bottom: the change an offset causes, computed from the flat model for the "
             "three extraction methods (the larger of the changes in a neighbour's light and in the fiber's own "
             "flux, or either of them); the vertical line is the measured offset.")),
         look=["The {{tf_n_sci|d}} sky lines of the galaxy frame put its traces {{tf_off_sci|f3}} ± "
               "{{tf_err_sci|f3}} rows from those of its flat, about an eighth of the {{pitch|f1}}-row pitch. "
               "With the delivered boxcar extraction this offset would change a fiber's own flux by "
               "{{tf_boxcar_own_pct|f1}}% and the light found in each nearest neighbour by "
               "{{tf_boxcar_nb_pct|f1}}% of the fiber's flux, well above the {{tf_thr_pct|f1}}% threshold, so fibra "
               "corrected it.",
               "The straight line through the galaxy frame's lines gives a rotation of {{tf_rot_sci|f2}} ± "
               "{{tf_roterr_sci|f2}} rows per 1000 columns, {{tf_rotsig_sci|f1}} times its error and so "
               "{{tf_rotdec_sci|s}}: the traces moved by the median offset alone.",
               "The standard star sits {{tf_off_std|f2}} ± {{tf_err_std|f2}} rows from its own flat, measured on "
               "only {{tf_n_std|d}} lines of its short exposure; the expected change, {{tf_xt_std_pct|f2}}%, stays "
               "below the threshold and the traces were left in place.",
               "At the galaxy's offset the nearest neighbours' light changes by about the same amount for the "
               "three methods ({{tf_boxcar_nb_pct|f1}}%, {{tf_optimal_nb_pct|f1}}% and {{tf_joint_nb_pct|f1}}% for "
               "boxcar, optimal and joint), while a fiber's own flux drops by {{tf_boxcar_own_pct|f1}}%, "
               "{{tf_optimal_own_pct|f1}}% and {{tf_joint_own_pct|f1}}%: the profile-weighted methods put their weight "
               "at the flat's position, and the light has moved away from it.",
               "The widths were measured on the {{tf_nwid|d}} fibers whose sky lines are bright enough; their median "
               "is {{tf_wid_med|f3}} times the flat's. Fibers {{tf_flagged|s}} change by more than the tolerable "
               "{{tf_wtol_pct|f1}}%, by more than twice their measurement error."],
         params=["traceflex.enable", "traceflex.apply", "traceflex.threshold", "traceflex.nlines",
                 "traceflex.width_tolerance", "traceflex.ncuts"],
         exercises=[dict(
             id="e4", title="Read the trace offset",
             goal="Find the offset fibra measured, what it expects from it, and its decision.",
             steps=["Open <code>out/science/mbxgpP202604250156_tflex.fits</code> and read the header cards "
                    "<code>TRREGOFF</code> (offset, rows), <code>TRREGXT</code> (expected change of the light "
                    "in a neighbour or of the fiber's own flux), <code>TRREGAPP</code> (corrected or not) and "
                    "<code>TRREGHOW</code> (who decided).",
                    "The per-fiber widths are in <code>out/science/mbxgpP202604250156_tracereg.csv</code>."],
             cmds=["python -c \"from astropy.io import fits; h = fits.getheader('out/science/"
                   "mbxgpP202604250156_tflex.fits'); print(h['TRREGOFF'], h['TRREGXT'], h['TRREGAPP'], "
                   "h['TRREGHOW'])\""],
             checks=[dict(label="Trace offset of the galaxy frame (rows)?", kind="number", answer="tf_off_sci",
                          tol=0.02, unit="rows"),
                     dict(label="Expected change (<code>TRREGXT</code>), in per cent of a fiber's flux?",
                          kind="number", answer="tf_xt_sci_pct", tol="10%", unit="%"),
                     dict(label="How many fibers does the width check flag (<code>TRWIDNFL</code>)?",
                          kind="number", answer="tf_nflag", tol=0, unit="")],
             see=["<code>TRREGXT</code> is the larger of the two changes: the fiber's own flux and the light in a "
                  "neighbour.",
                  "In a copy of the configuration with <code>traceflex.apply: no</code> and its own output folder, "
                  "the extraction uses the flat's traces unchanged; compare the extracted spectra of a bright "
                  "fiber in the two runs."])]),

    # ------------------------------------------------------------------ profile model
    dict(id="profile", num="05", title="The profile of a trace", stage="extract",
         prose=(
             "<p>Across the slit, the light of a fiber is not a simple Gaussian. The fiber face is a uniformly "
             "lit disc, imaged onto the detector and blurred by the optics: its cut is flat-topped. Around "
             "this core lies a Lorentzian wing, and the whole slit shares a broad scattered-light halo. "
             "SMI Paper II measured the wing as f<sub>l</sub> (wing peak / core peak) and γ (its half "
             "width).</p>"
             "<p>fibra fits this profile on the flat with a model of the whole slit at a few cuts along the "
             "dispersion: every trace's core and wing with the trace's own amplitude, the halo, and a single "
             "constant. In a packed comb the wings of all traces add up to a near-constant pedestal; the slit "
             "ends, the gaps between slit blocks and the fibers next to dead fibers are where that pedestal "
             "changes, and they separate the wing from the background.</p>"
             "<p>The core can be a Gaussian or flat-topped: a disc of radius r<sub>d</sub> convolved with a "
             "Gaussian of width σ (<code>extract.joint_core</code>). A Gaussian core fitted to a flat-topped "
             "profile leaves the shoulders to the wing and drives f<sub>l</sub> toward zero; "
             "<code>auto</code> fits both at the middle cut and keeps the better.</p>"
             "<p>The joint extraction (<code>extract.method: joint</code>) solves all fibers of a column "
             "together with these profiles, so each fiber's light goes back to it instead of being cut "
             "between apertures. The trace-flexure stage uses the same model to measure offsets.</p>"),
         explorer=dict(id="profile", caption=(
             "The practice flat across nine fibers near the middle of the slit at column {{pf_col|d}} (the window "
             "includes a gap between slit blocks), with the whole-slit model of fibra for the flat-topped core "
             "and for a Gaussian core, and the residual of each in per cent of the peak.")),
         look=["At column {{pf_col|d}} the Gaussian core leaves a residual of {{pf_rms_gauss_pct|f2}}% of the "
               "peak over the whole slit and the flat-topped core {{pf_rms_disc_pct|f2}}%, so <code>auto</code> "
               "picks the disc.",
               "The disc radius there is {{pf_rd|f2}} rows and the blur σ {{pf_sig|f2}} rows; with a pitch of "
               "{{pitch|f1}} rows the cores nearly touch. The blur grows along the dispersion, from σ "
               "{{pf_sig0|f1}} rows at column {{pf_x0|d}} to {{pf_sig2|f1}} rows at column {{pf_x2|d}}.",
               "At columns {{pf_x0|d}} and {{pf_x2|d}} the wing comes out at f<sub>l</sub> {{pf_fl0|f3}}, γ "
               "{{pf_gam0|f1}} rows and f<sub>l</sub> {{pf_fl2|f3}}, γ {{pf_gam2|f1}} rows. At the middle cut the fit "
               "moves that light into the broad halo instead (f<sub>l</sub> {{pf_fl1|f3}}, γ {{pf_gam1|f0}} rows): in "
               "a packed comb a wide wing and the halo both add a near-constant pedestal, and the residual hardly "
               "tells them apart. The light outside the core is constrained better than its split between wing "
               "and halo."],
         params=["extract.method", "extract.joint_core", "extract.joint_wings", "extract.joint_ncuts",
                 "extract.joint_halo", "extract.joint_background"],
         exercises=[dict(
             id="e5", title="Look at the profile model",
             goal="Read the core fibra chose and the wing it fitted.",
             steps=["The trace-flexure stage of the science run wrote the model and its quality plot to "
                    "<code>out/science/joint_glprofile_light.npz</code> and "
                    "<code>out/science/joint_glprofile_light_qa.png</code>; open the plot.",
                    "The first science run printed the core choice (<code>core auto at x=…</code>) and a line "
                    "per cut (<code>cut x=…: whole slit -- disc r_d …</code>). The model file keeps the same "
                    "numbers: the command below prints the chosen core, the residual rms of the Gaussian and the "
                    "flat-topped core at the middle cut (fractions of the peak), and the median disc radius of each "
                    "cut."],
             cmds=["python -c \"import numpy as np; z = np.load('out/science/joint_glprofile_light.npz'); "
                   "print(z['core'], z['cut_core_auto'], np.median(z['cut_slit_rd'], axis=1))\""],
             checks=[dict(label="Residual rms of the flat-topped core at the middle cut, in per cent of the peak?",
                          kind="number", answer="pf_rms_disc_pct", tol=0.02, unit="%"),
                     dict(label="Disc radius r<sub>d</sub> at the middle cut (rows)?", kind="number", answer="pf_rd",
                          tol=0.02, unit="rows")],
             see=["<code>extract.method: joint</code> extracts with this model; for the joint extraction "
                  "fibra builds it from <code>extract.joint_ncuts</code> cuts (9 by default)."])]),

    # ------------------------------------------------------------------ apertures
    dict(id="aper", num="06", title="Apertures and contamination", stage="extract",
         prose=(
             "<p>A boxcar extraction adds up, column by column, the pixels between the aperture bounds "
             "<code>lower</code> and <code>upper</code> around each trace. A wide aperture keeps more of the "
             "fiber's own light; on a dense pseudo-slit it also takes in light from the neighbouring fibers. "
             "This light from the neighbours is the contamination.</p>"
             "<p>fibra measures both on the flat: every trace is fitted with a Gaussian plus a constant in "
             "15 cuts along the dispersion. For an aperture, the contamination is the neighbours' Gaussian "
             "light inside it divided by all Gaussian light inside it, and the enclosed light is the share of "
             "the fiber's own light inside it. The neighbours' extended wings are not in the model, so the "
             "contamination is a lower bound.</p>"
             "<p>Apertures can differ from fiber to fiber and along the wavelength; they live in a table "
             "(<code>extract.aperture_file</code>). The <em>Contamination map…</em> button of the extraction "
             "window and the command <code>fibra contam</code> set them by sections of the slit and the "
             "wavelength range, either from a chosen half-width or from a chosen contamination. A row "
             "<code>fiber, exclude</code> in the same table masks a fiber.</p>"),
         explorer=dict(id="aper", caption=(
             "Choose whether you set the half-width or the contamination. The map shows the other quantity "
             "for every fiber and cut of the practice flat; the cross-section below it shows the apertures "
             "on the detector.")),
         look=["At the delivered half-width (6.6 px) the median contamination is {{ap_contam_pct|f1}}%.",
               "Fibers beside a gap have neighbours on a single side: their contamination is lower, and in the "
               "half-width view they can take wider apertures.",
               "Enclosed light rises slowly beyond about 2σ of the fitted Gaussian (σ ≈ {{ap_sigma|f1}} px), "
               "while contamination keeps rising."],
         params=["extract.lower", "extract.upper", "extract.clip_neighbours", "extract.aperture_file",
                 "extract.aploss_correct", "extract.aploss_profile"],
         exercises=[dict(
             id="e6", title="Contamination by sections",
             goal="Measure the contamination of the delivered aperture and the half-width for 5%.",
             steps=["Run the contamination map with the delivered half-width.",
                    "Read the median contamination of section S1 (slit centre), wavelength section 1.",
                    "Run it again asking for 5% contamination and read the half-width S1 gets.",
                    "Open the same map in the extraction window (<em>Contamination map…</em>) and compare."],
             cmds=["fibra contam practice.yaml --width 6.6", "fibra contam practice.yaml --contamination 5"],
             checks=[dict(label="Median contamination of S1 · λ1 at 6.6 px?", kind="number", answer="e6_contam",
                          tol=0.15, unit="%"),
                     dict(label="Half-width S1 · λ1 gets for 5% contamination?", kind="number",
                          answer="e6_width", tol=0.06, unit="px")],
             see=["<code>--apply</code> writes the widths as a table and points <code>extract.aperture_file</code> "
                  "at it; the next extraction then uses them."])]),

    # ------------------------------------------------------------------ flat
    dict(id="flat", num="07", title="Flat field", stage="flatnorm",
         prose=(
             "<p>The extracted flat carries three things: the lamp spectrum, the fiber-to-fiber throughput, and "
             "pixel-scale structure (detector response, fringing). Flat fielding removes the last two from the "
             "science.</p>"
             "<p>fibra fits a smooth continuum to each fiber of the flat (<code>flatnorm.method</code>, "
             "<code>flatnorm.order</code>), rejecting outliers beyond <code>sigma</code> robust deviations over "
             "<code>iters</code> passes and ignoring <code>edge_cut</code> pixels at each end; masked pixels "
             "(chip gaps, bad columns) stay out of the fit. The flat divided by its fit is the response: about "
             "1 with the pixel structure on top. The fiber throughput is then put back as a single number per "
             "fiber (<code>apply_throughput</code>), and the illumination correction (<code>illum</code>) "
             "accounts for the lamp lighting the slit differently from the sky.</p>"),
         explorer=dict(id="flat", caption=(
             "A fiber of the extracted flat with the continuum fit, and the response (flat / fit) below. The "
             "fit runs in your browser with fibra's rules.")),
         look=["Too low an order leaves the lamp shape in the response: broad bumps that the science would "
               "inherit.",
               "Too high an order starts to follow pixel-scale structure and the response flattens where it "
               "should not.",
               "Fibers 122 and 123 sit at the edges of a gap and fiber 244 at the end of the slit: their flats "
               "are fainter, so their responses are noisier."],
         params=["flatnorm.method", "flatnorm.order", "flatnorm.sigma", "flatnorm.iters", "flatnorm.edge_cut",
                 "flatnorm.apply_throughput", "illum.source"],
         exercises=[dict(
             id="e7", title="Tune the flat in its window",
             goal="Compare continuum orders in the flat-normalisation window.",
             steps=["Open the flat-normalisation window.",
                    "Step through a few fibers and change the order between 3, 8 and 15.",
                    "Keep the order where the response has no broad bumps and the fit does not follow "
                    "single-pixel structure; accept to write it to <code>practice.yaml</code>."],
             cmds=["fibra tune practice.yaml --stage flatnorm"], checks=[],
             see=["The delivered order (8) is a compromise for this crop; the full three-CCD frames use the same "
                  "order over three times the range."])]),

    # ------------------------------------------------------------------ wavelength
    dict(id="wave", num="08", title="Wavelength calibration", stage="wavecal",
         prose=(
             "<p>The arc is extracted with the same traces as the science. On a reference fiber "
             "(<code>wavecal.ref_ap</code>) fibra finds the emission lines and matches them to the line list, "
             "either automatically (<code>identify_method: rascal</code>, a Hough transform plus RANSAC) or "
             "from lines you mark in the identify window. A polynomial of order <code>wavecal.order</code> maps "
             "pixel to wavelength, with three passes of 3σ rejection. The solution is then carried to every "
             "other fiber (reidentify), and all spectra are resampled onto a common wavelength grid; a pixel "
             "mask (chip gaps, bad columns) moves with each fiber's own solution.</p>"
             "<p>Fewer lines than the order can follow make the fit chase noise; more order than the optics need "
             "only lowers the rms on the lines it was fitted to.</p>"),
         explorer=dict(id="wave", caption=(
             "The Xe arc on fiber {{wv_ref|d}} with the {{wv_nlines|d}} lines fibra identified. Click a line "
             "to leave it out of the fit. The fit runs in your browser with fibra's rules.")),
         look=["Order 1 leaves a curved residual pattern: the dispersion is not constant.",
               "Orders 3–5 bring the rms near 0.2 Å, about a tenth of the line width (about 2 Å).",
               "Leaving out the lines at either end lets a high order swing freely there."],
         params=["wavecal.linelist", "wavecal.identify_method", "wavecal.kind", "wavecal.order", "wavecal.cdelt",
                 "wavecal.ref_ap", "wavecal.wmin", "wavecal.wmax", "wavecal.reidentify_mode"],
         exercises=[dict(
             id="e8", title="The order of the wavelength solution",
             goal="Measure how the rms over all 244 fibers changes with the order.",
             steps=tryout([("wavecal", "order", "1")], "out/try_wc1") + [
                 "Run up to the wavelength calibration and read <code>RMS median</code> in the output.",
                 "Repeat with orders 2 and 5 (new output folders)."],
             cmds=["fibra run try.yaml --target science --stage detproc,cosrem,traceflex,extract,flatfield,wavecal"],
             checks=[dict(label="Median rms with order 1?", kind="number", answer="e8_rms1", tol=0.01, unit="Å"),
                     dict(label="Median rms with order 2?", kind="number", answer="e8_rms2", tol=0.01, unit="Å"),
                     dict(label="Median rms with order 5?", kind="number", answer="e8_rms5", tol=0.01, unit="Å")],
             see=["The rms on the fitted lines keeps falling with order; check the residuals at the ends of the "
                  "range in the wavelength window (<code>fibra tune practice.yaml --stage wavecal</code>) before "
                  "raising it."])]),

    # ------------------------------------------------------------------ wavelength flexure
    dict(id="flexure", num="09", title="Wavelength flexure", stage="flexure",
         prose=(
             "<p>Between the arc and the science exposure the spectrograph can also bend along the dispersion, "
             "shifting the spectra by a fraction of a pixel in wavelength. fibra measures the shift of known "
             "night-sky lines (<code>flexure.sky_lines</code>) in the science frame and moves the wavelength "
             "scale to match. (The offset across the slit is the trace flexure of chapter 04.)</p>"
             "<p>On the practice frame fibra measured a shift of {{flx_shift|f2}} Å from {{flx_n|d}} OH lines "
             "(header keys <code>FLEXSHFT</code>, <code>FLEXNLIN</code> of the <code>_flex</code> product). "
             "The default list holds lines from 5577 Å to the near-infrared; the practice configuration lists "
             "the six OH lines that fall on this CCD.</p>"),
         explorer=None,
         look=["A shift much larger than the line width means a wrong line list or a wrong arc, not flexure; "
               "<code>max_shift</code> rejects such matches."],
         params=["flexure.enable", "flexure.sky_lines", "flexure.max_shift", "flexure.search",
                 "flexure.use_sky_only"],
         exercises=[dict(
             id="e9", title="Read the wavelength shift",
             goal="Find the shift fibra applied.",
             steps=["Open <code>out/science/mbxgpP202604250156_flex.fits</code> with any FITS viewer, or in Python, "
                    "and read <code>FLEXSHFT</code> in the primary header."],
             cmds=["python -c \"from astropy.io import fits; print(fits.getheader('out/science/"
                   "mbxgpP202604250156_flex.fits')['FLEXSHFT'])\""],
             checks=[dict(label="Wavelength shift?", kind="number", answer="flx_shift", tol=0.02, unit="Å")],
             see=[])]),

    # ------------------------------------------------------------------ sky
    dict(id="sky", num="10", title="Sky subtraction", stage="skysub",
         prose=(
             "<p>SMI-300 has 34 sky fibers in two bundles beside the galaxy field. On SALT the sky seen by a "
             "fiber depends on where the fiber sits in the field (the telescope is not telecentric), so a "
             "single sky spectrum for all fibers leaves residuals.</p>"
             "<p>fibra groups the fibers into zones along that field coordinate (<code>skysub.num_zones</code>) "
             "and builds the sky of each zone from its own sky fibers: a continuum per fiber, and for each "
             "sky-line column a polynomial of order <code>skyline_order</code> across the fibers of the zone. "
             "Masked pixels stay out of every fit.</p>"
             "<p>After the subtraction fibra audits each zone: the residual of the sky fibers divided by their "
             "photon noise. A value near 1 means the sky is gone down to the noise. Because the sky fibers also "
             "built the model, values well below 1 mean the model is following their noise.</p>"
             "<p>The audit says nothing about the object fibers, which did not take part in the fit. The "
             "explorer therefore also reports two measures on them: the residual at the sky-line wavelengths "
             "relative to each fiber's own continuum, and the continuum level of the object fibers far from "
             "the galaxy (the outer 30%), which sky subtraction should bring to zero, for each half of the "
             "field.</p>"),
         explorer=dict(id="sky", caption=(
             "Residuals of all 244 fibers between 6850 and 6990 Å, in units of each pixel's photon noise "
             "(computed by fibra for each setting). The galaxy's Hα sits at 6914 Å beside the OH line at "
             "6912.6 Å.")),
         look=["With a single zone the sky fibers keep residuals of {{sky_1_cont|f1}} times their photon noise in "
               "the continuum; with 8 zones {{sky_8_cont|f1}} times in the continuum and {{sky_8_line|f1}} "
               "times at the lines.",
               "On the object fibers the picture differs. With zones, the far object fibers of the two halves of "
               "the field move apart: {{sky_8_offl|f1}}σ for x &lt; 0 and {{sky_8_offr|f1}}σ for x &gt; 0 with "
               "the delivered 8 zones, against {{sky_1_offl|f1}}σ and {{sky_1_offr|f1}}σ with a single zone. "
               "The cause is the flat field of the sky fibers: a zone's sky continuum comes from a single "
               "bundle, and the two bundles differ after the flat field (the User Manual traces this in its "
               "sky-subtraction chapter).",
               "A higher <code>skyline_order</code> raises the object fibers' sky-line residuals (with 8 zones: "
               "{{sky_8_o0_obj|f1}}σ at order 0, {{sky_8_o1_obj|f1}}σ at order 1, {{sky_8_o2_obj|f0}}σ at order 2): "
               "a zone's few sky fibers sit in a few slit rows, and the spatial polynomial fitted on them is "
               "extrapolated to the object fibers. With a single zone the sky-fiber audit falls with the order "
               "({{sky_1_o0_line|f2}}, {{sky_1_o1_line|f2}}, {{sky_1_o2_line|f2}}); with 8 zones it does not "
               "({{sky_8_o0_line|f2}}, {{sky_8_o1_line|f2}}, {{sky_8_o2_line|f2}}). On this frame order 0 serves the "
               "object fibers better than the delivered order 1; <code>skyline_use_all: true</code> fits the "
               "polynomial on all fibers instead.",
               "Judge a sky model on object fibers away from the galaxy as well as on the audit."],
         params=["skysub.zoning", "skysub.num_zones", "skysub.continuum_order", "skysub.skyline_order",
                 "skysub.min_sky_per_zone", "skysub.mask"],
         exercises=[dict(
             id="e10", title="A single sky or eight",
             goal="Compare the zone audit for 1 and 8 zones.",
             steps=tryout([("skysub", "num_zones", "1")], "out/try_sky1") + [
                 "Run up to the sky subtraction and average the continuum residual and sky-line residual values "
                 "of the audit lines.",
                 "Repeat with 8 zones (output folder <code>out/try_sky8</code>)."],
             cmds=["fibra run try.yaml --target science --stage detproc,cosrem,traceflex,extract,flatfield,"
                   "wavecal,flexure,skysub"],
             checks=[dict(label="Sky-line residual with 1 zone (× photon noise)?", kind="number",
                          answer="sky_1_line", tol=0.05, unit="×"),
                     dict(label="Sky-line residual with 8 zones, averaged over zones?", kind="number",
                          answer="sky_8_line", tol=0.05, unit="×")],
             see=["The sky-subtraction window (<code>fibra tune practice.yaml --stage skysub</code>) shows the "
                  "zones on the field and the residual of each."])]),

    # ------------------------------------------------------------------ flux
    dict(id="sens", num="11", title="Standard star and flux calibration", stage="fluxcal",
         prose=(
             "<p>The standard star G138-31 covers several fibers. <code>stdcor</code> fits a Moffat profile to "
             "the star across the fibers in wavelength bins, follows the star's centre as atmospheric "
             "refraction moves it with wavelength, and sums the star fibers into a 1-D spectrum.</p>"
             "<p><code>fluxcal</code> divides the catalogue flux of the star by that spectrum, corrected for "
             "exposure time, telescope area and extinction at the star's airmass. The points of this ratio, in "
             "log, are the sensitivity; fibra fits them with a smooth function (<code>fluxcal.function</code>, "
             "<code>order</code>) and rejects points beyond <code>low_reject</code> / <code>high_reject</code> "
             "times the rms. Points in masked wavelengths (chip gaps) are left out. The science spectra are "
             "multiplied by the fitted curve.</p>"
             "<p>Points inside telluric bands lie low and should be rejected; the telluric correction handles "
             "those bands separately.</p>"),
         explorer=dict(id="sens", caption=(
             "Sensitivity points of G138-31 on this CCD and the fit. Set the order and rejection; the fit runs "
             "in your browser with fibra's rules.")),
         look=["Order 2 cannot follow the curvature of the throughput; the residuals show a wave.",
               "The B band (6860–6960 Å) and the water band beyond 7160 Å drop out as rejected points.",
               "A high order starts to wiggle between the points; the ripple ends up in every calibrated "
               "spectrum."],
         params=["stdcor.alpha_multiple", "stdcor.moffat_beta", "fluxcal.catalog", "fluxcal.extinction",
                 "fluxcal.function", "fluxcal.order", "fluxcal.low_reject", "fluxcal.high_reject",
                 "fluxcal.catalog_scale"],
         exercises=[dict(
             id="e11", title="The sensitivity function window",
             goal="Fit the sensitivity by hand.",
             steps=["Open the sensitivity window with the standard's 1-D spectrum.",
                    "Change the order between 2, 6 and 12 and watch the residual panel.",
                    "Click points inside the telluric bands to exclude them, and accept."],
             cmds=["fibra tune practice.yaml --stage fluxcal --std out/standard/mbxgpP202604250165_std1d.fits"],
             checks=[dict(label="In the explorer, how many points does order 6 reject (2.5σ, 5 passes)?",
                          kind="number", answer="sens_rej6", tol=0, unit="")],
             see=["The standard on this CCD covers 6580–7510 Å; a fit over the full three-CCD range needs a "
                  "higher order (the full-frame configuration uses 17)."])]),

    # ------------------------------------------------------------------ telluric
    dict(id="tell", num="12", title="Telluric correction", stage="telluric",
         prose=(
             "<p>Oxygen and water vapour absorb narrow bands of the starlight. The standard star shows them on "
             "a smooth spectrum, so fibra fits the star's continuum outside the bands (Chebyshev, order "
             "<code>telluric.fit_order</code>) and takes the observed / continuum inside the bands as the "
             "transmission. The science is divided by it.</p>"
             "<p>The standard and the galaxy are rarely observed at the same airmass. The optical depth of a "
             "band grows with airmass, more slowly than linearly for saturated lines, so fibra scales the "
             "transmission to the science airmass band by band: T<sub>sci</sub> = "
             "T<sub>std</sub><sup>(X<sub>sci</sub>/X<sub>std</sub>)<sup>β</sup></sup>, with β of "
             "{{beta_o2|f2}} for the O₂ bands and {{beta_h2o|f2}} for the water bands "
             "(<code>airmass_scaling</code>). <code>fit_water</code> also fits a scale of the water exponent on "
             "the science itself, since water vapour changes independently of airmass.</p>"
             "<p>The standard's spectrum also carries small residuals of the sky lines removed from it. With "
             "<code>sky_bridge</code> on, fibra replaces the transmission across each sky-line range (recorded "
             "by the sky subtraction in the <code>SKYLINES</code> header card) with a smooth curve through its "
             "sides.</p>"),
         explorer=dict(id="tell", caption=(
             "The standard's spectrum with the continuum fitted outside the bands, and the transmission inside "
             "them, as measured at the standard's airmass and scaled to the galaxy's.")),
         look=["With <code>sky_bridge</code> on, the transmission measured on the standard has a median of "
               "{{tl_b_med|f2}} in the O₂ B band (6860–6960 Å) and {{tl_w_med|f2}} in the water band between 7160 "
               "and 7340 Å, with narrow deeper lines in both.",
               "The standard was observed at airmass {{x_std|f3}} and the galaxy at {{x_sci|f3}}: the exponents "
               "are {{ex_o2|f3}} for O₂ and {{ex_h2o|f3}} for water, so the bands applied to the galaxy are slightly "
               "shallower, with medians of {{tl_b_med_sci|f2}} and {{tl_w_med_sci|f2}}.",
               "Turn <code>sky_bridge</code> off: sky-line residuals in the standard's spectrum then dive to the "
               "floor (0.02) and would be painted into every science spectrum as false absorption.",
               "A continuum order too low or too high sets the depth of the bands wrong; the transmission "
               "outside the bands stays at 1 either way."],
         params=["telluric.source", "telluric.fit_order", "telluric.floor", "telluric.bands",
                 "telluric.sky_bridge", "telluric.airmass_scaling", "telluric.beta_o2", "telluric.beta_h2o",
                 "telluric.fit_water"],
         exercises=[dict(
             id="e12", title="Read the airmass scaling",
             goal="Find the exponents fibra applied to the transmission.",
             steps=["Open <code>out/science/mbxgpP202604250156_tell.fits</code> and read <code>TELXSCI</code>, "
                    "<code>TELXREF</code>, <code>TELEXO2</code> and <code>TELEXH2O</code> in the primary header."],
             cmds=["python -c \"from astropy.io import fits; h = fits.getheader('out/science/"
                   "mbxgpP202604250156_tell.fits'); print(h['TELXSCI'], h['TELXREF'], h['TELEXO2'], "
                   "h['TELEXH2O'])\""],
             checks=[dict(label="Exponent of the O₂ bands?", kind="number", answer="ex_o2", tol=0.002, unit="")],
             see=[])]),

    # ------------------------------------------------------------------ cube
    dict(id="cube", num="13", title="The data cube", stage="cube",
         prose=(
             "<p>Each fiber samples a position on the sky. The cube puts the fiber spectra on a regular grid of "
             "spaxels (<code>out_arcsec_per_pixel</code>): every spaxel is a weighted mean of the fibers within "
             "<code>rlim_arcsec</code>, with Gaussian weights of width <code>gaussian_sigma_arcsec</code> (the "
             "method of the MaNGA pipeline), scaled from flux per fiber to flux per spaxel. Masked pixels are "
             "left out channel by channel.</p>"
             "<p>A wider kernel gives a smoother map with lower noise and a broader point-spread function; a "
             "kernel much narrower than the fiber spacing leaves the fiber pattern visible.</p>"),
         explorer=dict(id="cube", caption=(
             "Hα flux of each object fiber (6905–6923 Å, continuum subtracted, from the telluric-corrected "
             "spectra) put on the grid in your browser with fibra's kernel.")),
         look=["The nucleus is the bright peak; fainter Hα extends beyond it across the field.",
               "The Hα values in the right half of the map (slit traces 1–121) come out below zero, shown in "
               "blue. The continuum of these fibers is also below zero after sky subtraction; chapter 10 shows "
               "the sky subtraction of the two halves.",
               "A kernel σ of 1.2″ lowers the peak and broadens it; 0.5″ starts to show the fiber pattern.",
               "<code>rlim</code> cuts the kernel; set it to about three times σ."],
         params=["cube.method", "cube.out_arcsec_per_pixel", "cube.gaussian_sigma_arcsec", "cube.rlim_arcsec",
                 "cube.core_diameter_arcsec", "cube.dar_correct"],
         exercises=[dict(
             id="e13", title="Kernel width and the Hα peak",
             goal="Measure the Hα peak of the cube for three kernel widths.",
             steps=tryout([("cube", "gaussian_sigma_arcsec", "0.5"), ("cube", "rlim_arcsec", "1.5")],
                          "out/try_cube05") + [
                 "Run the whole science chain.",
                 "Measure the Hα peak with the Python lines below (flux of the brightest spaxel in "
                 "10⁻¹⁷ erg s⁻¹ cm⁻²).",
                 "Repeat with σ = 1.2″ and rlim = 3.6″ (<code>out/try_cube12</code>)."],
             cmds=["fibra run try.yaml --target science",
                   "python - <<'EOF'\nfrom astropy.io import fits; import numpy as np\n"
                   "h = fits.open('out/try_cube05/mbxgpP202604250156_cube.fits')\n"
                   "c, w = h['SCI'].data, h['WAVE'].data\nwin = (w > 6905) & (w < 6923)\n"
                   "side = ((w > 6869) & (w < 6889)) | ((w > 6955) & (w < 6975))\n"
                   "ha = (np.nansum(c[win], 0) - np.nanmedian(c[side], 0) * win.sum()) * np.median(np.diff(w))\n"
                   "print(round(np.nanmax(ha) / 1e-17, 1))\nEOF"],
             checks=[dict(label="Hα peak with σ = 0.5″?", kind="number", answer="cube_05", tol="2%", unit="10⁻¹⁷"),
                     dict(label="Hα peak with the delivered σ = 0.7″?", kind="number", answer="cube_07", tol="2%",
                          unit="10⁻¹⁷"),
                     dict(label="Hα peak with σ = 1.2″?", kind="number", answer="cube_12", tol="2%", unit="10⁻¹⁷")],
             see=["The total Hα over the galaxy changes much less than the peak: the kernel moves light around, "
                  "it does not create or remove it."])]),
]
