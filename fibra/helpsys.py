"""
fibra.helpsys
-------------
IRAF-style help: one page per tab, per interactive window, per pipeline stage
(with every configuration parameter), plus CLI and product-file pages.

Completeness is **machine-checked**, not promised: widget labels are harvested
from the GUI source files (:func:`collect_widget_controls`) and parameters from
the live config dataclasses (:func:`collect_config_parameters`);
:func:`verify_completeness` lists anything lacking a description, and the test
suite asserts that list is empty — so a new button or parameter cannot ship
undocumented.
"""

from __future__ import annotations

import os
import re
import dataclasses
from collections import OrderedDict

_GUI_DIR = os.path.dirname(os.path.abspath(__file__)) + "/gui"

# label patterns harvested from matplotlib + ttk widget constructors; the
# first argument may contain nested brackets (fig.add_axes([...])), so match
# any non-quote soup up to the first string literal inside the call
_CALL = r"""\((?:[^"'()]|\([^()]*\)|\[[^\]]*\])*?["']([^"']{1,60})["']"""
_PATTERNS = [
    re.compile(r"\bButton" + _CALL),
    re.compile(r"\bSlider" + _CALL),
    re.compile(r"\bTextBox" + _CALL),
    re.compile(r"""text=[rf]?["']([^"']{1,60})["']"""),
]
_RADIO = re.compile(r"""RadioButtons\((?:[^"'(\[]|\([^()]*\))*?[\(\[]([^\)\]]+)[\)\]]""")
_CHECK = re.compile(r"""CheckButtons\((?:[^"'(\[]|\([^()]*\))*?[\(\[]([^\)\]]+)[\)\]]""")
_STR = re.compile(r"""["']([^"']+)["']""")

# status/hint strings the patterns also catch — not controls
_NOISE_PREFIX = ("fit:", "plot something", "select at least", "offsets must",
                 "no file", "busy", "λ =", "(", "!", "%", "Tip:", "Detected ",
                 "Frame types  (", "Reduction target", "…click", "…picking")
_NOISE_EXACT = {"stage", "state", "…"}


def _is_control(lab):
    if not lab or "{" in lab or lab in _NOISE_EXACT:
        return False
    if lab.startswith(_NOISE_PREFIX):
        return False
    return len(lab) < 48


def _norm(lab):
    if "\\u" in lab or "\\x" in lab:
        try:
            return lab.encode().decode("unicode_escape")
        except Exception:
            return lab
    return lab


def _labels_from_source(path):
    src = open(path).read()
    out = set()
    for pat in _PATTERNS:
        for m in pat.finditer(src):
            lab = _norm(m.group(1).strip())
            if _is_control(lab):
                out.add(lab)
    for listpat in (_RADIO, _CHECK):
        for m in listpat.finditer(src):
            for s in _STR.finditer(m.group(1)):
                lab = _norm(s.group(1).strip())
                if _is_control(lab):
                    out.add(lab)
    return out


#: source file per interactive-window page
_WINDOW_SOURCES = OrderedDict([
    ("window: extract", "extract_gui.py"),
    ("window: background", "background_gui.py"),
    ("window: bg surface", "surface_gui.py"),
    ("window: wavecal", "wavecal_gui.py"),
    ("window: skysub", "skysub_gui.py"),
    ("window: flatnorm", "flatnorm_gui.py"),
    ("window: fluxcal", "fluxcal_gui.py"),
    ("window: stdcor", "stdcor_gui.py"),
    ("window: cosrem", "cosrem_gui.py"),
    ("window: contamination", "contam_gui.py"),
])


def collect_widget_controls():
    """{page: sorted list of widget labels} harvested from the GUI sources.

    Tuner windows map one-to-one to files; the main app's and Display tab's
    labels are collected together and assigned to tab pages via
    :data:`APP_PAGE_OF_LABEL` (an unmapped label fails
    :func:`verify_completeness`)."""
    pages = OrderedDict()
    common = _labels_from_source(os.path.join(_GUI_DIR, "base.py"))
    for page, fn in _WINDOW_SOURCES.items():
        p = os.path.join(_GUI_DIR, fn)
        labs = _labels_from_source(p) if os.path.exists(p) else set()
        if page != "window: cosrem":            # matplotlib tuners share base.py
            labs |= common                       # controls (e.g. Close)
        pages[page] = sorted(labs)
    app_labels = _labels_from_source(os.path.join(_GUI_DIR, "app.py"))
    disp_labels = _labels_from_source(os.path.join(_GUI_DIR, "display.py"))
    pages["_app"] = sorted(app_labels)
    pages["_display"] = sorted(disp_labels)
    return pages


def collect_config_parameters():
    """{section: [(name, type, default, description)]} from the live config
    dataclasses + their inline help — every parameter, guaranteed current."""
    from .config import ReductionConfig
    cfg = ReductionConfig()
    _DESC = getattr(ReductionConfig, "_DESC", {})
    out = OrderedDict()
    for sec in vars(cfg):
        val = getattr(cfg, sec)
        if not dataclasses.is_dataclass(val):
            continue
        rows = []
        for f in dataclasses.fields(val):
            d = getattr(val, f.name)
            t = type(d).__name__ if d is not None else "str/null"
            rows.append((f.name, t, repr(d),
                         _DESC.get(f"{sec}.{f.name}", "")))
        out[sec] = rows
    return out


# ---------------------------------------------------------------------------
# hand-written content: control descriptions, page metadata, algorithms
# ---------------------------------------------------------------------------
#: dynamic/shared controls the source scan cannot see (f-string labels,
#: loop-generated radio texts, shared Close buttons)
DYNAMIC_EXTRAS = {
    "window: extract": ["Close", "Edit apertures", "Load table…", "Edit table…",
                        "Same aperture at all λ", "Reset aperture(s)",
                        "Pinhole profile…", "Contamination map…"],
    "window: contamination": ["Close", "Cancel", "set half-width", "set contamination",
                              "fold slit halves", "deblend neighbours", "core only",
                              "per-fiber widths", "map enclosed light", "click on the map"],
    "window: background": ["Close"],
    "window: bg surface": ["Close"],
    "window: wavecal": ["Close"],
    "window: skysub": ["Close"], "window: flatnorm": ["Close"],
    "window: fluxcal": ["Close"], "window: stdcor": ["Close"],
    "_app": ["Preview <stage> (live)…"],
    "_display": ["row", "column", "White light", "Brightest channel",
                 "Channel", "wavelength slider", "matplotlib toolbar"],
}

#: routing of every main-app / Display label onto its tab or dialog page
APP_PAGE_OF_LABEL = {
    # notebook tab names
    "Project": "tab: project", "Stages & Files": "tab: stages_files",
    "Parameters": "tab: parameters", "Run": "tab: run",
    "Status": "tab: status", "QA": "tab: qa", "Display": "tab: display",
    "Help": "tab: help", "Log": "tab: run",
    # Project tab
    "Config:": "tab: project", "Open…": "tab: project", "New…": "tab: project",
    "Reload from YAML": "tab: project",
    "Browse…": "tab: project", "Detect frame types": "tab: project",
    "List frames": "tab: project", "Save manifest": "tab: project",
    "Target": "tab: project",
    "Save current inputs as this target": "tab: project",
    "Object frames for temporal CR": "tab: project",
    "Set object frames": "tab: project",
    # Stages & Files
    "Stages to run (check one, several, or all)": "tab: stages_files",
    "All": "tab: stages_files", "None": "tab: stages_files",
    "Files needed by the selected stage(s)": "tab: stages_files",
    # Parameters
    "Save all to YAML": "tab: parameters",
    "Preview <stage> (live)…": "tab: parameters",
    "Estimate cube time…": "tab: parameters",
    "Build cube(s) from RSS…": "tab: parameters",
    "Add ARC extension from arcs…": "tab: parameters",
    "Build ARC extension": "dialog: arc_extension",
    "Attach as the ARC extension of this cube": "dialog: arc_extension",
    "pick an existing arc RSS file": "dialog: arc_extension",
    "Clear attach path": "dialog: arc_extension",
            "Combine dithered frames…": "tab: parameters",
    # Run
    "Run selected stage(s)": "tab: run", "Run all stages (full chain)": "tab: run",
    "reuse cached (resume)": "tab: run", "force (ignore stale upstream)": "tab: run",
    "sample N:": "tab: run",
    # Status / QA
    "Refresh": "tab: status",
    "Adopt existing products…": "tab: status",
    # combine dialog
    "Combine frames": "dialog: combine", "Registration:": "dialog: combine",
    "Add files…": "dialog: combine", "Select all": "dialog: combine",
    "Cancel": "dialog: combine",
    # cube picker
    "Build cube(s)": "dialog: cube_picker",
    # Display tab
    "Open file…": "tab: display", "product:": "tab: display",
    "cmap:": "tab: display", "log image": "tab: display",
    "log x": "tab: display", "log y": "tab: display", "grid": "tab: display",
    "Fit line (pick 2 points)": "tab: display", "click plots a": "tab: display",
    "frame:": "tab: display", "row": "tab: display", "column": "tab: display",
    "White light": "tab: display", "Brightest channel": "tab: display",
    "Channel": "tab: display", "wavelength slider": "tab: display",
    "◀◀": "tab: display", "◀": "tab: display", "■": "tab: display",
    "▶": "tab: display", "▶▶": "tab: display",
    "matplotlib toolbar": "tab: display",
}

#: full per-control documentation, {page: {label: text}}
CONTROL_DOCS = {
 "tab: project": {
  "Project": "First tab: where the config file and the three data locations live.",
  "Config:": "Path of the active YAML config — the single file that remembers every choice.",
  "Open…": "Load an existing config. Locked while a task runs (switching projects mid-run is unsafe).",
  "New…": "Create a fresh config for a chosen instrument and save it where you like.",
  "Reload from YAML": "Re-read the config from disk, discarding unsaved on-screen edits (useful after hand-editing the YAML).",
  "Browse…": "File/folder chooser for the adjacent path box; the choice is written into the config immediately. A hand-typed path commits when you press Enter in the box.",
  "Detect frame types": "Scan the input folder and sort every FITS into bias/dark/flat/arc/science/standard using headers and statistics; writes the typing manifest and binds the flat/arc it finds. Correct any mis-typed row afterwards.",
  "List frames": "Print every FITS found in the input folder to the Log, with its detected type.",
  "Save manifest": "Write the (possibly hand-corrected) frame-type table to the manifest file the pipeline reads.",
  "Target": "Named bundles of input choices (science vs standard reductions of the same night share calibrations).",
  "Save current inputs as this target": "Snapshot every input/output field AND every reduction parameter under the selected target (science or standard), and write the config to disk. Pending edits on the Parameters tab are committed first, so a fiber map or path you just browsed to is saved as typed rather than as its previous value; the log names the fiber map actually saved. Each target keeps its OWN paths.fibermap, so set and save the science and standard targets separately.",
  "Object frames for temporal CR": "The science exposures the temporal cosmic-ray method median-stacks; only needed when cosrem.method = temporal.",
  "Set object frames": "Open a multi-select chooser for the temporal-CR object frames.",
 },
 "tab: stages_files": {
  "Stages & Files": "Second tab: choose the processing steps and hand over the extra files they need.",
  "Stages to run (check one, several, or all)": "One checkbox per pipeline stage, in run order. Unticked = skipped; its Parameters page becomes read-only.",
  "All": "Tick every stage (a full reduction).",
  "None": "Untick everything.",
  "Files needed by the selected stage(s)": "The right panel: for the ticked stages, every extra file they require (masters, arc + line list, standard + catalog, fiber map) with a Browse… beside each; red rows are missing.",
 },
 "tab: parameters": {
  "Parameters": "Third tab: every parameter of every stage, one sub-tab per stage in run order, each with inline help and a WHEN/NEEDS/OUTPUT/ISSUES/TIPS note.",
  "Save all to YAML": "Write every on-screen edit into the config now. (Run and Preview also commit automatically first.) Locked while a task runs.",
  "Preview <stage> (live)…": "Open that stage's interactive tuner window on real data (see the matching 'window:' help page). The preview holds the one-task gate until you close it, and Accept in the window writes the tuned values back to the config.",
  "Estimate cube time…": "Time a few wavelength channels of a real (or synthetic) RSS with the current cube parameters and report the projected build time and peak memory.",
  "Build cube(s) from RSS…": "Open the cube picker (see 'dialog: cube_picker'): detected reduced RSS frames, combined_rss.fits first; one cube per selected frame.",
  "Add ARC extension from arcs…": "Open the ARC-extension dialog: combine N copies of the wavelength-calibrated arc RSS (arc_rss_wcal.fits), cube them on the science grid, and optionally attach the result to a science cube as its ARC extension.",
  "Combine dithered frames…": "Open the Frame-Combination dialog (see 'dialog: combine'): detected reduced frames + per-frame offsets → combined_rss.fits.",
 },
 "tab: run": {
  "Run": "Fourth tab: execute the ticked stages over every science frame, watching the Log.",
  "Run selected stage(s)": "Run exactly the stages ticked on Stages & Files, in pipeline order, seeding mid-chain starts from the nearest valid product.",
  "Run all stages (full chain)": "Run the complete chain regardless of the tick-boxes.",
  "reuse cached (resume)": "Skip any stage whose product already exists with a matching provenance stamp — resume instead of recompute.",
  "force (ignore stale upstream)": "Run even when an upstream product is stale (its parameters changed since it was written). Use knowingly.",
  "sample N:": "Process only the first N science frames — the way to test the whole chain on one file before committing to the night.",
  "Log": "The shared message panel at the bottom of the window: every task, warning, busy-refusal and result line lands here.",
 },
 "tab: status": {
  "Adopt existing products…": "Register products already sitting in the output folder with the product index, so later stages will reuse them. Reuse is driven by that index, NOT by file names: products made in a different output folder, under a different target (each keeps its own paths.output_dir), or before the index existed are invisible even though the files are right there. You are shown exactly what would be adopted before anything changes. Adoption records each product under your CURRENT parameter key -- nothing in a file says which settings produced it, so this declares that these were made with your current config; if they were not, later stages will silently mix settings.",
  "Status": "Fifth tab: per-frame × per-stage progress read from the product store.",
  "Refresh": "Re-scan the output folder, so products made outside this window (CLI runs) appear too. The same button on QA reloads qa_report.json.",
 },
 "tab: qa": {
  "QA": "Sixth tab: per-frame/stage medians and S/N from qa_report.json, with OUTLIER flags from a robust z-score — a flagged frame is the one to re-tune.",
 },
 "tab: display": {
  "Display": "Seventh tab: quick-look viewer for any FITS (usable mid-run; it is read-only and outside the one-task gate).",
  "Open file…": "Browse anywhere for a FITS file to display (default folder: your products).",
  "product:": "Drop-down of the output folder's FITS files, newest first; picking one loads it immediately.",
  "cmap:": "Colormap for the image: viridis, gray, magma or cividis.",
  "log image": "Logarithmic image stretch over the positive pixel range (percentile-limited); data with no positive pixels falls back to linear with a Log message.",
  "log x": "Logarithmic x axis on the 1-D plot (falls back with a message when values make it impossible).",
  "log y": "Logarithmic y axis on the 1-D plot.",
  "grid": "Toggle gridlines on both the image and the 1-D plot.",
  "click plots a": "For 2-D files: whether a click on the image plots the ROW or the COLUMN under the mouse.",
  "row": "Click plots the image row at the clicked y (an RSS row plots against wavelength when its WAVE extension matches).",
  "column": "Click plots the image column at the clicked x.",
  "frame:": "For cubes: which 2-D view the image shows — White light, Brightest channel, or a specific Channel.",
  "White light": "The wavelength-summed image (NaN-safe) — the default cube view.",
  "Brightest channel": "Jump the slider to the channel with the largest total flux and show it.",
  "Channel": "Show the single channel the wavelength slider selects (the λ readout uses the cube's WCS).",
  "wavelength slider": "Scrubs through the cube's channels; moving it switches the frame mode to Channel.",
  "◀": "Step the cube one channel backward (clamped at the first channel); like the slider, it switches the frame mode to Channel.",
  "▶": "Step one channel forward (clamped at the last channel).",
  "◀◀": "Play backward continuously through the channels, wrapping at the ends; the slider and λ readout follow.",
  "▶▶": "Play forward continuously, wrapping at the ends.",
  "■": "Stop playback (stepping, loading a file, or changing the frame mode also stops it).",
  "Fit line (pick 2 points)": "splot-style Gaussian fit: press, click two points on the LOWER plot bracketing a line (each pick is marked; image clicks are ignored meanwhile; press again to cancel). Reports centre, FWHM, peak, flux and EW (negative for emission) and overplots the model.",
  "matplotlib toolbar": "Standard zoom / pan / home / save controls under the figure; they act on whichever axes you drag in.",
 },
 "tab: help": {
  "Help": "Eighth tab: this help system — pick a topic on the left, read on the right. The 'overview' topic is the guided tour; every other page documents one tab, window, dialog or stage down to each button and parameter.",
 },
 "dialog: combine": {
  "Combine frames": "Run it: writes the (possibly edited) offsets to combine_offsets.txt, saves method/offsets_file into the config, then builds combined_rss.fits from the selected frames (wavelength coverage is auto-harmonised to the overlap).",
  "Registration:": "manual = use the per-frame offset entries; auto = derive offsets and flux scales from background-subtracted white-light centroids (everything scaled to the first frame).",
  "Add files…": "Add reduced RSS files the detector did not list (other folders, unusual names).",
  "Select all": "Select every listed frame.",
  "Cancel": "Close without doing anything.",
 },
 "dialog: arc_extension": {
  "Build ARC extension": "Run it: combines the arc RSS the given number of times, cubes it on the science grid, writes the arc cube (which carries the arc in its own 3-D ARC extension) and, when a cube is named, adds or replaces that cube's ARC extension.",
  "Attach as the ARC extension of this cube": "Optional science cube to receive the ARC extension. Leave blank to only write the standalone arc cube. When a cube is named, the arc is automatically resampled onto that cube's WAVE axis and gridded with its spatial limits, so the two always match -- the science cube is rarely on the arc's native grid, since combine harmonises wavelengths and later stages trim channels.",
  "Clear attach path": "Clear the attach-to path, so only the standalone arc cube is written.",
  "pick an existing arc RSS file": "Shown when the arc path is empty or missing: wavecal writes arc_rss_wcal.fits into the product folder when wavecal.save_arc is on.",
 },
 "dialog: cube_picker": {
  "Build cube(s)": "Build one cube per selected frame with the current cube parameters — selecting an individual frame and combined_rss.fits gives both cubes in one go.",
 },
 "window: bg surface": {
  "wavelength #": "Which sampled wavelength is shown. Only this one is drawn, so a gap a few pixels wide is actually resolvable; step through them to anchor each in turn. The title reports how many wavelengths already have anchors.",
  "wavelengths": "How many dispersion columns to sample (5-7 is usually enough: scattered light varies slowly with wavelength). Changing this re-seeds the panels.",
  "sum cols": "Columns median-combined at each sampled wavelength, so the slit profile you pick on is not photon-noise limited.",
  "snap (px)": "Half-width of the snap-to-local-minimum window. A click lands NEAR a gap, not in it; snapping puts the anchor on the actual inter-fiber floor so the surface is not biased upward by a pick that caught a trace wing.",
  "slit order": "Order of the polynomial slit fits. Ignored by spline3 and linear.",
  "auto anchors": "How many anchors 'Re-seed' spreads along the slit: it favours the deepest minima but forces coverage so no stretch is left unanchored.",
  "Re-seed": "Replace every panel's anchors with a fresh automatic selection at the current settings.",
  "Clear panel": "Clear the anchors at the wavelength currently shown, leaving the others untouched ('c' over the plot does the same).",
  "Accept": "Set background=surface and store the anchors, fit family and order in the config.",
  "Close": "Close the window; the current anchors and settings are committed first.",
 },
 "window: background": {
  "sample": "Background rows as OFFSETS from each trace centre, e.g. -12:-8,8:12 (comma-separate several windows). Press Enter to apply. One setting serves every fiber, which is why the axis is an offset and not a detector row.",
  "Pick window": "Click two points on the profile to add a background window. The profile x axis IS the offset from the trace centre, so what you pick applies to all fibers. Click again to stop picking.",
  "Clear windows": "Empty the sample so you can pick or type a fresh set.",
  "bg order": "Order of the polynomial fitted across the sampled rows per column (0 = constant, 1 = linear). Keep it low unless the sample spans several fiber gaps -- a high order with narrow windows swings between them.",
  "reject iters": "Sigma-clip iterations on the background fit (0 = no rejection). Use a few when a sample window clips the wing of a bright neighbour.",
  "low reject": "Low-side sigma for rejecting sampled rows from the background fit.",
  "high reject": "High-side sigma for rejecting sampled rows -- the side that catches a neighbouring fiber's wing leaking into a window.",
  "column": "Detector column to inspect. The background is fitted per column, so check a few across the dispersion.",
  "fiber": "Which trace to centre the view on. Low-throughput fibers are where an unsubtracted pedestal does the most damage, so inspect those.",
  "subtract background": "Turn the in-aperture background subtraction on or off (written as extract.background on Accept).",
  "Accept": "Write the sample, family, order and rejection settings into the config.",
  "2D surface (pick per wavelength)...": "Open the 2D scattered-light window: the slit profile at several wavelengths, anchors picked by hand in the fiber gaps on each, interpolated into a full background surface. Use this instead of the per-aperture fit when the slit is packed tightly enough that no clean gap sits under every aperture.",
  "Close": "Close the window. The current settings are committed to the config first, so closing does not discard what you tuned.",
 },
 "window: extract": {
  "clip neighbours": "Clip each aperture at the midpoint to its neighbouring trace so packed fibers never overlap (matches the Tier-0 interactive GUI). Off = fixed apertures even where fibers touch. Redraws the profile immediately; persisted as extract.clip_neighbours.",
  "Background: apall…": "IRAF apall-style background: a low-order polynomial fitted across sample rows OFFSET from each trace and subtracted under that aperture, refitted independently at every column. Right when the fibers are well separated, so the sampled rows sit on genuinely empty detector.",
  "Background: dense…": "Dense-packing background: for slits where the gaps are only a few pixels wide, so no clean background sits under every aperture and an apall sample would land on the neighbouring fibers. Opens the surface window - one wavelength at a time, anchors picked in the gaps, interpolated into a 2D scattered-light model subtracted from the whole frame.",
  "background fit": "Toggle the IRAF apall-style per-column background: a polynomial is fitted across the rows in extract.b_sample (offsets from the trace) and subtracted under the aperture. Off = extract.background: none. Persisted with Save.",
  "flat": "Show the flat exposure (trace on the flat: high, uniform signal in every fiber).",
  "science": "Show the science exposure (check the traced apertures really sit on your data).",
  "trace step (px)": "Column step between trace measurements along the dispersion axis; smaller follows curvature better, larger is faster/steadier.",
  "sum cols (nsum)": "Columns summed at each trace step before centroiding — raise for faint flats.",
  "trace order": "Polynomial order of the trace fit along the dispersion axis (2–4 is typical).",
  "y shift (px)": "Rigid vertical shift applied to all apertures — the fix when the whole trace set is offset from the data (flexure between flat and science).",
  "y low": "Lower edge of the displayed detector window (visual only).",
  "y high": "Upper edge of the displayed detector window.",
  "lower (px)": "Default aperture lower bound below each trace, in pixels (fibers without their own aperture).",
  "upper (px)": "Default aperture upper bound above each trace (fibers without their own aperture).",
  "Edit apertures": "Toggle aperture editing in the cross-section panel: click an aperture to select it; drag its lower or upper edge to change that side only; drag its middle to move the centre off the trace. Delete removes the knot at this column, r resets the fiber.",
  "per-λ knots": "Store each edit as a knot at the inspected column (up to 50 per fiber); the extraction interpolates the aperture between knots along the dispersion axis. Off: the edit applies at every wavelength.",
  "symmetric": "Mirror the dragged edge on the other side of the centre, so the aperture stays symmetric.",
  "Load table…": "Load a per-fiber aperture table: fiber, col (-1 = all wavelengths), centre offset, lower, upper — or the symmetric form fiber, col, centre, half.",
  "Edit table…": "Open the current apertures as editable text (Apply updates the window; Save as… writes a CSV).",
  "Same aperture at all λ": "Remove the wavelength dependence: the selected fiber (or, with none selected, every fiber) keeps one aperture, its values at the inspected column. Use it after per-λ knot edits or a contamination map with several wavelength sections, to go back to one aperture per fiber while keeping each fiber's own width and centre (Reset aperture(s) instead returns to the slider aperture).",
  "Reset aperture(s)": "Return the selected fiber (or, with none selected, every fiber) to the lower/upper slider aperture.",
  "Contamination map…": "Open the Contamination Map window on the trace flat, after the background subtraction set here (apall fit or 2D surface), if any: every trace is fitted in cross-cuts, and a 2D map over slit position and wavelength shows either the contamination a chosen half-width gives, or the half-width a chosen contamination allows. The slit and the wavelength range are split into sections; closing that window applies their apertures here, writes apertures.csv (the aperture table) and saves the config. Needs traces (click Update first).",
  "Apply": "Table editor: read the text as the aperture table and redraw the apertures in the window (a row that does not parse is reported and nothing is applied).",
  "Fill template (all fibers)": "Table editor: replace the text with one row per fiber holding its current aperture, a starting point for editing by hand.",
  "Save as…": "Table editor: write the text to a CSV file (it can be loaded with Load table… or named in extract.aperture_file).",
  "Pinhole profile…": "Choose the pinhole exposure (FITS) or saved profile model (.npz) that gives each fiber's cross-dispersion profile, wings included, for the aperture-loss correction, and switch the correction on. A pinhole profile is kept when the contamination map closes.",
  "aperture-loss corr": "Divide every boxcar-extracted spectrum (science, standard, flat, arc) by the fraction of the fiber's light its aperture enclosed, per fiber and column from the aperture actually used (table, wavelength knots, neighbour clipping). The profile is the pinhole one if set (total = central 98%, extract.aploss_ee); otherwise the flat fits of the contamination map (total = each fiber's Gaussian core), which ticking this box measures when there are none yet. Optimal and joint extraction are not corrected.",
  "inspect col": "Detector column shown in the cross-section panel.",
  "inspect y": "Row marker in the cross-section panel.",
  "Update (re-trace)": "Re-run tracing with the current slider values and redraw the apertures.",
  "Extract RSS": "Extract all apertures with the current settings and write the RSS product (the file name is echoed in the window).",
  "Close": "Close the window; parameters Accepted (or committed by the last action) are kept.",
 },
 "window: contamination": {
  "click on the map": "Select the section under the pointer (both halves of the slit when the halves are folded); it is outlined in red, its curves are drawn on the right and the two sliders show its half-width and median contamination.",
  "set half-width": "Choose each section's half-width (slider 'half-width (px)'); the map shows the contamination that width gives at every fiber and wavelength, and the 'contamination (%)' slider shows the section's median.",
  "set contamination": "Choose each section's contamination (slider 'contamination (%)'); the section's half-width becomes the largest one whose median contamination stays below it (up to 'max half-width'), and the map shows the half-width every fiber and wavelength would need to stay below it.",
  "half-width (px)": "Half-width of the selected section's aperture, symmetric about the fitted centre. Moving it switches to 'set half-width'.",
  "contamination (%)": "Contamination of the selected section: in 'set half-width' the section's median at its width; moving it switches to 'set contamination' and makes it the section's limit.",
  "slit sections": "Number of sections along the slit, of equal width in slit position (in its absolute value when the halves are folded, section S1 at the slit centre). Press Enter to apply; each section's width starts from the median of the widths on the map.",
  "wavelength sections": "Number of equal sections along the dispersion columns (1 to 25: the apertures get two knots in each, within the 50-knot limit). Press Enter to apply.",
  "reference (%)": "White point of the contamination colours (blue below, red above, dark red beyond three times it); also the starting limit of every section when the window opens in 'set contamination'.",
  "max half-width (px)": "Largest half-width 'set contamination' gives a section or a fiber (default 0.6 times the trace pitch). Fibers beside a gap or at a slit end have neighbours on one side only and would otherwise get very wide apertures that collect background.",
  "cuts": "Number of cross-cuts along the dispersion (3 to 60); each cut is the median of 41 columns. Click Measure after changing it.",
  "fold slit halves": "Pool the two halves of the slit, so section S1 is the centre and the last section the two ends; off, the sections run from one slit end to the other.",
  "deblend neighbours": "Refit each trace after subtracting the neighbours' Gaussians from the previous pass (two passes), so neighbour light no longer enters the fitted background or narrows the width. Off is the Paper II measurement, a lower bound on the contamination. Click Measure after changing it.",
  "core only": "Enclosed light relative to the fiber's Gaussian core only; off, relative to all the light in the cut, wings included.",
  "per-fiber widths": "In 'set contamination', give every fiber its own half-width in each wavelength section: the largest whose median contamination over its cuts there stays below its section's limit. Off, every fiber of a section gets the section's width.",
  "map enclosed light": "Colour the map by the fraction of each fiber's light inside its aperture, instead of contamination or half-width.",
  "Measure": "Fit every trace of the flat again in the given number of cuts (a few seconds; longer with deblending), after the extraction's background subtraction if one is set.",
  "Same for all sections": "Copy the selected section's value to every section: its half-width in 'set half-width', its contamination limit in 'set contamination'.",
  "Apply to apertures": "Write the apertures into the Spectral Extraction window now, write its aperture table (apertures.csv), make the flat fits the aperture-loss profile (unless a pinhole profile is set) and save the config, and keep this window open. Every fiber gets its section's width (or its own with per-fiber widths), constant inside each wavelength section and changing over a few pixels between sections; the centre offsets are kept.",
  "Save products": "Write contamination_fits.npz, contamination_table.csv (per fiber and cut), contamination_cumulative.csv, contamination_sections.csv and contamination_map.png to the output folder.",
  "Close": "Save the products, apply the apertures to the Spectral Extraction window and its aperture table (apertures.csv), switch on the aperture-loss correction with these flat fits as its profile (unless a pinhole profile is set), save the config, and close. Closing the window frame does the same.",
  "Cancel": "Close without applying anything; the extraction apertures stay as they were before this window opened (or at the last Apply to apertures).",
 },
 "window: wavecal": {
  "flux conserve": "Rectify with the cumulative flux-conserving rebin so total counts are preserved onto the linear wavelength grid (recommended). Off = resample the flux density with the chosen interp kernel instead.",
  "save wave ext": "Also write a per-pixel WAVELENGTH extension alongside the rectified flux, so downstream tools can inspect or undo the rectification. Off = flux (and variance) only.",
  "arc": "Path box: the extracted arc RSS to identify (auto-loaded when given).",
  "linelist": "Path box: the lamp line list — one 'wavelength [intensity]' per line; species names, # comments and comma/semicolon separators are tolerated.",
  "Load arc": "(Re)load the arc file into the window.",
  "Auto-ID": "Automatic identification: tries your matcher, then the other, then both with cdsearch widened ×3 and ×10 in both dispersion directions; a lock must pass an RMS quality gate, and a merely-best poor lock is flagged low confidence. Every problem is reported in the status line.",
  "spacing": "Matcher choice: line-spacing voting (robust for sparse lists).",
  "RANSAC": "Matcher choice: RANSAC/RASCAL-style consensus (robust for rich lists).",
  "Add": "Add the marked line with the wavelength typed in the box (manual identification). Mark it first on the spectrum: left click = the pixel under the pointer; right click = the nearest detected peak (red dots), centroided.",
  "Delete": "Remove the mark nearest the click.",
  "Undo": "Put the marked lines back as they were before the last change -- an Add, a Delete, Find rest, Auto-ID, Adopt, a mask that dropped lines, or Load sol. Press again to step further back (up to 100 steps). If a fit existed it is redone on the restored lines. Keys: u, ctrl+z or cmd+z (not while typing in a box).",
  "Fit": "Fit the dispersion solution through the current marks; the residual panel shows Δλ per line.",
  "ext": "FITS extension of the arc to load (0 = primary).",
  "ref ap": "Reference aperture (fiber row) shown and identified; blank = middle fiber.",
  "order": "Order of the dispersion fit (degree for polynomials, knots for spline3).",
  "cdelt": "Approximate dispersion in Å/pixel — seeds Auto-ID and the template overlay.",
  "cdsearch": "± search range around cdelt for Auto-ID.",
  "wmin": "Blue limit of the line-list window (Å); blank = no cut.",
  "wmax": "Red limit of the line-list window (Å); blank = no cut.",
  "minSNR": "Peak-detection threshold in units of the noise; lower to pick up fainter lines.",
  "FWHM": "Typical arc-line FWHM in pixels — sets peak separation, template line width and Adopt's matching tolerance.",
  "ntarget": "Spacing method: number of brightest peaks used in the vote.",
  "nbins": "Spacing method: histogram bins for the spacing vote.",
  "Save sol": "Save the current dispersion solution (fit + marked lines + pixel masks) to identify_solution.json in the output directory. The Identify window re-opens with a saved solution automatically.",
  "Load sol": "Apply the saved solution at any time: restores the marked lines, the fitted curve, the pixel masks and the residual panel exactly as saved.",
  "Mask range": "Mask a pixel range by clicking: arm, then click the LEFT and RIGHT edges on the spectrum. Masked ranges (grey) are ignored by peak detection, Auto-ID, Find rest and Add — use for chip gaps, contaminated or dead regions.",
  "Clear masks": "Remove every masked pixel range and re-detect peaks on the full spectrum.",
  "mask px": "Type a range as lo:hi (e.g. 2004:2151) and press Enter to mask it; comma-separate several. Same effect as Mask range clicks.",
  "Shift": "Template alignment: overlay a synthetic arc built from the linelist (green, each peak labelled with its wavelength) and drag left/right to move the WHOLE template — the wavelength zero point. The template is confined to the supplied wmin–wmax window.",
  "Stretch": "Template alignment: drag left/right to rescale the template's dispersion about the grab point (the redshift-like stretch).",
  "Warp": "Template alignment for curved solutions: grab one of the purple handles and drag left/right to bend the template locally. The warp is a smooth monotone curve through all handles, so a 3rd-order (or higher) deformation is reached by adjusting the handles one by one.",
  "handles": "Number of warp handles (2–12; default 4 = enough freedom for a cubic). Changing the count resamples the current warp without moving the template.",
  "Adopt": "Take the aligned template: every template line landing on a detected peak (within the line FWHM, outside masks) becomes a (pixel, wavelength) mark, and the solution is fitted immediately. Blended doubles are skipped and counted.",
  "Find rest": "With ≥3–4 good marks fitted, auto-match the remaining atlas lines using your marks as anchors.",
  "Accept  >": "Accept this window's result and continue.",
  "Accept & Next  >": "Write the tuned parameters into the config and open the next stage window.",
  "Run": "Reidentify: propagate the reference solution to every fiber; the plot shows per-fiber RMS (blue) and incremental shift (green).",
  "refit": "Reidentify mode: full refit per fiber.",
  "shift": "Reidentify mode: shift-only (rigid) per fiber — faster, for stable spectrographs.",
  "Run preview": "Dispcor: rectify a preview onto the chosen output grid.",
  "spectrum": "Preview panel choice: show a rectified spectrum.",
  "wavelength": "Preview panel choice: show the wavelength map.",
  "out": "Path box: where Save writes the rectified RSS.",
  "Save": "Write the rectified (dispersion-corrected) RSS FITS.",
  "Close": "Close this window of the 3-stage chain.",
 },
 "window: skysub": {
  "show trace": "Step 4: trace number of the fiber of the zone drawn in the lower panel; type a trace of the same zone and press Enter.",
  "Yes": "Step 1 radio: this instrument has usable sky fibers — build zones and a sky model.",
  "No": "Step 1 radio: no sky fibers — skip sky subtraction for this data.",
  "num zones": "How many non-telecentricity zones to bin objects/sky into (0 = automatic from the instrument model). Ignored by the 'labels' mode, which uses however many distinct ids zone_coord holds.",
  "min sky/zone": "Minimum sky fibers a zone must own; zones below it pool ALL sky for their continuum.",
  "# sky groups (0=auto)": "Number of spatial sky-fiber bundles; 0 lets friends-of-friends find them.",
  "Re-zone": "Recompute the zoning with the current sliders and boxes and redraw the panels; the status line lists object/sky fibers per zone.",
  "Load offsets file…": "Frame Combination: pick an offsets file anywhere on disk (one x_offset y_offset [flux_scale] row per exposure, arcsec) and fill the offsets table with it, row by row in the order of the selected frames.",
  "Measure from cubes…": "Frame Combination: measure the dither offsets on the cubes of the individual exposures -- white light or an emission-line map; cross-correlation (extended objects) or centroid (compact objects); against the first exposure or a reference map of the known object -- write an offsets file and fill the table with it.",
  "Measure": "Collapse the listed cubes into maps, register them as chosen, write the offsets file and fill the Frame Combination table.",
  "zoning": "How the zones are made: auto (bin the zone-by quantity into zones), none (a single global sky) or database (the fiber map's zone_coord ids, used verbatim). Saved as skysub.zoning.",
  "zone by (auto)": "What auto bins into zones: nt (non-telecentricity, i.e. the input angle at the fiber; zone count capped by min sky/zone), radius, throughput (extracted flat or a fiber-map column), flux (this frame's fiber fluxes), slit (trace position) or column (any numeric fiber-map column). Saved as skysub.zone_by.",
  "column ": "zone by column: the fiber-map column to bin on. zone by throughput: an optional column instead of the extracted flat. Saved as skysub.zone_column.",
  "centre x,y ": "zone by radius: centre in arcsec (sky_x, sky_y); blank = median position of the object fibers. Saved as skysub.zone_center.",
  "edges ": "Zone boundaries in the units of the zoning quantity, comma-separated (e.g. 3, 6 -> three zones); blank = num zones zones of equal object-fiber count. Saved as skysub.zone_edges.",
  "flux window A ": "zone by flux: wavelength ranges lo:hi[,lo:hi] for each fiber's median flux; blank = all. Saved as skysub.zone_flux_window.",
  "sky fibers ": "How sky fibers join the zones: own (by their own value), spread (spread evenly over the zones) or auto (spread for radius, own otherwise). Saved as skysub.zone_sky_assign.",
  "line model": "Step 3: fit = spatial polynomial across the fitting fibers; average = a single line spectrum for the zone, the chosen average of the fitting fibers. Saved per zone in skysub.skyline_model_by_zone.",
  "average": "How fibers are averaged into the sky: mean, wmean (inverse variance), median, sigma_clip (iterations and sigma from the sliders; centre/scale/combine from the Parameters tab) or minmax. Shared by the Step-3 line average and the Step-4 master sky of the zone. Saved per zone in skysub.sky_combine_by_zone.",
  "fibers averaged": "Step 4: fibers that build the master sky continuum: zone_sky (the zone's sky fibers; all sky fibers if fewer than min sky/zone), zone_all (every fiber of the zone), global_sky (every sky fiber) or global_all (every fiber). Saved per zone in skysub.master_source_by_zone.",
  "split +/- NT": "Treat the two directions of non-telecentricity as separate zone families: num zones is divided between the negative and positive side (4 => 2 + 2) with a hard boundary at NT = 0, so no zone mixes both signs. Takes effect on Re-zone and is persisted as skysub.split_nt_sign.",
  "Accept Spatial Zones": "Lock step 1's zoning and open step 2.",
  "Polynomial Order": "Step 2: order of the per-zone sky-continuum fit along wavelength.",
  "Sigma Clip": "Step 2/3: rejection threshold (σ) for deviant pixels during the fits.",
  "Iterations": "Step 2/3: clip-and-refit iterations.",
  "Accept Continuum Fit": "Lock step 2 and open step 3 (sky-line modelling).",
  "Mask range": "Mask a wavelength range by clicking: arm, then click the LEFT and RIGHT edges on the step-2 spectrum. Masked ranges (grey) are excluded from the continuum and sky-line fits — chip gaps, detector defects, strong object emission.",
  "Clear masks": "Remove every masked wavelength range.",
  "mask A": "Type a range in Angstrom as lo:hi (comma-separate several) and press Enter. Same effect as Mask range clicks; stored in skysub.mask.",
  "Spatial Polynomial Order": "Step 3: order of the spatial (fiber-direction) fit of each sky line's strength.",
  "Execute Line Subtraction": "Fit and subtract the sky emission lines with the current settings.",
  "Subtract Master Background": "Step 4: subtract the zone-aware master background from every object fiber and finish.",
  "Close": "Close the current step's window.",
 },
 "window: flatnorm": {
  "flat": "Show the flat's extracted spectra (what is being normalised).",
  "science": "Show a science exposure divided by the current normalised flat — the ripple check.",
  "Spatial Row": "Which fiber row the single-fiber panel displays.",
  "Model Order / Knots": "Smoothness of the per-fiber flat model (polynomial order or spline knots): the model should follow the lamp colour, not the fringes.",
  "Apply to All": "Fit every fiber with the current settings and show the summary.",
  "Save & Next": "Write the normalised flat and continue.",
  "Close": "Close the window.",
 },
 "window: fluxcal": {
  "order": "Sensitivity-function fit order along wavelength.",
  "func": "Fit family for the sensitivity function (e.g. spline3 / legendre).",
  "nIter": "Clip-and-refit iterations while fitting the sensfunc.",
  "loRej": "Lower rejection threshold (σ) — points this far BELOW the fit are dropped.",
  "hiRej": "Upper rejection threshold (σ).",
  "Band Å": "Width (A) of the window averaged around each sample point. It does NOT add points: the count is set by the catalog's tabulated wavelengths, or by Step A when that is on. When sampling at the catalog wavelengths, match it to the catalog's bin width (column 3 of ESO/IRAF tables). Press Enter to resample.",
  "Step Å": "Sample the standard every this many A instead of only at the catalog's tabulated wavelengths (0 = catalog wavelengths). This is what sets the number of points. Between tabulated points the catalog is interpolated, which is valid only where the star's spectrum is smooth -- list its absorption lines in Exclude A. Keep Band A <= Step A. Press Enter to resample.",
  "Exclude Å": "Wavelength ranges never sampled, 'lo:hi,lo:hi' -- the standard's own absorption lines (the broad Balmer lines of a DA white dwarf such as EG 21) and telluric bands. Press Enter to resample.",
  "Tel m": "Telescope aperture (metres) used to convert counts to physical flux.",
  "Accept": "Write the sensitivity function and the tuned parameters back to the config.",
  "Restore pts": "Put back every point you removed by hand (auto sigma-rejection is unaffected); the fit refreshes immediately.",
  "Close": "Close the window.",
 },
 "window: stdcor": {
  "radius x alpha": "Extraction radius for the standard star, in units of the fitted profile's α.",
  "n_bins": "Number of wavelength bins used when fitting the standard's spatial profile.",
  "Re-extract": "Re-extract the standard's 1-D spectrum with the current settings and redraw.",
  "variable α": "Moffat width free in every wavelength bin — the seeing FWHM may vary across the spectrum (default; follows chromatic seeing).",
  "fixed α": "Freeze the Moffat width to the white-light fit: one seeing FWHM for the whole spectrum; the ADR centroid track is still fitted per bin. Takes effect on Re-extract and is saved as stdcor.fix_fwhm.",
  "Close": "Close the window.",
 },
 "window: cosrem": {
  "Load Single FITS": "Open one 2-D frame for the analytical (single-frame) method.",
  "Load Multiple FITS Files": "Open the dither/repeat set for the temporal method.",
  "Rejection Methodology": "Choose between the two methods below.",
  "Option 1: Analytical IFU (PyCosmic Proxy)": "Single-frame detection: Laplacian edge detection tuned for fiber data (sharp cosmic hits vs smooth fiber profiles).",
  "Option 1 Parameters (Single Frame)": "Its knobs: detection sigma, fraction limit, iteration count — raise sigma if real line cores get eaten.",
  "Option 2: Temporal / Dither Stacking": "Multi-frame detection: pixels deviant against the median of repeated exposures.",
  "Option 2 Parameters (Multiple Frames)": "Its knobs: the sigma threshold against the temporal median.",
  "Output Filename (Option 1 Only):": "Where the cleaned single frame is written.",
  "Execute Cosmic Ray Rejection": "Run the selected method and show before/after with the mask.",
  "Close": "Close the window.",
 },
}


#: how each stage's algorithm works — shared by the Help pages and the PDF
ALGO = {
 "detproc": "Overscan is measured per row/column in the raw frame's own coordinates and subtracted; the frame is trimmed, bias- and (exposure-scaled) dark-subtracted, bad pixels are masked from the BPM, counts are multiplied by the gain into electrons, and read-noise + Poisson variance is originated here — every later stage only propagates it. Finally the frame is reoriented into the canonical layout (dispersion along x, fibers along y).",
 "cosrem": "Analytical mode convolves with a Laplacian kernel: cosmic hits are single-pixel-sharp while fiber profiles are smooth, so the ratio of edge signal to expected noise flags hits, which are replaced from the local median and iterated. Temporal mode median-stacks repeated exposures and flags pixels deviating by more than the threshold from that median.",
 "extract": "Fiber tracing centroids each fiber's profile every `trace step` columns (summing `nsum` columns for S/N) and fits a polynomial of `trace order` through the centers. Extraction then sums (boxcar) or optimally weights (profile-weighted, variance-propagating) the pixels between the lower/upper aperture edges around each trace, row by row, producing the RSS: one spectrum per fiber. The joint method instead fits every trace of a group together, column by column, with a core (Gaussian, or flat-topped: the fibre-face disc convolved with a Gaussian) plus a Lorentzian wing (SMI Paper II): cores and wings are calibrated on the flat with a model of the whole slit including the scattered-light halo (no pinhole data), the disc radius of every trace is fitted over several adjacent cuts, and traces with a large flat residual are flagged; and the background is measured on the trace-free rows; the neighbours' light is deconvolved rather than cut away. With joint_model kernel the profile is instead a sampled kernel fitted on the flat (the trace positions convolved with the kernel, which varies smoothly along the slit), stored, and used on the science with the amplitudes alone free, so any fibre image, asymmetric images included, is followed. On-sky frames are checked against the flat from their sky lines: the trace offset (with the cross-talk the flat model predicts at that offset, and the choice to register) and each fibre's profile width (fibres beyond the tolerable change are flagged).",
 "wavecal": "Identify detects emission peaks in a reference fiber's arc, then matches them to the atlas either by line-spacing voting or RANSAC consensus over dispersion hypotheses around your `cdelt` guess (Auto-ID widens the search and tries both directions itself, and gates any lock on its fit RMS). A polynomial λ(pixel) is fit. Reidentify propagates that solution fiber by fiber (full refit or rigid shift), and Dispcor resamples every spectrum onto the chosen output grid (linear/log/native) with flux-conserving rebinning.",
 "flatnorm": "The flat frame is illumination-corrected FIRST (illum.source), then each fiber's flat spectrum is divided by a smooth model of itself (polynomial/spline of the chosen order), leaving only the pixel-to-pixel and fiber-to-fiber response, which then divides the science RSS.",
 "traceflex": "Before extraction. The night-sky lines are in every fibre: at a sky-line column, with the continuum along the dispersion removed, the cut shows the traces as they sit in this frame. A rigid offset of all traces against the profile model of the flat is fitted at each of the brightest lines, and a straight line through these offsets along the dispersion gives the offset at the middle column and the rotation of the traces (judged against its error from the scatter of the lines, with at least five lines). The cross-talk the offset (and the rotation, at the frame ends) would cause is computed from the flat model for the configured extraction method, and the traces are corrected (moved by the offset, or by the fitted line when the rotation is significant; the image is not resampled) when the user agrees or the expected change exceeds the threshold. A rotation also moves the spectra along the dispersion by up to the rotation times half the slit length; that shift is reported (TRREGDXS) and is not corrected here. Each fibre's profile width is measured at the same lines against the flat, with its error from the scatter over the lines, and fibres beyond the tolerable change by more than twice that error are flagged.",
 "flexure": "Sky lines in the science exposure are cross-correlated against their reference wavelengths; the fitted shift (and optionally stretch) updates each fiber's wavelength solution, correcting instrument flexure between arc and science.",
 "skysub": "Sky fibers are grouped into non-telecentricity zones (signed radial coordinate from the instrument model; object fibers define the zone edges; split_nt_sign keeps the two NT directions in separate zones). Per zone, a sky continuum is fit along wavelength with sigma-clipping; sky emission lines are then fit across fibers with a spatial polynomial and subtracted; the zone-aware master background is finally removed from every object fiber. With subtract_model (default) the spatial line fit runs ONLY at columns where the sky fibers show real line flux, so pure-continuum wavelengths never inherit the fit's noise; with ivar_weight (default) the continuum, spatial-line and master-sky fits are all inverse-variance weighted. Zones with too few sky fibers pool all sky for their continuum. The per-column spatial line fit sigma-clips asymmetrically (a tight high side rejects object emission, which is strictly positive; sky-line flux common to all fibers survives), so fitting on all fibers is safe and matches the classic IRAF fit1d(axis=2, sample=all, high=2, low=3) recipe.",
 "stdcor": "The standard star's light is spread over many fibers; a radial profile is fit per wavelength bin and the star is re-extracted within `radius × alpha`, producing the clean 1-D standard spectrum fluxcal needs.",
 "fluxcal": "The standard's counts are integrated in the catalogue bandpasses and compared with its published magnitudes, giving sensitivity points that a smooth function (chosen family/order, sigma-clipped) fits across wavelength; dividing science spectra by it converts counts to physical flux.",
 "telluric": "A telluric absorption template (from the standard or a model) is scaled to the science airmass and divided out over the telluric bands only. When the template comes from the standard, the transmission is bridged across the sky-line wavelength ranges skysub detected (SKYLINES header card), so sky residuals in the standard cannot paint emission lines back into the science.",
 "cube": "Every fiber's kernel footprint on the output grid is precomputed once (Gaussian of `gaussian_sigma_arcsec` truncated at `rlim_arcsec`, or exact drizzle area overlap); flux, normalisation and inverse-variance are then accumulated over wavelength CHUNKS on flat planes, so peak memory stays near the output cube itself regardless of size. Sky fibers are excluded (objects_only), explicit x/y limits pin the extent, spaxels can sit on a rectangular or hexagonal lattice, DAR shifts each plane, and a full 3-axis WCS (AWAV wavelength) is written.",
 "combine": "Each exposure's fibers are shifted by its offset (from the offsets file, or white-light-centroid auto-registration scaled to the first frame) and flux-scaled; wavelength coverage is harmonised to the common overlap (resampling only when samplings differ); all fibers are concatenated into combined_rss.fits with traces renumbered and sky flags carried — a normal RSS any cube build accepts.",
 "illum": "A twilight/sky illumination correction: the relative throughput of each fiber under uniform illumination, applied multiplicatively. With model=smooth the correction is a fitted factorised surface t = a_f * g(x) * V(slit, x) whose components average thousands of pixels, so the correction's own measurement noise no longer amplifies low-throughput edge fibers; its residual scatter is propagated into the variance, fibers under min_throughput are flagged rather than boosted, and an optional Wiener shrinkage bounds the variance where the model is uncertain.",
 "crosstalk": "Wing cross-talk correction from a pinhole frame: each isolated pinhole trace is traced and its cross-dispersion profile recorded per dispersion bin, defining one slit zone (nearest pinhole in y, symmetric about the trace). Fiber positions come from the extraction trace; integrating a source fiber's zone profile over its neighbours' apertures gives the contamination fraction as a function of separation, reaching max_dist (or automatically to where the wings fall below wing_floor). Per column the banded system (I+C) F_true = F_meas is solved (or first-order subtracted), removing the flux each fiber's wings deposited in its neighbours while returning the flux it lost to them.",
 "paths": "Not an algorithm — the file locations every stage shares (input, output, fiber map, arc, manifest).",
 "qa": "After each stage, simple per-product metrics (median level, S/N, counts) are collected into qa_report.json; a robust z-score across frames flags outliers.",
}


#: prose for the non-stage pages
PAGE_META = OrderedDict([
 ("overview", dict(title="overview — the guided tour",
    body=None)),                       # filled from gui_help_text() at render
 ("tab: project", dict(title="Project tab", sections=["paths"],
    desc="Where a reduction begins: the config file plus the three locations "
         "everything else uses (raw input folder, output folder, fiber map), "
         "frame-type detection and the target bundles.")),
 ("tab: stages_files", dict(title="Stages & Files tab", sections=[],
    desc="Choose which pipeline stages run and provide the extra files they "
         "need. A stage left unticked is skipped and its Parameters page is "
         "read-only; the file panel turns red where something is missing.")),
 ("tab: parameters", dict(title="Parameters tab", sections=[],
    desc="Every parameter of every stage, grouped per stage in run order, "
         "each with inline one-line help (also written as comments into the "
         "YAML). Stage pages start with WHEN/NEEDS/OUTPUT/ISSUES/TIPS; four "
         "action buttons live here (Preview per stage, cube ETA, the cube "
         "picker and the combine dialog). Edits are committed by Save all, "
         "or automatically when a Run/Preview starts.")),
 ("tab: run", dict(title="Run tab", sections=[],
    desc="Execute the ticked stages over every science frame on a worker "
         "thread, with live Log output. ONE TASK AT A TIME: while anything "
         "runs, every other launch button is disabled and a click on a "
         "reachable action answers '! busy …' in the Log.")),
 ("tab: status", dict(title="Status tab", sections=[],
    desc="Per-frame × per-stage progress read from the product store.")),
 ("tab: qa", dict(title="QA tab", sections=["qa"],
    desc="Per-frame/stage statistics from qa_report.json with OUTLIER flags "
         "from a robust z-score.")),
 ("tab: display", dict(title="Display tab", sections=[],
    desc="Quick-look viewer for any FITS: 2-D images with row/column click "
         "plots, cubes with white-light/brightest/channel views, a "
         "wavelength slider with step/play/stop buttons (◀◀ ◀ ■ ▶ ▶▶) "
         "and spaxel spectra, log/linear scales, "
         "colormaps, colorbar, gridlines, zoom, and a Gaussian line fit. "
         "Read-only, so it works even while a run is going.")),
 ("tab: help", dict(title="Help tab", sections=[],
    desc="This topic browser.")),
 ("dialog: combine", dict(title="Frame-Combination dialog", sections=["combine"],
    desc="Opened by 'Combine dithered frames…': the detected reduced frames "
         "(most-reduced product per frame, telluric-corrected first) in a "
         "multi-select list, a per-selected-frame offsets table prefilled "
         "from an offsets file found in the product folder, and the manual/"
         "auto registration choice. Output is combined_rss.fits ONLY; build "
         "its cube from the cube picker, where it is listed first.")),
 ("dialog: cube_picker", dict(title="Cube-Construction picker", sections=["cube"],
    desc="Opened by 'Build cube(s) from RSS…': the detected reduced RSS "
         "frames (combined_rss.fits first) in a multi-select list plus "
         "Add files…; one cube is built per selected frame with the "
         "current cube parameters.")),
])

#: which config sections each interactive window edits
WINDOW_SECTIONS = {
    "window: extract": ["extract"], "window: wavecal": ["wavecal"],
    "window: skysub": ["skysub"], "window: flatnorm": ["flatnorm", "illum"],
    "window: fluxcal": ["fluxcal", "telluric"], "window: stdcor": ["stdcor"],
    "window: cosrem": ["cosrem"],
    "window: contamination": [],
}
WINDOW_TITLES = {
    "window: extract": "Spectral Extraction window",
    "window: wavecal": "Wavelength Calibration windows (Identify / Reidentify / Dispcor)",
    "window: skysub": "Sky Subtraction windows (Steps 1–4)",
    "window: flatnorm": "Flat-Field Normalization window",
    "window: fluxcal": "Flux Calibration window",
    "window: stdcor": "Standard-Star Correction window",
    "window: cosrem": "Cosmic Ray Removal window",
    "window: contamination": "Contamination Map window (from Spectral Extraction)",
}

#: windows with their own description instead of a stage's notes
WINDOW_TEXT = {
    "window: contamination": [
        ("when", "After tracing, to choose aperture widths over the slit and the wavelength "
                 "range from the light the neighbouring fibers put into each aperture. Either "
                 "set a half-width and read the contamination it gives, or set a contamination "
                 "and read the half-width it allows. Open it with Contamination map… in the "
                 "Spectral Extraction window, or run 'fibra contam' for the same tables and "
                 "map without a window."),
        ("needs", "The trace flat and its traces (Update in the extraction window). When the "
                  "extraction subtracts a background (apall fit or 2D surface), the flat is "
                  "measured after the same subtraction."),
        ("output", "On Close: the apertures in the extraction window and its aperture table "
                   "(apertures.csv, set as extract.aperture_file), the config saved, and the fit "
                   "table, per-fiber table, cumulative curves, section table and a PNG of the "
                   "map. Cancel closes without applying."),
        ("algorithm", "The flat is first corrected with the extraction's background, if any: a 2D "
                      "surface is subtracted from the frame, or the apall polynomial of every fiber "
                      "is evaluated from its sample rows and subtracted inside that fiber's window. "
                      "Cross-cuts are taken along the dispersion, each the median of 41 columns; "
                      "a cut with less than 5% of the signal of the brightest cut, or with fewer "
                      "than 95% of the traces fitted, is dropped. Every trace is fitted in each cut "
                      "with a Gaussian plus a constant inside +-half the median trace pitch. A fit "
                      "more than 1.4 times wider than the cut's median width is refitted with a "
                      "straight-line background (a fiber beside a gap or at a slit end), and limited "
                      "to 1.8 times the median if it is still wider. For an aperture of half-width w "
                      "about the fitted centre, the contamination is the Gaussian flux of the three "
                      "neighbours on each side inside the aperture over all Gaussian flux inside it; "
                      "the neighbours' extended wings are not modelled, so the value is a lower bound. "
                      "The enclosed light is the fiber's Gaussian flux inside the aperture times the "
                      "cut's core fraction (summed Gaussian flux over all the light in the cut). With "
                      "'set contamination', a section's half-width is the largest whose median "
                      "contamination over its fibers and cuts stays below the limit, interpolated "
                      "between 0.25 px grid widths and rounded down to 0.05 px; the map shows the "
                      "same quantity for every fiber and cut."),
        ("tips", "Sections near gaps in the slit or at the slit ends usually allow wider apertures. "
                 "Compare 'deblend neighbours' on and off: the two bracket the contamination from "
                 "the neighbours' cores. The per-fiber table gives fit_flag 1 or 2 where a wide fit "
                 "was refitted."),
    ],
}


def _param_block(section):
    rows = collect_config_parameters().get(section, [])
    if not rows:
        return ""
    w = max(len(n) for n, *_ in rows)
    out = [f"PARAMETERS  (config section '{section}')"]
    for n, t, d, ds in rows:
        head = f"  {n.ljust(w)}  ({t}, default {d})"
        out.append(head)
        for line in _wrap(ds, 66):
            out.append(f"  {' ' * w}    {line}")
    return "\n".join(out)


def _wrap(text, width):
    words, line, out = str(text).split(), "", []
    for w_ in words:
        if len(line) + len(w_) + 1 > width:
            out.append(line)
            line = w_
        else:
            line = (line + " " + w_).strip()
    if line:
        out.append(line)
    return out or [""]


def _controls_block(page, labels):
    docs = CONTROL_DOCS.get(page, {})
    out = ["CONTROLS"]
    for lab in labels:
        d = docs.get(lab, "")
        out.append(f"  {lab}")
        for line in _wrap(d, 66):
            out.append(f"      {line}")
    return "\n".join(out)


def _page_labels():
    """{page: [labels]} with dynamic extras added and app/display labels
    routed onto their tab/dialog pages."""
    raw = collect_widget_controls()
    pages = OrderedDict((k, list(v)) for k, v in raw.items()
                        if not k.startswith("_"))
    for k, extra in DYNAMIC_EXTRAS.items():
        if k.startswith("window"):
            pages[k] = sorted(set(pages.get(k, [])) | set(extra))
    routed = {}
    for src in ("_app", "_display"):
        labs = set(raw.get(src, [])) | set(DYNAMIC_EXTRAS.get(src, []))
        for lab in labs:
            pg = APP_PAGE_OF_LABEL.get(lab)
            routed.setdefault(pg or "?", []).append(lab)
    for pg, labs in routed.items():
        if pg != "?":
            pages.setdefault(pg, [])
            pages[pg] = sorted(set(pages[pg]) | set(labs))
    pages["?"] = sorted(routed.get("?", []))     # unmapped → completeness fail
    return pages


def topics():
    """Ordered (key, title) list for the Help tab's topic browser."""
    from .pipeline import STAGE_META
    out = [("overview", PAGE_META["overview"]["title"])]
    out += [(k, PAGE_META[k]["title"]) for k in PAGE_META if k != "overview"]
    out += [(k, WINDOW_TITLES[k]) for k in WINDOW_SECTIONS]
    for sec in collect_config_parameters():
        out.append((f"stage: {sec}", f"stage: {sec}"))
    out += [("cli", "command line (fibra …)"),
            ("files", "products & file suffixes")]
    return out


def render_page(key):
    """One IRAF-style help page as plain text."""
    from .gui.base import STAGE_DOCS
    pages = _page_labels()
    if key == "overview":
        from .gui.app import gui_help_text
        return gui_help_text()
    if key in PAGE_META:
        m = PAGE_META[key]
        parts = [m["title"].upper(), "", *_wrap(m["desc"], 76), ""]
        if pages.get(key):
            parts += [_controls_block(key, pages[key]), ""]
        for sec in m.get("sections", []):
            parts += [_param_block(sec), ""]
        return "\n".join(parts)
    if key in WINDOW_SECTIONS:
        secs = WINDOW_SECTIONS[key]
        parts = [WINDOW_TITLES[key].upper(), ""]
        if key in WINDOW_TEXT:
            for tag, text in WINDOW_TEXT[key]:
                parts += [tag.upper(), *("  " + l for l in _wrap(text, 74)), ""]
            parts += [_controls_block(key, pages.get(key, [])), ""]
            return "\n".join(parts)
        d = STAGE_DOCS.get(secs[0], {})
        for tag in ("when", "needs", "output", "issues", "tips"):
            if d.get(tag):
                parts += [tag.upper(), *("  " + l for l in _wrap(d[tag], 74)), ""]
        if ALGO.get(secs[0]):
            parts += ["ALGORITHM", *("  " + l for l in _wrap(ALGO[secs[0]], 74)), ""]
        parts += [_controls_block(key, pages.get(key, [])), ""]
        for sec in secs:
            parts += [_param_block(sec), ""]
        return "\n".join(parts)
    if key.startswith("stage: "):
        sec = key.split(": ", 1)[1]
        d = STAGE_DOCS.get(sec, {})
        parts = [f"STAGE: {sec}".upper(), ""]
        for tag in ("when", "needs", "output", "issues", "tips"):
            if d.get(tag):
                parts += [tag.upper(), *("  " + l for l in _wrap(d[tag], 74)), ""]
        if ALGO.get(sec):
            parts += ["ALGORITHM", *("  " + l for l in _wrap(ALGO[sec], 74)), ""]
        parts += [_param_block(sec)]
        return "\n".join(parts)
    if key == "cli":
        return CLI_PAGE
    if key == "files":
        return _files_page()
    return f"(no help page for {key!r})"


CLI_PAGE = """COMMAND LINE

  fibra init <config.yaml> [--instrument NAME]
      Write a default config for the instrument.
  fibra setup <config.yaml>
      Scan the input folder, type every frame (bias/flat/arc/science/...)
      and write the manifest — the CLI twin of 'Detect frame types'.
  fibra masters <config.yaml> --type bias|dark|flat|arc [--frames ...]
      [--method median|mean|sum] [--reject sigclip|none] [--scale ...]
      [--detproc] [--update-config]
      Combine raw frames of one type into a master calibration.
  fibra run <config.yaml> [--stage a,b,c] [--only STAGE] [--from STAGE]
      [--reuse] [--force] [--sample N]
      The batch runner. --only/--from seed each frame from the NEAREST
      valid upstream product (the log notes stages skipped over).
  fibra tune <stage> <config.yaml> [input]
      Open a stage's interactive tuner (the GUI Preview buttons call this).
  fibra contam <config.yaml> [--flat F] [--cuts 15] [--slit-sections 4]
      [--lambda-sections 3] [--width W | --contamination T [--per-fiber]
      [--max-width W]] [--threshold 5] [--no-fold] [--deblend] [--core-only]
      [--apply] [--out DIR]
      Contamination map from the trace flat, after the extraction's background
      subtraction if one is set: fit every trace in cross-cuts, print the
      section table and write contamination_*.csv/.npz and contamination_map.png.
      --width sets one half-width and reports the contamination; --contamination
      gives each section (or with --per-fiber each fiber) the largest
      half-width below it. --apply writes apertures_contam.csv and sets
      extract.aperture_file.
  fibra cube <config.yaml> <rss1> [<rss2> ...] [--out path]
      Build one cube per given reduced RSS with the config's cube
      parameters (combined_rss.fits is a valid input).
  fibra gui [config.yaml]
      Start this application.
"""


def _files_page():
    from .pipeline import STAGE_META
    out = ["PRODUCTS & FILE SUFFIXES", "",
           "Every stage writes '<frame><suffix>.fits', stamped with its",
           "provenance key (FIBRKEY) so later runs can safely reuse it.", ""]
    for stage, (kind, suffix, _) in STAGE_META.items():
        out.append(f"  {suffix + '.fits':<16} {kind:<9} written by {stage}")
    out += ["", "  combined_rss.fits   rss      Frame Combination (dialog / run hook)",
            "  combined_rss_cube.fits / <rss>_cube.fits   cube per picked RSS",
            "  master_<type>.fits  image    fibra masters",
            "  combine_offsets.txt          offsets written by the combine dialog",
            "  qa_report.json               per-stage QA metrics",
            "  (typing manifest)            frame types from Detect / fibra setup"]
    return "\n".join(out)


def verify_completeness():
    """Machine check that the help really is IRAF-complete. Returns a list of
    problems (empty = good): undocumented controls, doc entries for labels
    that no longer exist, unrouted app labels, parameters without inline help,
    stages without an ALGORITHM text, and unrenderable topics."""
    problems = []
    pages = _page_labels()
    for pg, labs in pages.items():
        if pg == "?":
            for lab in labs:
                problems.append(f"unrouted app/display label: {lab!r}")
            continue
        docs = CONTROL_DOCS.get(pg, {})
        for lab in labs:
            if not docs.get(lab):
                problems.append(f"{pg}: control {lab!r} has no description")
        for lab in docs:
            if lab not in labs:
                problems.append(f"{pg}: stale description for {lab!r}")
    for sec, rows in collect_config_parameters().items():
        for n, t, d, ds in rows:
            if not ds:
                problems.append(f"parameter {sec}.{n} has no inline help")
        if sec not in ALGO:
            problems.append(f"stage {sec!r} has no ALGORITHM text")
    for k, _t in topics():
        try:
            if len(render_page(k)) < 40:
                problems.append(f"page {k!r} renders too short")
        except Exception as e:
            problems.append(f"page {k!r} failed to render: {type(e).__name__}: {e}")
    return problems
