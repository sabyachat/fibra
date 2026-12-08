"""
fibra.gui.base
-----------------
The contract that unifies interactive and bulk processing.

An interactive shell never owns the algorithm and never owns the parameters'
"truth": it borrows a pure core and a config section, lets the user tune, and on
*accept* writes the chosen values back into the :class:`ReductionConfig` and
saves it.  Bulk mode then re-reads that config and runs the same core headlessly.

Subclasses implement ``build()`` (draw widgets) and ``collect()`` (return the
current parameter dict).  ``commit()`` does the persist step for everyone.
"""

from __future__ import annotations

import os
from typing import Any

from ..config import ReductionConfig

_PRESS_BUTTON = None


def _press_button_class():
    """matplotlib Button that acts when the mouse button goes DOWN on it.

    matplotlib's own Button acts only when the press AND the release both
    land inside the button, so a click whose pointer moved off the button
    before the release did nothing -- the buttons "did not always react".
    This one acts on the press, with any mouse button, and first releases a
    mouse grab left over from an earlier press whose release never arrived
    (otherwise matplotlib refuses the new grab and drops the click)."""
    global _PRESS_BUTTON
    if _PRESS_BUTTON is not None:
        return _PRESS_BUTTON
    from matplotlib.widgets import Button as _MplButton

    class PressButtonCls(_MplButton):
        def _click(self, event):
            if not self.eventson or self.ignore(event):
                return
            try:
                inside = self.ax.contains(event)[0]
            except Exception:
                inside = False
            if not inside:
                return
            canvas = event.canvas
            g = getattr(canvas, "mouse_grabber", None)
            if g is not None:
                try:
                    canvas.release_mouse(g)
                except Exception:
                    pass
            self._observers.process("clicked", event)

        def _release(self, event):
            return                       # the press already acted

    _PRESS_BUTTON = PressButtonCls
    return _PRESS_BUTTON


def mouse_kind(event):
    """'primary' or 'secondary' for a mouse event, else None.

    secondary = right click. On macOS it can arrive as button 3 or as button
    2: matplotlib's Tk backend swaps 2 and 3 on macOS for old Tk versions,
    and Tk 8.6.11 or later already reports the right button as 3, so there
    the swap turns a right click into button 2 (middle). A control-click
    (the macOS right click on a single-button mouse or trackpad) also counts.
    No fibra window uses the middle button, so 2 is taken as right."""
    b = getattr(event, "button", None)
    try:
        b = int(getattr(b, "value", b) or 0)
    except (TypeError, ValueError):
        return None
    mods = getattr(event, "modifiers", None) or set()
    key = str(getattr(event, "key", "") or "")
    ctrl = ("ctrl" in mods) or ("control" in key) or key.startswith("ctrl")
    if b in (2, 3) or (b == 1 and ctrl):
        return "secondary"
    if b == 1:
        return "primary"
    return None


def PressButton(*args, **kwargs):
    """Drop-in for ``matplotlib.widgets.Button`` that acts on mouse-down (see
    ``_press_button_class``). Every fibra tuner window uses it."""
    return _press_button_class()(*args, **kwargs)


# Human-readable names for pipeline stages / config sections.  Used for the
# interactive matplotlib window titles, the main-app tab and checkbox labels,
# and log messages, so the same wording appears everywhere.  Keys not listed
# fall back to the raw key via :func:`stage_title`.
STAGE_TITLES = {
    "paths":     "Paths",
    "detproc":   "Detector Processing",
    "combine":   "Frame Combination",
    "imcombine": "Image Combination",
    "cosrem":    "Cosmic Ray Removal",
    "traceflex": "Trace Flexure Correction",
    "extract":   "Spectral Extraction",
    "wavecal":   "Wavelength Calibration",
    "flatfield": "Flat Fielding",
    "flatnorm":  "Flat-Field Normalization",
    "illum":     "Illumination Correction",
    "flexure":   "Wavelength Flexure Correction",
    "skysub":    "Sky Subtraction",
    "stdcor":    "Standard-Star Correction",
    "fluxcal":   "Flux Calibration",
    "telluric":  "Telluric Correction",
    "cube":      "Cube Construction",
}


def stage_title(stage: str) -> str:
    """Human-readable title for a stage/section key (falls back to the key)."""
    return STAGE_TITLES.get(stage, stage)


def name_window(fig, stage: str, sub: str = None) -> str:
    """Title an interactive matplotlib window with the stage's proper name,
    plus an optional sub-name when a stage opens more than one window
    (e.g. ``Sky Subtraction — Step 1: Spatial Zoning``).  Safe under
    non-GUI backends (Agg): the title is still recorded where supported."""
    title = stage_title(stage) + (f" — {sub}" if sub else "")
    try:
        fig.canvas.manager.set_window_title(title)
    except Exception:
        pass
    return title


def ellipsize(text: str, limit: int = 60) -> str:
    """Middle-ellipsize a long string (typically a path) so it fits a fixed
    box without overflowing into neighbouring widgets."""
    text = str(text)
    if len(text) <= limit or limit < 5:
        return text
    keep = limit - 1
    head = keep // 2
    return text[:head] + "…" + text[-(keep - head):]


# Per-stage usage guidance shown at the top of each Parameters sub-tab and in
# the Help tab: when the stage runs, what it needs, what it writes, the usual
# failure modes, and how to pick its key parameters.  Keys match the config
# sections / chain stages; :func:`stage_doc_text` formats an entry.
STAGE_DOCS = {
    "paths": dict(
        when="First thing after opening a config — everything else reads these.",
        needs="Input folder of raw FITS, an output folder, and the fiber-map CSV "
              "(one row per fiber: trace, sky_x, sky_y, Type object/sky).",
        output="Config entries only; no data product.",
        issues="A stale fibermap path is the classic trap: RSS products carry the "
               "map they were extracted with, so pointing at a new CSV only takes "
               "effect once you re-run Spectral Extraction.",
        tips="Set paths.fibermap before extracting anything; use 'Detect frame "
             "types' on the Project tab to bind the flat/arc automatically."),
    "detproc": dict(
        when="Stage 1 of the chain — first thing done to every raw frame.",
        needs="Raw science FITS; optional master bias / dark / bad-pixel mask "
              "(build them with `fibra masters --type bias|dark`).",
        output="<frame>_proc.fits — overscan/bias/dark-corrected image with "
               "variance and mask planes.",
        issues="A frame that comes out rotated/flipped means detproc.orient is "
               "wrong for this instrument; missing bias/dark simply skips that "
               "correction (no error).",
        tips="Leave gain/ron at 0 to take them from the FITS header; set orient "
             "so dispersion runs along columns and fibers along rows."),
    "cosrem": dict(
        when="Stage 2, after Detector Processing and before extraction.",
        needs="One _proc frame (analytical mode) or several dithered frames of "
              "the same field (temporal stacking mode).",
        output="<frame>_cr.fits — cosmic-ray-cleaned image.",
        issues="Too-aggressive settings eat fiber cores: if traces look chewed "
               "after extraction, raise sigclip / the edge-contrast limit.",
        tips="Start sigclip≈5 and fiber width ≈ the trace FWHM in pixels; the "
             "preview shows the rejection mask so you can see what it removes."),
    "traceflex": dict(
        when="Before extraction, after Cosmic Ray Removal: the traces of an "
             "on-sky frame move against the flat traces (flexure).",
        needs="The trace flat; its profile model (joint_glprofile.npz) is "
              "built once and cached. Sky emission lines in the frame.",
        output="<frame>_tflex.fits — the image with the measured offset, the "
               "expected cross-talk and the decision in its header (TRREG*), "
               "and <frame>_tracereg.csv with each fiber's width ratio.",
        issues="Frames without sky lines (flats, short exposures) report 'no "
               "sky lines' and pass unchanged. Without a terminal, apply 'ask' "
               "decides like 'auto'.",
        tips="Look at the expected cross-talk the log reports for the offset: "
             "it is computed from the flat model for your extraction method. "
             "Fibers flagged by the width check can be excluded or given a "
             "small aperture in the aperture table."),
    "extract": dict(
        when="Stage 3 — turns 2-D frames into fiber spectra; every later stage "
             "works on its RSS, so tune this one first and carefully.",
        needs="Fiber-map CSV (paths.fibermap) and a trace source: the flat "
              "(recommended) or the science frame itself.",
        output="rss_<frame>.fits — fibers × wavelength array with variance, mask "
               "and the fiber map embedded.",
        issues="Traced-fiber count ≠ CSV rows is the common failure: tighten the "
               "y-low/y-high search window, tune the find_peaks boxes, or pin the "
               "count with 'n fibers'. Products keep the map used at extraction "
               "time, so re-extract after changing the CSV.",
        tips="Press Update (re-trace) after every knob change and Inspect a "
             "column to check aperture placement before Extract RSS."),
    "flatfield": dict(
        when="Stage 4 — applies the normalized flat + illumination correction "
             "to each science RSS (configured on the Flat-Field Normalization "
             "and Illumination Correction pages).",
        needs="An extracted flat RSS (rss_<flat>.fits).",
        output="<frame>_ff.fits — flat-fielded RSS.",
        issues="Structure left along wavelength means the flat model order is "
               "too low; wiggles mean too high.",
        tips="Tune on one spatial row in the preview, then Apply to All."),
    "flatnorm": dict(
        when="Half of Flat Fielding (stage 4): removes the flat lamp's spectral "
             "shape so only pixel/fiber response remains.",
        needs="Extracted flat RSS.",
        output="The normalized flat used to build <frame>_ff.fits.",
        issues="Model order too high chases noise and imprints wiggles on the "
               "science spectra; too low leaves the lamp colour in.",
        tips="Raise the order until the residual is flat, stop at the first "
             "sign of ringing; 'Save & Next' walks the rows. In the standard "
             "target=flat mode, flat frames themselves stop after this stage "
             "(a lamp exposure is never wavelength-calibrated or "
             "sky-subtracted)."),
    "illum": dict(
        when="The other half of Flat Fielding: fiber-to-fiber throughput.",
        needs="The same extracted flat (or a twilight/sky flat).",
        output="Per-fiber illumination factors folded into <frame>_ff.fits.",
        issues="Dome flats can differ from on-sky illumination — a visible "
               "fiber-to-fiber pattern in sky residuals points here.",
        tips="Defaults are fine for most data; only tune if the pattern shows."),
    "wavecal": dict(
        when="Stage 5, after Flat Fielding.",
        needs="An extracted arc RSS (paths.arc) and a line list "
              "(wavecal.linelist) matching the lamp.",
        output="<frame>_wcal.fits — RSS with a wavelength array; the solution "
               "is refit per aperture from the reference one.",
        issues="Few identified lines → lower min_snr or raise the target line "
               "count; a bad initial dispersion guess (cdelt) derails the "
               "automatic identification.",
        tips="Identify on a middle reference aperture, watch the RMS at each "
             "of the three stages (Identify → Reidentify → Dispcor); fit order "
             "3–5 is typical."),
    "flexure": dict(
        when="Stage 6 — per-frame wavelength touch-up from sky lines.",
        needs="flexure.sky_lines: 2–3 bright sky wavelengths inside your range.",
        output="<frame>_flex.fits — RSS with the rigid shift applied.",
        issues="No listed line inside the wavelength range → the stage is a "
               "no-op (that is by design, not an error).",
        tips="Strong OH lines or [OI] 5577/6300 work well in the optical."),
    "skysub": dict(
        when="Stage 7, after wavelength calibration/flexure.",
        needs="A fiber map whose sky fibers are marked (Type=sky). 'sky "
              "fibers? No' falls back to one global sky model.",
        output="<frame>_ss.fits — sky-subtracted RSS.",
        issues="Old products carry the fiber map they were extracted with; the "
               "configured CSV wins only when its fiber count matches the RSS — "
               "otherwise re-extract. Zones with few sky fibers automatically "
               "pool the full sky set for their master sky.",
        tips="Step 1: ~4 zones, min sky/zone ~6; NT is signed by sky_x and each "
             "sky bundle is spread over all zones — accept when the histogram "
             "looks balanced. Steps 2–4 set per-zone continuum/sky-line orders."),
    "stdcor": dict(
        when="Standard-star frames only (Reduction target = standard); science "
             "targets skip it.",
        needs="The standard's sky-subtracted RSS + the fiber map (positions).",
        output="<frame>_std1d.fits — the 1-D standard spectrum (side product; "
               "the RSS chain is not advanced).",
        issues="A faint standard breaks the Moffat fit — enlarge the radius / "
               "n_bins; check the growth curve converges.",
        tips="moffat_beta 2–3 suits most seeing; verify the FWHM track is "
             "smooth with wavelength."),
    "fluxcal": dict(
        when="Stage 8 on science frames, once a standard has been reduced "
             "through Standard-Star Correction.",
        needs="The _std1d spectrum and its catalog reference "
              "(fluxcal.catalog).",
        output="<frame>_fluxcal.fits — RSS in physical flux units.",
        issues="Wrong catalog star (or magnitudes vs flux mix-ups) gives a "
               "tilted spectrum; the sensitivity function extrapolates badly "
               "past its ends — trim to the standard's coverage.",
        tips="In the preview, add/remove knots until the sensitivity curve is "
             "smooth through the points, rejecting outlier bins. The tuner "
             "opens a companion 'Catalog & Observation' window with Tier-0's "
             "panels: observed F_nu (raw and extinction-corrected), the "
             "catalog F_lambda profile, and the catalog F_nu on a log scale, "
             "each with the sampled band points marked — the catalog values "
             "behind every sensitivity point. Click near a point in the fit "
             "or residual panel to remove/restore it by hand."),
    "telluric": dict(
        when="Stage 9, after flux calibration (red-side data mainly).",
        needs="telluric.bands wavelength windows inside your coverage.",
        output="<frame>_tell.fits — telluric-corrected RSS.",
        issues="Bands outside the wavelength range are skipped silently.",
        tips="The default A/B-band windows suit optical spectra; add water "
             "bands only if you actually cover them."),
    "cube": dict(
        when="Last stage — resamples the RSS onto a spatial grid. The 'Build "
             "cube(s) from RSS…' button opens a picker of the detected reduced "
             "frames (combined_rss.fits first) and builds one cube per "
             "selected frame — e.g. an individual frame AND the combined one "
             "in a single go (or `fibra cube <cfg> <rss…>`).",
        needs="Fiber positions from the fiber map; DAR atmosphere parameters "
              "(temperature/pressure/water vapour) and the plate scale.",
        output="<frame>_cube.fits — the 3-D data cube, one per science frame "
               "(individual; combining is a separate opt-in step), with a full "
               "WCS: an AWAV wavelength axis so ds9's cube slider shows "
               "wavelength, and arcsec spatial axes (RA/Dec with "
               "celestial_wcs).",
        issues="Use 'Estimate cube time…' before committing — it also reports "
               "the expected peak memory (the reconstruction streams wavelength "
               "chunks, so memory ≈ the output cube itself); a wrong plate "
               "scale mis-corrects DAR.",
        tips="Do a quick-look with large spaxels first, then the final "
             "sampling once everything upstream is accepted. The grid covers "
             "object fibers only by default (objects_only), x_min/x_max/"
             "y_min/y_max pin the spatial extent exactly, and pixel_shape "
             "switches the spaxel lattice between rectangle and hexagon "
             "(hexagon needs method: gaussian)."),
    "combine": dict(
        when="Optional side task, not part of the per-frame chain: register and "
             "stack 2+ reduced, dithered exposures of the same field into ONE "
             "combined RSS. The 'Combine dithered frames\u2026' button opens a "
             "dialog that detects the reduced frames in the product folder "
             "(telluric-corrected first) — select any number, add others, and "
             "enter each frame's offset (prefilled from an offsets file found "
             "in the folder).",
        needs="Two or more reduced RSS files. Non-matching wavelength coverage "
              "is handled automatically: the overlapping range is selected, and "
              "only mismatched samplings are resampled (onto the first "
              "exposure's grid, with a note). method=manual reads one "
              "'x_offset y_offset [flux_scale]' row per exposure (arcsec) from "
              "offsets_file; method=auto derives offsets and relative flux "
              "scales from each exposure's white-light centroid.",
        output="combined_rss.fits ONLY — every exposure's fibers, shifted and "
               "scaled, sky flags carried, NCOMBINE (and WAVETRIM when the "
               "wavelengths were harmonized) in the header. Build its cube "
               "from the Cube page's picker, where it appears first.",
        issues="A row-count mismatch in offsets_file, a missing embedded fiber "
               "map, or differing wavelength grids abort with a message in the "
               "Log. astrometry_file overrides the fiber positions: a shared "
               "table (CSV 'x y' or 'trace x y', or a 1-HDU FITS bintable) "
               "still needs offsets/auto; a FITS with one table HDU per "
               "exposure gives absolute registered positions, so zero offsets "
               "are then fine.",
        tips="auto scales every exposure to the first — put the best one first; "
             "for manual, offsets are what you must ADD to an exposure's fiber "
             "positions to align it with the first."),
}


def stage_doc_text(section: str) -> str:
    """Format a STAGE_DOCS entry as the multi-line guidance block used at the
    top of a Parameters sub-tab (empty string for unknown sections)."""
    d = STAGE_DOCS.get(section)
    if not d:
        return ""
    return ("WHEN    " + d["when"] + "\n"
            "NEEDS   " + d["needs"] + "\n"
            "OUTPUT  " + d["output"] + "\n"
            "ISSUES  " + d["issues"] + "\n"
            "TIPS    " + d["tips"])


class InteractiveStage:
    #: config section name this GUI edits, e.g. "extract"
    section: str = ""

    def __init__(self, config: ReductionConfig):
        self.config = config

    # -- to be provided by subclasses ----------------------------------
    def build(self):  # draw widgets, wire callbacks
        raise NotImplementedError

    def collect(self) -> dict[str, Any]:  # current parameter values
        raise NotImplementedError

    # -- shared behaviour ----------------------------------------------
    def commit(self, save: bool = True) -> None:
        """Write the tuned parameters back into the config (and persist)."""
        for key, value in self.collect().items():
            try:
                self.config.set(self.section, key, value)
            except KeyError:
                pass  # ignore widget-only values with no config home
        if save:
            self.config.save()

    def run(self):
        """Launch the GUI (blocks until the window is closed).

        When opened from inside another tuner (e.g. a background window launched
        from the extraction window), the Tk main loop is already running and
        ``plt.show()`` returns at once: this object would then lose its last
        reference, its widgets would be garbage-collected and the new window's
        sliders/buttons would stop responding, while the caller's follow-up code
        would run before the user had accepted anything. In that case wait on
        this window with a local Tk loop instead, so the call stays modal."""
        import matplotlib.pyplot as plt
        built = self.build()
        fig = getattr(self, "fig", None) or built
        mgr = getattr(getattr(fig, "canvas", None), "manager", None)
        if mgr is not None and getattr(type(mgr), "_owns_mainloop", False):
            mgr.show()
            win = getattr(mgr, "window", None)
            if win is not None:
                try:
                    win.wait_window()          # returns when this window is destroyed
                except Exception:
                    pass
            return
        plt.show()

    # -- close handling (shared by the matplotlib tuners) ---------------
    def _safe_commit(self) -> None:
        """Commit the current parameters to the config, swallowing any error.

        Used on window close so whatever the user last set in the interactive
        window propagates back to the config (and thus to the main GUI, which
        reloads it when the tuner process exits)."""
        try:
            self.commit(save=True)
        except Exception:
            pass

    def add_close_button(self, fig, axes_rect, *, label="Close",
                         color="mistyrose", commit=True):
        """Add a Close button (and wire the window-manager close) that, by
        default, commits the current parameters before closing."""
        import matplotlib.pyplot as plt
        btn = PressButton(fig.add_axes(axes_rect), label, color=color)

        def _do_close(_event=None):
            if commit:
                self._safe_commit()
            plt.close(fig)

        btn.on_clicked(_do_close)
        if commit:
            fig.canvas.mpl_connect("close_event", lambda _e: self._safe_commit())
        self._close_btn = btn          # keep a reference so the callback survives
        return btn


# ---------------------------------------------------------------------------
# shared status box + text hygiene for the matplotlib tuner windows
# ---------------------------------------------------------------------------
def make_status(fig, rect, *, lines=2, fontsize=8.6):
    """A dedicated OUTPUT BOX for interaction results: a framed strip at
    *rect* (figure coords) that wraps messages to fit and never lets text
    escape the box. Returns ``say(msg, error=False)``.

    Every tuner window routes its results/errors here instead of floating
    ``fig.text`` messages (which overlapped plots and path boxes) or abusing
    the suptitle."""
    import textwrap
    ax = fig.add_axes(list(rect))
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("0.78")
    ax.set_facecolor("#f7f7f1")
    txt = ax.text(0.005, 0.93, "", ha="left", va="top", fontsize=fontsize,
                  color="0.15", family="monospace",
                  transform=ax.transAxes, clip_on=True)

    def say(msg, error=False):
        w_px = fig.get_size_inches()[0] * fig.dpi * rect[2]
        chars = max(24, int(w_px / (fontsize * 0.62)))
        out = textwrap.wrap(str(msg), chars) or [""]
        if len(out) > lines:                     # keep the END (paths/results)
            out = out[-lines:]
            out[0] = "…" + out[0]
        txt.set_text("\n".join(out))
        txt.set_color("darkred" if error else "0.15")
        try:
            fig.canvas.draw_idle()
        except Exception:
            pass

    return say


def clip_textbox(*textboxes):
    """Keep TextBox contents INSIDE their boxes: long paths no longer spill
    across the window (the full value is still stored and can be echoed to
    the status box)."""
    for tb in textboxes:
        try:
            tb.text_disp.set_clip_on(True)
        except Exception:
            pass


def scroll_textbox(*textboxes):
    """Cursor-follow viewport for long TextBox contents (paths): the visible
    window slides so the character under the cursor is always on screen —
    arrow keys / Home / End / clicks scroll the view; the value itself is
    untouched. Implies :func:`clip_textbox`.

    Works by shifting the value Text's x-position (clipped by the box) before
    matplotlib's own ``_rendercursor`` measures it, so the cursor and the
    visible text stay consistent."""
    clip_textbox(*textboxes)

    def _install(tb):
        # the widget's own left inset, captured from where it actually put the
        # value text (constant name varies across matplotlib versions)
        base_x = float(tb.text_disp.get_position()[0])
        orig = tb._rendercursor

        def _autoscroll():
            try:
                fig = tb.ax.get_figure(root=True)
            except TypeError:                     # older matplotlib
                fig = tb.ax.figure
            r = fig._get_renderer() if hasattr(fig, "_get_renderer") else None
            if r is None:
                fig.canvas.draw()
                r = fig._get_renderer()
            disp = tb.text_disp
            full = tb.text
            cur = int(getattr(tb, "cursor_index", len(full)) or 0)
            old_text = disp.get_text()
            disp.set_position((base_x, 0.5))
            disp.set_text(full[:cur])
            w_prefix = disp.get_window_extent(r).width
            disp.set_text(old_text)
            ax_w = tb.ax.get_window_extent(r).width or 1.0
            margin = 10.0                          # px: keep cursor off the edge
            avail = max(12.0, ax_w * (1.0 - base_x) - margin)
            off_px = max(0.0, w_prefix - avail)
            disp.set_position((base_x - off_px / ax_w, 0.5))

        def wrapped():
            try:
                _autoscroll()
            except Exception:
                pass                               # never break typing
            orig()

        tb._rendercursor = wrapped

    for tb in textboxes:
        _install(tb)
