"""
fibra.gui.extract_gui
------------------------
Interactive RSS extractor with a **raw, fully-exposed** fiber detector matched to
:func:`fibra.core.extract.trace_fibres`.

Top: the flat (or science) image with the fitted fiber traces, the inspect
cursor, and the ``[y_low, y_high]`` spatial detection band. Middle: the **summed**
cross-dispersion profile at the inspected column with the apertures (green),
trace centres (blue), and the live ``find_peaks`` detections (red x).

Detection knobs (all live-preview the red peaks; **Update** re-traces):
* **sum cols (nsum)** -- columns summed into the profile (one consistent window);
* **y low / y high** -- the spatial (cross-dispersion) rows find_peaks may search
  (magenta band on the image, dashed lines on the profile); nothing is detected
  outside this window, so fiber-free detector edges are ignored;
* **trace step (px)** -- spacing between the dispersion columns where peaks are
  re-detected while tracking (0 = auto: evenly-spaced columns);
* **n fibers** -- pin the fiber count (keep the brightest N at the reference col);
* **prominence / min distance** -- the two ``scipy.signal.find_peaks`` selectors:
  prominence (how far a peak stands out from the baseline) and the minimum distance
  between fibers (0 = that selector off).

The red markers show *every* peak passing the selectors at the inspected column
(the fiber-count target is applied only at the reference column, so a faint fiber
that is tracked still shows a red cross here). Aperture/inspect sliders (lower,
upper, trace order, inspect col, inspect y, y shift) and the extract method /
trace source / options control the extraction; the sub-pixel flux-weighted
centroid is applied to each peak *after* it is detected (in the core). Extract
writes every tuned parameter back to the config so a headless run reproduces it.

**Per-fiber apertures.** ``Edit apertures`` turns the profile panel into an
editor: click an aperture to select it, drag its lower or upper edge to widen or
narrow that side (``symmetric`` mirrors the other side), drag its middle to move
the centre off the trace. With ``per-λ knots`` on, each edit is stored as a knot
at the inspected column (up to 50 per fiber; the extraction interpolates between
knots), otherwise it applies at every wavelength; ``Same aperture at all λ``
collapses the knots of the selected fiber (or of every fiber) with one click.
``Contamination map…`` sets the apertures by sections of the slit and the
wavelength range from the contamination measured on the flat. Tables can be loaded
(``fiber, col, centre, lower, upper`` or the symmetric ``fiber, col, centre,
half``), edited in a text window and are saved as ``apertures.csv`` beside the
products (``extract.aperture_file``). ``aperture-loss corr`` divides every
extracted spectrum by the fraction of the fiber's light the aperture enclosed,
from the pinhole profile chosen with ``Pinhole profile…`` (see
:mod:`fibra.core.aploss`).

Numerics come from :mod:`fibra.core.extract` (``trace_fibres`` /
``detect_column_peaks`` / ``_summed_column`` / ``aperture_geometry_at`` /
``extract_fibres``) and :mod:`fibra.core.aperture`.
"""

from __future__ import annotations

import os
import time
import numpy as np

from ..containers import Image2D
from ..core.aperture import ApertureSet, MAX_KNOTS
from ..config import ReductionConfig
from ..core import extract as cext
from ..core import background as cbg_mod
from ..instrument import get_spectrograph
from .base import InteractiveStage, name_window, ellipsize, make_status

_METHODS = ("boxcar", "optimal", "joint")


class ExtractTuner(InteractiveStage):
    section = "extract"

    def __init__(self, config: ReductionConfig, flat: Image2D, science: Image2D = None,
                 flat_path: str = "", sci_path: str = "", ext: int = 0, out_dir: str = "."):
        super().__init__(config)
        self.flat = flat
        self.science = science
        self.flat_path = flat_path
        self.sci_path = sci_path
        self.ext = int(ext)
        self.out_dir = out_dir or "."
        self.spec = get_spectrograph(config.instrument)
        self.coeffs = None
        self._base_coeffs = None        # trace BEFORE y_shift, so y_shift stays live
        self.active_method = (config.extract.method
                              if config.extract.method in _METHODS else "boxcar")
        self.active_trace_source = (config.extract.trace_source
                                    if config.extract.trace_source in ("science", "flat")
                                    else "science")
        self._w = {}                    # sliders
        self._tb = {}                   # text boxes (find_peaks selectors + target)
        self._trace_coll = None         # single LineCollection for ALL traces (fast)
        self._img_step = 1              # spatial decimation of the displayed image
        self._blitted = False           # a fast profile-blit happened -> settle on release
        # -- per-fiber apertures --
        self.apset: ApertureSet | None = None   # built after the first trace (needs the fiber count)
        self._apedit = False            # profile panel in aperture-edit mode
        self._sel = None                # selected fiber (0-based)
        self._drag = None               # active edge/centre drag
        self._last_motion = 0.0
        self._knot_art = None           # knot markers of the selected fiber on the image
        self._editor = None             # table editor Toplevel

    # -- which frame is traced/displayed (honours the trace-source radio) --
    def _trace_image(self):
        if self.active_trace_source == "science" and self.science is not None:
            return self.science
        return self.flat

    # -- small readers for the text-box knobs (blank/invalid -> default) --
    def _tb_float(self, key, default=0.0):
        try:
            s = self._tb[key].text.strip()
            return float(s) if s else default
        except (KeyError, ValueError):
            return default

    def _tb_int(self, key, default=0):
        try:
            s = self._tb[key].text.strip()
            return int(float(s)) if s else default
        except (KeyError, ValueError):
            return default

    def _selectors(self):
        """The two find_peaks selectors from the text boxes (0 = off)."""
        return dict(prominence=self._tb_float("pp"), distance=self._tb_float("pd"))

    def _nsum(self):
        return int(self._w["nsum"].val) if self._w else int(self.config.extract.nsum)

    def _ywin(self):
        ylo, yhi = int(self._w["ylo"].val), int(self._w["yhi"].val)
        return (ylo, yhi + 1) if yhi <= ylo else (ylo, yhi)

    # -- (re)compute the base trace, honouring EVERY detection knob live --
    def _retrace(self):
        """(Re)compute the base trace from the selected source. Reads the summed
        window, row window, target count and the five find_peaks selectors from the
        widgets; y_shift is applied separately (live). Trace-fit rejection comes
        from the config (no longer a slider)."""
        p = self.config.extract
        kw = cext.trace_params(p)                    # config baseline (incl trace_niterate)
        if self._w:                                  # override with live widget values
            kw["poly_order"] = int(self._w["order"].val)
            kw["nsum"] = self._nsum()
            kw["trace_step"] = int(self._w["tstep"].val)
            ylo, yhi = self._ywin()
            kw["y_low"], kw["y_high"] = ylo, yhi
            kw["n_fibers_target"] = self._tb_int("ntar", 0)
            sel = self._selectors()
            kw["peak_prominence"] = sel["prominence"]
            kw["peak_distance"] = sel["distance"]
            mr = self._tb_float("mrad", 8.0)
            kw["match_radius"] = mr if mr > 0 else 8.0
        self._base_coeffs = cext.trace_fibres(self._trace_image(), **kw)
        self._apply_yshift()

    def _apply_yshift(self):
        ys = float(self._w["yshift"].val) if self._w else float(self.config.extract.y_shift)
        c = np.array(self._base_coeffs, dtype=float, copy=True)
        if c.size:
            c[:, -1] += ys              # rigid spatial offset of every aperture centre
        self.coeffs = c
        self._sync_apset()

    # -- per-fiber aperture set: created after the first trace, kept across re-traces
    def _sync_apset(self):
        nfib = len(self.coeffs) if self.coeffs is not None else 0
        lo = float(self._w["lower"].val) if self._w else float(self.config.extract.lower)
        hi = float(self._w["upper"].val) if self._w else float(self.config.extract.upper)
        if self.apset is not None and self.apset.nfib == nfib:
            self.apset.lower, self.apset.upper = lo, hi
            return
        had = self.apset is not None and not self.apset.is_uniform()
        try:
            base = os.path.dirname(getattr(self.config, "_path", "") or "")
            self.apset = ApertureSet.from_config(self.config.extract, nfib, base_dir=base)
            self.apset.lower, self.apset.upper = lo, hi
        except Exception as e:
            self.apset = ApertureSet(nfib, lo, hi)
            if self._w:
                self.say(f"aperture table not loaded ({e}); using the slider aperture", error=True)
        if had and self._w:
            self.say(f"fiber count changed to {nfib}: per-fiber apertures reloaded from the config")
        if self._sel is not None and self._sel >= nfib:
            self._sel = None

    def _geom_at(self, col=None):
        """(centre rows, lo, hi) of every aperture at the inspected column."""
        c = int(self._w["icol"].val) if col is None else int(col)
        return cext.aperture_geometry_at(self.coeffs, c, self._w["lower"].val, self._w["upper"].val,
                                         clip_neighbours=self.config.extract.clip_neighbours,
                                         apertures=self.apset)

    # -- build -----------------------------------------------------------
    def build(self):
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Slider, RadioButtons, CheckButtons, TextBox
        from .base import PressButton as Button   # acts on mouse-down

        p = self.config.extract
        ny, nx = self.flat.shape
        self.ref_col = nx // 2
        ylo0, yhi0 = cext._resolve_y_range(p.y_low, p.y_high, ny)   # spatial search window

        fig = plt.figure(figsize=(15, 10)); self.fig = fig
        name_window(fig, "extract")
        self.ax_img = fig.add_axes([0.06, 0.73, 0.90, 0.23])
        self.ax_prof = fig.add_axes([0.06, 0.44, 0.90, 0.20])
        fig.suptitle("Spectral Extraction", fontsize=12, fontweight="bold",
                     x=0.06, y=0.985, ha="left")
        fig.text(0.96, 0.985, "parameter help: HOW_TO_RUN.md / main-GUI Parameters tab",
                 ha="right", va="top", fontsize=9, color="0.35")

        disp = self._trace_image().data
        self._img_step = max(1, disp.shape[0] // 700)   # decimate tall frames for speed
        self._img_artist = self.ax_img.imshow(
            disp[::self._img_step, ::self._img_step], origin="lower", aspect="auto",
            cmap="gray", vmax=np.nanpercentile(disp, 99), extent=[0, nx, 0, ny])
        self.inspect_vline = self.ax_img.axvline(self.ref_col, color="cyan", lw=1.0)
        self.y_lo_line = self.ax_img.axhline(ylo0, color="magenta", lw=1.1, ls="--")
        self.y_hi_line = self.ax_img.axhline(yhi0, color="magenta", lw=1.1, ls="--")
        self.ax_img.set_xlabel("dispersion x (px)"); self.ax_img.set_ylabel("spatial y (px)")

        # -- middle slider column (aperture / inspect / row window) --
        # starts a touch lower than the profile panel's x-label so they never touch
        def sax(y):
            return fig.add_axes([0.30, y, 0.22, 0.017], facecolor="whitesmoke")
        self._w["lower"] = Slider(sax(0.390), "lower (px)", -15.0, -1.0, valinit=p.lower)
        self._w["upper"] = Slider(sax(0.364), "upper (px)", 1.0, 15.0, valinit=p.upper)
        self._w["order"] = Slider(sax(0.338), "trace order", 1, 7, valinit=p.trace_order, valstep=1)
        self._w["nsum"]  = Slider(sax(0.312), "sum cols (nsum)", 1, 51, valinit=p.nsum, valstep=1)
        self._w["tstep"] = Slider(sax(0.286), "trace step (px)", 0, max(10, nx // 4),
                                  valinit=p.trace_step, valstep=1)
        self._w["icol"]  = Slider(sax(0.260), "inspect col", 1, nx - 1, valinit=self.ref_col, valstep=1)
        self._w["iy"]    = Slider(sax(0.234), "inspect y", 10, ny - 10, valinit=ny // 2, valstep=1)
        self._w["yshift"] = Slider(sax(0.208), "y shift (px)", -5.0, 5.0, valinit=p.y_shift)
        self._w["ylo"]   = Slider(sax(0.182), "y low", 0, ny - 1, valinit=ylo0, valstep=1)
        self._w["yhi"]   = Slider(sax(0.156), "y high", 1, ny - 1, valinit=yhi0, valstep=1)

        # -- right text-box column: the five find_peaks selectors + target count --
        def tbx(y, label, init):
            ax = fig.add_axes([0.80, y, 0.07, 0.03])
            return TextBox(ax, label, initial=("" if not init else str(init)))
        fig.text(0.855, 0.400, "find_peaks (0 = off)", fontsize=9, ha="center", fontweight="bold")
        self._tb["pp"]   = tbx(0.360, "prominence ", p.peak_prominence or "")
        self._tb["pd"]   = tbx(0.315, "min distance ", p.peak_distance or "")
        self._tb["ntar"] = tbx(0.255, "n fibers ", p.n_fibers_target or "")
        fig.text(0.855, 0.233, "0 = use all detected", fontsize=7, ha="center", color="0.4")
        self._tb["mrad"] = tbx(0.192, "match radius ", p.match_radius or "")
        fig.text(0.855, 0.170, "peak->fiber gate (px)", fontsize=7, ha="center", color="0.4")

        # -- far-left radios + checkboxes --
        ax_method = fig.add_axes([0.015, 0.315, 0.115, 0.085], facecolor="whitesmoke")
        self.rad_method = RadioButtons(ax_method, _METHODS, active=_METHODS.index(self.active_method))
        ax_method.set_title("extract method", fontsize=8)
        ax_tsrc = fig.add_axes([0.015, 0.238, 0.115, 0.062], facecolor="whitesmoke")
        self.rad_tsrc = RadioButtons(ax_tsrc, ("science", "flat"),
                                     active=("science", "flat").index(self.active_trace_source))
        ax_tsrc.set_title("trace source", fontsize=8)
        ax_opts = fig.add_axes([0.015, 0.138, 0.155, 0.080], facecolor="whitesmoke")
        self.chk_opts = CheckButtons(
            ax_opts, ["clip neighbours", "background fit", "aperture-loss corr"],
            [bool(p.clip_neighbours), str(p.background).lower() == "fit",
             bool(getattr(p, "aploss_correct", False))])

        # -- aperture column (between the sliders and the find_peaks boxes) --
        fig.text(0.643, 0.400, "per-fiber apertures", fontsize=9, ha="center", fontweight="bold")
        ax_apchk = fig.add_axes([0.555, 0.347, 0.175, 0.048], facecolor="whitesmoke")
        self.chk_ap = CheckButtons(ax_apchk, ["per-λ knots", "symmetric"], [False, False])
        def abtn(k, label, color="whitesmoke", hover="lightgrey"):
            return Button(fig.add_axes([0.555, 0.3154 - 0.0245 * k, 0.175, 0.023]), label,
                          color=color, hovercolor=hover)
        self.b_apedit = abtn(0, "Edit apertures: off", "lightsteelblue", "cornflowerblue")
        self.b_apload = abtn(1, "Load table…")
        self.b_aptable = abtn(2, "Edit table…")
        self.b_apflat = abtn(3, "Same aperture at all λ", "wheat", "orange")
        self.b_apreset = abtn(4, "Reset aperture(s)", "mistyrose", "lightcoral")
        self.b_pin = abtn(5, "Pinhole profile…")
        self.b_contam = abtn(6, "Contamination map…", "lavender", "plum")


        # -- action buttons --
        self.b_update = Button(fig.add_axes([0.26, 0.093, 0.15, 0.045]), "Update (re-trace)",
                               color="lightsteelblue", hovercolor="cornflowerblue")
        self.b_extract = Button(fig.add_axes([0.43, 0.093, 0.17, 0.045]), "Extract RSS",
                                color="lightgreen", hovercolor="mediumseagreen")
        # two background routes, side by side in the free right-hand slot
        # (the find_peaks text boxes above start at y=0.315, so this row is clear)
        self.b_bg = Button(fig.add_axes([0.62, 0.093, 0.16, 0.045]),
                           "Background: apall…", color="wheat",
                           hovercolor="orange")
        self.b_bgdense = Button(fig.add_axes([0.795, 0.093, 0.175, 0.045]),
                                "Background: dense…", color="lightsteelblue",
                                hovercolor="cornflowerblue")
        self.say = make_status(fig, (0.015, 0.002, 0.965, 0.075), lines=3)
        class _Msg:                      # legacy adapter: msg.set_text -> strip
            def __init__(m, say): m._say = say
            def set_text(m, t): m._say(t)
        self.msg = _Msg(self.say)

        self.b_update.on_clicked(self._on_update)
        self.b_extract.on_clicked(self._on_extract)
        self.b_apedit.on_clicked(self._on_apedit_toggle)
        self.b_apload.on_clicked(self._on_apload)
        self.b_aptable.on_clicked(self._on_aptable)
        self.b_apflat.on_clicked(lambda _e: self._on_flatten(all_fibers=self._sel is None))
        self.b_apreset.on_clicked(self._on_apreset)
        self.b_pin.on_clicked(self._on_pinhole)
        self.b_contam.on_clicked(self._on_contam)
        fig.canvas.mpl_connect("button_press_event", self._on_ap_press)
        fig.canvas.mpl_connect("motion_notify_event", self._on_ap_motion)
        fig.canvas.mpl_connect("key_press_event", self._on_ap_key)
        self.b_bg.on_clicked(self._on_background)
        self.b_bgdense.on_clicked(self._on_background_dense)
        self.rad_method.on_clicked(lambda lbl: setattr(self, "active_method", lbl))
        self.rad_tsrc.on_clicked(self._on_tsrc)
        self.chk_opts.on_clicked(self._toggle_opts)
        # LIVE but THROTTLED: profile-only sliders
        for k in ("icol", "iy", "lower", "upper", "nsum"):
            self._w[k].on_changed(self._on_slider_prof)
        self._w["yshift"].on_changed(self._on_slider_yshift)
        self._w["ylo"].on_changed(self._on_slider_ybounds)
        self._w["yhi"].on_changed(self._on_slider_ybounds)
        # editing a find_peaks selector or the target re-marks the peaks (on Enter)
        for k in ("pp", "pd", "ntar"):
            self._tb[k].on_submit(lambda _t: self._redraw_profile())
        # flush the final frame whenever a drag ends
        fig.canvas.mpl_connect("button_release_event", self._on_release)
        self.add_close_button(fig, [0.12, 0.093, 0.12, 0.045])  # free slot left of Update (was on top of Background: apall)

        self._retrace()                 # honours source / order / nsum / window / find_peaks / y_shift
        self._draw_traces(); self._draw_profile()

    # -- fast redraw: blit only the profile so the image is never re-rendered ---
    def _blit_profile(self):
        """Redraw the profile axes and blit it (~5x faster than a full draw, which
        would re-rasterise the whole image every tick). Falls back to a full draw on
        backends without blit. The image cursor / band / title are refreshed by one
        full render on mouse release (``_on_release``)."""
        self._draw_profile()
        try:
            self.ax_prof.redraw_in_frame()
            self.fig.canvas.blit(self.ax_prof.bbox)
            self._blitted = True
        except Exception:
            self.fig.canvas.draw_idle(); self._blitted = False

    def _full_draw(self):
        self.fig.canvas.draw_idle(); self._blitted = False

    def _on_release(self, _e):
        if self._drag is not None:
            d = self._drag; self._drag = None
            if d["which"] is not None and self.apset is not None:
                self.say(self._ap_desc(d["i"]))
            self._draw_knots(); self._draw_profile(); self.fig.canvas.draw_idle(); self._blitted = False
            return
        # after fast profile blits, settle with one full render so the image cursor,
        # the y-window band, and the title all match the final slider positions
        if self._blitted:
            self._draw_profile(); self.fig.canvas.draw_idle(); self._blitted = False

    # -- aperture geometry (honours clip_neighbours; preview == run) -----
    def _recompute_apertures(self):
        self._sync_apset()
        return self._geom_at()

    def _draw_traces(self):
        """All fiber traces as ONE LineCollection (far faster than N Line2D)."""
        from matplotlib.collections import LineCollection
        nx = self.flat.shape[1]
        xs = np.linspace(0, nx - 1, 40)
        segs = [np.column_stack([xs, np.polyval(c, xs)]) for c in self.coeffs] if len(self.coeffs) else []
        if self._trace_coll is None:
            self._trace_coll = LineCollection(segs, colors="orange", linewidths=0.5, alpha=0.8)
            self.ax_img.add_collection(self._trace_coll)
        else:
            self._trace_coll.set_segments(segs)
        self.inspect_vline.set_xdata([self._w["icol"].val, self._w["icol"].val])

    def _draw_profile(self):
        ny, nx = self.flat.shape
        cens, lo, hi = self._recompute_apertures()
        c = int(self._w["icol"].val)
        src = self._trace_image().data
        prof = cext._summed_column(src, c, self._nsum())          # SUMMED, raw
        self.ax_prof.clear()
        y0, y1 = int(self._w["iy"].val) - 40, int(self._w["iy"].val) + 40
        yy = np.arange(max(0, y0), min(ny, y1))
        self.ax_prof.plot(yy, prof[yy], color="0.25", lw=0.8)
        traces = np.array([np.polyval(cc, c) for cc in self.coeffs]) if len(self.coeffs) else np.array([])
        sel = np.where((cens >= y0) & (cens <= y1))[0] if cens.size else np.array([], int)
        try:
            bg_off = (cext._parse_sample(str(self.config.extract.b_sample))
                      if str(self.config.extract.background).lower() == "fit" else [])
        except Exception:
            bg_off = []
        bg_win = []
        if bg_off:                       # contiguous runs -> shaded windows
            a = bg_off[0]; prev = a
            for o in bg_off[1:] + [None]:
                if o is None or o != prev + 1:
                    bg_win.append((a, prev)); a = o
                prev = o
        for i in sel:
            own = self.apset is not None and self.apset.has_entry(i)
            is_sel = (i == self._sel)
            col = "crimson" if is_sel else ("darkorchid" if own else "green")
            self.ax_prof.axvspan(cens[i] + lo[i], cens[i] + hi[i], color=col,
                                 alpha=0.28 if is_sel else 0.18)
            if own or is_sel:            # edges of hand-set apertures are drawn explicitly
                for e in (cens[i] + lo[i], cens[i] + hi[i]):
                    self.ax_prof.axvline(e, color=col, lw=1.4 if is_sel else 0.9)
            for (a, b) in bg_win:        # the rows the background is fitted on
                self.ax_prof.axvspan(cens[i] + a, cens[i] + b + 1,
                                     color="orange", alpha=0.16)
            self.ax_prof.axvline(traces[i], color="blue", lw=0.7)
            if abs(cens[i] - traces[i]) > 1e-6:          # centre offset from the trace
                self.ax_prof.axvline(cens[i], color=col, lw=0.8, ls=":")
            ic = int(round(traces[i]))
            if 0 <= ic < ny:
                self.ax_prof.plot(traces[i], prof[ic], "b.", ms=5)
        # LIVE find_peaks at THIS column with the current selectors, restricted to the
        # row window. target=0 here on purpose: show EVERY peak passing the selectors,
        # so a faint fiber that is tracked (not among the brightest N) still gets a
        # red cross. The count target only limits the reference column.
        ylo, yhi = self._ywin()
        raw = cext.detect_column_peaks(prof, target=0, y_low=ylo, y_high=yhi, **self._selectors())
        vis = raw[(raw >= max(0, y0)) & (raw < min(ny, y1))] if raw.size else raw
        if vis.size:
            self.ax_prof.plot(vis, prof[vis], "rx", ms=8, mew=1.6)
        if ylo > y0:
            self.ax_prof.axvspan(y0, ylo, color="0.6", alpha=0.18)
        if yhi < y1:
            self.ax_prof.axvspan(yhi, y1, color="0.6", alpha=0.18)
        for edge in (ylo, yhi):
            if y0 <= edge <= y1:
                self.ax_prof.axvline(edge, color="magenta", lw=1.0, ls="--")
        hw = 0.5 * (hi[sel] - lo[sel]) if len(sel) else np.array([0.0])
        seltxt = (f"  |  {self._ap_desc(self._sel, short=True)}" if self._sel is not None else "")
        mode = "  |  EDIT: drag an edge or the middle" if self._apedit else ""
        self.ax_prof.set_title(f"col x={c} (nsum={self._nsum()})  |  aperture green (purple = own, "
                               f"red = selected), trace blue, find_peaks red x  |  {len(self.coeffs)} traced, "
                               f"{vis.size} peaks (rows {ylo}..{yhi})  |  mean half-width "
                               f"{np.mean(hw):.2f} px{seltxt}{mode}", fontsize=8.5)
        self.ax_prof.set_xlabel("spatial y (px)", labelpad=1); self.ax_prof.set_ylabel("summed counts")
        self.ax_prof.set_xlim(y0, y1); self.ax_prof.grid(alpha=0.25)

    def _redraw_profile(self):
        """Immediate profile redraw (discrete events like text-box submit)."""
        self._blit_profile()

    # -- callbacks (fast: profile-only sliders blit) --------------------
    def _on_slider_prof(self, _v):
        self.inspect_vline.set_xdata([self._w["icol"].val, self._w["icol"].val])
        self._blit_profile()

    def _on_slider_ybounds(self, _v):
        ylo, yhi = self._ywin()
        self.y_lo_line.set_ydata([ylo, ylo]); self.y_hi_line.set_ydata([yhi, yhi])
        self.msg.set_text(f"Search rows {ylo}..{yhi} — click Update to re-trace.")
        self._draw_profile(); self._full_draw()      # band lives on the image

    def _on_slider_yshift(self, _v):
        self._apply_yshift(); self._draw_traces()     # traces move on the image
        self._draw_profile(); self._full_draw()

    def _on_tsrc(self, lbl):
        self.active_trace_source = lbl
        img = self._trace_image().data
        self._img_artist.set_data(img[::self._img_step, ::self._img_step])
        self._img_artist.set_clim(vmin=np.nanmin(img), vmax=np.nanpercentile(img, 99))
        self.msg.set_text(f"Trace source -> {lbl}; click Update to re-trace.")
        self._full_draw()

    def _on_update(self, _):
        self.msg.set_text("Re-tracing…"); self.fig.canvas.draw_idle()
        self._retrace()
        self._draw_traces(); self._draw_knots(); self._draw_profile()
        self.msg.set_text(f"Updated: {len(self.coeffs)} traces "
                          f"(order {int(self._w['order'].val)}, nsum {self._nsum()}, "
                          f"target {self._tb_int('ntar', 0) or 'off'}, "
                          f"rows {self._ywin()[0]}..{self._ywin()[1]}, "
                          f"y-shift {self._w['yshift'].val:+.2f}, src {self.active_trace_source}).")
        self._full_draw()

    def _on_extract(self, _):
        import matplotlib.pyplot as plt
        p = self.config.extract
        clipn = self.config.extract.clip_neighbours
        gain = float(getattr(self.spec, "gain", 1.0) or 1.0)
        rdn = float(getattr(self.spec, "read_noise", 3.5) or 3.5)
        self.msg.set_text(f"Extracting flat + object ({self.active_method})…")
        self.fig.canvas.draw_idle(); plt.pause(0.01)
        os.makedirs(self.out_dir, exist_ok=True)

        aploss = self._aploss_dict()
        if aploss is None and bool(getattr(p, "aploss_correct", False)):
            return                           # message already shown
        pmodel = None
        glm, jopts = None, None
        if self.active_method == "joint" and str(getattr(p, "joint_model", "gl")).lower() in ("gl", "kernel"):
            try:                         # same G+L profile model as the batch run
                from types import SimpleNamespace
                from .. import pipeline as _pl
                _ctx = SimpleNamespace(cfg=self.config, spec=self.spec, out=self.out_dir, ext=0)
                kern = str(getattr(p, "joint_model", "gl")).lower() == "kernel"
                self.msg.set_text("Fitting the kernel on the flat…" if kern else
                                  "Calibrating the Gaussian + Lorentzian profile on the flat…")
                self.fig.canvas.draw_idle(); plt.pause(0.01)
                fn = _pl.kernel_model_for if kern else _pl.joint_model_for
                glm = fn(_ctx, flat_img=self.flat, flat_coeffs=self.coeffs)
                jopts = _pl.joint_opts(p)
            except Exception as e:
                self.msg.set_text(f"joint G+L profile: {e}; using the legacy joint")
                glm = None
        elif self.active_method in ("optimal", "joint") and str(getattr(p, "profile", "gaussian")) != "gaussian":
            try:                         # same measured profile as the batch run
                from types import SimpleNamespace
                from .. import pipeline as _pl
                _ctx = SimpleNamespace(cfg=self.config, spec=self.spec, out=self.out_dir, ext=0)
                _m = p.method
                p.method = self.active_method
                try:
                    pmodel = _pl.profile_model_for(_ctx, self.coeffs, self.flat.data.shape[1])
                finally:
                    p.method = _m
            except Exception as e:
                self.msg.set_text(f"profile {p.profile}: {e}; using the fixed fwhm")

        def _do(img):
            from ..core.detproc import frame_gain
            return cext.extract_fibres(img, self.coeffs, method=self.active_method,
                                       profile_model=pmodel, gl_model=glm, joint_opts=jopts,
                                       bg2d_anchors=p.bg2d_anchors, bg2d_nsum=p.bg2d_nsum,
                                       bg2d_slit_method=p.bg2d_slit_method,
                                       bg2d_slit_order=p.bg2d_slit_order,
                                       lower=self._w["lower"].val, upper=self._w["upper"].val,
                                       clip_neighbours=clipn, fwhm=p.fwhm, neighbours=p.neighbours,
                                       gain=frame_gain(img, gain), read_noise=rdn,
                                       background=self.config.extract.background,
                                       b_sample=self.config.extract.b_sample,
                                       b_order=int(self.config.extract.b_order),
                                       b_function=self.config.extract.b_function,
                                       b_niterate=p.b_niterate, b_low_reject=p.b_low_reject,
                                       b_high_reject=p.b_high_reject,
                                       saturation=float(p.saturation),   # from config (no slider)
                                       clean=bool(self.config.extract.clean),
                                       lsigma=p.lsigma, usigma=p.usigma, fibermap=None,
                                       apertures=self.apset, aploss=aploss)
        flat_rss = _do(self.flat)
        fo = os.path.join(self.out_dir, "rss_" + (os.path.basename(self.flat_path) or "flat.fits"))
        flat_rss.write(fo); saved = [fo]
        if self.science is not None:
            sci_rss = _do(self.science)
            so = os.path.join(self.out_dir, "rss_" + (os.path.basename(self.sci_path) or "object.fits"))
            sci_rss.write(so); saved.append(so)
        self.commit(save=True)              # persist tuned params (fibra contract)
        names = " and ".join(os.path.basename(p) for p in saved)
        extra = ""
        if self.apset is not None and not self.apset.is_uniform():
            extra += f"  |  {self.apset.summary()} -> apertures.csv"
        if aploss is not None:
            extra += (f"  |  aperture-loss corrected, median enclosed fraction "
                      f"{flat_rss.header.get('APLOSMED', float('nan')):.3f}")
        self.msg.set_text(f"Saved {names}  in {self.out_dir}   shape {flat_rss.flux.shape}{extra}")
        self._full_draw()

    def _on_background(self, _evt):
        """Open the dedicated background-fit window on the current traces."""
        if self.coeffs is None or not len(self.coeffs):
            self.say("trace first (Update) - the background sample is defined "
                     "as offsets from the trace centres")
            return
        from .background_gui import BackgroundTuner
        img = self.flat if self.active_trace_source == "flat" else self.science
        if img is None:
            img = self.flat if self.flat is not None else self.science
        self.say("opening the background-fit window; close it to return here")
        BackgroundTuner(self.config, img, self.coeffs).run()
        want = str(self.config.extract.background).lower() == "fit"
        if bool(self.chk_opts.get_status()[1]) != want:
            self.chk_opts.set_active(1)      # keep the toggle in step
        self.say(f"background: {self.config.extract.background}, "
                 f"sample {self.config.extract.b_sample}, "
                 f"{self.config.extract.b_function} order "
                 f"{self.config.extract.b_order}")
        self._full_draw()

    def _on_background_dense(self, _evt):
        """Open the dense-packing (2D surface) background window."""
        if self.coeffs is None or not len(self.coeffs):
            self.say("trace first (Update) - the surface is sampled against the "
                     "fiber gaps, which need the traces")
            return
        from .surface_gui import SurfaceTuner
        img = self.flat if self.active_trace_source == "flat" else self.science
        if img is None:
            img = self.flat if self.flat is not None else self.science
        self.say("opening the dense-packing background window: one wavelength at "
                 "a time, pick anchors in the fiber gaps")
        SurfaceTuner(self.config, img, self.coeffs).run()
        ex = self.config.extract
        want = str(ex.background).lower() == "fit"
        if bool(self.chk_opts.get_status()[1]) != want:
            self.chk_opts.set_active(1)
        self.say(f"background = {ex.background}"
                 + (f", anchors at {len(cbg_mod.parse_anchors(ex.bg2d_anchors))} "
                    f"wavelengths" if str(ex.background).lower() == "surface"
                    else ""))
        self._full_draw()

    def _toggle_opts(self, label):
        ex = self.config.extract
        if label == "clip neighbours":
            ex.clip_neighbours = not bool(ex.clip_neighbours)
            self._redraw_profile()
        elif label == "background fit":
            ex.background = "none" if str(ex.background).lower() == "fit" else "fit"
        elif label == "aperture-loss corr":
            if getattr(self, "_guard_opts", False):
                return
            ex.aploss_correct = not bool(getattr(ex, "aploss_correct", False))
            src = self._pinhole_source()
            if ex.aploss_correct and (not src or src.lower() == "flat"):
                path = self._build_flat_profile()
                if path:
                    ex.aploss_profile = path
                    self.say(f"aperture-loss correction on, from the flat fits "
                             f"{os.path.basename(path)} (Gaussian core of every fiber, per "
                             f"column from its aperture); 'Pinhole profile…' uses a pinhole instead")
                else:
                    ex.aploss_correct = False
            else:
                self.say(f"aperture-loss correction {'on' if ex.aploss_correct else 'off'}"
                         + (f" (profile {os.path.basename(self._pinhole_source())})"
                            if ex.aploss_correct else ""))
        self._full_draw()


    # ======================================================================
    # per-fiber apertures: editing, tables, aperture-loss profile
    # ======================================================================
    def _ap_desc(self, i, short=False):
        if i is None or self.apset is None:
            return ""
        c, lo, hi = self.apset.at(i, int(self._w["icol"].val))
        nk = self.apset.n_knots(i)
        kind = ("default" if not self.apset.has_entry(i)
                else (f"{nk} λ-knot{'s' if nk != 1 else ''}" if self.apset.varies_with_wavelength(i)
                      else "all λ"))
        if short:
            return f"fiber {i + 1}: {lo:+.2f}..{hi:+.2f} px, centre {c:+.2f} ({kind})"
        return (f"fiber {i + 1}: lower {lo:+.2f}  upper {hi:+.2f}  centre offset {c:+.2f} px  "
                f"[{kind}]  |  {self.apset.summary()}")

    def _toolbar_busy(self):
        tb = getattr(self.fig.canvas, "toolbar", None)
        return bool(tb is not None and getattr(tb, "mode", ""))

    def _per_lambda(self):
        try:
            return bool(self.chk_ap.get_status()[0])
        except Exception:
            return False

    def _symmetric(self):
        try:
            return bool(self.chk_ap.get_status()[1])
        except Exception:
            return False

    def _store(self, i, c, lo, hi):
        """Write one edited aperture into the set (knot at the inspected column
        or the whole fiber, per the 'per-λ knots' toggle)."""
        lo = min(float(lo), -0.5); hi = max(float(hi), 0.5)
        try:
            if self._per_lambda():
                self.apset.set_knot(i, int(self._w["icol"].val), c, lo, hi)
            else:
                self.apset.set_uniform(i, c, lo, hi)
        except ValueError as e:
            self.say(str(e), error=True)
            return False
        return True

    def _on_apedit_toggle(self, _e):
        self._apedit = not self._apedit
        self.b_apedit.label.set_text(f"Edit apertures: {'on' if self._apedit else 'off'}")
        if self._apedit:
            self.say("aperture edit: click an aperture in the profile panel to select it; drag "
                     "its lower/upper edge (symmetric mirrors the other side) or its middle "
                     "(centre offset). Keys: Delete removes the knot at this column, r resets the fiber.")
        else:
            self.say("aperture edit off")
        self._draw_profile(); self._full_draw()

    def _on_ap_press(self, ev):
        if (not self._apedit or ev.inaxes is not self.ax_prof or ev.button != 1
                or ev.xdata is None or self._toolbar_busy() or self.apset is None
                or not len(self.coeffs)):
            return
        cens, lo, hi = self._geom_at()
        x = float(ev.xdata)
        a_all, b_all = cens + lo, cens + hi
        tol_all = np.maximum(0.8, 0.2 * (b_all - a_all))
        inside = np.where((x >= a_all - tol_all) & (x <= b_all + tol_all))[0]
        if self._sel is not None and self._sel in inside:
            i = int(self._sel)                        # keep editing the selected fiber
        elif inside.size:
            i = int(inside[np.argmin(np.abs(cens[inside] - x))])
        else:
            i = int(np.argmin(np.abs(cens - x)))
        a, b = a_all[i], b_all[i]
        tol = float(tol_all[i])
        if abs(x - a) <= tol:
            which = "lo"
        elif abs(x - b) <= tol:
            which = "hi"
        elif a < x < b:
            which = "cen"
        elif abs(x - cens[i]) < 2.0 * (b - a):
            which = None                              # select only
        else:
            return
        self._sel = i
        tr = float(np.polyval(self.coeffs[i], int(self._w["icol"].val)))
        self._drag = dict(i=i, which=which, x0=x, cen0=cens[i] - tr, lo0=lo[i], hi0=hi[i])
        self.say(self._ap_desc(i) + ("" if which else "  (selected; drag an edge or the middle to edit)"))
        self._draw_knots(); self._blit_profile()

    def _on_ap_motion(self, ev):
        d = self._drag
        if d is None or d["which"] is None or ev.inaxes is not self.ax_prof or ev.xdata is None:
            return
        now = time.monotonic()
        if now - self._last_motion < 0.04:
            return
        self._last_motion = now
        dx = float(ev.xdata) - d["x0"]
        c, lo, hi = d["cen0"], d["lo0"], d["hi0"]
        if d["which"] == "lo":
            lo = lo + dx
            if self._symmetric():
                hi = -lo
        elif d["which"] == "hi":
            hi = hi + dx
            if self._symmetric():
                lo = -hi
        else:
            c = c + dx
        if self._store(d["i"], c, lo, hi):
            self._blit_profile()

    def _on_ap_key(self, ev):
        if not self._apedit or self._sel is None or self.apset is None:
            return
        i = self._sel
        if ev.key in ("delete", "backspace"):
            if self.apset.remove_knot(i, int(self._w["icol"].val)):
                self.say(f"fiber {i + 1}: knot at column {int(self._w['icol'].val)} removed; "
                         + self._ap_desc(i, short=True))
            else:
                self.say(f"fiber {i + 1}: no knot at column {int(self._w['icol'].val)}")
        elif ev.key == "r":
            self.apset.reset(i); self.say(f"fiber {i + 1}: back to the slider aperture")
        else:
            return
        self._draw_knots(); self._draw_profile(); self._full_draw()

    def _draw_knots(self):
        """Knot columns of the selected fiber as markers on its trace (image panel)."""
        xs, ys = [], []
        if self._sel is not None and self.apset is not None and len(self.coeffs) > self._sel:
            for col, *_ in self.apset.knots(self._sel):
                if col is not None:
                    xs.append(col); ys.append(float(np.polyval(self.coeffs[self._sel], col)))
        if self._knot_art is None:
            (self._knot_art,) = self.ax_img.plot(xs, ys, "v", color="crimson", ms=7, mec="white", mew=0.6)
        else:
            self._knot_art.set_data(xs, ys)

    def _on_flatten(self, all_fibers):
        if self.apset is None:
            return
        col = int(self._w["icol"].val)
        if all_fibers:
            n = sum(1 for i in self.apset.fibers if self.apset.varies_with_wavelength(i))
            self.apset.flatten_all(col)
            self.say(f"all fibers: aperture made the same at every wavelength (values at column "
                     f"{col}; {n} fiber{'s' if n != 1 else ''} had λ-knots)")
        else:
            if self._sel is None:
                self.say("select a fiber first (Edit apertures, then click one)", error=True); return
            self.apset.flatten(self._sel, col)
            self.say(f"fiber {self._sel + 1}: same at all wavelengths -> " + self._ap_desc(self._sel, short=True))
        self._refresh_editor()
        self._draw_knots(); self._draw_profile(); self._full_draw()

    def _on_apreset(self, _e):
        if self.apset is None:
            return
        if self._sel is not None:
            self.apset.reset(self._sel); self.say(f"fiber {self._sel + 1}: back to the slider aperture")
        else:
            self.apset.reset(); self.config.extract.aperture_file = ""
            self.say("all fibers back to the slider aperture (lower/upper)")
        self._refresh_editor()
        self._draw_knots(); self._draw_profile(); self._full_draw()

    def _on_contam(self, _e):
        """Open the contamination map on the flat with the current traces; its
        Apply writes section widths into this window's per-fiber apertures."""
        if self.coeffs is None or not len(self.coeffs):
            self.say("trace first (Update): the map fits every traced fiber", error=True)
            return
        self._sync_apset()
        from .contam_gui import ContaminationMap
        try:
            from ..instrument import get_spectrograph
            plate = float(get_spectrograph(self.config.instrument).plate_scale)
        except Exception:
            plate = 0.1267
        from ..core import contamination as ct
        try:
            bg, bg_desc = ct.background_spec(self.config.extract, self.flat.data)
        except Exception as e:
            bg, bg_desc = None, f"background not applied ({e})"
        self.say(f"opening the contamination map on the flat {bg_desc} (fitting takes a few "
                 f"seconds); Close there applies the apertures here")
        self.fig.canvas.draw_idle()

        def applied(n, W, ns, nl, per_fiber=False, mode="width", closing=False, targets=None,
                    profile=""):
            loss = self._use_flat_profile(profile) if profile else ""
            path = self._save_apertures()
            if path:
                self.config.extract.aperture_file = path
            try:
                self.commit(save=True)
            except Exception as e:
                self.say(f"apertures set but the config was not saved: {e}", error=True)
            self._refresh_editor()
            how = ("per-fiber widths" if per_fiber else
                   f"half-widths {np.nanmin(W):.2f}–{np.nanmax(W):.2f} px")
            lim = (f" for contamination ≤ {100 * np.nanmin(targets):.1f}–{100 * np.nanmax(targets):.1f}%"
                   if targets is not None else "")
            self.say(f"contamination map: apertures of {n} fibers set from {ns} slit x {nl} "
                     f"wavelength sections ({how}{lim}); table written to "
                     f"{os.path.basename(path) or '-'} and the config saved{loss}")
            self._draw_knots(); self._draw_profile(); self._full_draw()
            return path

        out = str(getattr(self.config.paths, "output_dir", "") or "") or self.out_dir
        ContaminationMap(self.config, self.flat.data, self.coeffs, self.apset, plate=plate,
                         out_dir=out, on_apply=applied, background=bg, bg_desc=bg_desc).run()
        self._draw_knots(); self._draw_profile(); self._full_draw()

    def _refresh_editor(self):
        """Show the current apertures in the table editor, if it is open."""
        fn = getattr(self, "_editor_refresh", None)
        if self._editor is not None and fn is not None:
            try:
                fn()
            except Exception:
                self._editor = None

    def _tk_parent(self):
        try:
            return self.fig.canvas.manager.window
        except Exception:
            return None

    def _on_apload(self, _e):
        from tkinter import filedialog
        path = filedialog.askopenfilename(
            parent=self._tk_parent(), title="Load per-fiber apertures (CSV)",
            initialdir=self.out_dir,
            filetypes=[("aperture tables", "*.csv *.txt *.dat"), ("all files", "*.*")])
        if not path:
            return
        try:
            n = self.apset.load_text(open(path).read())
        except Exception as e:
            self.say(f"could not load {os.path.basename(path)}: {e}", error=True); return
        self.config.extract.aperture_file = path
        self.say(f"loaded {n} aperture rows from {os.path.basename(path)}: {self.apset.summary()}")
        self._draw_knots(); self._draw_profile(); self._full_draw()

    def _on_aptable(self, _e):
        """Text window to view/edit the aperture table in place."""
        import tkinter as tk
        from tkinter import filedialog
        if self.apset is None:
            return
        if self._editor is not None:
            try:
                self._editor.lift(); return
            except Exception:
                self._editor = None
        parent = self._tk_parent()
        win = tk.Toplevel(parent) if parent is not None else tk.Tk()
        win.title("fibra - extraction apertures (edit, then Apply)")
        win.geometry("760x560")
        frm = tk.Frame(win); frm.pack(fill="both", expand=True)
        txt = tk.Text(frm, wrap="none", font=("TkFixedFont", 10), undo=True)
        ysb = tk.Scrollbar(frm, orient="vertical", command=txt.yview)
        txt.configure(yscrollcommand=ysb.set)
        ysb.pack(side="right", fill="y"); txt.pack(side="left", fill="both", expand=True)
        txt.insert("1.0", self.apset.to_text(template=self.apset.is_uniform()))
        status = tk.Label(win, anchor="w", fg="gray25",
                          text="one row per knot: fiber, col (-1 = all wavelengths), centre, lower, upper"
                               "  |  symmetric: fiber, col, centre, half  |  rows missing -> slider aperture")
        status.pack(fill="x")
        bar = tk.Frame(win); bar.pack(fill="x", pady=4)

        def apply():
            try:
                n = self.apset.load_text(txt.get("1.0", "end"))
            except Exception as e:
                status.config(text=f"not applied: {e}", fg="firebrick"); return
            status.config(text=f"applied {n} rows: {self.apset.summary()}", fg="darkgreen")
            self.say(f"aperture table applied: {self.apset.summary()}")
            self._draw_knots(); self._draw_profile(); self._full_draw()

        def fill_template():
            txt.delete("1.0", "end"); txt.insert("1.0", self.apset.to_text(template=True))
            status.config(text="template: every fiber listed with its current aperture", fg="gray25")

        def refresh():
            txt.delete("1.0", "end")
            txt.insert("1.0", self.apset.to_text(template=self.apset.is_uniform()))
            status.config(text=f"updated from the window: {self.apset.summary()}", fg="darkgreen")
        self._editor_refresh = refresh

        def save_as():
            path = filedialog.asksaveasfilename(parent=win, initialdir=self.out_dir,
                                                initialfile="apertures.csv", defaultextension=".csv")
            if path:
                open(path, "w").write(txt.get("1.0", "end"))
                status.config(text=f"saved {path}", fg="darkgreen")

        def close():
            self._editor = None; win.destroy()
        tk.Button(bar, text="Apply", command=apply, width=10).pack(side="left", padx=4)
        tk.Button(bar, text="Fill template (all fibers)", command=fill_template).pack(side="left", padx=4)
        tk.Button(bar, text="Save as…", command=save_as).pack(side="left", padx=4)
        tk.Button(bar, text="Close", command=close).pack(side="right", padx=4)
        win.protocol("WM_DELETE_WINDOW", close)
        self._editor = win

    def _use_flat_profile(self, path):
        """Make the flat fits at ``path`` the aperture-loss profile and switch the
        correction on, unless a pinhole profile is set (it measures the wings and
        is kept). Returns a note for the status line."""
        ex = self.config.extract
        cur = self._pinhole_source()
        if cur and cur.lower() != "flat" and not self._is_flat_fits(cur):
            return (f"; aperture-loss profile kept: pinhole {os.path.basename(cur)}")
        ex.aploss_profile = path
        ex.aploss_correct = True
        if not bool(self.chk_opts.get_status()[2]):
            self._guard_opts = True
            try:
                self.chk_opts.set_active(2)
            finally:
                self._guard_opts = False
        return (f"; aperture-loss correction on, from the flat fits "
                f"{os.path.basename(path)} (Gaussian core per fiber and column)")

    @staticmethod
    def _is_flat_fits(path):
        try:
            from ..core import aploss as apl
            return path.lower().endswith(".npz") and os.path.exists(path) and apl._npz_is_measurement(path)
        except Exception:
            return False

    def _build_flat_profile(self):
        """Fit the traces of this window's flat (after its background subtraction)
        and save the fits as the aperture-loss profile. Returns the path or ""."""
        from ..core import contamination as ct
        if self.coeffs is None:
            self.say("aperture-loss from the flat needs traces: click Update first", error=True)
            return ""
        try:
            bg, desc = ct.background_spec(self.config.extract, self.flat.data)
            self.say(f"aperture-loss: fitting the {len(self.coeffs)} traces of the flat, {desc}…")
            self.fig.canvas.draw(); self.fig.canvas.flush_events()
            plate = float(getattr(self.spec, "plate_scale", 1.0) or 1.0)
            m = ct.measure(self.flat.data, self.coeffs, ncuts=15, plate=plate, background=bg,
                           **ct.fit_kwargs(self.config.extract))
            out = str(getattr(self.config.paths, "output_dir", "") or "") or self.out_dir
            os.makedirs(out, exist_ok=True)
            return ct.save_measurement(m, ct.default_paths(out)["npz"])
        except Exception as e:
            self.say(f"aperture-loss profile from the flat failed: {e}", error=True)
            return ""

    def _pinhole_source(self):
        ex = self.config.extract
        src = str(getattr(ex, "aploss_profile", "") or "").strip()
        if src:
            return src
        cache = os.path.join(self.out_dir, "crosstalk_model.npz")
        if os.path.exists(cache):
            return cache
        return str(getattr(self.config.crosstalk, "pinhole", "") or "").strip()

    def _on_pinhole(self, _e):
        from tkinter import filedialog
        path = filedialog.askopenfilename(
            parent=self._tk_parent(), title="Pinhole profile: pinhole frame (FITS) or saved model (.npz)",
            initialdir=self.out_dir,
            filetypes=[("pinhole frame / model", "*.fits *.fit *.fits.gz *.npz"), ("all files", "*.*")])
        if not path:
            return
        self.config.extract.aploss_profile = path
        self.config.extract.aploss_correct = True
        if not bool(self.chk_opts.get_status()[2]):
            self.chk_opts.set_active(2)
        self.say(f"pinhole profile: {os.path.basename(path)}; aperture-loss correction on")
        self._full_draw()

    def _aploss_dict(self):
        """The aploss argument for the extractors from the current settings, or
        None when the correction is off (an error message is shown when it is on
        but the profile cannot be loaded)."""
        ex = self.config.extract
        if not bool(getattr(ex, "aploss_correct", False)):
            return None
        src = self._pinhole_source()
        if not src or src.lower() == "flat":
            src = self._build_flat_profile()
            if not src:
                return None
            ex.aploss_profile = src
        if str(getattr(self, "active_method", "boxcar")) != "boxcar":
            self.say("aperture-loss correction applies to boxcar extraction only; "
                     f"'{self.active_method}' products are left uncorrected")
            return None
        try:
            from ..core import aploss as apl
            cp = self.config.crosstalk
            model = apl.load_profile_model(src, ext=self.ext, n_traces=cp.n_traces,
                                           halfwidth=cp.halfwidth, nxbins=cp.nxbins)
        except Exception as e:
            self.say(f"pinhole profile {os.path.basename(src)} could not be used: {e}", error=True)
            return None
        return dict(model=model, ee=float(getattr(ex, "aploss_ee", 0.98)),
                    per_wavelength=str(getattr(ex, "aploss_wavelength", "auto")), source=src)

    # -- config write-back ----------------------------------------------
    def _save_apertures(self):
        """Persist the per-fiber apertures as apertures.csv beside the products and
        return the path ("" when every fiber is on the slider defaults)."""
        if self.apset is None or self.apset.is_uniform():
            return ""
        out = str(getattr(self.config.paths, "output_dir", "") or "") or self.out_dir
        os.makedirs(out, exist_ok=True)
        path = os.path.join(out, "apertures.csv")
        self.apset.write(path)
        return path

    def collect(self):
        ex = self.config.extract
        return {"aperture_file": self._save_apertures(),
                "aploss_correct": bool(getattr(ex, "aploss_correct", False)),
                "aploss_profile": str(getattr(ex, "aploss_profile", "") or ""),
                "b_function": str(ex.b_function),
                "b_sample": str(ex.b_sample),
                "lower": float(self._w["lower"].val),
                "upper": float(self._w["upper"].val),
                "trace_order": int(self._w["order"].val),
                "nsum": self._nsum(),
                "y_shift": float(self._w["yshift"].val),
                "method": self.active_method,
                "trace_source": self.active_trace_source,
                "clip_neighbours": bool(ex.clip_neighbours),
                "background": ex.background,
                "clean": bool(ex.clean),
                # -- detection knobs --
                "n_fibers_target": self._tb_int("ntar", 0),
                "y_low": self._ywin()[0],
                "y_high": self._ywin()[1],
                "trace_step": int(self._w["tstep"].val),
                "peak_prominence": self._tb_float("pp"),
                "peak_distance": self._tb_float("pd"),
                "match_radius": (self._tb_float("mrad", 8.0) or 8.0)}


def launch(config: ReductionConfig, flat_path: str, ext: int = 0, sci_path: str = None,
           out_dir: str = None):
    flat = Image2D.read(flat_path, ext=ext)
    science = Image2D.read(sci_path, ext=ext) if sci_path else None
    out = out_dir or (os.path.dirname(sci_path or flat_path) or ".")
    ExtractTuner(config, flat, science=science, flat_path=flat_path,
                 sci_path=sci_path or "", ext=ext, out_dir=out).run()
