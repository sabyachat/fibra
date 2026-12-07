"""
fibra.gui.surface_gui
---------------------
Interactive 2D scattered-light background: the slit intensity pattern at a
handful of wavelengths, with the anchor points picked by hand on each one.

The layout follows the slit-peaks workflow: one panel per sampled wavelength,
each showing that column's spatial profile on a log scale with the current
anchors marked. Left-click adds a point snapped to the local minimum (a click
lands near a gap, not in it -- snapping puts the anchor on the actual
inter-fiber floor), right-click removes the nearest, and the panel under the
cursor is the one being edited. The curve fitted through each panel's anchors
is drawn over it, so a bad pick shows immediately as a curve pulled up onto a
trace wing.

Those per-column curves are then interpolated across dispersion into the full
2D background, previewed at the bottom. Picking per column rather than once
for the whole frame matters because a gap that is clean in the blue can be
filled by a bright neighbour in the red; dropping the anchor there is a local
decision.
"""
from __future__ import annotations

import numpy as np

from ..containers import Image2D
from ..config import ReductionConfig
from ..core import background as cbg
from .base import InteractiveStage, name_window, make_status, mouse_kind

_SLIT_METHODS = ("spline3", "chebyshev", "legendre", "polynomial", "linear")


class SurfaceTuner(InteractiveStage):
    """Pick background anchors at N wavelengths; build the 2D surface."""

    section = "extract"

    def __init__(self, config: ReductionConfig, image: Image2D, coeffs=None):
        super().__init__(config)
        self.image = image
        self.data = np.asarray(image.data, float)
        self.ny, self.nx = self.data.shape
        self.coeffs = np.asarray(coeffs, float) if coeffs is not None else None
        p = config.extract
        self.method = (str(p.bg2d_slit_method).lower()
                       if str(p.bg2d_slit_method).lower() in _SLIT_METHODS
                       else "spline3")
        self.nsum = int(p.bg2d_nsum)
        self.snap = int(p.bg2d_snap)
        self.cols = list(cbg.sample_columns(self.nx, int(p.bg2d_ncol)))
        stored = cbg.parse_anchors(p.bg2d_anchors)
        self.anchors = {}
        for c in self.cols:
            near = [k for k in stored if abs(k - c) <= max(2, self.nsum)]
            if near:
                self.anchors[c] = list(np.asarray(stored[near[0]], int))
            else:
                prof = cbg.column_profile(self.data, c, nsum=self.nsum)
                self.anchors[c] = list(cbg.auto_anchors(prof, n_want=int(p.bg2d_nauto),
                                                        snap=self.snap))
        self._profs = {c: cbg.column_profile(self.data, c, nsum=self.nsum)
                       for c in self.cols}

    # -- figure ---------------------------------------------------------
    def build(self):
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Slider, RadioButtons
        from .base import PressButton as Button   # acts on mouse-down

        fig = plt.figure(figsize=(15, 9))
        self.fig = fig
        name_window(fig, "fibra - dense-packing background")

        # ONE wavelength at a time: the profile fills the panel, so a gap only a
        # few pixels wide is actually resolvable by eye. The other wavelengths
        # are not drawn -- step to them with the selector.
        self.ax_prof = fig.add_axes([0.28, 0.46, 0.70, 0.48])
        self.ax_prev = fig.add_axes([0.28, 0.10, 0.70, 0.26])

        def sax(y):
            return fig.add_axes([0.09, y, 0.12, 0.022], facecolor="lavender")

        self._w = {}
        self._w["which"] = Slider(sax(0.93), "wavelength #", 1, len(self.cols),
                                  valinit=1, valstep=1)
        self._w["ncol"] = Slider(sax(0.895), "wavelengths", 3, 9,
                                 valinit=len(self.cols), valstep=1)
        self._w["nsum"] = Slider(sax(0.855), "sum cols", 1, 51,
                                 valinit=self.nsum, valstep=2)
        self._w["snap"] = Slider(sax(0.815), "snap (px)", 1, 30,
                                 valinit=self.snap, valstep=1)
        self._w["order"] = Slider(sax(0.775), "slit order", 1, 12,
                                  valinit=int(self.config.extract.bg2d_slit_order),
                                  valstep=1)
        self._w["nauto"] = Slider(sax(0.735), "auto anchors", 4, 60,
                                  valinit=int(self.config.extract.bg2d_nauto),
                                  valstep=1)

        ax_m = fig.add_axes([0.035, 0.585, 0.16, 0.125], facecolor="whitesmoke")
        self.rad_m = RadioButtons(ax_m, _SLIT_METHODS,
                                  active=_SLIT_METHODS.index(self.method))
        ax_m.set_title("slit fit", fontsize=8)

        self.b_auto = Button(fig.add_axes([0.035, 0.53, 0.075, 0.04]),
                             "Re-seed", color="wheat", hovercolor="orange")
        self.b_clear = Button(fig.add_axes([0.120, 0.53, 0.080, 0.04]),
                              "Clear panel", color="mistyrose",
                              hovercolor="lightcoral")
        self.b_apply = Button(fig.add_axes([0.035, 0.47, 0.075, 0.045]),
                              "Accept", color="lightgreen",
                              hovercolor="mediumseagreen")
        self.b_close = Button(fig.add_axes([0.120, 0.47, 0.080, 0.045]), "Close")
        self.say = make_status(fig, (0.02, 0.005, 0.96, 0.075), lines=3)

        for k in ("nsum", "snap", "order"):
            self._w[k].on_changed(lambda _v: self._on_param())
        self._w["which"].on_changed(lambda _v: self._draw())
        self._w["ncol"].on_changed(lambda _v: self._on_ncol())
        self._w["nauto"].on_changed(lambda _v: None)
        self.rad_m.on_clicked(self._on_method)
        self.b_auto.on_clicked(self._on_auto)
        self.b_clear.on_clicked(self._on_clear)
        self.b_apply.on_clicked(self._on_accept)
        self.b_close.on_clicked(self._on_close)
        fig.canvas.mpl_connect("button_press_event", self._on_click)
        fig.canvas.mpl_connect("key_press_event", self._on_key)
        self._draw()
        return fig

    # -- drawing --------------------------------------------------------
    def _draw(self):
        order = int(self._w["order"].val)
        y = np.arange(self.ny)
        c = self._active_col()
        ax = self.ax_prof
        ax.clear()
        prof = self._profs[c]
        ax.plot(y, np.clip(prof, 1e-3, None), lw=0.8, color="0.25")
        a = np.asarray(sorted(set(self.anchors[c])), int)
        if a.size:
            ax.plot(a, np.clip(prof[a], 1e-3, None), "o", ms=8, mfc="none",
                    mec="crimson", mew=1.8)
            curve = cbg.fit_slit_curve(prof, a, method=self.method, order=order)
            ax.plot(y, np.clip(curve, 1e-3, None), color="dodgerblue", lw=1.4)
        ax.set_yscale("log")
        pos = prof[np.isfinite(prof) & (prof > 0)]
        if pos.size:                    # keep the floor in view instead of 1e-3
            ax.set_ylim(max(1e-3, 0.3 * np.percentile(pos, 1)), 2.0 * pos.max())
        ax.set_xlim(0, self.ny)
        ax.set_xlabel("slit position (px)", fontsize=9)
        ax.set_ylabel("counts", fontsize=9)
        ax.grid(True, ls=":", alpha=0.3)
        k = int(self._w["which"].val)
        done = sum(1 for cc in self.cols if self.anchors[cc])
        ax.set_title(
            f"wavelength {k}/{len(self.cols)} - column {c}   "
            f"({len(a)} anchors here, {done}/{len(self.cols)} wavelengths "
            f"anchored)\n"
            f"left-click adds an anchor (snapped to the local minimum), "
            f"right-click removes, 'c' clears this wavelength",
            fontsize=9)

        # preview: the interpolated surface, and how it varies with wavelength
        self.ax_prev.clear()
        try:
            # the surface only changes with the anchors / fit settings, so stepping
            # between wavelengths reuses it; the preview is drawn decimated (the
            # full-resolution image made every redraw take seconds and the
            # window feel frozen)
            key = (tuple((c, tuple(sorted(set(v)))) for c, v in sorted(self.anchors.items())),
                   self.method, order, self.nsum)
            if getattr(self, "_surf_key", None) != key:
                self._surf = cbg.build_surface(self.data, self.anchors, nsum=self.nsum,
                                               method=self.method, order=order)
                self._surf_key = key
            surf = self._surf
            step = max(1, int(max(surf.shape) // 800))
            im = self.ax_prev.imshow(surf[::step, ::step], origin="lower", aspect="auto",
                                     cmap="viridis", extent=(0, surf.shape[1], 0, surf.shape[0]))
            self.ax_prev.set_title(
                f"interpolated 2D background   median {np.median(surf):.2f}, "
                f"range {surf.min():.2f}-{surf.max():.2f} counts", fontsize=9)
            self.ax_prev.set_xlabel("dispersion (px)", fontsize=9)
            self.ax_prev.set_ylabel("slit (px)", fontsize=9)
            frac = 100.0 * np.median(surf) / max(np.median(self.data), 1e-9)
            self.say(f"{sum(len(v) for v in self.anchors.values())} anchors over "
                     f"{len(self.cols)} wavelengths; surface median "
                     f"{np.median(surf):.2f} counts = {frac:.1f}% of the frame "
                     f"median. At 5% fiber throughput this pedestal would be "
                     f"amplified to {np.median(surf) * 20:.0f} counts of "
                     f"spurious continuum.")
        except Exception as e:
            self.say(f"cannot build the surface yet: {e}")
        self.fig.canvas.draw_idle()

    # -- callbacks ------------------------------------------------------
    def _active_col(self):
        k = int(np.clip(int(self._w["which"].val) - 1, 0, len(self.cols) - 1))
        return self.cols[k]

    def _panel_of(self, event):
        return self._active_col() if event.inaxes is self.ax_prof else None

    def _on_click(self, event):
        c = self._panel_of(event)
        if c is None or event.xdata is None:
            return
        prof = self._profs[c]
        kind = mouse_kind(event)
        if kind == "primary":
            j = cbg.snap_to_minimum(prof, event.xdata, snap=int(self._w["snap"].val))
            if j not in self.anchors[c]:
                self.anchors[c].append(int(j))
        elif kind == "secondary" and self.anchors[c]:
            arr = np.asarray(self.anchors[c])
            k = int(np.argmin(np.abs(arr - event.xdata)))
            if abs(arr[k] - event.xdata) < 5 * max(1, int(self._w["snap"].val)):
                self.anchors[c].pop(k)
        self._draw()

    def _on_key(self, event):
        if event.key != "c":
            return
        c = self._panel_of(event)
        if c is not None:
            self.anchors[c] = []
            self._draw()

    def _on_method(self, label):
        self.method = str(label)
        self._draw()

    def _on_param(self):
        self.nsum = int(self._w["nsum"].val)
        self.snap = int(self._w["snap"].val)
        self._profs = {c: cbg.column_profile(self.data, c, nsum=self.nsum)
                       for c in self.cols}
        self._draw()

    def _on_ncol(self):
        self.cols = list(cbg.sample_columns(self.nx, int(self._w["ncol"].val)))
        self._w["which"].valmax = len(self.cols)
        self._w["which"].ax.set_xlim(1, len(self.cols))
        if int(self._w["which"].val) > len(self.cols):
            self._w["which"].set_val(len(self.cols))
        self._profs = {c: cbg.column_profile(self.data, c, nsum=self.nsum)
                       for c in self.cols}
        n_auto = int(self._w["nauto"].val)
        self.anchors = {c: list(cbg.auto_anchors(self._profs[c], n_want=n_auto,
                                                 snap=self.snap))
                        for c in self.cols}
        self.say(f"now sampling {len(self.cols)} wavelengths - anchors re-seeded; "
                 f"step through them with 'wavelength #'")
        self._draw()

    def _on_auto(self, _e):
        n_auto = int(self._w["nauto"].val)
        for c in self.cols:
            self.anchors[c] = list(cbg.auto_anchors(self._profs[c], n_want=n_auto,
                                                    snap=self.snap))
        self._draw()

    def _on_clear(self, _e):
        c = self._active_col()
        self.anchors[c] = []
        self.say(f"cleared the anchors at column {c}; other wavelengths kept")
        self._draw()

    def _on_accept(self, _e):
        ex = self.config.extract
        ex.background = "surface"
        ex.bg2d_anchors = cbg.format_anchors(self.anchors)
        ex.bg2d_slit_method = self.method
        ex.bg2d_slit_order = int(self._w["order"].val)
        ex.bg2d_nsum = int(self._w["nsum"].val)
        ex.bg2d_snap = int(self._w["snap"].val)
        ex.bg2d_ncol = len(self.cols)
        ex.bg2d_nauto = int(self._w["nauto"].val)
        self.say(f"accepted: background=surface, "
                 f"{sum(len(v) for v in self.anchors.values())} anchors over "
                 f"{len(self.cols)} wavelengths, {self.method} order "
                 f"{ex.bg2d_slit_order}")

    def _on_close(self, _e):
        import matplotlib.pyplot as plt
        self._safe_commit()
        plt.close(self.fig)

    def collect(self):
        return {"bg2d_anchors": cbg.format_anchors(self.anchors),
                "bg2d_slit_method": self.method,
                "bg2d_slit_order": int(self._w["order"].val),
                "bg2d_nsum": int(self._w["nsum"].val),
                "bg2d_snap": int(self._w["snap"].val),
                "bg2d_ncol": len(self.cols),
                "bg2d_nauto": int(self._w["nauto"].val)}


def launch(config: ReductionConfig, image, coeffs=None):
    """Open the 2D background surface picker."""
    return SurfaceTuner(config, image, coeffs).run()
