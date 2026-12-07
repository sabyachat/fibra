"""
fibra.gui.flatnorm_gui
-------------------------
Per-row continuum-normalisation inspector -- a faithful port of the Tier-0
``AdvancedFluxProcessor.launch_interactive_gui`` in ``flatnorm_alltrace.py``:
raw fiber + robust model + rejected-outlier overlay with the 100-px guard
boundaries, a method radio (polynomial/chebyshev/legendre/cubicspline), Model
Order / Knots and Spatial Row sliders, and Save&Next / Apply-to-All buttons.
On "Apply to All" the chosen method/order are written back to the config
(fibra's "tune once, run headless" contract).
"""

from __future__ import annotations

import numpy as np

from ..containers import RSS
from ..config import ReductionConfig
from ..core import flatnorm as cfn
from .base import InteractiveStage, name_window, make_status

_METHODS = ("polynomial", "chebyshev", "legendre", "cubicspline")


class FlatnormTuner(InteractiveStage):
    section = "flatnorm"

    def __init__(self, config: ReductionConfig, rss: RSS):
        super().__init__(config)
        self.rss = rss
        self.data = rss.flux
        self.num_rows, self.num_cols = self.data.shape
        self.x_indices = np.arange(self.num_cols)
        self.edge_cut = int(config.flatnorm.edge_cut)
        self.active_method = config.flatnorm.method if config.flatnorm.method in _METHODS else "chebyshev"
        self.active_order = int(config.flatnorm.order)
        self.active_target = config.flatnorm.target if config.flatnorm.target in ("flat", "science") else "flat"
        self.apply_through = bool(config.flatnorm.apply_throughput)
        self.current_row_idx = 0

    def _fit(self, row_data):
        return cfn.fit_row(row_data, self.x_indices, method=self.active_method,
                           order=self.active_order, edge_cut=self.edge_cut,
                           sigma=self.config.flatnorm.sigma, iters=self.config.flatnorm.iters,
                           return_rejected=True)

    def build(self):
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Slider, RadioButtons
        from .base import PressButton as Button   # acts on mouse-down

        initial_fit, rejected_mask = self._fit(self.data[0, :])
        fig, ax = plt.subplots(figsize=(12, 7))
        name_window(fig, "flatnorm")
        plt.subplots_adjust(left=0.25, bottom=0.30, right=0.83)   # room for tick labels above the status strip
        self.fig, self.ax = fig, ax

        (self.line_raw,) = ax.plot(self.x_indices, self.data[0, :], color="black",
                                   alpha=0.5, label="Raw Data")
        (self.line_fit,) = ax.plot(self.x_indices, initial_fit, color="crimson",
                                   lw=2, label="Robust Model")
        self.scatter_outliers = ax.scatter(
            self.x_indices[rejected_mask], self.data[0, rejected_mask], color="orange",
            marker="o", facecolors="none", edgecolors="orange", alpha=0.35, s=45,
            zorder=3, label="Rejected Outliers")
        ax.axvline(self.edge_cut - 0.5, color="gray", linestyle=":", alpha=0.7,
                   label=f"{self.edge_cut}-px Guard Boundary")
        ax.axvline(self.num_cols - self.edge_cut - 0.5, color="gray", linestyle=":", alpha=0.7)
        ax.set_title(f"GUI Robust Inspector ({self.edge_cut}-Pixel Truncation) - "
                     f"Row {self.current_row_idx} / {self.num_rows}")
        ax.set_xlabel("Dispersion Axis (Pixels)")
        ax.set_ylabel("Counts (ADU)")
        ax.set_ylim(*self._yview(self.data[0, :], initial_fit, rejected_mask))
        ax.legend(loc="upper left")

        ax_methods = plt.axes([0.02, 0.6, 0.15, 0.20], facecolor="lightgray")
        self.rad_methods = RadioButtons(ax_methods, _METHODS,
                                        active=_METHODS.index(self.active_method))
        ax_methods.set_title("fit basis", fontsize=8)
        ax_target = plt.axes([0.02, 0.43, 0.15, 0.12], facecolor="lightgray")
        self.rad_target = RadioButtons(ax_target, ("flat", "science"),
                                       active=("flat", "science").index(self.active_target))
        ax_target.set_title("target (flat=master÷sci)", fontsize=8)
        _thr = ("apply throughput", "no throughput")
        ax_thru = plt.axes([0.02, 0.30, 0.15, 0.10], facecolor="lightgray")
        self.rad_thru = RadioButtons(ax_thru, _thr, active=0 if self.apply_through else 1)
        ax_order = plt.axes([0.25, 0.12, 0.60, 0.03], facecolor="lightgray")
        self.slider_order = Slider(ax_order, "Model Order / Knots", 1, 50,
                                   valinit=self.active_order, valfmt="%d")
        ax_row = plt.axes([0.25, 0.05, 0.60, 0.03], facecolor="lightgray")
        self.slider_row = Slider(ax_row, "Spatial Row", 0, self.num_rows - 1,
                                 valinit=0, valfmt="%d")
        self.say = make_status(self.fig, (0.25, 0.170, 0.60, 0.05), lines=2, fontsize=8.2)
        self.btn_next = Button(plt.axes([0.855, 0.20, 0.12, 0.05]), "Save & Next")
        self.btn_all = Button(plt.axes([0.855, 0.27, 0.12, 0.05]), "Apply to All")
        self.add_close_button(fig, [0.855, 0.34, 0.12, 0.05])

        self.slider_order.on_changed(self._update)
        self.slider_row.on_changed(self._update)
        self.rad_methods.on_clicked(self._change_method)
        self.rad_target.on_clicked(lambda lbl: setattr(self, "active_target", lbl))
        self.rad_thru.on_clicked(lambda lbl: setattr(self, "apply_through", lbl.startswith("apply")))
        self.btn_next.on_clicked(self._save_and_advance)
        self.btn_all.on_clicked(self._apply_globally)

    def _yview(self, row_data, fit, bad_mask):
        """y-limits framed on the robust model + inlier data (1-99 pct), so a few
        huge rejected outliers (cosmics, hot columns) don't flatten the model to a
        line at the bottom of the axes."""
        row_data = np.asarray(row_data, float)
        inl = row_data[~bad_mask] if (bad_mask is not None and np.any(~bad_mask)) else row_data
        finite_fit = np.asarray(fit, float)
        finite_fit = finite_fit[np.isfinite(finite_fit)]
        cand_lo, cand_hi = [], []
        if inl.size:
            cand_lo.append(np.nanpercentile(inl, 1)); cand_hi.append(np.nanpercentile(inl, 99))
        if finite_fit.size:
            cand_lo.append(finite_fit.min()); cand_hi.append(finite_fit.max())
        if not cand_lo:
            lo, hi = np.nanmin(row_data), np.nanmax(row_data)
        else:
            lo, hi = min(cand_lo), max(cand_hi)
        if not (np.isfinite(lo) and np.isfinite(hi)) or hi <= lo:
            lo, hi = float(np.nanmin(row_data)), float(np.nanmax(row_data))
            if hi <= lo:
                hi = lo + 1.0
        pad = 0.08 * (hi - lo) if hi > lo else max(1.0, abs(hi) * 0.1)
        return lo - pad, hi + pad

    def _update(self, _val):
        self.current_row_idx = int(self.slider_row.val)
        self.active_order = int(self.slider_order.val)
        row_data = self.data[self.current_row_idx, :]
        fit, bad_mask = self._fit(row_data)
        self.line_raw.set_ydata(row_data)
        self.line_fit.set_ydata(fit)
        if np.any(bad_mask):
            self.scatter_outliers.set_offsets(
                np.column_stack((self.x_indices[bad_mask], row_data[bad_mask])))
            self.scatter_outliers.set_visible(True)
        else:
            self.scatter_outliers.set_visible(False)
        self.ax.set_title(f"GUI Robust Inspector ({self.edge_cut}-Pixel Truncation) - "
                          f"Row {self.current_row_idx} / {self.num_rows}")
        self.ax.set_ylim(*self._yview(row_data, fit, bad_mask))
        self.say(f"row {self.current_row_idx}: {self.active_method}, "
                 f"order/knots {self.active_order} — "
                 f"{int(bad_mask.sum())} pixel(s) rejected")
        self.fig.canvas.draw_idle()

    def _change_method(self, label):
        self.active_method = label
        self._update(None)

    def _save_and_advance(self, _event):
        self.say(f"row {self.current_row_idx}: model saved "
                 f"({self.active_method}, order/knots {self.active_order}); advancing")
        # fibra keeps a single global method/order, so this advances the inspector
        # to the next fiber (the final product comes from "Apply to All").
        if self.current_row_idx < self.num_rows - 1:
            self.slider_row.set_val(self.current_row_idx + 1)

    def _apply_globally(self, _event):
        self.say(f"applying {self.active_method} "
                 f"(order/knots {self.active_order}) to all "
                 f"{self.num_rows} fibers…")
        self.commit(save=True)            # write method/order to the config
        import matplotlib.pyplot as plt
        plt.close(self.fig)

    def collect(self):
        return {"method": self.active_method, "order": int(self.active_order),
                "target": self.active_target, "apply_throughput": bool(self.apply_through)}


def launch(config: ReductionConfig, rss_path: str):
    FlatnormTuner(config, RSS.read(rss_path)).run()
