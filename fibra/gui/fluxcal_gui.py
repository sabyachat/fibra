"""
fibra.gui.fluxcal_gui
------------------------
Interactive sensitivity-function fitter -- a faithful port of the Tier-0
``interactive_sensfunc_gui`` in ``flux_calib.py``: a single window showing the
log-sensitivity points with the fitted envelope, a function radio
(spline3/legendre/chebyshev), an Order text box, and right-click toggling of
individual points; on Accept the tuned function/order are written back to the
config (fibra's "tune once, run headless" contract).
"""

from __future__ import annotations

import numpy as np

from ..config import ReductionConfig
from ..core import fluxcal as cfx
from .base import InteractiveStage, name_window, make_status, clip_textbox, mouse_kind

_FUNCS = ("spline3", "legendre", "chebyshev")


class SensfuncTuner(InteractiveStage):
    section = "fluxcal"

    def __init__(self, config: ReductionConfig, sens_w, log_sens, full_wave=None,
                 diag=None, std=None):
        super().__init__(config)
        self.std = std                  # kept so sampling changes can RESAMPLE live
        self.cat_wave = np.asarray(sens_w, float)
        self.log_sens = np.asarray(log_sens, float)
        self.full_wave = (np.asarray(full_wave, float)
                          if full_wave is not None else self.cat_wave)
        self.diag = diag                # Tier-0 catalog/observation arrays (optional)
        p = config.fluxcal
        self.state = {"func": p.function if p.function in _FUNCS else "spline3",
                      "order": int(p.order),
                      "user_mask": np.ones(len(self.cat_wave), bool),
                      "auto_mask": np.zeros(len(self.cat_wave), bool)}

    # -- fitting ---------------------------------------------------------
    def _fit(self):
        p = self.config.fluxcal
        env, rej = cfx.sensfunc_fit(self.cat_wave, self.log_sens,
                                    function=self.state["func"], order=self.state["order"],
                                    low_reject=p.low_reject, high_reject=p.high_reject,
                                    niter=p.niter, user_mask=self.state["user_mask"])
        self.state["auto_mask"] = rej
        self._env = env                       # envelope sampled at the catalog points
        return np.interp(self.full_wave, self.cat_wave, env)

    def _residuals(self):
        """Fit residuals at the catalog points and the rms over the points actually
        used (so the rejection bands match what sensfunc_fit applied)."""
        res = self.log_sens - self._env
        used = self.state["user_mask"] & ~self.state["auto_mask"]
        rms = float(np.std(res[used])) if used.any() else 0.0
        return res, rms

    # -- widgets ---------------------------------------------------------
    def build(self):
        import matplotlib.pyplot as plt
        from matplotlib.widgets import RadioButtons, TextBox
        from .base import PressButton as Button   # acts on mouse-down

        fig = plt.figure(figsize=(12, 8))
        name_window(fig, "fluxcal")
        plt.subplots_adjust(bottom=0.25)
        self.fig = fig
        self.ax = fig.add_axes([0.10, 0.49, 0.86, 0.44])           # main fit
        self.ax_resid = fig.add_axes([0.10, 0.315, 0.86, 0.13],     # residuals
                                     sharex=self.ax)
        ax = self.ax

        full_curve = self._fit()
        self.sc_pts = ax.scatter(self.cat_wave, self.log_sens, color="black",
                                 label="Valid Points")
        self.scatter_rej = ax.scatter(
            self.cat_wave[self.state["auto_mask"]], self.log_sens[self.state["auto_mask"]],
            color="red", s=50, marker="x", label="Rejected (Auto or Manual)", zorder=3)
        (self.line_fit,) = ax.plot(
            self.full_wave, full_curve, color="blue", linewidth=2,
            label=f"Sensfunc ({self.state['func']}, {self.state['order']})")
        ax.set_title("Interactive Sensitivity Fitting\n"
                     "Click near a point (either panel) to remove/restore it "
                     "by hand")
        ax.set_ylabel("Log10( System Efficiency Scalar )")
        ax.legend(loc="upper left")
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.tick_params(labelbottom=False)

        # -- residuals panel (makes the sigma-rejection legible) --
        p = self.config.fluxcal
        res, rms = self._residuals()
        self._res = res                        # cached for click hit-testing
        self.ax_resid.axhline(0.0, color="grey", lw=1)
        (self.band_hi,) = self.ax_resid.plot(
            [self.cat_wave.min(), self.cat_wave.max()], [p.high_reject * rms] * 2,
            color="red", ls="--", lw=1)
        (self.band_lo,) = self.ax_resid.plot(
            [self.cat_wave.min(), self.cat_wave.max()], [-p.low_reject * rms] * 2,
            color="red", ls="--", lw=1)
        self.sc_res = self.ax_resid.scatter(self.cat_wave, res, color="black", s=18)
        am = self.state["auto_mask"]
        self.sc_res_rej = self.ax_resid.scatter(
            self.cat_wave[am], res[am], color="red", marker="x", s=40, zorder=3)
        self.ax_resid.set_ylabel("residual")
        self.ax_resid.set_xlabel("Wavelength (Angstroms)")
        self.ax_resid.grid(True, linestyle="--", alpha=0.4)

        ax_func = plt.axes([0.15, 0.05, 0.15, 0.15])
        self.radio_func = RadioButtons(ax_func, _FUNCS, active=_FUNCS.index(self.state["func"]))
        p = self.config.fluxcal
        ax_order = plt.axes([0.37, 0.11, 0.06, 0.04])
        self.text_order = TextBox(ax_order, "order ", initial=str(self.state["order"]))
        ax_lo = plt.axes([0.50, 0.11, 0.05, 0.04])
        self.text_lo = TextBox(ax_lo, "loRej ", initial=str(p.low_reject))
        ax_hi = plt.axes([0.63, 0.11, 0.05, 0.04])
        self.text_hi = TextBox(ax_hi, "hiRej ", initial=str(p.high_reject))
        ax_nit = plt.axes([0.76, 0.11, 0.05, 0.04])
        self.text_niter = TextBox(ax_nit, "nIter ", initial=str(p.niter))
        ax_tel = plt.axes([0.40, 0.04, 0.06, 0.04])
        self.text_tel = TextBox(ax_tel, "Tel m ", initial=str(p.telescope_diameter_m))
        ax_band = plt.axes([0.62, 0.04, 0.05, 0.04])
        self.text_band = TextBox(ax_band, "Band \u00c5 ", initial=str(p.band_width))
        # -- sampling: these change WHICH points exist, so they resample --
        ax_step = plt.axes([0.74, 0.04, 0.05, 0.04])
        self.text_step = TextBox(ax_step, "Step \u00c5 ",
                                 initial=str(getattr(p, "sample_step", 0.0)))
        ax_excl = plt.axes([0.42, 0.16, 0.40, 0.035])
        self.text_excl = TextBox(ax_excl, "Exclude \u00c5 ",
                                 initial=str(getattr(p, "sample_exclude", "") or ""))
        _UNITS = ("flux", "abmag")
        _u = str(getattr(p, "catalog_units", "flux")).lower()
        ax_units = plt.axes([0.02, 0.05, 0.10, 0.10])
        self.radio_units = RadioButtons(ax_units, _UNITS,
                                        active=_UNITS.index(_u) if _u in _UNITS else 0)
        ax_units.set_title("catalog", fontsize=8)
        ax_apply = plt.axes([0.85, 0.10, 0.12, 0.06])
        self.btn_apply = Button(ax_apply, "Accept", color="lightgreen")
        ax_restore = plt.axes([0.85, 0.035, 0.12, 0.05])
        self.btn_restore = Button(ax_restore, "Restore pts")
        self.btn_restore.on_clicked(self._restore_points)
        self.say = make_status(fig, (0.10, 0.208, 0.86, 0.048), lines=2, fontsize=8.2)
        clip_textbox(self.text_order, self.text_lo, self.text_hi,
                     self.text_niter, self.text_tel, self.text_band,
                     self.text_step, self.text_excl)

        fig.canvas.mpl_connect("button_press_event", self._on_click)
        self._build_catalog_window()           # Tier-0 catalog panels (if data given)
        self.radio_func.on_clicked(self._update)
        self.text_order.on_submit(self._update)
        self.text_lo.on_submit(self._update)
        self.text_hi.on_submit(self._update)
        self.text_niter.on_submit(self._update)
        self.btn_apply.on_clicked(self._accept)
        for tb in (self.text_band, self.text_step, self.text_excl, self.text_tel):
            tb.on_submit(self._resample)
        self.radio_units.on_clicked(self._resample)
        self.add_close_button(fig, [0.905, 0.945, 0.08, 0.045])

    def _resample(self, _event=None):
        """Re-sample the standard with the current sampling settings.

        Band, step, exclusions, catalog units and telescope diameter decide
        WHICH points exist and their values, so they cannot just refit the old
        points -- previously Band was only written to the config on Accept and
        the points on screen never changed. Hand-removed points are cleared,
        since they refer to the previous point set.
        """
        if self.std is None:
            self.say("sampling changes take effect on the next launch (no "
                     "standard spectrum attached to this window)", error=True)
            return
        p = self.config.fluxcal
        try:
            p.band_width = float(self.text_band.text)
            p.sample_step = float(self.text_step.text or 0)
            p.telescope_diameter_m = float(self.text_tel.text)
        except (ValueError, TypeError):
            self.say("band, step and telescope must be numbers", error=True)
            return
        p.sample_exclude = str(self.text_excl.text or "").strip()
        p.catalog_units = str(self.radio_units.value_selected)
        import io as _io, contextlib as _cl
        buf = _io.StringIO()
        try:
            with _cl.redirect_stdout(buf):
                sw, ls, wave, info = cfx.raw_sens_points(
                    self.std, catalog=p.catalog, extinction=p.extinction,
                    telescope_diameter_m=p.telescope_diameter_m,
                    band_width=p.band_width, catalog_scale=p.catalog_scale,
                    catalog_units=p.catalog_units, sample_step=p.sample_step,
                    sample_exclude=p.sample_exclude)
        except Exception as e:
            self.say(f"resample failed: {e}", error=True)
            return
        if sw.size < 4:
            self.say(f"only {sw.size} points with these settings -- need at least 4",
                     error=True)
            return
        warn = [l for l in buf.getvalue().splitlines() if "WARNING" in l]
        self.cat_wave, self.log_sens = np.asarray(sw, float), np.asarray(ls, float)
        self.full_wave, self.diag = np.asarray(wave, float), info
        self.state["user_mask"] = np.ones(self.cat_wave.size, bool)
        self.state["auto_mask"] = np.zeros(self.cat_wave.size, bool)
        self._res = None
        self.sc_pts.set_offsets(np.column_stack((self.cat_wave, self.log_sens)))
        self.ax.relim(); self.ax.autoscale_view()
        self._update()
        self.say(f"resampled: {sw.size} points ({p.catalog_units}, band "
                 f"{p.band_width:g} A, step {p.sample_step:g} A"
                 + (f", excluding {p.sample_exclude}" if p.sample_exclude else "") + ")"
                 + (f"  |  {warn[0].split('WARNING:')[-1].strip()[:90]}" if warn else ""),
                 error=bool(warn))

    def _update(self, _event=None):
        self.state["func"] = self.radio_func.value_selected
        try:
            self.state["order"] = max(2, int(float(self.text_order.text)))
        except (ValueError, TypeError):
            # an empty/garbled order box must NOT freeze the window: keep the
            # last good order, say so, and carry on
            self.say(f"order '{self.text_order.text}' is not a number — "
                     f"keeping order {self.state['order']}", error=True)
        # live rejection controls feed _fit (reads cfg.fluxcal.low_reject/high_reject/niter)
        p = self.config.fluxcal
        try:
            p.low_reject = float(self.text_lo.text)
            p.high_reject = float(self.text_hi.text)
            p.niter = max(0, int(self.text_niter.text))
        except (ValueError, AttributeError):
            pass
        full_curve = self._fit()
        self.line_fit.set_ydata(full_curve)
        self.line_fit.set_label(f"Sensfunc ({self.state['func']}, {self.state['order']})")
        # residuals first (they feed the resid-panel crosses), then ONE overlay refresh
        res, rms = self._residuals()
        self._res = res                        # cached for click hit-testing
        self.sc_res.set_offsets(np.column_stack((self.cat_wave, res)))
        self._refresh_rejected()
        n_auto = int(np.sum(self.state["auto_mask"]))
        n_user = int(np.sum(~self.state["user_mask"]))
        self.say(f"{self.state['func']} order {self.state['order']}: "
                 f"{n_auto} auto-rejected, {n_user} removed by hand, "
                 f"residual RMS {rms:.4f} dex")
        self.band_hi.set_ydata([p.high_reject * rms] * 2)
        self.band_lo.set_ydata([-p.low_reject * rms] * 2)
        self.ax_resid.relim(); self.ax_resid.autoscale_view()
        self.ax.legend(loc="upper left")
        self.fig.canvas.draw_idle()

    def _build_catalog_window(self):
        """Tier-0's catalog panels alongside the fit window: observed F_nu
        (raw + extinction-corrected), the catalog F_lambda profile, and the
        catalog F_nu on a log scale, each with the sampled band points marked.
        The main window is Tier-0's fourth panel (the sensitivity points)."""
        d = self.diag
        need = ("f_nu_raw", "f_nu_corr", "cat_wave", "cat_fnu", "cat_flam",
                "sampled_obs", "sampled_cat_fnu", "sampled_cat_flam")
        if not d or any(k not in d for k in need):
            return
        import matplotlib.pyplot as plt
        figc, axs = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
        name_window(figc, "fluxcal", "Catalog & Observation (Tier-0 panels)")
        self.fig_cat = figc

        axs[0].plot(self.full_wave, d["f_nu_raw"], color="lightcoral", alpha=0.5,
                    label="Observed Flux Density (Raw)")
        axs[0].plot(self.full_wave, d["f_nu_corr"], color="black", alpha=0.7,
                    label="Observed Flux Density (Extinction Corrected)")
        axs[0].scatter(self.cat_wave, d["sampled_obs"], color="red", zorder=4,
                       label="Sampled Bins")
        axs[0].set_ylabel("Obs. Flux\n(erg/s/cm2/Hz)")
        axs[0].set_title("Empirical Observation Translated to Absolute Frequency Space")

        axs[1].plot(d["cat_wave"], d["cat_flam"], color="green", alpha=0.5,
                    label="True Catalog Flux (F_lambda)")
        axs[1].scatter(self.cat_wave, d["sampled_cat_flam"], color="red", zorder=3,
                       label="Sampled Catalog Points")
        axs[1].set_ylabel("F_lambda\n(erg/s/cm2/A)")
        axs[1].set_title("Panel 2a: Theoretical Standard Star Catalog (Wavelength Domain)")

        axs[2].plot(d["cat_wave"], d["cat_fnu"], color="blue", alpha=0.5,
                    label="Theoretical Standard Flux (F_nu)")
        axs[2].scatter(self.cat_wave, d["sampled_cat_fnu"], color="red", zorder=3)
        axs[2].set_yscale("log")
        axs[2].set_ylabel("True Flux F_nu\n(erg/s/cm2/Hz)")
        axs[2].set_title("Panel 2b: Theoretical Catalog (Frequency Domain Transformation)")
        axs[2].set_xlabel("Wavelength (Angstroms)")

        for ax in axs:
            ax.legend(loc="best", fontsize=9)
            ax.grid(True, linestyle="--", alpha=0.5)
        figc.tight_layout()
        # the companion lives and dies with the fit window
        self.fig.canvas.mpl_connect(
            "close_event", lambda _e: plt.close(figc))

    def _refresh_rejected(self):
        """Redraw the red crosses (auto- and hand-rejected) in BOTH panels from
        the current masks. Called by _update and directly by every click, so a
        hand-removal is marked even if a parameter box is in a bad state."""
        rej = self.state["auto_mask"] | ~self.state["user_mask"]
        if np.any(rej):
            self.scatter_rej.set_offsets(np.column_stack(
                (self.cat_wave[rej], self.log_sens[rej])))
        else:
            self.scatter_rej.set_offsets(np.empty((0, 2)))
        self._paint_rej(self.scatter_rej, int(rej.sum()), 70)
        res = getattr(self, "_res", None)
        if res is None:
            res, _ = self._residuals()
            self._res = res
        self.sc_res_rej.set_offsets(np.column_stack((self.cat_wave[rej], res[rej]))
                                    if np.any(rej) else np.empty((0, 2)))
        self._paint_rej(self.sc_res_rej, int(rej.sum()), 55)
        self.fig.canvas.draw_idle()

    @staticmethod
    def _paint_rej(sc, n, size):
        """Re-assert the rejected-marker style after ``set_offsets``: a scatter
        created EMPTY (no auto-rejections at build) loses its scalar color on
        older matplotlib versions, so hand-removed points would get positions
        but render invisibly. Explicit color/size arrays are version-proof."""
        sc.set_color("red")
        sc.set_linewidth(2.0)
        sc.set_sizes(np.full(max(n, 1), float(size)))
        sc.set_zorder(3)

    def _on_click(self, event):
        """Left- OR right-click near a point -- in the fit panel or the
        residuals panel -- toggles it in/out of the fit by hand. Ignored while
        a toolbar tool (zoom/pan) is active, so navigation stays untouched."""
        if event.inaxes not in (self.ax, self.ax_resid):
            return
        if mouse_kind(event) is None or event.xdata is None:
            return
        tb = getattr(self.fig.canvas, "toolbar", None)
        if tb is not None and getattr(tb, "mode", ""):
            return                              # zoom/pan in progress
        yvals = (self.log_sens if event.inaxes is self.ax
                 else getattr(self, "_res", None))
        if yvals is None:
            return
        wr = self.cat_wave.max() - self.cat_wave.min()
        sr = (np.nanmax(yvals) - np.nanmin(yvals)) or 1.0
        nd = np.hypot((self.cat_wave - event.xdata) / (wr or 1.0),
                      (yvals - event.ydata) / sr)
        k = int(np.nanargmin(nd))
        if nd[k] >= 0.05:
            return
        self.state["user_mask"][k] = not self.state["user_mask"][k]
        self._update()
        self._refresh_rejected()               # cross appears no matter what
        verb = "restored" if self.state["user_mask"][k] else "removed by hand"
        n_user = int(np.sum(~self.state["user_mask"]))
        n_fit = int(np.sum(self.state["user_mask"] & ~self.state["auto_mask"]))
        self.say(f"point {self.cat_wave[k]:.1f} A {verb} — "
                 f"{n_user} hand-removed, {n_fit} in the fit")

    def _restore_points(self, _event=None):
        self.state["user_mask"][:] = True
        self._update()
        self.say("all hand-removed points restored")

    def _accept(self, _event):
        self.say("sensitivity accepted — parameters written to the config")
        self.commit(save=True)
        import matplotlib.pyplot as plt
        plt.close(self.fig)

    # -- config write-back ----------------------------------------------
    def collect(self):
        out = {"function": self.state["func"], "order": int(self.state["order"])}
        for tb, key, cast in ((getattr(self, "text_tel", None), "telescope_diameter_m", float),
                              (getattr(self, "text_band", None), "band_width", float),
                              (getattr(self, "text_lo", None), "low_reject", float),
                              (getattr(self, "text_hi", None), "high_reject", float),
                              (getattr(self, "text_niter", None), "niter", int),
                              (getattr(self, "text_step", None), "sample_step", float)):
            try:
                out[key] = cast(tb.text)
            except (ValueError, AttributeError):
                pass
        if getattr(self, "text_excl", None) is not None:
            out["sample_exclude"] = str(self.text_excl.text or "").strip()
        if getattr(self, "radio_units", None) is not None:
            out["catalog_units"] = str(self.radio_units.value_selected)
        return out


# the fitted multiplicative sensitivity (10**envelope) the caller can read back
def fit_sensitivity_curve(tuner: SensfuncTuner) -> np.ndarray:
    return 10.0 ** tuner._fit()


def launch(config: ReductionConfig, std_path: str):
    """Interactive sensitivity-function fitter / inspector for a standard-star
    1-D spectrum (the stdcor ``_std1d`` output). Shows the log-sensitivity points
    with the fitted envelope and rejection bands; tune function/order, toggle
    points, Accept to write the choice back to the config. Needs ``fluxcal.catalog``."""
    from ..containers import Spectrum
    from ..cli import _read_std
    p = config.fluxcal
    if not p.catalog:
        raise SystemExit("tune fluxcal needs fluxcal.catalog (the reference standard table)")
    std_path = cfx._resolve_input(std_path, "standard spectrum")
    std = Spectrum(**_read_std(std_path))
    sw, ls, wave, info = cfx.raw_sens_points(
        std, catalog=p.catalog, extinction=p.extinction,
        telescope_diameter_m=p.telescope_diameter_m, band_width=p.band_width,
        catalog_scale=p.catalog_scale, catalog_units=p.catalog_units,
        sample_step=p.sample_step, sample_exclude=p.sample_exclude)
    if sw.size < 4:
        raise SystemExit("too few standard points to fit a sensitivity function "
                         "(check the standard spectrum and fluxcal.catalog overlap in wavelength)")
    SensfuncTuner(config, sw, ls, full_wave=wave, diag=info, std=std).run()
