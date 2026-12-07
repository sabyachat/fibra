"""
fibra.gui.stdcor_gui
-----------------------
Standard-star Moffat-extraction inspector.  Tier-0 (``std_corr_moffat.py``) had
no interactive widgets, but it *did* produce a rich three-panel diagnostic: the
IFU plane at the central wavelength (with the fitted centroid and a PSF-FWHM
circle), the atmospheric-dispersion / seeing tracks (centroid x/y and Moffat
FWHM versus wavelength), and the reconstructed 1-D spectrum.  This tuner now
reproduces those panels and makes them live: the two parameters (``n_bins`` and
``alpha_multiple``) have sliders, "Re-extract" re-runs the
core, and on close the chosen values are written back into the config (fibra's
"tune once -> run headless" contract).

The panels are drawn from the diagnostics the core itself returns
(``extract_standard(..., return_diagnostics=True)``), so what you see is exactly
the centroid/width tracks the extraction used -- not a re-derivation.
"""

from __future__ import annotations

import numpy as np

from ..containers import RSS
from ..config import ReductionConfig
from ..core import stdcor as cstd
from ..core.stdcor import MOFFAT_FWHM
from ..instrument import get_spectrograph
from .base import InteractiveStage, name_window, make_status


class StdcorTuner(InteractiveStage):
    section = "stdcor"

    def __init__(self, config: ReductionConfig, rss: RSS, fibermap=None, out_path: str = None):
        super().__init__(config)
        self.rss = rss
        self.fm = fibermap if fibermap is not None else getattr(rss, "fibermap", None)
        self.spec = get_spectrograph(config.instrument)
        self.out_path = out_path
        p = config.stdcor
        self.n_bins = int(p.n_bins)
        self.alpha_multiple = float(p.alpha_multiple)
        self.fix_fwhm = bool(getattr(p, "fix_fwhm", False))
        self.spectrum = None
        self.diag = None

    # -- sky-fiber flag (so the object-only panels can drop distant sky fibers) --
    def _derive_is_sky(self, nfib):
        """Per-fiber sky flag: from the fiber map (is_sky, else a 'Type' column),
        falling back to the instrument's sky_fibers trace ids only if the map
        carries no sky information at all."""
        fm = self.fm
        trace = getattr(fm, "trace", None)
        if trace is None:
            return None
        arr = np.zeros(nfib, bool)
        fm_sky = fm.sky_mask() if hasattr(fm, "sky_mask") else getattr(fm, "is_sky", None)
        if fm_sky is not None and np.asarray(fm_sky, bool).any():
            for t, s in zip(trace, fm_sky):
                i = int(t) - 1
                if 0 <= i < nfib:
                    arr[i] = bool(s)
            return arr
        sky_ids = {int(s) for s in (getattr(self.spec, "sky_fibers", ()) or ())}
        if sky_ids:
            for t in trace:
                i = int(t) - 1
                if 0 <= i < nfib:
                    arr[i] = int(t) in sky_ids
            return arr
        return None

    # -- core call (single source of truth for the tracks) ---------------
    def _extract(self):
        self.spectrum, self.diag = cstd.extract_standard(
            self.rss, fibermap=self.fm, n_bins=int(self.n_bins),
            alpha_multiple=float(self.alpha_multiple),
            fix_fwhm=bool(self.fix_fwhm),
            return_diagnostics=True)
        sky = self._derive_is_sky(self.rss.flux.shape[0])   # robust flag for the panels
        if sky is not None:
            self.diag["is_sky"] = sky
        return self.spectrum

    def _wave(self):
        wl = getattr(self.spectrum, "wavelength", None)
        n = self.spectrum.flux.size
        return np.asarray(wl, float) if wl is not None else np.arange(n)

    def _bin_wave(self, vb=None):
        """Per-bin centres mapped from pixel index onto the wavelength axis."""
        w = self._wave()
        vb = self.diag["vbin"] if vb is None else vb
        return np.interp(vb, np.arange(w.size), w)

    # -- widgets ---------------------------------------------------------
    def build(self):
        import matplotlib.pyplot as plt
        from matplotlib.widgets import RadioButtons, Slider
        from .base import PressButton as Button   # acts on mouse-down
        from matplotlib.patches import Circle

        self._extract()                                # fills self.spectrum + self.diag
        d = self.diag

        fig = plt.figure(figsize=(16, 9)); self.fig = fig
        name_window(fig, "stdcor")
        fig.subplots_adjust(bottom=0.16, hspace=0.34, wspace=0.30, top=0.92)
        fig.suptitle("Standard-star Moffat extraction -- set n_bins / radius, "
                     "Re-extract, close", fontweight="bold")
        gs = fig.add_gridspec(2, 3)
        self.ax_map = fig.add_subplot(gs[0, 0])     # object fibers (all object, no sky)
        self.ax_rad = fig.add_subplot(gs[0, 1])     # radial profile (object fibers only)
        self.ax_trk = fig.add_subplot(gs[0, 2])     # tracks last: its twin FWHM axis/label
        self.ax_fwhm = self.ax_trk.twinx()          # then sits at the right figure edge
        self.ax_spec = fig.add_subplot(gs[1, :])    # reconstructed spectrum (full width)

        self._draw_spatial(Circle)
        self._draw_radial()
        self._draw_tracks()
        self._draw_spectrum()

        self.s_bins = Slider(plt.axes([0.10, 0.07, 0.34, 0.03], facecolor="whitesmoke"),
                             "n_bins", 5, 100, valinit=self.n_bins, valstep=1)
        self.s_alpha = Slider(plt.axes([0.10, 0.03, 0.34, 0.03], facecolor="whitesmoke"),
                              "radius x alpha", 1.0, 12.0, valinit=self.alpha_multiple)
        self.say = make_status(self.fig, (0.56, 0.095, 0.41, 0.045), lines=2, fontsize=8.2)
        ax_fw = plt.axes([0.46, 0.02, 0.09, 0.075], facecolor="whitesmoke")
        ax_fw.set_title("Moffat width", fontsize=8)
        self.r_fwhm = RadioButtons(ax_fw, ["variable α", "fixed α"],
                                   active=(1 if self.fix_fwhm else 0))

        def _fwhm_mode(label):
            self.fix_fwhm = label.startswith("fixed")
            self.say(f"Moffat width mode: {label} — press Re-extract to apply")
        self.r_fwhm.on_clicked(_fwhm_mode)
        self.b_apply = Button(plt.axes([0.56, 0.035, 0.16, 0.05]), "Re-extract",
                              color="lightgreen", hovercolor="mediumseagreen")
        self.b_apply.on_clicked(self._on_apply)
        self.add_close_button(fig, [0.75, 0.035, 0.12, 0.05])

    # -- panel drawing ---------------------------------------------------
    def _draw_spatial(self, Circle):
        """Top-left: all OBJECT fibers at the central wavelength (sky fibers dropped),
        shown at the full object-IFU extent. Fit fibers are coloured by intensity."""
        d = self.diag
        x, y, valid = d["x_map"], d["y_map"], d["valid"]
        star = d["star"]
        sky = d.get("is_sky")
        obj = valid & (~sky if sky is not None else np.ones_like(valid))  # object (non-sky) fibers
        non_star = obj.copy(); non_star[star] = False
        mid = self.spectrum.flux.size // 2
        mid_int = self.rss.flux[:, mid]
        ax = self.ax_map; ax.clear()
        ax.scatter(x[non_star], y[non_star], facecolors="none", edgecolors="lightgrey",
                   s=120, label="object fibers")
        self._sc = ax.scatter(x[star], y[star], c=mid_int[star], cmap="viridis",
                              s=120, label="fit fibers")
        cx, cy = d["cx"][mid], d["cy"][mid]
        fwhm = float(d["fwhm"][mid])
        ax.plot(cx, cy, "rx", ms=12, mew=3, label="centroid")
        ax.add_patch(Circle((cx, cy), fwhm / 2.0, fill=False, color="red",
                            ls="--", lw=2, label=f'PSF FWHM ({fwhm:.2f}")'))
        # show ALL object fibers (full object-IFU extent), not just the star bundle
        if obj.any():
            pad = d["pitch"]
            ax.set_xlim(np.min(x[obj]) - pad, np.max(x[obj]) + pad)
            ax.set_ylim(np.min(y[obj]) - pad, np.max(y[obj]) + pad)
        ax.set_aspect("equal")
        ax.set_title("Object fibers @ central wavelength")
        ax.set_xlabel("sky x (arcsec)"); ax.set_ylabel("sky y (arcsec)")
        ax.legend(loc="upper left", fontsize=8)

    def _draw_tracks(self):
        d = self.diag
        w = self._wave(); bw = self._bin_wave()
        ax, axf = self.ax_trk, self.ax_fwhm
        ax.clear(); axf.clear()
        ax.plot(w, d["cx"], color="blue", label="x centroid")
        ax.plot(w, d["cy"], color="orange", label="y centroid")
        ax.scatter(bw, d["fx0"], s=18, color="blue", alpha=0.5, zorder=3)
        ax.scatter(bw, d["fy0"], s=18, color="orange", alpha=0.5, zorder=3)
        ax.set_title("ADR drift & seeing track")
        ax.set_xlabel("wavelength (A)" if getattr(self.spectrum, "wavelength", None) is not None
                      else "pixel")
        ax.set_ylabel("centroid (arcsec)"); ax.grid(True, ls="--", alpha=0.4)
        fwhm = np.asarray(d["fwhm"], float)
        axf.plot(w, fwhm, color="green", ls="--", lw=2, label="Moffat FWHM")
        axf.scatter(bw, MOFFAT_FWHM * d["fal"], s=18, color="green", alpha=0.5, zorder=3)
        axf.set_ylabel("PSF FWHM (arcsec)", color="green")
        axf.yaxis.set_label_position("right")          # keep the twin label on the right
        axf.tick_params(axis="y", labelcolor="green")
        lo, hi = np.nanpercentile(fwhm, [2, 98])        # scale to the seeing, not to a wild bin
        pad = max(0.15, 0.4 * (hi - lo))
        axf.set_ylim(max(0.0, lo - pad), hi + pad)
        lines = ax.get_lines() + axf.get_lines()
        ax.legend(lines, [l.get_label() for l in lines], loc="best", fontsize=8)

    def _draw_radial(self):
        """Radial profile: every OBJECT fiber's white-light flux vs its distance from
        the fitted centroid (sky fibers dropped), with the fitted q=2 Moffat and the
        alpha_multiple*alpha selection radius."""
        d = self.diag; wf = d["white_fit"]
        r, f, valid = d["rad_r"], d["rad_f"], d["valid"]
        sky = d.get("is_sky")
        obj = valid & (~sky if sky is not None else np.ones_like(valid))
        in_star = np.zeros_like(valid); in_star[d["star"]] = True
        ax = self.ax_rad; ax.clear()
        out = obj & ~in_star
        ax.scatter(r[out], f[out], s=22, facecolors="none", edgecolors="0.6", label="object fibers")
        ax.scatter(r[in_star], f[in_star], s=26, color="tab:blue", label="fit fibers")
        rmax = float(np.nanmax(r[obj])) if obj.any() else d["clip_radius"] * 2
        rr = np.linspace(0, rmax, 200)
        model = wf["A"] * (1.0 + (rr / wf["alpha"]) ** 2) ** (-2.0) + wf["bg"]
        ax.plot(rr, model, color="red", lw=2, label=f'Moffat q=2 (\u03b1={wf["alpha"]:.2f}")')
        amul = float(d.get("alpha_multiple", 5.0))
        r = float(d["clip_radius"]); alpha = float(wf["alpha"])
        eff = r / alpha if alpha > 0 else amul          # the TRUE multiple of alpha actually used
        if eff > amul * 1.05:        # floor grew the radius (undersampled PSF) -> say so
            lab = f'radius {r:.2f}" = {eff:.1f}\u03b1 (floored from {amul:.1f}\u03b1)'
        else:
            lab = f'radius {r:.2f}" = {eff:.1f}\u03b1'
        ax.axvline(r, color="red", ls="--", lw=1.2, label=lab)
        ax.set_title("Radial profile (white light)")
        ax.set_xlabel("radius from centroid (arcsec)"); ax.set_ylabel("fiber flux")
        ax.grid(True, ls="--", alpha=0.3); ax.legend(fontsize=7, loc="upper right")

    def _draw_spectrum(self):
        w = self._wave()
        ax = self.ax_spec; ax.clear()
        fl_raw = np.asarray(self.spectrum.flux, float)
        ax.plot(w, fl_raw, color="0.75", lw=0.6, label="per pixel")
        from scipy.ndimage import median_filter
        good = np.where(np.isfinite(fl_raw), fl_raw, np.nanmedian(fl_raw))
        sm = median_filter(good, size=31, mode="nearest")
        (self.line_spec,) = ax.plot(w, sm, color="black", lw=1.4, label="31-px running median")
        ax.legend(fontsize=7, loc="upper right")
        r = float(self.diag["clip_radius"]); alpha = float(self.diag["white_fit"]["alpha"])
        eff = r / alpha if alpha > 0 else 0.0
        ax.set_title(f"reconstructed standard ({self.n_bins} bins, "
                     f"{self.diag['star'].size} fit fibers, r \u2264 {r:.2f}\" = {eff:.1f}\u03b1)")
        ax.set_xlabel("wavelength (A)" if getattr(self.spectrum, "wavelength", None) is not None
                      else "pixel")
        ax.set_ylabel("total reconstructed counts"); ax.grid(True, ls="--", alpha=0.3)
        fl = sm[np.isfinite(sm)]
        if fl.size:                       # range from the smoothed star, not from per-pixel noise spikes
            lo, hi = np.percentile(fl, [1, 99])
            pad = 0.6 * (hi - lo) if hi > lo else 1.0
            ax.set_ylim(min(lo - pad, 0.0), hi + pad)

    def _on_apply(self, _event):
        self.say(f"re-extracting: n_bins={int(self.s_bins.val)}, "
                 f"radius x alpha = {self.s_alpha.val:.2f}…")
        self.n_bins = int(self.s_bins.val)
        self.alpha_multiple = float(self.s_alpha.val)
        from matplotlib.patches import Circle
        self._extract()
        self._draw_spatial(Circle)
        self._draw_radial()
        self._draw_tracks()
        self._draw_spectrum()
        self.fig.canvas.draw_idle()

    # -- config write-back ----------------------------------------------
    def collect(self):
        return {"n_bins": int(self.n_bins),
                "alpha_multiple": float(self.alpha_multiple),
                "fix_fwhm": bool(self.fix_fwhm)}


def launch(config: ReductionConfig, rss_path: str, fibermap=None):
    rss = RSS.read(rss_path)
    if fibermap is None:                           # use the standard's fiber map (sky_x/sky_y)
        fibermap = getattr(rss, "fibermap", None)
        if fibermap is None and config.paths.fibermap:
            from ..containers import FiberMap
            try:
                fibermap = FiberMap.from_csv(config.paths.fibermap)
            except Exception:
                fibermap = None
    StdcorTuner(config, rss, fibermap=fibermap).run()
