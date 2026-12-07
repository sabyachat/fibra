"""
fibra.gui.background_gui
------------------------
Dedicated window for the IRAF apall-style in-aperture background.

Background fitting deserves its own window because judging it needs things the
extract tuner has no room for: the sampled rows shown against the *actual*
inter-fiber level, the fitted curve drawn through them, and -- the part that
decides whether the settings are right -- the residual left under the aperture
after subtraction.

Why it matters: the flat divides each fiber by its throughput, so any additive
light left in the aperture (scattered light, the wings of a bright neighbour)
is amplified by 1/throughput. On a fiber at 5% throughput an 8 e- pedestal
becomes 160 e- of spurious continuum with no sky lines in it. Removing it here,
before the division, is the only place it can be done cleanly.

Controls: click-to-pick sample windows (offsets from the trace, so one setting
serves every fiber), the IRAF ``b_sample`` string, the fit family
(chebyshev/legendre/polynomial) and order, and the sigma-rejection settings.
"""
from __future__ import annotations

import numpy as np

from ..containers import Image2D
from ..config import ReductionConfig
from ..core import extract as cext
from ..core import background as cext_bg
from .base import InteractiveStage, name_window, make_status

_FAMILIES = ("chebyshev", "legendre", "polynomial")
_SLIT_METHODS = ("spline3", "chebyshev", "legendre", "polynomial", "linear")


class BackgroundTuner(InteractiveStage):
    section = "extract"

    def __init__(self, config: ReductionConfig, image: Image2D, coeffs):
        super().__init__(config)
        self.image = image
        self.data = np.asarray(image.data, float)
        self.ny, self.nx = self.data.shape
        self.coeffs = np.asarray(coeffs, float)
        p = config.extract
        self.b_sample = str(p.b_sample)
        self.b_function = (str(p.b_function).lower()
                           if str(p.b_function).lower() in _FAMILIES else "chebyshev")
        self.enabled = str(p.background).lower() == "fit"
        self._pick = None
        self._pick_started = False

    # -- helpers --------------------------------------------------------
    def _offsets(self):
        try:
            return cext._parse_sample(self.b_sample)
        except Exception:
            return []

    def _windows(self):
        """Contiguous runs of the sampled offsets, as (lo, hi) pairs."""
        offs = self._offsets()
        if not offs:
            return []
        out, a, prev = [], offs[0], offs[0]
        for o in offs[1:] + [None]:
            if o is None or o != prev + 1:
                out.append((a, prev))
                a = o
            prev = o
        return out

    def _centres(self, col):
        return np.array([np.polyval(c, col) for c in self.coeffs], float) \
            if len(self.coeffs) else np.array([])

    def _nearest_centre(self, y, col):
        c = self._centres(col)
        if not c.size:
            return float(y)
        return float(c[int(np.argmin(np.abs(c - y)))])

    def _fit_at(self, col, centre):
        """Fitted background across the sampled offsets at one column."""
        offs = self._offsets()
        if not offs:
            return None, None
        o = np.asarray(offs, float)
        rows = np.clip(np.round(centre + o).astype(int), 0, self.ny - 1)
        y = self.data[rows, int(col)]
        order = int(min(self._w["order"].val, max(0, len(offs) - 1)))
        span = (float(o.min()), float(o.max()))
        A = cext._bg_basis(o, order, self.b_function, span=span)
        keep = np.isfinite(y)
        nit = int(self._w["niter"].val)
        lo_r, hi_r = float(self._w["lrej"].val), float(self._w["hrej"].val)
        coef = np.zeros(order + 1)
        for _ in range(max(0, nit) + 1):
            if keep.sum() <= order:
                break
            coef, *_ = np.linalg.lstsq(A[keep], y[keep], rcond=None)
            if nit <= 0:
                break
            resid = y - A @ coef
            s = np.std(resid[keep]) or np.inf
            new = keep & (resid > -lo_r * s) & (resid < hi_r * s)
            if new.sum() <= order + 1 or np.array_equal(new, keep):
                break
            keep = new
        return coef, keep

    def _bg_curve(self, col, centre, coef, lo, hi):
        oo = np.linspace(lo, hi, 200)
        o = np.asarray(self._offsets(), float)
        span = (float(o.min()), float(o.max()))
        order = coef.size - 1
        return oo, cext._bg_basis(oo, order, self.b_function, span=span) @ coef

    # -- figure ---------------------------------------------------------
    def build(self):
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Slider, RadioButtons, CheckButtons, TextBox
        from .base import PressButton as Button   # acts on mouse-down

        fig = plt.figure(figsize=(14, 9))
        self.fig = fig
        name_window(fig, "fibra - background fit")
        self.ax_prof = fig.add_axes([0.30, 0.56, 0.66, 0.38])
        self.ax_res = fig.add_axes([0.30, 0.30, 0.66, 0.20])
        self.ax_prof.set_ylabel("counts")
        self.ax_res.set_xlabel("offset from trace centre (px)")
        self.ax_res.set_ylabel("residual")

        def sax(y):
            return fig.add_axes([0.10, y, 0.15, 0.022], facecolor="lavender")

        self._w = {}
        self._w["icol"] = Slider(sax(0.90), "column", 1, self.nx - 1,
                                 valinit=self.nx // 2, valstep=1)
        self._w["ifib"] = Slider(sax(0.86), "fiber", 1, max(1, len(self.coeffs)),
                                 valinit=max(1, len(self.coeffs) // 2), valstep=1)
        self._w["order"] = Slider(sax(0.82), "bg order", 0, 6,
                                  valinit=int(self.config.extract.b_order), valstep=1)
        self._w["niter"] = Slider(sax(0.78), "reject iters", 0, 10,
                                  valinit=int(self.config.extract.b_niterate), valstep=1)
        self._w["lrej"] = Slider(sax(0.74), "low reject", 1.0, 6.0,
                                 valinit=float(self.config.extract.b_low_reject))
        self._w["hrej"] = Slider(sax(0.70), "high reject", 1.0, 6.0,
                                 valinit=float(self.config.extract.b_high_reject))

        ax_fam = fig.add_axes([0.035, 0.55, 0.13, 0.10], facecolor="whitesmoke")
        self.rad_fam = RadioButtons(ax_fam, _FAMILIES,
                                    active=_FAMILIES.index(self.b_function))
        ax_fam.set_title("fit family", fontsize=8)

        ax_en = fig.add_axes([0.035, 0.47, 0.16, 0.05], facecolor="whitesmoke")
        self.chk_en = CheckButtons(ax_en, ["subtract background"], [self.enabled])

        self.tb_sample = TextBox(fig.add_axes([0.10, 0.40, 0.15, 0.040]),
                                 "sample ", initial=self.b_sample)
        self.b_pick = Button(fig.add_axes([0.035, 0.33, 0.10, 0.045]),
                             "Pick window", color="wheat", hovercolor="orange")
        self.b_clear = Button(fig.add_axes([0.145, 0.33, 0.10, 0.045]),
                              "Clear windows", color="mistyrose",
                              hovercolor="lightcoral")
        self.b_surface = Button(fig.add_axes([0.035, 0.185, 0.21, 0.045]),
                                "2D surface (pick per wavelength)...",
                                color="lightsteelblue",
                                hovercolor="cornflowerblue")
        self.b_accept = Button(fig.add_axes([0.035, 0.25, 0.10, 0.05]),
                               "Accept", color="lightgreen",
                               hovercolor="mediumseagreen")
        self.b_close = Button(fig.add_axes([0.145, 0.25, 0.10, 0.05]), "Close")
        self.say = make_status(fig, (0.02, 0.02, 0.96, 0.18), lines=4)

        for k in ("icol", "ifib", "order", "niter", "lrej", "hrej"):
            self._w[k].on_changed(lambda _v: self._draw())
        self.rad_fam.on_clicked(self._on_family)
        self.chk_en.on_clicked(self._on_enable)
        self.tb_sample.on_submit(self._on_sample)
        self.b_pick.on_clicked(self._on_pick)
        self.b_surface.on_clicked(self._on_surface)
        self.b_clear.on_clicked(self._on_clear)
        self.b_accept.on_clicked(self._on_accept)
        self.b_close.on_clicked(self._on_close)
        fig.canvas.mpl_connect("button_press_event", self._on_click)
        self._draw()
        return fig

    # -- drawing --------------------------------------------------------
    def _draw(self):
        col = int(self._w["icol"].val)
        fib = int(self._w["ifib"].val) - 1
        cen = self._centres(col)
        if not cen.size:
            self.say("no traces available")
            return
        fib = int(np.clip(fib, 0, cen.size - 1))
        centre = float(cen[fib])
        p = self.config.extract
        lo_ap, hi_ap = float(p.lower), float(p.upper)
        offs = self._offsets()
        half = max(16, int(max(abs(min(offs)), abs(max(offs))) + 4)) if offs else 16

        rows = np.arange(max(0, int(centre) - half), min(self.ny, int(centre) + half + 1))
        prof = self.data[rows, col]
        o = rows - centre

        self.ax_prof.clear()
        self.ax_prof.plot(o, prof, color="0.25", lw=0.9, label="profile")
        self.ax_prof.axvspan(lo_ap, hi_ap, color="green", alpha=0.15, label="aperture")
        for (a, b) in self._windows():
            self.ax_prof.axvspan(a, b + 1, color="orange", alpha=0.20)
        # neighbouring traces, so you can see whether a window sits on one
        for c in cen:
            d = c - centre
            if abs(d) <= half and abs(d) > 1e-6:
                self.ax_prof.axvline(d, color="crimson", lw=0.8, ls=":")
        coef, keep = self._fit_at(col, centre)
        resid = None
        if coef is not None:
            oo, bb = self._bg_curve(col, centre, coef, o.min(), o.max())
            self.ax_prof.plot(oo, bb, color="dodgerblue", lw=1.4,
                              label=f"background ({self.b_function}, "
                                    f"order {coef.size - 1})")
            oa = np.asarray(offs, float)
            rws = np.clip(np.round(centre + oa).astype(int), 0, self.ny - 1)
            ys = self.data[rws, col]
            span = (float(oa.min()), float(oa.max()))
            model = cext._bg_basis(oa, coef.size - 1, self.b_function, span=span) @ coef
            self.ax_prof.plot(oa[keep], ys[keep], "b.", ms=6)
            if (~keep).any():
                self.ax_prof.plot(oa[~keep], ys[~keep], "rx", ms=7,
                                  label="rejected")
            resid = ys - model
        self.ax_prof.set_xlim(o.min(), o.max())
        self.ax_prof.legend(fontsize=7, loc="upper right")
        self.ax_prof.set_title(
            f"fiber {fib + 1}/{cen.size} at column {col}  (trace row "
            f"{centre:.1f})", fontsize=9)

        self.ax_res.clear()
        if resid is not None:
            oa = np.asarray(offs, float)
            self.ax_res.axhline(0, color="0.6", lw=0.8)
            self.ax_res.plot(oa[keep], resid[keep], "b.", ms=6)
            if (~keep).any():
                self.ax_res.plot(oa[~keep], resid[~keep], "rx", ms=7)
            self.ax_res.set_xlim(o.min(), o.max())
            rms = float(np.std(resid[keep])) if keep.any() else float("nan")
            # what the subtraction removes under the aperture, and what a
            # low-throughput fiber would see it amplified to
            ap_o = np.linspace(lo_ap, hi_ap, 25)
            ap_bg = cext._bg_basis(ap_o, coef.size - 1, self.b_function,
                                   span=(oa.min(), oa.max())) @ coef
            per_px = float(np.mean(ap_bg))
            total = per_px * (hi_ap - lo_ap)
            self.say(f"background under the aperture: {per_px:.2f} counts/px "
                     f"= {total:.1f} over {hi_ap - lo_ap:.1f} px.  fit residual "
                     f"rms {rms:.2f} ({int(keep.sum())}/{len(offs)} rows kept).  "
                     f"At 5% throughput this pedestal would be amplified to "
                     f"{total * 20:.0f} counts of spurious continuum.")
        else:
            self.say("no background sample: pick a window or type one, "
                     "e.g. -12:-8,8:12")
        self.fig.canvas.draw_idle()

    # -- callbacks ------------------------------------------------------
    def _on_family(self, label):
        self.b_function = str(label)
        self._draw()

    def _on_enable(self, _label):
        self.enabled = not self.enabled
        self.say(f"background subtraction {'ON' if self.enabled else 'OFF'} "
                 f"(written as extract.background on Accept)")

    def _on_sample(self, text):
        try:
            offs = cext._parse_sample(str(text))
        except Exception as e:
            self.say(f"! could not parse '{text}': {e}")
            return
        if not offs:
            self.say("! empty sample")
            return
        self.b_sample = str(text).strip()
        self._draw()

    def _on_pick(self, _e):
        if self._pick is None:
            self._pick = []
            self.b_pick.label.set_text("...picking")
            self.say("click two points on the PROFILE to add a window "
                     "(x axis is already the offset from the trace centre)")
        else:
            self._pick = None
            self.b_pick.label.set_text("Pick window")
        self.fig.canvas.draw_idle()

    def _on_clear(self, _e):
        self.b_sample = ""
        self._pick_started = False
        self.tb_sample.set_val("")
        self.say("windows cleared - pick or type a new sample")
        self._draw()

    def _on_click(self, event):
        if self._pick is None or event.inaxes is not self.ax_prof:
            return
        if event.xdata is None:
            return
        self._pick.append(float(event.xdata))
        if len(self._pick) < 2:
            self.say(f"first edge at offset {self._pick[0]:+.1f} px; "
                     f"click the second")
            return
        a, b = sorted(self._pick[:2])
        self._pick = []
        win = f"{a:.0f}:{b:.0f}"
        cur = self.b_sample.strip()
        self.b_sample = win if (not cur or not self._pick_started) else cur + "," + win
        self._pick_started = True
        self.tb_sample.set_val(self.b_sample)
        self._draw()

    def _on_surface(self, _e):
        """Open the 2D scattered-light surface picker on this image."""
        from .surface_gui import SurfaceTuner
        self.say("opening the 2D surface window: pick anchors in the fiber gaps "
                 "at each wavelength; close it to return here")
        SurfaceTuner(self.config, self.image, self.coeffs).run()
        ex = self.config.extract
        self.enabled = str(ex.background).lower() != "none"
        self.say(f"background = {ex.background}"
                 + (f", {len(cext_bg.parse_anchors(ex.bg2d_anchors))} sampled "
                    f"wavelengths" if str(ex.background).lower() == "surface"
                    else f", sample {ex.b_sample}"))
        self._draw()

    def _on_close(self, _e):
        import matplotlib.pyplot as plt
        self._safe_commit()
        plt.close(self.fig)

    def _on_accept(self, _e):
        ex = self.config.extract
        ex.background = "fit" if self.enabled else "none"
        ex.b_sample = self.b_sample
        ex.b_function = self.b_function
        ex.b_order = int(self._w["order"].val)
        ex.b_niterate = int(self._w["niter"].val)
        ex.b_low_reject = float(self._w["lrej"].val)
        ex.b_high_reject = float(self._w["hrej"].val)
        self.say(f"accepted: background={ex.background} sample={ex.b_sample} "
                 f"{ex.b_function} order {ex.b_order} "
                 f"reject {ex.b_niterate}x({ex.b_low_reject:g},{ex.b_high_reject:g})")

    def collect(self):
        return {"background": "fit" if self.enabled else "none",
                "b_sample": self.b_sample,
                "b_function": self.b_function,
                "b_order": int(self._w["order"].val),
                "b_niterate": int(self._w["niter"].val),
                "b_low_reject": float(self._w["lrej"].val),
                "b_high_reject": float(self._w["hrej"].val)}


def launch(config: ReductionConfig, image, coeffs):
    """Open the background tuner on an image plus its trace coefficients."""
    return BackgroundTuner(config, image, coeffs).run()
