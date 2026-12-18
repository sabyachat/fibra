"""
Contamination map window (opened from the Spectral Extraction window).

The flat is measured once with :mod:`fibra.core.contamination`: every trace is
fitted with a Gaussian plus a constant in a number of cross-cuts along the
dispersion, after the extraction's own background subtraction when one is
switched on (a 2D surface, or the apall fit under every fiber). The slit x
wavelength plane is split into sections (the two slit halves are pooled by
default, section 1 at the slit centre), and every section gets one aperture.
There are two ways to set it:

* **set half-width**: choose the section's half-width; the map shows the
  contamination that width gives at every fiber and wavelength.
* **set contamination**: choose the section's contamination; the section's
  half-width becomes the largest one whose median contamination stays below
  it, and the map shows the half-width that every fiber and wavelength would
  need to stay below it. With **per-fiber widths** each fiber then gets its
  own width in every wavelength section instead of the section's.

Click a section to select it; the two sliders show its half-width and its
median contamination, and moving either one switches to that way of setting.
**Same for all sections** copies the selected section's value to the others.
**Close** saves the products and applies the apertures to the extraction
window and its aperture table; **Cancel** closes without applying.

The fit follows extract.contam_fit: with ee (the default) the background comes
from the fibre-free rows and the Gaussians are fitted to the cores and then
together, so the Gaussian area is the 100% EE; with window a Gaussian plus a
constant is fitted within +-pitch/2 of each trace. **deblend neighbours**
(window alone) refits each trace after subtracting its neighbours' Gaussians.
"""
from __future__ import annotations

import os

import numpy as np

from ..config import ReductionConfig
from ..core import contamination as ct
from .base import InteractiveStage, name_window, make_status

WIDTHS = np.arange(1.0, 12.0001, 0.25)
T_MIN, T_MAX = 0.5, 20.0          # contamination slider range (%)


class ContaminationMap(InteractiveStage):
    section = "extract"

    def __init__(self, config: ReductionConfig, flat_data, coeffs, apset=None, *,
                 plate: float = 0.1267, out_dir: str = ".", on_apply=None,
                 background=None, bg_desc: str = ""):
        super().__init__(config)
        self.data = np.asarray(flat_data, float)
        self.coeffs = np.asarray(coeffs, float)
        self.apset = apset
        self.plate = float(plate)
        self.out_dir = out_dir or "."
        self.on_apply = on_apply
        self.background = background
        self.bg_desc = bg_desc or ("no background subtraction" if background is None else "")
        self.m = None
        self.n_slit, self.n_lambda = 4, 3
        self.reference = 0.05             # colour white point and the starting contamination
        self.ncuts = 15
        self.fold = True
        self.deblend = False
        self.core_only = False
        self.per_fiber = False
        self.wmax = None                  # largest half-width "set contamination" may give (px)
        self.show_encl = False
        self.mode = "width"               # "width": set half-width | "contamination": set contamination
        self.sel = (0, 0)
        self.Wfib = None
        self._guard = False
        self._finished = False
        self.applied_n = 0

    # -- data -------------------------------------------------------------
    def _measure(self):
        self.say(f"measuring {len(self.coeffs)} traces in {self.ncuts} cuts"
                 f"{' (deblending neighbours)' if self.deblend else ''}, {self.bg_desc}…")
        self.fig.canvas.draw(); self.fig.canvas.flush_events()
        fk = ct.fit_kwargs(self.config.extract)
        self.m = ct.measure(self.data, self.coeffs, ncuts=self.ncuts, half=20,
                            plate=self.plate, deblend=2 if self.deblend else 0,
                            background=self.background, **fk)
        self._grids()
        if self.wmax is None:
            self.wmax = float(np.round(0.6 * np.median(self.m.pitch) * 2) / 2)
            if hasattr(self, "tb_wmax"):
                self._guard = True
                try:
                    self.tb_wmax.set_val(f"{self.wmax:g}")
                finally:
                    self._guard = False
        self._sections(reinit=True)
        msg = (f"{self.m.nfib} fibers, {self.m.ncut} cuts, {self.bg_desc}; median pitch "
               f"{np.median(self.m.pitch):.2f} px, median sigma {np.nanmedian(self.m.sigma):.2f} px")
        nref = int((self.m.flags > 0).sum()) if self.m.flags is not None else 0
        if nref:
            msg += f"; {nref} wide fits beside gaps or slit ends refitted"
        if self.m.dropped:
            msg += "; dropped cuts: " + ", ".join(f"x={c} ({why})" for c, why in self.m.dropped)
        self.say(msg)

    def _grids(self):
        self.C, self.E = ct.width_grid(self.m, WIDTHS, core_only=self.core_only)

    def _current_halfwidths(self):
        """Half-width of the extraction aperture at every (fiber, cut)."""
        m = self.m
        if self.apset is None:
            w = 0.5 * (float(self.config.extract.upper) - float(self.config.extract.lower))
            return np.full(m.mu.shape, w)
        W = np.empty(m.mu.shape)
        for i in range(m.nfib):
            _, lo, hi = self.apset.bounds(i, m.cols.astype(float))
            W[i] = 0.5 * (hi - lo)
        return W

    def _sections(self, reinit=False):
        """(Re)build the sections; their widths start from the section medians of
        the extraction apertures (``reinit``) or of the widths now on the map."""
        base = self._current_halfwidths() if (reinit or not hasattr(self, "Wmap")) else self.Wmap
        self.fz, self.cz, self.slit_edges, self.col_edges = ct.sections(
            self.m, self.n_slit, self.n_lambda, fold=self.fold)
        self.Wsec = np.full((self.n_slit, self.n_lambda), np.nan)
        for zs in range(self.n_slit):
            for zl in range(self.n_lambda):
                v = ct.section_stats(base, self.fz, self.cz, zs, zl)
                v = v[np.isfinite(v)]
                if v.size:
                    self.Wsec[zs, zl] = float(np.round(np.median(v) * 20) / 20)
        fill = np.nanmedian(self.Wsec) if np.isfinite(self.Wsec).any() else 5.0
        self.Wsec[~np.isfinite(self.Wsec)] = fill
        if self.mode == "contamination":
            self.Tsec = np.full((self.n_slit, self.n_lambda), self.reference)
        else:
            self.Tsec = ct.section_contamination(self.C, WIDTHS, self.Wsec, self.fz, self.cz)
        self.sel = (min(self.sel[0], self.n_slit - 1), min(self.sel[1], self.n_lambda - 1))
        self._update()

    def _update(self):
        """Recompute the widths, the per-location values and the section values
        from the master values of the current mode (Wsec or Tsec)."""
        ok = np.isfinite(self.m.mu)
        self.Wfib = None
        if self.mode == "contamination":
            Wa = ct.auto_widths(self.C, WIDTHS, self.fz, self.cz, self.n_slit, self.n_lambda, self.Tsec)
            good = np.isfinite(Wa)
            self.Wsec[good] = np.minimum(Wa[good], self.wmax)
            Tcell = ct.section_width_map(self.Tsec, self.fz, self.cz, self.reference)
            self.Wneed = ct.width_for_target(self.C, WIDTHS, Tcell)
            if self.per_fiber:
                Tf = np.full((self.m.nfib, self.n_lambda), self.reference)
                okf = self.fz >= 0
                Tf[okf] = self.Tsec[self.fz[okf]]
                self.Wfib = np.minimum(ct.fiber_widths(self.C, WIDTHS, self.cz, self.n_lambda, Tf),
                                       self.wmax)
        else:
            self.Wneed = None
        Wsm = ct.section_width_map(self.Wsec, self.fz, self.cz, np.nanmedian(self.Wsec))
        if self.Wfib is not None:
            Wf = self.Wfib[:, self.cz]
            self.Wmap = np.where(np.isfinite(Wf), Wf, Wsm)
        else:
            self.Wmap = Wsm
        self.Cnow = ct.at_widths(self.C, WIDTHS, self.Wmap)
        self.Enow = ct.at_widths(self.E, WIDTHS, self.Wmap)
        self.Cnow[~ok] = np.nan
        self.Enow[~ok] = np.nan
        if self.mode == "width":
            self.Tsec = ct.section_contamination(self.C, WIDTHS, self.Wsec, self.fz, self.cz)

    # -- figure -------------------------------------------------------------
    def build(self):
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Slider, RadioButtons, CheckButtons, TextBox
        from .base import PressButton as Button   # acts on mouse-down

        fig = plt.figure(figsize=(15, 9.5)); self.fig = fig
        name_window(fig, "extract", "Contamination Map")
        fig.suptitle("Contamination map", fontsize=12, fontweight="bold", x=0.05, y=0.985, ha="left")
        self.ax_map = fig.add_axes([0.06, 0.36, 0.58, 0.57])
        self.ax_cb = fig.add_axes([0.65, 0.36, 0.012, 0.57])
        self.ax_cum = fig.add_axes([0.745, 0.56, 0.21, 0.37])
        self.ax_cum2 = self.ax_cum.twinx()

        # -- controls --
        self.tb_slit = TextBox(fig.add_axes([0.83, 0.47, 0.06, 0.03]), "slit sections", initial="4")
        self.tb_lam = TextBox(fig.add_axes([0.83, 0.43, 0.06, 0.03]), "wavelength sections", initial="3")
        self.tb_ref = TextBox(fig.add_axes([0.83, 0.39, 0.06, 0.03]), "reference (%)", initial="5")
        self.tb_cuts = TextBox(fig.add_axes([0.83, 0.35, 0.06, 0.03]), "cuts", initial=str(self.ncuts))
        self.tb_wmax = TextBox(fig.add_axes([0.83, 0.31, 0.06, 0.03]), "max half-width (px)",
                               initial="" if self.wmax is None else f"{self.wmax:g}")
        ax_mode = fig.add_axes([0.03, 0.155, 0.15, 0.085], facecolor="whitesmoke")
        ax_mode.set_title("aperture of each section", fontsize=8)
        self.rad = RadioButtons(ax_mode, ["set half-width", "set contamination"], active=0)
        ax_chk = fig.add_axes([0.19, 0.115, 0.17, 0.155], facecolor="whitesmoke")
        self.chk = CheckButtons(ax_chk, ["fold slit halves", "deblend neighbours", "core only",
                                         "per-fiber widths", "map enclosed light"],
                                [self.fold, self.deblend, self.core_only, self.per_fiber,
                                 self.show_encl])
        self.sl_w = Slider(fig.add_axes([0.50, 0.285, 0.27, 0.022], facecolor="whitesmoke"),
                           "half-width (px)", float(WIDTHS[0]), float(WIDTHS[-1]),
                           valinit=5.0, valstep=0.05)
        self.sl_t = Slider(fig.add_axes([0.50, 0.250, 0.27, 0.022], facecolor="whitesmoke"),
                           "contamination (%)", T_MIN, T_MAX, valinit=5.0, valstep=0.1)
        self.b_meas = Button(fig.add_axes([0.40, 0.175, 0.10, 0.045]), "Measure",
                             color="lightsteelblue", hovercolor="cornflowerblue")
        self.b_all = Button(fig.add_axes([0.51, 0.175, 0.14, 0.045]), "Same for all sections",
                            color="wheat", hovercolor="orange")
        self.b_apply = Button(fig.add_axes([0.66, 0.175, 0.13, 0.045]), "Apply to apertures",
                              color="lightgreen", hovercolor="mediumseagreen")
        self.b_save = Button(fig.add_axes([0.80, 0.175, 0.11, 0.045]), "Save products")
        self.b_cancel = Button(fig.add_axes([0.66, 0.115, 0.13, 0.045]), "Cancel",
                               color="whitesmoke", hovercolor="lightgrey")
        self.b_close = Button(fig.add_axes([0.80, 0.115, 0.11, 0.045]), "Close",
                              color="mistyrose", hovercolor="lightcoral")
        self.say = make_status(fig, (0.015, 0.01, 0.965, 0.075), lines=3)

        self.tb_slit.on_submit(self._on_nsec)
        self.tb_lam.on_submit(self._on_nsec)
        self.tb_ref.on_submit(self._on_ref)
        self.tb_cuts.on_submit(self._on_cuts)
        self.tb_wmax.on_submit(self._on_wmax)
        self.chk.on_clicked(self._on_check)
        self.rad.on_clicked(self._on_mode)
        self.sl_w.on_changed(self._on_width)
        self.sl_t.on_changed(self._on_target)
        self.b_meas.on_clicked(self._on_measure)
        self.b_all.on_clicked(self._on_all)
        self.b_apply.on_clicked(lambda _e: self._apply())
        self.b_save.on_clicked(lambda _e: self._save())
        self.b_cancel.on_clicked(self._on_cancel)
        self.b_close.on_clicked(self._on_close)
        fig.canvas.mpl_connect("button_press_event", self._on_click)
        fig.canvas.mpl_connect("close_event", self._on_window_close)

        self._measure()
        self._redraw()
        return fig

    # -- drawing -----------------------------------------------------------
    def _order(self):
        s = self.m.fiber_slit()
        o = np.argsort(np.where(np.isfinite(s), s, np.inf))
        o = o[np.isfinite(s[o])]
        return o, s[o]

    def _section_text(self, zs, zl):
        ev = ct.section_stats(self.Enow, self.fz, self.cz, zs, zl)
        ev = ev[np.isfinite(ev)]
        enc = f"{100 * np.median(ev):.0f}%" if ev.size else "–"
        if self.mode == "width":
            t = self.Tsec[zs, zl]
            return (f"S{zs + 1}·λ{zl + 1}  w={self.Wsec[zs, zl]:.2f}\n"
                    + (f"{100 * t:.1f}% | {enc}" if np.isfinite(t) else "no data"))
        txt = f"S{zs + 1}·λ{zl + 1}  ≤{100 * self.Tsec[zs, zl]:.1f}%\n"
        if self.Wfib is not None:
            fi = np.where(self.fz == zs)[0]
            v = self.Wfib[fi, zl]; v = v[np.isfinite(v)]
            return txt + (f"w={v.min():.1f}–{v.max():.1f} | {enc}" if v.size else "no data")
        return txt + f"w={self.Wsec[zs, zl]:.2f} | {enc}"

    def _redraw(self):
        import matplotlib.pyplot as plt
        m = self.m
        ax = self.ax_map
        ax.clear(); self.ax_cb.clear()
        o, s = self._order()
        ye = np.concatenate([[s[0] - 0.5 * (s[1] - s[0])], 0.5 * (s[1:] + s[:-1]),
                             [s[-1] + 0.5 * (s[-1] - s[-2])]])
        c = m.cols.astype(float)
        xe = np.concatenate([[0.0], 0.5 * (c[1:] + c[:-1]), [float(m.nx)]])
        if self.show_encl:
            V = 100 * self.Enow[o]; cmap, norm = enclosed_style(V)
            lab = "enclosed light (%)"; ext = "neither"
            what = "enclosed light at the apertures"
        elif self.mode == "width":
            V = 100 * self.Cnow[o]; cmap, norm = contamination_style(self.reference)
            lab = "contamination (%)"; ext = "max"
            what = (f"contamination at the section half-widths; white = {100 * self.reference:.1f}%, "
                    f"red above, blue below")
        else:
            V = self.Wneed[o]; cmap, norm = width_style(V, self.wmax)
            lab = "half-width needed (px)"; ext = "max"
            what = "half-width each fiber and wavelength needs to stay below its section's contamination"
        mesh = ax.pcolormesh(xe, ye, np.ma.masked_invalid(V), cmap=cmap, norm=norm, shading="flat")
        cb = self.fig.colorbar(mesh, cax=self.ax_cb, extend=ext); cb.set_label(lab)
        if lab.startswith("contamination"):
            t = 100 * self.reference
            cb.set_ticks([0, 0.5 * t, t, 2 * t, 3 * t])
            cb.ax.axhline(t, color="k", lw=1.2)
        for xb in self.col_edges[1:-1]:
            ax.axvline(xb, color="0.15", lw=1.0, ls="--")
        edges = self.slit_edges
        yb = sorted(set(list(edges[1:-1]) + ([-e for e in edges[1:-1]] if self.fold else [])))
        for y in yb:
            ax.axhline(y, color="0.15", lw=1.0, ls="--")
        if self.fold:
            ax.axhline(0.0, color="0.15", lw=0.6, ls=":")
        for zs in range(self.n_slit):
            spans = [(edges[zs], edges[zs + 1])] + ([(-edges[zs + 1], -edges[zs])] if self.fold else [])
            for zl in range(self.n_lambda):
                txt = self._section_text(zs, zl)
                xm = 0.5 * (self.col_edges[zl] + self.col_edges[zl + 1])
                is_sel = (zs, zl) == self.sel
                for a, b in spans:
                    ax.text(xm, 0.5 * (a + b), txt, ha="center", va="center", fontsize=7.5,
                            color="black", bbox=dict(boxstyle="round,pad=0.2",
                                                     fc="yellow" if is_sel else "white",
                                                     ec="crimson" if is_sel else "0.5",
                                                     lw=1.6 if is_sel else 0.6, alpha=0.85))
                    if is_sel:
                        ax.add_patch(plt.Rectangle((self.col_edges[zl], a),
                                                   self.col_edges[zl + 1] - self.col_edges[zl], b - a,
                                                   fill=False, ec="crimson", lw=2.0))
        ax.set_xlim(0, m.nx); ax.set_ylim(ye[0], ye[-1])
        ax.set_xlabel("dispersion column (px)")
        ax.set_ylabel("slit position (arcsec from the slit centre)")
        how = ("set half-width: label = w, median contamination | median enclosed"
               if self.mode == "width" else
               "set contamination: label = contamination limit, w | median enclosed")
        ax.set_title(f"{what}\n{how}; flat {self.bg_desc}", fontsize=8.3)
        self._draw_cum()
        self._sync_sliders()
        self.fig.canvas.draw_idle()

    def _sync_sliders(self):
        self._guard = True
        try:
            zs, zl = self.sel
            self.sl_w.set_val(float(np.clip(self.Wsec[zs, zl], WIDTHS[0], WIDTHS[-1])))
            t = self.Tsec[zs, zl]
            self.sl_t.set_val(float(np.clip(100 * t if np.isfinite(t) else 100 * self.reference,
                                            T_MIN, T_MAX)))
            on, off = (self.sl_w, self.sl_t) if self.mode == "width" else (self.sl_t, self.sl_w)
            on.poly.set_alpha(1.0); on.label.set_color("black"); on.label.set_fontweight("bold")
            off.poly.set_alpha(0.35); off.label.set_color("0.4"); off.label.set_fontweight("normal")
        finally:
            self._guard = False

    def _draw_cum(self):
        zs, zl = self.sel
        ax, ax2 = self.ax_cum, self.ax_cum2
        ax.clear(); ax2.clear()
        Cs = ct.section_stats(self.C, self.fz, self.cz, zs, zl).reshape(-1, WIDTHS.size)
        Es = ct.section_stats(self.E, self.fz, self.cz, zs, zl).reshape(-1, WIDTHS.size)
        Cs = Cs[np.all(np.isfinite(Cs), axis=1)]; Es = Es[np.all(np.isfinite(Es), axis=1)]
        if Cs.size:
            q = np.percentile(100 * Cs, [16, 50, 84], axis=0)
            ax.fill_between(WIDTHS, q[0], q[2], color="crimson", alpha=0.18, lw=0)
            ax.plot(WIDTHS, q[1], color="crimson", lw=1.6, label="contamination")
        if Es.size:
            q = np.percentile(100 * Es, [16, 50, 84], axis=0)
            ax2.fill_between(WIDTHS, q[0], q[2], color="seagreen", alpha=0.15, lw=0)
            ax2.plot(WIDTHS, q[1], color="seagreen", lw=1.6, label="enclosed")
        t = self.Tsec[zs, zl]
        if np.isfinite(t):
            ax.axhline(100 * t, color="0.3", lw=1.0, ls="--")
        ax.axvline(self.Wsec[zs, zl], color="k", lw=1.0)
        ax.set_xlabel("half-width (px)")
        ax.set_ylabel("contamination (%)", color="crimson")
        ax2.yaxis.tick_right(); ax2.yaxis.set_label_position("right")
        ax2.set_ylabel("enclosed light (%)", color="seagreen")
        ax.set_title(f"section S{zs + 1}·λ{zl + 1}: median and 16–84%", fontsize=9)
        ax.set_xlim(WIDTHS[0], WIDTHS[-1]); ax.grid(alpha=0.25)

    # -- callbacks ----------------------------------------------------------
    def _on_click(self, ev):
        if ev.inaxes is not self.ax_map or ev.xdata is None or ev.ydata is None:
            return
        tb = getattr(self.fig.canvas, "toolbar", None)
        if tb is not None and getattr(tb, "mode", ""):
            return
        v = abs(ev.ydata) if self.fold else ev.ydata
        zs = int(np.clip(np.searchsorted(self.slit_edges, v, side="right") - 1, 0, self.n_slit - 1))
        zl = int(np.clip(np.searchsorted(self.col_edges, ev.xdata, side="right") - 1, 0, self.n_lambda - 1))
        self.sel = (zs, zl)
        self.say(f"section S{zs + 1}·λ{zl + 1} selected: slit {self.slit_edges[zs]:.1f}–"
                 f"{self.slit_edges[zs + 1]:.1f}\"{' (both halves)' if self.fold else ''}, columns "
                 f"{self.col_edges[zl]:.0f}–{self.col_edges[zl + 1]:.0f}; move half-width or "
                 f"contamination to change it")
        self._redraw()

    def _set_mode(self, mode, *, sync_radio=True):
        if mode == self.mode:
            return
        if mode == "contamination":
            # keep the widths where they are: start from each section's present contamination
            T = ct.section_contamination(self.C, WIDTHS, self.Wsec, self.fz, self.cz)
            self.Tsec = np.where(np.isfinite(T), np.round(T * 1000) / 1000, self.reference)
        self.mode = mode
        if sync_radio:
            want = 0 if mode == "width" else 1
            if self.rad.value_selected != ("set half-width", "set contamination")[want]:
                self._guard = True
                try:
                    self.rad.set_active(want)
                finally:
                    self._guard = False

    def _on_mode(self, label):
        if self._guard or self.m is None:
            return
        self._set_mode("width" if label == "set half-width" else "contamination", sync_radio=False)
        self._update()
        self.say("set half-width: choose each section's half-width, the map shows the contamination"
                 if self.mode == "width" else
                 "set contamination: choose each section's contamination, the map shows the "
                 "half-width every fiber and wavelength needs")
        self._redraw()

    def _on_width(self, val):
        if self._guard or self.m is None:
            return
        self._set_mode("width")
        self.Wsec[self.sel] = float(val)
        self._update()
        self._redraw()

    def _on_target(self, val):
        if self._guard or self.m is None:
            return
        self._set_mode("contamination")
        self.Tsec[self.sel] = float(val) / 100.0
        self._update()
        self._redraw()

    def _on_all(self, _e):
        zs, zl = self.sel
        if self.mode == "width":
            self.Wsec[:] = self.Wsec[zs, zl]
            what = f"half-width {self.Wsec[zs, zl]:.2f} px"
        else:
            self.Tsec[:] = self.Tsec[zs, zl]
            what = f"contamination ≤ {100 * self.Tsec[zs, zl]:.1f}%"
        self._update()
        self.say(f"every section set to {what}"
                 + (f" (half-widths {np.nanmin(self.Wsec):.2f}–{np.nanmax(self.Wsec):.2f} px)"
                    if self.mode == "contamination" else ""))
        self._redraw()

    def _on_nsec(self, _t):
        try:
            ns = int(float(self.tb_slit.text)); nl = int(float(self.tb_lam.text))
            if ns < 1 or nl < 1 or nl > ct.MAX_LAMBDA_SECTIONS:
                raise ValueError
        except ValueError:
            self.say(f"sections must be whole numbers, wavelength sections 1–{ct.MAX_LAMBDA_SECTIONS}",
                     error=True); return
        if (ns, nl) == (self.n_slit, self.n_lambda):
            return
        self.n_slit, self.n_lambda = ns, nl
        self._sections()
        self.say(f"{ns} slit x {nl} wavelength sections; values start from the map")
        self._redraw()

    def _on_ref(self, _t):
        try:
            t = float(self.tb_ref.text) / 100.0
            if not 0 < t < 1:
                raise ValueError
        except ValueError:
            self.say("reference is a percentage between 0 and 100", error=True); return
        self.reference = t
        self._redraw()

    def _on_wmax(self, _t):
        if self._guard:
            return
        try:
            w = float(self.tb_wmax.text)
            if not WIDTHS[0] < w <= WIDTHS[-1]:
                raise ValueError
        except ValueError:
            self.say(f"max half-width: a number of pixels from {WIDTHS[0]:g} to {WIDTHS[-1]:g}",
                     error=True); return
        self.wmax = w
        self._update()
        self.say(f"'set contamination' gives half-widths up to {w:g} px")
        self._redraw()

    def _on_cuts(self, _t):
        try:
            n = int(float(self.tb_cuts.text))
            if not 3 <= n <= 60:
                raise ValueError
        except ValueError:
            self.say("cuts: a whole number from 3 to 60", error=True); return
        self.ncuts = n
        self.say(f"{n} cuts set; click Measure to refit the traces")

    def _on_measure(self, _e):
        keep_mode, keep_T = self.mode, getattr(self, "Tsec", None)
        self._measure()
        if keep_mode == "contamination" and keep_T is not None and keep_T.shape == self.Tsec.shape:
            self.Tsec = keep_T.copy(); self._update()
        self._redraw()

    def _on_check(self, label):
        st = self.chk.get_status()
        self.fold, deb, core, perf, encl = (bool(v) for v in st)
        if label == "fold slit halves":
            self._sections(); self._redraw()
        elif label == "deblend neighbours":
            self.deblend = deb
            self.say(f"deblend neighbours {'on' if deb else 'off'}; click Measure to refit the traces")
        elif label == "core only":
            self.core_only = core
            self._grids(); self._update(); self._redraw()
        elif label == "per-fiber widths":
            self.per_fiber = perf
            if perf and self.mode == "width":
                self.say("per-fiber widths apply when you set the contamination; "
                         "switch to 'set contamination' to use them")
            self._update(); self._redraw()
        elif label == "map enclosed light":
            self.show_encl = encl
            self._redraw()

    # -- results ------------------------------------------------------------
    def _apply(self, *, closing=False):
        """Write the widths into the extraction window's apertures (and, through
        ``on_apply``, its aperture table and the config)."""
        if self.apset is None:
            self.say("no extraction apertures to write to (open this map from the "
                     "Spectral Extraction window)", error=True); return 0
        if self.apset.nfib != self.m.nfib:
            self.say(f"the extraction window traces {self.apset.nfib} fibers, the map "
                     f"{self.m.nfib}: click Update there, then reopen the map", error=True); return 0
        n = ct.apply_to_apertures(self.apset, self.Wsec, self.fz, self.col_edges, W_fib=self.Wfib)
        self.applied_n = n
        info = dict(per_fiber=self.Wfib is not None, mode=self.mode, closing=closing,
                    targets=self.Tsec.copy() if self.mode == "contamination" else None)
        try:                       # the flat fits: the aperture-loss profile for these apertures
            os.makedirs(self.out_dir, exist_ok=True)
            info["profile"] = ct.save_measurement(self.m, ct.default_paths(self.out_dir)["npz"])
        except Exception as e:
            print(f"[contam] flat fits not saved: {e}")
        path = ""
        if self.on_apply is not None:
            path = self.on_apply(n, self.Wsec.copy(), self.n_slit, self.n_lambda, **info) or ""
        if not closing:
            self.say(f"apertures of {n} fibers set from the {self.n_slit} x {self.n_lambda} sections"
                     + (" (per-fiber widths)" if self.Wfib is not None else "")
                     + (f"; aperture table written to {path}" if path else ""))
        return n

    def _save(self, *, quiet=False):
        os.makedirs(self.out_dir, exist_ok=True)
        p = ct.default_paths(self.out_dir)
        ct.save_measurement(self.m, p["npz"])
        ct.write_table(self.m, self.Cnow, self.Enow, self.Wmap, p["table"])
        ct.write_cumulative(self.C, self.E, WIDTHS, p["cumulative"])
        ct.write_sections(self.Wsec, self.Cnow, self.Enow, self.fz, self.cz, self.slit_edges,
                          self.col_edges, p["sections"], fold=self.fold)
        save_map_png(self.m, self.Cnow, self.Enow, self.Wmap, self.Wsec, self.slit_edges,
                     self.col_edges, p["png"], threshold=self.reference, fold=self.fold,
                     title=f"Contamination map ({self.bg_desc})")
        if not quiet:
            self.say("saved " + ", ".join(os.path.basename(v) for v in p.values())
                     + f" in {self.out_dir}")
        return p

    def _finish(self, apply):
        if self._finished:
            return
        self._finished = True
        if apply and self.m is not None:
            try:
                self._save(quiet=True)
            except Exception as e:
                print(f"[contam] products not saved: {e}")
            try:
                self._apply(closing=True)
            except Exception as e:
                print(f"[contam] apertures not applied: {e}")

    def _on_close(self, _e):
        import matplotlib.pyplot as plt
        self._finish(apply=True)
        plt.close(self.fig)

    def _on_cancel(self, _e):
        import matplotlib.pyplot as plt
        self._finish(apply=False)
        plt.close(self.fig)

    def _on_window_close(self, _e):
        self._finish(apply=True)          # closing the window applies, as Close does

    def collect(self):
        return {}


def contamination_style(threshold):
    """Colour map and norm for a contamination map in percent: blue below the
    reference, white at it, red above, saturating at three times it (the
    colour bar shows the overflow as an arrow)."""
    import matplotlib
    from matplotlib.colors import TwoSlopeNorm
    t = 100.0 * float(threshold)
    cmap = matplotlib.colormaps["RdBu_r"].copy()
    cmap.set_bad("0.6")
    cmap.set_over("#4a0010")
    return cmap, TwoSlopeNorm(vmin=0.0, vcenter=t, vmax=3.0 * t)


def enclosed_style(V):
    import matplotlib
    from matplotlib.colors import Normalize
    cmap = matplotlib.colormaps["viridis"].copy(); cmap.set_bad("0.6")
    if np.isfinite(V).any():
        lo, hi = np.nanpercentile(V, 2), np.nanpercentile(V, 99.5)
    else:
        lo, hi = 0.0, 100.0
    return cmap, Normalize(vmin=lo, vmax=max(hi, lo + 1e-6))


def width_style(V=None, wmax=None):
    """Half-width map: from the 2nd percentile of the values to the largest
    allowed half-width (``wmax``; beyond it the colour bar shows an arrow)."""
    import matplotlib
    from matplotlib.colors import Normalize
    cmap = matplotlib.colormaps["plasma"].copy(); cmap.set_bad("0.6")
    cmap.set_over("#f0f921")
    V = np.asarray(V, float) if V is not None else np.array([])
    fin = V[np.isfinite(V)]
    hi = float(wmax) if wmax else (float(np.percentile(fin, 98)) if fin.size else float(WIDTHS[-1]))
    lo = float(np.percentile(fin, 2)) if fin.size else float(WIDTHS[0])
    lo = min(lo, hi - 0.5)
    return cmap, Normalize(vmin=lo, vmax=hi)


def save_map_png(m, Cnow, Enow, Wmap, Wsec, slit_edges, col_edges, path, *, threshold=0.05,
                 fold=True, title=""):
    """Static three-panel map: contamination at the apertures, the aperture
    half-width at every fiber and wavelength, and the enclosed light."""
    import matplotlib.pyplot as plt
    s = m.fiber_slit()
    o = np.argsort(np.where(np.isfinite(s), s, np.inf)); o = o[np.isfinite(s[o])]; s = s[o]
    ye = np.concatenate([[s[0] - 0.5 * (s[1] - s[0])], 0.5 * (s[1:] + s[:-1]), [s[-1] + 0.5 * (s[-1] - s[-2])]])
    c = m.cols.astype(float)
    xe = np.concatenate([[0.0], 0.5 * (c[1:] + c[:-1]), [float(m.nx)]])
    fig, axs = plt.subplots(1, 3, figsize=(20, 6.2), sharey=True, constrained_layout=True)
    Vc, Vw, Ve = 100 * Cnow[o], np.asarray(Wmap, float)[o], 100 * Enow[o]
    for ax, V, (cm, norm), lab, ext in (
            (axs[0], Vc, contamination_style(threshold),
             f"contamination (%); white = {100 * threshold:.1f}%", "max"),
            (axs[1], Vw, width_style(Vw), "aperture half-width (px)", "neither"),
            (axs[2], Ve, enclosed_style(Ve), "enclosed light (%)", "neither")):
        mesh = ax.pcolormesh(xe, ye, np.ma.masked_invalid(V), cmap=cm, norm=norm, shading="flat")
        cb = fig.colorbar(mesh, ax=ax, label=lab, extend=ext)
        if ax is axs[0]:
            t = 100 * threshold
            cb.set_ticks([0, 0.5 * t, t, 2 * t, 3 * t]); cb.ax.axhline(t, color="k", lw=1.2)
        for xb in col_edges[1:-1]:
            ax.axvline(xb, color="0.15", ls="--", lw=1)
        for e in slit_edges[1:-1]:
            for y in ([e, -e] if fold else [e]):
                ax.axhline(y, color="0.15", ls="--", lw=1)
        if fold:
            ax.axhline(0.0, color="0.15", ls=":", lw=0.6)
        for zs in range(Wsec.shape[0]):
            spans = [(slit_edges[zs], slit_edges[zs + 1])] + ([(-slit_edges[zs + 1], -slit_edges[zs])] if fold else [])
            for zl in range(Wsec.shape[1]):
                xm = 0.5 * (col_edges[zl] + col_edges[zl + 1])
                for a, b in spans:
                    ax.text(xm, 0.5 * (a + b), f"w={Wsec[zs, zl]:.2f}", ha="center", va="center",
                            fontsize=7, bbox=dict(fc="white", ec="0.5", alpha=0.8, boxstyle="round,pad=0.2"))
        ax.set_xlabel("dispersion column (px)")
    axs[0].set_ylabel("slit position (arcsec from the slit centre)")
    fig.suptitle(title or "Contamination map (section half-widths)", fontsize=11)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
