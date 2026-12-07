"""Interactive 3-stage wavelength-calibration tuner (ported from the Tier-0
``wavecal.py`` GUI): IDENTIFY -> REIDENTIFY -> DISPCOR, one matplotlib window per
stage, results passed in memory.

  STAGE 1  IdentifyGUI   build the reference-aperture dispersion solution:
           Auto-ID (RANSAC/RASCAL or spacing vote), click-to-mark manual lines,
           Fit, "Find rest" (seeded extender), residual panel.
  STAGE 2  ReidentifyGUI propagate to every aperture; per-fiber RMS + incremental
           shift QA, refit/shift modes, optional trace (step) tracking.
  STAGE 3  DispcorGUI    rectify onto linear/log/native grid, preview, save FITS.

These windows need matplotlib and a display; they cannot be runtime-tested in a
headless sandbox, so the logic is validated by construction smoke tests.
"""
from __future__ import annotations
import os
import numpy as np

from ..containers import RSS
from ..core.wavecal import (
    detect_peaks, refine_peaks, centroid_line, read_linelist_weighted,
    rascal_identify, autoidentify, auto_identify, identify_from_marks,
    reidentify, dispcor, wavelength_map, DispSolution,
)
from .base import name_window, ellipsize, make_status, clip_textbox, scroll_textbox, mouse_kind

_FUNCS = ["legendre", "chebyshev", "poly", "spline3"]


# --------------------------------------------------------------------------
# small adapters
# --------------------------------------------------------------------------
def _i(tb, default):
    try:
        return int(float(tb.text))
    except Exception:
        return default


def _f(tb, default):
    try:
        return float(tb.text)
    except Exception:
        return default


def load_rss(path, ext=0):
    """Return the 2-D flux array of an RSS file (the GUIs index it by aperture)."""
    return RSS.read(path).flux


def _read_rss(path):
    return RSS.read(path)


class _StageGUI:
    """Shared show/close helpers for the stage windows."""

    def _guard(self, fn):
        """Wrap a widget callback so an exception can never leave a button
        silently dead: the error lands in the status line (and the full
        traceback still goes to the terminal)."""
        def _wrapped(*a, **k):
            try:
                return fn(*a, **k)
            except Exception as e:
                import traceback; traceback.print_exc()
                try:
                    self._set(f"{fn.__name__.lstrip('_')} failed: "
                              f"{type(e).__name__}: {e}")
                    self._draw()
                except Exception:
                    pass
        return _wrapped

    def show(self):
        import matplotlib.pyplot as plt
        plt.show()

    def _close(self):
        import matplotlib.pyplot as plt
        fig = self.fig
        try:
            g = fig.canvas.mouse_grabber
            if g is not None:
                fig.canvas.release_mouse(g)
        except Exception:
            pass
        plt.close(fig)
        try:                                   # some backends keep the window
            if plt.fignum_exists(fig.number):
                fig.canvas.manager.destroy()
        except Exception:
            pass

    def _guard_mouse(self):
        """Call right after the figure is created, before any widget: a new
        mouse press first releases a grab left over from an earlier press
        whose release never reached the window (released over a dialog or
        outside the window). Such a grab made every later button click fail
        with "Another Axes already grabs mouse input" -- Close included."""
        def _unstick(ev):
            try:
                g = ev.canvas.mouse_grabber
                if g is not None:
                    ev.canvas.release_mouse(g)
            except Exception:
                pass
        self.fig.canvas.mpl_connect("button_press_event", _unstick)

    def _add_close(self, rect=(0.93, 0.955, 0.06, 0.035)):
        """Add a Close button to this stage window. Any mouse button on it
        closes the window, tested on the pixel position as well, so a click on
        it works even when matplotlib's widget machinery does not deliver it."""
        from .base import PressButton as Button   # acts on mouse-down
        ax = self.fig.add_axes(list(rect))
        self.b_close = Button(ax, "Close", color="mistyrose")
        self._closing = False

        def _do(_e=None):
            if self._closing:
                return
            self._closing = True
            print("[wavecal] Close", flush=True)
            self._close()
        self.b_close.on_clicked(_do)

        def _press(ev):
            try:
                if ax.get_window_extent().contains(ev.x, ev.y):
                    _do()
            except Exception:
                pass
        self.fig.canvas.mpl_connect("button_release_event", _press)
        return self.b_close

    def _set(self, s):
        if hasattr(self, "say"):
            self.say(s)
        else:                               # message before the strip exists
            self._pending_msg = s

    def _draw(self):
        try:
            self.fig.canvas.draw_idle()
        except Exception:
            pass


# ==========================================================================
# STAGE 1 - IDENTIFY
# ==========================================================================
class IdentifyGUI(_StageGUI):
    """Build the reference-aperture dispersion solution."""

    def __init__(self, arc_path=None, ext=0, linelist=None, ref_ap=None,
                 cdelt=0.482, cdsearch=0.1, function="legendre", order=3,
                 method="rascal", wmin=None, wmax=None, min_snr=5.0,
                 ntarget=40, nbins=200, fwhm=4.0, build=True, out_dir=None,
                 cddir=0):
        import matplotlib.pyplot as plt
        from matplotlib.widgets import TextBox, RadioButtons
        from .base import PressButton as Button   # acts on mouse-down
        self.result = None
        self.out_dir = out_dir
        self._cddir0 = int(cddir)
        self.arc = self.flux = self.npix = self.pcen = None
        self.marks = {}; self.sel = None; self.sol = None; self._mk = []; self._labels = []
        self._hist = []                    # undo stack: (marks before a change, what changed)
        self._tmpl = None                  # {"xs","ls"} warp handles
        self._tmpl_art = None; self._align_mode = None; self._drag0 = None
        self._h_art = None; self._h_lines = []; self._tmpl_labels = []
        self.pix_mask = []                 # [[lo, hi], ...] pixel ranges excluded
        self._mask_spans = []; self._peak_art = None
        self._mask_arm = 0; self._mask_first = None
        self.fig = plt.figure(figsize=(15, 9))
        self._guard_mouse()
        name_window(self.fig, "wavecal", "Identify (reference aperture)")
        self.fig.suptitle("STAGE 1 / 3   IDENTIFY  (reference aperture)", fontsize=13)

        # ---- four control columns: General | Manual | Auto-ID | Template ----
        C = [0.015, 0.262, 0.509, 0.756]            # column left edges
        CW = 0.235
        for cxh, name in zip(C, ("General", "Manual fit", "Auto-ID", "Template align")):
            self.fig.text(cxh + CW / 2, 0.362, name, ha="center", va="bottom",
                          fontsize=9, fontweight="bold", color="0.25")

        # -- column 1: General -------------------------------------------
        cx = C[0]
        self.t_arc = TextBox(self.fig.add_axes([cx + 0.045, 0.318, 0.185, 0.032]),
                             "arc ", initial=arc_path or "")
        self.t_ext = TextBox(self.fig.add_axes([cx + 0.045, 0.278, 0.050, 0.032]),
                             "ext ", initial=str(ext))
        self.t_ref = TextBox(self.fig.add_axes([cx + 0.175, 0.278, 0.055, 0.032]),
                             "ref ap ", initial="" if ref_ap is None else str(ref_ap))
        self.t_ll = TextBox(self.fig.add_axes([cx + 0.062, 0.238, 0.168, 0.032]),
                            "linelist ", initial=linelist or "")
        self.b_load = Button(self.fig.add_axes([cx + 0.005, 0.194, 0.225, 0.036]),
                             "Load arc")
        self.b_ssol = Button(self.fig.add_axes([cx + 0.005, 0.150, 0.108, 0.036]), "Save sol")
        self.b_lsol = Button(self.fig.add_axes([cx + 0.121, 0.150, 0.109, 0.036]), "Load sol")
        self.b_mask = Button(self.fig.add_axes([cx + 0.005, 0.106, 0.108, 0.036]), "Mask range")
        self.b_mclr = Button(self.fig.add_axes([cx + 0.121, 0.106, 0.109, 0.036]), "Clear masks")
        self.t_mask = TextBox(self.fig.add_axes([cx + 0.075, 0.062, 0.155, 0.032]),
                              "mask px ", initial="")

        # -- column 2: Manual fit ----------------------------------------
        cx = C[1]
        axf = self.fig.add_axes([cx + 0.005, 0.238, 0.225, 0.096])
        axf.set_title("function", fontsize=7, pad=2)
        self.r_fun = RadioButtons(axf, _FUNCS, active=_FUNCS.index(function) if function in _FUNCS else 0)
        self.t_ord = TextBox(self.fig.add_axes([cx + 0.075, 0.194, 0.115, 0.032]),
                             "order ", initial=str(order))
        self.t_wave = TextBox(self.fig.add_axes([cx + 0.095, 0.150, 0.135, 0.032]),
                              "wavelength ")
        self.b_add = Button(self.fig.add_axes([cx + 0.005, 0.106, 0.071, 0.036]), "Add")
        self.b_undo = Button(self.fig.add_axes([cx + 0.081, 0.106, 0.071, 0.036]), "Undo")
        self.b_fit = Button(self.fig.add_axes([cx + 0.157, 0.106, 0.073, 0.036]), "Fit")
        self.b_del = Button(self.fig.add_axes([cx + 0.005, 0.062, 0.108, 0.036]), "Delete")
        self.b_ext = Button(self.fig.add_axes([cx + 0.121, 0.062, 0.109, 0.036]), "Find rest")

        # -- column 3: Auto-ID -------------------------------------------
        cx = C[2]
        self.b_auto = Button(self.fig.add_axes([cx + 0.005, 0.318, 0.225, 0.036]),
                             "Auto-ID")
        axm = self.fig.add_axes([cx + 0.005, 0.238, 0.225, 0.068])
        axm.set_title("method", fontsize=7, pad=2)
        self.r_meth = RadioButtons(axm, ["RANSAC", "spacing"],
                                   active=(1 if str(method).lower() in ("spacing", "vote") else 0))
        self.t_cd = TextBox(self.fig.add_axes([cx + 0.050, 0.194, 0.055, 0.032]),
                            "cdelt ", initial=str(cdelt))
        self.t_cds = TextBox(self.fig.add_axes([cx + 0.176, 0.194, 0.054, 0.032]),
                             "cdsearch ", initial=str(cdsearch))
        self.t_wmin = TextBox(self.fig.add_axes([cx + 0.050, 0.150, 0.055, 0.032]),
                              "wmin ", initial="" if not wmin else str(wmin))
        self.t_wmax = TextBox(self.fig.add_axes([cx + 0.176, 0.150, 0.054, 0.032]),
                              "wmax ", initial="" if not wmax else str(wmax))
        self.t_snr = TextBox(self.fig.add_axes([cx + 0.060, 0.106, 0.048, 0.032]),
                             "minSNR ", initial=str(min_snr))
        self.t_fwhm = TextBox(self.fig.add_axes([cx + 0.180, 0.106, 0.050, 0.032]),
                              "FWHM ", initial=str(fwhm))
        self.t_nt = TextBox(self.fig.add_axes([cx + 0.060, 0.062, 0.048, 0.032]),
                            "ntarget ", initial=str(ntarget))
        self.t_nb = TextBox(self.fig.add_axes([cx + 0.180, 0.062, 0.050, 0.032]),
                            "nbins ", initial=str(nbins))

        # -- column 4: Template align ------------------------------------
        cx = C[3]
        self.b_tsh = Button(self.fig.add_axes([cx + 0.005, 0.318, 0.225, 0.036]), "Shift")
        self.b_tst = Button(self.fig.add_axes([cx + 0.005, 0.274, 0.225, 0.036]), "Stretch")
        self.b_twp = Button(self.fig.add_axes([cx + 0.005, 0.230, 0.225, 0.036]), "Warp")
        self.b_tad = Button(self.fig.add_axes([cx + 0.005, 0.186, 0.225, 0.036]), "Adopt")
        self.t_hand = TextBox(self.fig.add_axes([cx + 0.075, 0.142, 0.055, 0.032]),
                              "handles ", initial="4")
        self.fig.text(cx + CW / 2, 0.126,
                      "arm, then drag on the spectrum;\n"
                      "Warp drags one purple handle",
                      ha="center", va="top", fontsize=8, color="0.35")

        # ---- plots + top bar --------------------------------------------
        self.ax = self.fig.add_axes([0.06, 0.575, 0.92, 0.360])
        self.axr = self.fig.add_axes([0.06, 0.415, 0.92, 0.120], sharex=self.ax)
        self.ax.set_title("Load an arc, then Auto-ID, or mark a line (left click: at the pointer; "
                          "right click: nearest peak) and Add its wavelength; Undo (u) reverts the last change")
        self.ax.set_ylabel("counts", fontsize=14, labelpad=8)
        self.ax.tick_params(axis="both", which="major", labelsize=10)
        self.axr.set_xlabel("pixel", fontsize=11, labelpad=1)
        self.axr.set_ylabel("dW (A)", fontsize=12, labelpad=6)
        self.axr.tick_params(axis="both", which="major", labelsize=10)
        self.sel_line = self.ax.axvline(np.nan, color="orange", lw=1)
        self.b_acc = Button(self.fig.add_axes([0.660, 0.947, 0.225, 0.042]),
                            "Accept & Next  >")
        self.say = make_status(self.fig, (0.015, 0.002, 0.968, 0.040), lines=2)
        scroll_textbox(self.t_arc, self.t_ll)
        if getattr(self, "_pending_msg", None):
            self.say(self._pending_msg); self._pending_msg = None
        self.b_load.on_clicked(self._guard(self._load))
        self.b_auto.on_clicked(self._auto)          # has its own guard + messages
        self.b_add.on_clicked(self._guard(self._add))
        self.b_fit.on_clicked(self._guard(self._fit))
        self.b_del.on_clicked(self._guard(self._del))
        self.b_undo.on_clicked(self._guard(self._undo))
        self.fig.canvas.mpl_connect("key_press_event", self._guard(self._undo_key))
        self.b_ext.on_clicked(self._guard(self._extend))
        self.b_acc.on_clicked(self._guard(self._accept))
        self.b_ssol.on_clicked(self._guard(self._save_sol))
        self.b_lsol.on_clicked(self._guard(self._load_sol))
        self.b_mask.on_clicked(self._guard(self._mask_click_arm))
        self.b_mclr.on_clicked(self._guard(self._mask_clear))
        self.t_mask.on_submit(self._guard(self._mask_from_text))
        self.b_tsh.on_clicked(self._guard(lambda e: self._tmpl_arm("shift")))
        self.b_tst.on_clicked(self._guard(lambda e: self._tmpl_arm("stretch")))
        self.b_twp.on_clicked(self._guard(lambda e: self._tmpl_arm("warp")))
        self.b_tad.on_clicked(self._guard(self._tmpl_adopt))
        self.t_hand.on_submit(self._guard(self._on_handles))
        self.fig.canvas.mpl_connect("motion_notify_event", self._guard(self._tmpl_motion))
        self.fig.canvas.mpl_connect("button_release_event", self._guard(self._tmpl_release))
        self.fig.canvas.mpl_connect("button_press_event", self._guard(self._click))
        self._add_close()
        if arc_path and build:
            try:                                    # a bad path must not kill the window
                self._load(None)
            except Exception as e:
                self._set(f"could not load {ellipsize(str(arc_path), 50)}: "
                          f"{type(e).__name__}: {e}")
            else:
                # a previously saved solution reopens with the window
                try:
                    if self.flux is not None and os.path.exists(self._sol_path()):
                        self._load_sol(None, opening=True)
                except Exception as e:
                    self._set(f"saved solution present but unreadable: {e}")

    def _ref(self):
        return _i(self.t_ref, (self.arc.shape[0] // 2 if self.arc is not None else 0))

    def _cddir(self):
        return self._cddir0        # from wavecal.cddir (parameters tab)

    def _window(self):
        wmin = _f(self.t_wmin, None) if self.t_wmin.text.strip() else None
        wmax = _f(self.t_wmax, None) if self.t_wmax.text.strip() else None
        return wmin, wmax

    def _load(self, _):
        self._set(f"arc = {self.t_arc.text}   linelist = {self.t_ll.text}")
        path = self.t_arc.text.strip()
        if not path:
            self._set("enter an arc path"); self._draw(); return
        try:
            self.arc = load_rss(path, _i(self.t_ext, 0))
        except Exception as e:
            self._set(f"load failed: {e}"); self._draw(); return
        self.flux = self.arc[self._ref()]; self.npix = self.flux.size
        snr = _f(self.t_snr, 5.0)
        mflux = self._masked_flux()
        self.pcen, _ = refine_peaks(mflux, detect_peaks(mflux, fwhm=_f(self.t_fwhm, 4.0), min_snr=snr))
        self.ax.clear(); self._mk = []; self._labels = []; self._mask_spans = []
        self._tmpl_art = None; self._align_mode = None; self._drag0 = None
        self._h_art = None; self._h_lines = []; self._tmpl_labels = []
        self.ax.plot(self.flux, lw=0.7, color="0.3")
        self._peak_art, = self.ax.plot(self.pcen, self.flux[np.round(self.pcen).astype(int)], "r.", ms=4)
        self._draw_mask_spans()
        self.ax.set_xlim(0, self.npix)
        self.ax.set_ylabel("counts", fontsize=20)
        self.ax.set_title(f"reference aperture {self._ref()}: {self.pcen.size} peaks")
        self.sel_line = self.ax.axvline(np.nan, color="orange", lw=1)
        self._set(f"loaded {self.arc.shape}"); self._draw()

    def _run_matcher(self, method, ll, intens, wmin, wmax,
                     cds_scale=1.0, cddir_override=None):
        """Call one matcher with the on-screen parameters. ``cds_scale`` widens
        the cdsearch window and ``cddir_override`` forces a dispersion direction
        (0 = try both) — used by Auto-ID's adaptive retries. Returns
        ``(sol, (mp, mw))``."""
        cds = _f(self.t_cds, 0.1) * float(cds_scale)
        cddir = self._cddir() if cddir_override is None else int(cddir_override)
        if method == "RANSAC":
            return rascal_identify(self._masked_flux(), ll, cdelt=_f(self.t_cd, 0.482),
                                   cdsearch=cds, intens=intens,
                                   wmin=wmin, wmax=wmax, kind=self.r_fun.value_selected,
                                   degree=_i(self.t_ord, 3), min_snr=_f(self.t_snr, 5.0),
                                   verbose=False)
        return autoidentify(self._masked_flux(), ll, cdelt=_f(self.t_cd, 0.482),
                            cdsearch=cds, intens=intens,
                            cddir=cddir, ntarget=_i(self.t_nt, 40),
                            nbins=_i(self.t_nb, 200), kind=self.r_fun.value_selected,
                            order=_i(self.t_ord, 3), min_snr=_f(self.t_snr, 5.0),
                            fwhm=_f(self.t_fwhm, 4.0), wmin=wmin, wmax=wmax, verbose=False)

    def _auto(self, _):
        try:
            self._auto_impl()
        except Exception as e:                       # never a silently dead button
            import traceback; traceback.print_exc()
            self._set(f"Auto-ID failed: {type(e).__name__}: {e}")
            self._draw()

    def _auto_impl(self):
        if self.flux is None:
            self._set("load an arc first"); self._draw(); return
        path = self.t_ll.text.strip()
        if not path:
            self._set("need a linelist for Auto-ID"); self._draw(); return
        try:
            ll, intens = read_linelist_weighted(path)
        except OSError as e:                         # missing/unreadable file
            self._set(f"linelist not readable: {e}"); self._draw(); return
        if getattr(ll, "size", 0) == 0:
            self._set(f"no lines parsed from {path!r} — expected one "
                      f"'wavelength [intensity]' per line (comments start with #)")
            self._draw(); return
        wmin, wmax = self._window()
        n_atlas = int(np.sum((ll >= (wmin if wmin else -np.inf)) &
                             (ll <= (wmax if wmax else np.inf))))
        primary = self.r_meth.value_selected
        # try the selected method first, then the other one; if neither locks,
        # retry both with a widened cdsearch and both dispersion directions, so a
        # slightly-off cdelt guess or a pinned direction can't kill Auto-ID.
        seq = ["RANSAC", "spacing"] if primary == "RANSAC" else ["spacing", "RANSAC"]
        attempts = [(m, 1.0, None) for m in seq]
        for scale in (3.0, 10.0):
            attempts += [(m, scale, 0) for m in seq]
        need = max(2, _i(self.t_ord, 3) + 2)

        def _cd_of(mp, mw):
            mp = np.asarray(mp, float); mw = np.asarray(mw, float)
            if mp.size < 2:
                return None
            return float((mw.max() - mw.min()) / max(mp.max() - mp.min(), 1.0))

        notes, hit, best, low_conf = [], None, None, False
        for m, scale, dirov in attempts:
            try:
                sol, (mp, mw) = self._run_matcher(m, ll, intens, wmin, wmax,
                                                  cds_scale=scale, cddir_override=dirov)
            except Exception as e:
                notes.append(f"{m}\u00d7{scale:g}: {type(e).__name__}: {e}")
                continue
            n = len(mp)
            if n < need:
                notes.append(f"{m}\u00d7{scale:g}: only {n} line(s) (need {need})")
                continue
            # a lock must also be *good*: line count alone accepts garbage matches
            # when the cdelt guess is off, so gate on the fit RMS relative to the
            # dispersion implied by the matched pairs themselves.
            rms = float(getattr(sol, "rms", np.inf))
            cdf = _cd_of(mp, mw) or abs(_f(self.t_cd, 0.482))
            good = np.isfinite(rms) and rms <= max(0.2 * abs(cdf), 5e-3)
            cand = (m, scale, sol, mp, mw, rms)
            key = (1 if good else 0, n, -rms)
            if best is None or key > best[0]:
                best = (key, cand)
            if good:
                hit = cand
                break
            notes.append(f"{m}\u00d7{scale:g}: {n} lines but RMS {rms:.3g} A (poor)")
        if hit is None and best is not None and best[0][1] >= need:
            hit, low_conf = best[1], True             # best of the poor locks
        if hit is None:
            short = "; ".join(notes[:3]) + ("; \u2026" if len(notes) > 3 else "")
            self._set(f"Auto-ID could not lock on with {n_atlas} atlas lines in the window "
                      f"({short}). Check cdelt (a widened search up to \u00d710 was already "
                      f"tried); if that line count is far larger than your Tier-0 list, "
                      f"point 'linelist' at the same curated file; otherwise mark 3-4 "
                      f"strong lines, click Fit, then 'Find rest'.")
            self._draw(); return
        used, scale, sol, mp, mw, rms = hit
        self._push("Auto-ID")
        self.marks = {float(p): float(w) for p, w in zip(mp, mw)}
        try:
            self._redraw_marks(); self._fit(None)
        except Exception as e:
            self._set(f"Auto-ID ({used}) matched {len(self.marks)} lines but the "
                      f"fit/redraw failed: {type(e).__name__}: {e}")
            self._draw(); return
        fb = "" if used == primary else f"  [fell back to {used}]"
        wid = "" if scale == 1.0 else f"  [widened cdsearch \u00d7{scale:g}, both directions]"
        win = f" in [{wmin},{wmax}]" if (wmin or wmax) else ""
        rms_used = self.sol.rms if self.sol is not None else sol.rms
        warn = ("  \u26a0 low confidence: no attempt gave a clean lock (best RMS "
                f"{rms:.3g} A) — check cdelt/direction and verify the lines"
                if low_conf else
                "  (verify the strong lines; mark+Fit+Find-rest if off)")
        self._set(f"Auto-ID ({used}){fb}{wid}: {len(self.marks)} lines{win}, "
                  f"RMS {rms_used:.4f} A from {n_atlas} atlas lines{warn}")

    def _click(self, ev):
        if (self._align_mode and self._tmpl is not None and self.flux is not None
                and ev.inaxes is self.ax and ev.xdata is not None):
            hk = None
            if self._align_mode == "warp":
                hk = int(np.argmin(np.abs(self._tmpl["xs"] - float(ev.xdata))))
                if abs(self._tmpl["xs"][hk] - float(ev.xdata)) > 0.04 * self.npix:
                    self._set("warp: grab CLOSER to a purple handle"); self._draw()
                    return
            self._drag0 = (self._align_mode, float(ev.xdata),
                           np.array(self._tmpl["xs"], float),
                           np.array(self._tmpl["ls"], float), hk)
            return
        if (self._mask_arm and self.flux is not None
                and ev.inaxes is self.ax and ev.xdata is not None):
            x = float(ev.xdata)
            if self._mask_arm == 1:
                self._mask_first = x; self._mask_arm = 2
                self._set(f"mask: left edge {x:.0f} — now click the RIGHT edge")
                self._draw(); return
            self.pix_mask.append([min(self._mask_first, x), max(self._mask_first, x)])
            self._mask_arm = 0; self._mask_first = None
            self._apply_masks(); return
        if self.flux is not None and ev.inaxes is self.ax and ev.xdata is not None:
            tb = getattr(self.fig.canvas, "toolbar", None)
            if tb is not None and str(getattr(tb, "mode", "") or ""):
                return                       # zoom / pan in use: not a mark
            kind = mouse_kind(ev)
            if kind == "secondary":          # right click: the nearest detected peak
                c, how = self._nearest_peak(float(ev.xdata))
            elif kind == "primary":          # left click: exactly at the pointer
                c, how = float(ev.xdata), "at the pointer"
            else:
                return
            self.sel = c; self.sel_line.set_xdata([c, c])
            if self.sol is not None:
                predw = float(self.sol(np.array([c]))[0])
                self.t_wave.set_val(f"{predw:.3f}")
                self._set(f"selected pixel {c:.2f} ({how})  ->  predicted {predw:.3f} A "
                          f"(edit if needed, then Add)")
            else:
                self._set(f"selected pixel {c:.2f} ({how}; no solution yet -- type its wavelength)")
            self._draw()

    def _nearest_peak(self, x):
        """Centre of the peak nearest to pixel ``x``: the nearest detected line
        (the window's FWHM and S/N settings), else the highest pixel within
        two FWHM of ``x``; refined by the same centroid as Auto-ID."""
        fw = max(2.0, _f(self.t_fwhm, 4.0))
        mf = self._masked_flux()
        pc = np.asarray(self.pcen if getattr(self, "pcen", None) is not None else [], float)
        pc = pc[np.isfinite(pc)]
        if pc.size:
            k = int(np.argmin(np.abs(pc - x)))
            if abs(pc[k] - x) <= 10.0 * fw:
                return float(pc[k]), f"nearest detected peak, {pc[k] - x:+.1f} px from the click"
        lo, hi = max(0, int(round(x - 2 * fw))), min(mf.size, int(round(x + 2 * fw)) + 1)
        if hi - lo < 3:
            return x, "at the pointer (no peak nearby)"
        p = lo + int(np.nanargmax(mf[lo:hi]))
        c, _ = centroid_line(mf, p, int(max(3, round(fw))), "gauss")
        return float(c), f"local peak, {c - x:+.1f} px from the click"

    # -- undo of line marking ------------------------------------------
    _HIST_MAX = 100

    def _push(self, what):
        """Remember the marked lines before a change, so Undo can restore them."""
        self._hist.append(({float(p): float(w) for p, w in self.marks.items()}, str(what)))
        if len(self._hist) > self._HIST_MAX:
            del self._hist[0]

    def _undo(self, _):
        """Restore the marked lines as they were before the last change (Add,
        Delete, Find rest, Auto-ID, Adopt, a mask dropping lines, Load sol).
        A fit that existed is redone on the restored lines, so the residual
        panel matches what is marked."""
        if not self._hist:
            self._set("nothing to undo"); self._draw(); return
        marks, what = self._hist.pop()
        had_fit = self.sol is not None
        self.marks = marks
        self._redraw_marks()
        msg = f"undid {what}: {len(self.marks)} line(s) marked"
        if had_fit and len(self.marks) >= 2:
            self._fit(None)
            msg += f", refitted (RMS {self.sol.rms:.4f} A)"
        elif had_fit:
            msg += " -- fewer than 2 lines, the fit is unchanged until you add lines and Fit"
        if self._hist:
            msg += f"; {len(self._hist)} more step(s) can be undone"
        self._set(msg); self._draw()

    def _undo_key(self, ev):
        """'u', ctrl+z or cmd+z undo, unless a text box is being typed in."""
        if str(getattr(ev, "key", "") or "").lower() not in ("u", "ctrl+z", "cmd+z", "super+z"):
            return
        for tb in (getattr(self, n, None) for n in dir(self) if n.startswith("t_")):
            if getattr(tb, "capturekeystrokes", False):
                return
        self._undo(None)

    def _add(self, _):
        try:
            w = float(self.t_wave.text)
        except ValueError:
            self._set("enter a numeric wavelength"); self._draw(); return
        if self.sel is not None and any(lo <= self.sel <= hi for lo, hi in self.pix_mask):
            self._set(f"pixel {self.sel:.1f} is inside a masked range — "
                      f"unmask it first (Clear masks)"); self._draw(); return
        if self.sel is None:
            self._set("mark a line first (left click: at the pointer; right click: nearest peak)")
            self._draw(); return
        prev = self.marks.get(self.sel)
        self._push(f"Add {self.sel:.2f} px -> {w} A")
        self.marks[self.sel] = w; self._redraw_marks()
        self._set(f"added {self.sel:.2f}px -> {w} A"
                  + (f" (replaced {prev} A)" if prev is not None else "") + "  [Undo: u]")

    def _del(self, _):
        if not self.marks:
            self._set("no marked lines to delete"); self._draw(); return
        if self.sel is None:
            self._set("click near a marked line first, then Delete"); self._draw(); return
        k = min(self.marks, key=lambda p: abs(p - self.sel))
        self._push(f"Delete {k:.2f} px ({self.marks[k]} A)")
        w = self.marks.pop(k, None)
        self._redraw_marks(); self._set(f"deleted {k:.2f} px ({w} A)  [Undo: u]")

    def _extend(self, _):
        if self.flux is None:
            self._set("load an arc first"); self._draw(); return
        if not self.t_ll.text.strip():
            self._set("need a linelist to find more lines"); self._draw(); return
        if len(self.marks) < 2:
            self._set("mark and Fit at least 2 lines first"); self._draw(); return
        if self.sol is None:
            self._fit(None)
        if self.sol is None:
            return
        ll, _ = read_linelist_weighted(self.t_ll.text.strip())
        wmin, wmax = self._window()
        sol, (mp, mw) = auto_identify(self._masked_flux(), ll, seed_solution=self.sol,
                                      kind=self.r_fun.value_selected,
                                      order=_i(self.t_ord, 3), min_snr=_f(self.t_snr, 5.0),
                                      wmin=wmin, wmax=wmax, verbose=False)
        manual = {float(p): float(w) for p, w in self.marks.items()}
        mwaves = {round(w, 2) for w in manual.values()}
        merged = {float(p): float(w) for p, w in zip(mp, mw)
                  if round(float(w), 2) not in mwaves}
        n_new = len(merged)
        merged.update(manual)
        self._push("Find rest")
        self.marks = merged
        self._redraw_marks(); self._fit(None)
        self._set(f"found {n_new} more lines from your {len(manual)} marks "
                  f"-> {len(self.marks)} total, RMS {self.sol.rms:.4f} A")

    # -- template alignment (third identification method) -------------------
    # A synthetic arc rendered FROM THE LINELIST is overlaid on the data with a
    # linear map lambda(px) = w0 + disp*px -- the right model when the
    # dispersion is nearly constant (high resolution, short wavelength range).
    # "Shift" drags the template left/right (zero point / spectrograph angle);
    # "Stretch" rescales the dispersion about the grab point (the redshift-like
    # stretch); "Adopt" converts every aligned template line into a
    # (peak pixel, wavelength) mark and fits.
    def _tmpl_lines(self):
        ll, ii = read_linelist_weighted(self.t_ll.text.strip())
        wmin, wmax = self._window()
        m = np.ones(ll.size, bool)
        if wmin is not None:
            m &= ll >= wmin
        if wmax is not None:
            m &= ll <= wmax
        return ll[m], ii[m]

    def _tmpl_default_handles(self):
        """Initial handles from the linear guess: N fixed pixel positions with
        wavelengths from lambda(px) = w0 + disp*px."""
        n = self._n_handles()
        disp = abs(_f(self.t_cd, 0.482)) or 0.482
        if self._cddir() == -1:
            disp = -disp
        wmin, wmax = self._window()
        if disp > 0:
            w0 = wmin if wmin is not None else float(np.min(self._tmpl_lines()[0]))
        else:
            w0 = wmax if wmax is not None else float(np.max(self._tmpl_lines()[0]))
        xs = np.linspace(0.06, 0.94, n) * (self.npix - 1)
        ls, _, _ = self._clamp_ls(w0 + disp * xs)
        return {"xs": xs, "ls": ls}

    def _n_handles(self):
        try:
            return int(np.clip(int(float(self.t_hand.text)), 2, 12))
        except (ValueError, TypeError):
            return 4

    @staticmethod
    def _tmpl_map(xs, ls):
        """Monotone (PCHIP) warp through the handles: smooth, no Runge wiggle,
        wavelength stays monotonic while the handles do."""
        from scipy.interpolate import PchipInterpolator
        return PchipInterpolator(np.asarray(xs, float), np.asarray(ls, float),
                                 extrapolate=True)

    def _tmpl_eval(self, px):
        t = self._tmpl
        return self._tmpl_map(t["xs"], t["ls"])(np.asarray(px, float))

    def _tmpl_inverse(self, lams):
        """Pixel position of each wavelength under the current warp (dense-grid
        inversion). Returns (pixels, monotonic_flag)."""
        grid = np.arange(self.npix, dtype=float)
        lam = self._tmpl_eval(grid)
        d = np.diff(lam)
        mono = bool(np.all(d > 0) or np.all(d < 0))
        if lam[0] > lam[-1]:
            lam, grid = lam[::-1], grid[::-1]
        o = np.argsort(lam)
        return np.interp(np.asarray(lams, float), lam[o], grid[o],
                         left=np.nan, right=np.nan), mono

    def _handles_resample(self, n):
        """Change the handle count WITHOUT moving the template: sample the
        current warp at the new handle positions."""
        xs = np.linspace(0.06, 0.94, n) * (self.npix - 1)
        ls, _, _ = self._clamp_ls(self._tmpl_eval(xs))
        self._tmpl = {"xs": xs, "ls": ls}

    def _on_handles(self, _):
        if self._tmpl is None or self.flux is None:
            return
        self._handles_resample(self._n_handles())
        self._tmpl_show()
        self._set(f"template: {self._n_handles()} handles (warp unchanged)")
        self._draw()

    def _clamp_ls(self, ls):
        """Confine handle wavelengths to the SUPPLIED wmin/wmax window (each
        side only if given). Returns (clipped, hit_low, hit_high)."""
        wmin, wmax = self._window()
        ls = np.asarray(ls, float)
        lo = bool(wmin is not None and np.any(ls < wmin))
        hi = bool(wmax is not None and np.any(ls > wmax))
        if wmin is not None:
            ls = np.maximum(ls, wmin)
        if wmax is not None:
            ls = np.minimum(ls, wmax)
        return ls, lo, hi

    def _tmpl_show(self):
        """(Re)build the synthetic-arc overlay, its per-line wavelength labels
        and the handle markers for the current warp."""
        if self.flux is None:
            self._set("load an arc first"); self._draw(); return False
        if not self.t_ll.text.strip():
            self._set("need a linelist for the template overlay"); self._draw(); return False
        try:
            ll, ii = self._tmpl_lines()
        except Exception as e:
            self._set(f"linelist not readable: {e}"); self._draw(); return False
        if ll.size == 0:
            self._set("no linelist lines inside the wmin/wmax window"); self._draw(); return False
        if self._tmpl is None:
            self._tmpl = self._tmpl_default_handles()
        x = np.arange(self.npix, dtype=float)
        base = float(np.median(self.flux))
        amp = 0.9 * (float(np.max(self.flux)) - base)
        sig = max(1.0, _f(self.t_fwhm, 4.0) / 2.355)
        h = 1.0 + np.log10(np.clip(ii, 1.0, None))
        h = h / h.max()
        pks, mono = self._tmpl_inverse(ll)
        y = np.zeros(self.npix)
        for p, hh in zip(pks, h):
            if np.isfinite(p) and -6 * sig <= p <= self.npix - 1 + 6 * sig:
                y += hh * np.exp(-0.5 * ((x - p) / sig) ** 2)
        ym = y.max()
        y = base + (y / ym) * amp if ym > 0 else np.full(self.npix, base)
        if self._tmpl_art is None:
            (self._tmpl_art,) = self.ax.plot(x, y, color="seagreen", lw=1.0,
                                             alpha=0.85, zorder=2)
        else:
            self._tmpl_art.set_data(x, y)
        # wavelength labels on the template peaks (brightest 50 if crowded)
        for t in self._tmpl_labels:
            try:
                t.remove()
            except Exception:
                pass
        self._tmpl_labels = []
        on = np.isfinite(pks) & (pks >= 0) & (pks < self.npix)
        idx = np.where(on)[0]
        if idx.size > 50:
            idx = idx[np.argsort(ii[idx])[::-1][:50]]
        for i in idx:
            yl = base + h[i] * amp
            self._tmpl_labels.append(self.ax.text(
                float(pks[i]), yl + 0.03 * amp, f"{ll[i]:.2f}",
                rotation=90, ha="center", va="bottom", fontsize=7,
                color="seagreen", alpha=0.9, clip_on=True, zorder=3))
        # handle markers: diamonds near the top + dotted guides
        for a in self._h_lines:
            try:
                a.remove()
            except Exception:
                pass
        self._h_lines = [self.ax.axvline(hx, color="purple", lw=0.7, ls=":",
                                         alpha=0.6, zorder=1)
                         for hx in self._tmpl["xs"]]
        ytop = base + 1.02 * amp
        if self._h_art is None:
            (self._h_art,) = self.ax.plot(self._tmpl["xs"],
                                          np.full(len(self._tmpl["xs"]), ytop),
                                          "D", color="purple", ms=7, zorder=4)
        else:
            self._h_art.set_data(self._tmpl["xs"],
                                 np.full(len(self._tmpl["xs"]), ytop))
        d = np.diff(self._tmpl_eval(np.arange(self.npix, dtype=float)))
        if not (np.all(d >= 0) or np.all(d <= 0)):
            self._set("WARNING template warp is non-monotonic — move the "
                      "offending handle back", error=True)
        return True

    def _tmpl_arm(self, mode):
        if not self._tmpl_show():
            return
        self._align_mode = mode
        verb = {"shift": "drag LEFT/RIGHT to shift the whole template "
                         "(zero point)",
                "stretch": "drag LEFT/RIGHT to stretch the dispersion about "
                           "the grab point",
                "warp": "grab a purple handle and drag LEFT/RIGHT to warp the "
                        "template locally (curvature)"}[mode]
        self._set(f"template ({len(self._tmpl['xs'])} handles): {verb}")
        self._draw()

    def _tmpl_motion(self, ev):
        if self._drag0 is None or ev.inaxes is not self.ax or ev.xdata is None:
            return
        mode, x0, xs0, ls0, hk = self._drag0
        M_old = self._tmpl_map(xs0, ls0)
        dx = float(ev.xdata) - x0
        xs = np.asarray(xs0, float).copy()
        if mode == "shift":
            ls = M_old(xs - dx)
        elif mode == "stretch":
            f = float(np.clip(1.0 + dx / (0.5 * self.npix), 0.5, 2.0))
            ls = M_old(x0 + (xs - x0) / f)
        else:                                   # warp: one handle only
            ls = np.asarray(ls0, float).copy()
            ls[hk] = float(M_old(xs[hk] - dx))
        ls, clo, chi = self._clamp_ls(ls)       # confined to supplied wmin-wmax
        self._clamped = (clo, chi)
        self._tmpl = {"xs": xs, "ls": ls}
        self._tmpl_show()
        self.fig.canvas.draw_idle()

    def _tmpl_release(self, _ev):
        if self._drag0 is None:
            return
        self._drag0 = None
        self._align_mode = None
        disp = float(np.median(np.gradient(self._tmpl_eval(
            np.linspace(0, self.npix - 1, 64)))) /
            np.median(np.gradient(np.linspace(0, self.npix - 1, 64))))
        clo, chi = getattr(self, "_clamped", (False, False))
        cl = ""
        if clo or chi:
            wmin, wmax = self._window()
            cl = (f"  [held at wmin={wmin}]" if clo else f"  [held at wmax={wmax}]")
        self._set(f"template placed ({len(self._tmpl['xs'])} handles, median "
                  f"disp {disp:+.5f} A/px){cl} — Shift/Stretch/Warp to refine, "
                  f"Adopt to take the pairs")
        self._draw()

    def _tmpl_adopt(self, _):
        if self._tmpl is None or self._tmpl_art is None:
            self._set("show and align the template first (Shift / Stretch / Warp)")
            self._draw(); return
        try:
            ll, _ii = self._tmpl_lines()
        except Exception as e:
            self._set(f"linelist not readable: {e}"); self._draw(); return
        tol = max(3.0, _f(self.t_fwhm, 4.0))
        pks, _mono = self._tmpl_inverse(ll)
        claims = {}
        n_blend = 0
        fw = _f(self.t_fwhm, 4.0)
        for l, p in zip(ll, pks):
            if not np.isfinite(p) or not (0 <= p < self.npix):
                continue
            if any(lo <= p <= hi for lo, hi in self.pix_mask):
                continue
            if self.pcen.size == 0:
                continue
            k = int(np.argmin(np.abs(self.pcen - p)))
            d = abs(self.pcen[k] - p)
            if d > tol:
                continue
            others = np.abs(self.pcen - self.pcen[k])
            others = others[others > 1e-6]
            if others.size and others.min() < 2.0 * fw:
                n_blend += 1               # blended double: centroid untrustworthy
                continue
            if k not in claims or d < claims[k][0]:
                claims[k] = (d, float(l))
        added = 0
        self._push("Adopt")
        for k, (_d, l) in sorted(claims.items()):
            c, _ = centroid_line(self._masked_flux(), self.pcen[k], 5, "gauss")
            if not np.isfinite(c) or abs(c - self.pcen[k]) > 1.5:
                c = float(self.pcen[k])        # gauss centroid ran away: keep the peak
            if any(abs(c - q) < 1.0 for q in self.marks):
                continue
            self.marks[float(c)] = l
            added += 1
        if len(self.marks) < 2:
            self._set(f"template adopt matched only {added} line(s) — align "
                      f"closer or lower min SNR"); self._draw(); return
        self._redraw_marks()
        self._fit(None)
        bl = f", {n_blend} blended line(s) skipped" if n_blend else ""
        self._set(f"template adopt: {added} pair(s) taken "
                  f"({len(self.marks)} total{bl}), fit RMS {self.sol.rms:.4f} A")
        self._draw()

    # -- pixel masking -----------------------------------------------------
    def _masked_flux(self):
        """The working spectrum: masked pixel ranges flattened to the unmasked
        median so peak detection, Auto-ID, Find-rest and click-centroiding all
        ignore them. The PLOT always shows the true flux."""
        if self.flux is None or not self.pix_mask:
            return self.flux
        out = self.flux.copy()
        keep = np.ones(out.size, bool)
        for lo, hi in self.pix_mask:
            keep[int(max(0, lo)):int(min(out.size, hi)) + 1] = False
        fill = float(np.median(out[keep])) if keep.any() else 0.0
        for lo, hi in self.pix_mask:
            out[int(max(0, lo)):int(min(out.size, hi)) + 1] = fill
        return out

    def _norm_masks(self):
        """Clip to the detector, sort and merge overlapping ranges."""
        if self.npix is None:
            return
        rr = sorted([[max(0.0, float(min(a, b))), min(float(self.npix - 1), float(max(a, b)))]
                     for a, b in self.pix_mask if min(a, b) < self.npix and max(a, b) > 0])
        merged = []
        for lo, hi in rr:
            if merged and lo <= merged[-1][1] + 1:
                merged[-1][1] = max(merged[-1][1], hi)
            else:
                merged.append([lo, hi])
        self.pix_mask = merged

    def _draw_mask_spans(self):
        for a in self._mask_spans:
            try:
                a.remove()
            except Exception:
                pass
        self._mask_spans = [self.ax.axvspan(lo, hi, color="0.82", alpha=0.6, zorder=0)
                            for lo, hi in self.pix_mask]

    def _apply_masks(self, announce=True):
        """Re-detect peaks on the masked spectrum, drop marks inside masks,
        refresh the grey spans, and report."""
        if self.flux is None:
            self._set("load an arc first"); self._draw(); return
        self._norm_masks()
        dropped = [p for p in self.marks
                   if any(lo <= p <= hi for lo, hi in self.pix_mask)]
        if dropped:
            self._push(f"mask (dropped {len(dropped)} line(s))")
        for p in dropped:
            del self.marks[p]
        mflux = self._masked_flux()
        self.pcen, _ = refine_peaks(mflux, detect_peaks(
            mflux, fwhm=_f(self.t_fwhm, 4.0), min_snr=_f(self.t_snr, 5.0)))
        if self._peak_art is not None:
            try:
                self._peak_art.remove()
            except Exception:
                pass
        self._peak_art, = self.ax.plot(
            self.pcen, self.flux[np.round(self.pcen).astype(int)], "r.", ms=4)
        self._draw_mask_spans()
        self._redraw_marks()
        self.ax.set_title(f"reference aperture {self._ref()}: {self.pcen.size} peaks")
        if announce:
            txt = ", ".join(f"[{int(lo)}:{int(hi)}]" for lo, hi in self.pix_mask) or "none"
            extra = f"  ({len(dropped)} mark(s) inside masks removed)" if dropped else ""
            self._set(f"{len(self.pix_mask)} masked range(s): {txt}{extra}")
        self._draw()

    def _mask_from_text(self, _):
        raw = (self.t_mask.text or "").strip()
        if not raw:
            return
        added = 0
        for tok in raw.replace(";", ",").split(","):
            tok = tok.strip().replace("-", ":")
            if not tok:
                continue
            try:
                lo, hi = (float(v) for v in tok.split(":"))
            except (ValueError, TypeError):
                self._set(f"could not parse mask range {tok!r} — use lo:hi "
                          f"(comma-separate several)"); self._draw(); return
            self.pix_mask.append([lo, hi]); added += 1
        if added:
            self.t_mask.set_val("")
            self._apply_masks()

    def _mask_click_arm(self, _):
        if self.flux is None:
            self._set("load an arc first"); self._draw(); return
        self._mask_arm = 1; self._mask_first = None
        self._set("mask: click the LEFT edge of the range on the spectrum")
        self._draw()

    def _mask_clear(self, _):
        if not self.pix_mask:
            self._set("no masked ranges"); self._draw(); return
        self.pix_mask = []
        self._apply_masks(announce=False)
        self._set("all pixel masks cleared"); self._draw()

    def _fit(self, _):
        if len(self.marks) < 2:
            self._set("need >= 2 marked lines"); self._draw(); return
        self.sol = identify_from_marks(list(self.marks), list(self.marks.values()),
                                       self.npix, self.r_fun.value_selected, _i(self.t_ord, 3))
        self._render_solution(f"fit RMS {self.sol.rms:.4f} A")

    def _render_solution(self, msg):
        """Draw the residual panel + marks for the CURRENT self.sol/self.marks
        (shared by Fit and by loading a saved solution)."""
        resid = np.array(list(self.marks.values())) - self.sol(np.array(list(self.marks)))
        cur = self.ax.get_xlim()
        if cur[1] - cur[0] <= 1.5 and self.npix:
            cur = (0, self.npix)
        self.axr.clear(); self.axr.axhline(0, color="0.6", lw=0.6)
        self.axr.plot(list(self.marks), resid, "b.")
        self.axr.set_xlabel("pixel", fontsize=20); self.axr.set_ylabel("dW (A)", fontsize=20)
        self.axr.relim(); self.axr.autoscale(axis="y")
        self.ax.set_xlim(cur)
        self._redraw_marks()
        self._set(msg); self._draw()

    def _sol_path(self):
        base = self.out_dir
        if not base:
            ap = (self.t_arc.text or "").strip()
            base = os.path.dirname(os.path.abspath(ap)) if ap else os.getcwd()
        return os.path.join(base, "identify_solution.json")

    def _save_sol(self, _):
        if self.sol is None:
            self._fit(None)
        if self.sol is None:
            return
        import json, datetime
        path = self._sol_path()
        payload = {"solution": self.sol.to_dict(),
                   "marks_pix": [float(p) for p in self.marks],
                   "marks_wave": [float(w) for w in self.marks.values()],
                   "npix": int(self.npix or 0),
                   "arc": os.path.basename((self.t_arc.text or "").strip()),
                   "linelist": (self.t_ll.text or "").strip(),
                   "function": self.r_fun.value_selected,
                   "order": _i(self.t_ord, 3),
                   "pix_mask": [[float(a), float(b)] for a, b in self.pix_mask],
                   "created": datetime.datetime.now().isoformat(timespec="seconds")}
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as fh:
            json.dump(payload, fh, indent=1)
        self._set(f"solution saved ({len(self.marks)} lines, RMS {self.sol.rms:.4f} A) "
                  f"-> {ellipsize(path, 60)}")
        self._draw()

    def _load_sol(self, _, opening=False):
        import json
        path = self._sol_path()
        if not os.path.exists(path):
            self._set(f"no saved solution at {ellipsize(path, 60)}"); self._draw(); return
        if self.flux is None:
            self._set("load the arc first, then Load sol"); self._draw(); return
        with open(path) as fh:
            d = json.load(fh)
        from ..core.wavecal import DispSolution
        sol = DispSolution.from_dict(d["solution"])
        mp = [float(p) for p in d.get("marks_pix", [])]
        mw = [float(w) for w in d.get("marks_wave", [])]
        note = ""
        if int(d.get("npix", 0) or 0) not in (0, int(self.npix or 0)):
            note = f"  [saved for npix={d.get('npix')}, arc has {self.npix}]"
        self._push("Load sol")
        self.marks = {p: w for p, w in zip(mp, mw) if 0 <= p < (self.npix or 1e12)}
        self.sol = sol
        self.pix_mask = [[float(a), float(b)] for a, b in d.get("pix_mask", [])]
        self._apply_masks(announce=False)
        seg = ""
        if getattr(sol, "segments", None):
            seg = "  segments " + ", ".join(f"[{int(a)}:{int(b)}] {c:+.1f}px"
                                            for a, b, c in sol.segments)
        verb = "opened with saved solution" if opening else "loaded saved solution"
        self._render_solution(f"{verb} ({len(self.marks)} lines, "
                              f"RMS {sol.rms:.4f} A){seg}{note}")

    def _accept(self, _):
        if self.sol is None:
            self._fit(None)
        if self.sol is None:
            return
        mp = np.array(list(self.marks)); mw = np.array(list(self.marks.values()))
        self.result = dict(arc=self.arc, arc_path=self.t_arc.text.strip(), ext=_i(self.t_ext, 0),
                           ref_ap=self._ref(), sol=self.sol, lines=(mp, mw),
                           function=self.r_fun.value_selected, order=_i(self.t_ord, 3),
                           method=self.r_meth.value_selected,
                           cdelt=_f(self.t_cd, 0.482), cdsearch=_f(self.t_cds, 0.1),
                           wmin=_f(self.t_wmin, 0.0), wmax=_f(self.t_wmax, 0.0),
                           min_snr=_f(self.t_snr, 5.0), fwhm=_f(self.t_fwhm, 4.0))
        self._close()

    def _redraw_marks(self):
        for art in self._mk + self._labels:
            try:
                art.remove()
            except Exception:
                pass
        self._mk = []; self._labels = []
        if self.marks:
            mp = np.array(list(self.marks))
            yv = self.flux[np.round(mp).astype(int)]
            self._mk = self.ax.plot(mp, yv, "gv", ms=8)
            for p, w in self.marks.items():
                yp = self.flux[int(round(p))]
                self._labels.append(
                    self.ax.annotate(f"{w:.2f}", xy=(p, yp), xytext=(0, 4.5),
                                     textcoords="offset points", rotation=90, ha="center",
                                     va="bottom", fontsize=10, color="darkgreen", clip_on=True))
        self._draw()


# ==========================================================================
# STAGE 2 - REIDENTIFY
# ==========================================================================
class ReidentifyGUI(_StageGUI):
    """Propagate the solution to every aperture, with QA."""

    def __init__(self, arc, ref_ap, ref_sol, ref_lines, function="legendre",
                 order=3, mode="refit", window=5, max_shift=60, nlost=-1, trace=True):
        import matplotlib.pyplot as plt
        from matplotlib.widgets import TextBox, RadioButtons, CheckButtons
        from .base import PressButton as Button   # acts on mouse-down
        self.arc = arc; self.ref_ap = ref_ap; self.ref_sol = ref_sol
        self.rp, self.rw = ref_lines
        self.result = None; self.allsol = None; self.qa = None
        self.fig = plt.figure(figsize=(14, 8))
        self._guard_mouse()
        name_window(self.fig, "wavecal", "Reidentify (all apertures)")
        self.fig.suptitle("STAGE 2 / 3   REIDENTIFY  (all apertures)", fontsize=13)

        def tb(y, label, init):
            return TextBox(self.fig.add_axes([0.12, y, 0.08, 0.034]), label, initial=str(init))
        self.t_ord = tb(0.86, "order ", order)
        self.t_win = tb(0.81, "window ", window)
        self.t_ms = tb(0.76, "max shift ", max_shift)
        self.t_nl = tb(0.71, "nlost ", "" if (nlost is None or nlost < 0) else nlost)
        axf = self.fig.add_axes([0.02, 0.50, 0.18, 0.13]); axf.set_title("function", fontsize=8)
        self.r_fun = RadioButtons(axf, _FUNCS, active=_FUNCS.index(function) if function in _FUNCS else 0)
        axm = self.fig.add_axes([0.02, 0.40, 0.18, 0.07]); axm.set_title("mode", fontsize=8)
        self.r_mode = RadioButtons(axm, ["refit", "shift"], active=(1 if mode == "shift" else 0))
        axt = self.fig.add_axes([0.02, 0.33, 0.18, 0.05])
        self.c_trace = CheckButtons(axt, ["trace (step)"], [bool(trace)])
        self.b_run = Button(self.fig.add_axes([0.02, 0.25, 0.085, 0.045]), "Run")
        self.b_acc = Button(self.fig.add_axes([0.115, 0.25, 0.085, 0.045]), "Accept  >")

        self.ax = self.fig.add_axes([0.30, 0.38, 0.63, 0.50])
        self.ax2 = self.ax.twinx()
        self.say = make_status(self.fig, (0.015, 0.002, 0.965, 0.082), lines=3)

        if getattr(self, "_pending_msg", None):
            self.say(self._pending_msg); self._pending_msg = None
        self.ax.set_xlabel("fiber", fontsize=20)
        self.ax.set_ylabel("RMS (A)", color="tab:blue", fontsize=20, labelpad=15)
        self.ax.tick_params(axis='both', which='major', labelsize=12)
        self.ax2.set_ylabel("incremental shift (px)", color="tab:green", fontsize=20, labelpad=15)
        self.ax2.tick_params(axis='y', which='major', labelsize=12)
        self.fig.tight_layout()
        self.b_run.on_clicked(self._guard(self._run)); self.b_acc.on_clicked(self._guard(self._accept))
        self._add_close()

    def _run(self, _):
        try:
            nl = int(self.t_nl.text)
        except Exception:
            nl = None
        self.allsol, self.qa = reidentify(
            self.arc, self.ref_ap, self.ref_sol, self.rp, self.rw,
            kind=self.r_fun.value_selected, order=_i(self.t_ord, 3),
            mode=self.r_mode.value_selected, window=_i(self.t_win, 5),
            max_shift=_i(self.t_ms, 60), trace=self.c_trace.get_status()[0],
            nlost=nl, verbose=False)
        rms = [q["rms_A"] for q in self.qa]; sh = [q["shift_px"] for q in self.qa]
        fl = [q["flag"] == "high-loss" for q in self.qa]; x = list(range(len(self.qa)))
        self.ax.clear(); self.ax2.clear()
        self.ax.plot(x, rms, "o-", ms=3, color="tab:blue")
        self.ax2.plot(x, sh, "s-", ms=3, color="tab:green", alpha=0.6)
        if any(fl):
            self.ax.plot([i for i in x if fl[i]], [rms[i] for i in x if fl[i]],
                         "rx", ms=9, label="flagged"); self.ax.legend(loc="upper right")
        self.ax.set_xlabel("fiber", fontsize=20)
        self.ax.set_ylabel("RMS (A)", color="tab:blue", fontsize=20, labelpad=15)
        self.ax.tick_params(axis='both', which='major', labelsize=12)
        self.ax2.yaxis.tick_right(); self.ax2.yaxis.set_label_position("right")
        self.ax2.set_ylabel("incremental shift (px)", color="tab:green", fontsize=20, labelpad=15)
        self.ax2.tick_params(axis='y', which='major', labelsize=12)
        self.ax.set_title(f"{len(self.qa)} apertures | median RMS {np.median(rms):.4f} A "
                          f"| {sum(fl)} flagged ({'traced' if self.c_trace.get_status()[0] else 'direct'})")
        self._set(f"done: median RMS {np.median(rms):.4f} A, {sum(fl)} flagged"); self._draw()

    def _accept(self, _):
        if self.allsol is None:
            self._run(None)
        if self.allsol is None:
            return
        self.result = (self.allsol, self.qa); self._close()


# ==========================================================================
# STAGE 3 - DISPCOR
# ==========================================================================
class DispcorGUI(_StageGUI):
    """Rectify / choose wavelength output, preview, and save."""

    def __init__(self, solutions, spec_path="", ext=0, sampling="linear",
                 w1=0.0, w2=0.0, dw=0.0, nw=0, nsinc=21, flux_conserve=True,
                 interp="linear", save_wave_ext=False):
        import matplotlib.pyplot as plt
        from matplotlib.widgets import TextBox, RadioButtons, CheckButtons
        from .base import PressButton as Button   # acts on mouse-down
        self.sols = solutions; self.result = None
        self.spec = self.out = self.wcs = self.wm = None
        self._loaded = None
        self.fig = plt.figure(figsize=(15, 8.5))
        self._guard_mouse()
        name_window(self.fig, "wavecal", "Dispcor (wavelength output)")
        self.fig.suptitle("STAGE 3 / 3   DISPCOR  (rectify / wavelength output)", fontsize=13)

        def tb(y, label, init):
            return TextBox(self.fig.add_axes([0.13, y, 0.07, 0.032]), label, initial=str(init))
        self.t_spec = TextBox(self.fig.add_axes([0.10, 0.92, 0.10, 0.032]), "spectrum ", initial=spec_path)
        self.t_ext = tb(0.875, "ext ", ext)
        self.t_w1 = tb(0.83, "w1 ", "" if not w1 else w1); self.t_w2 = tb(0.785, "w2 ", "" if not w2 else w2)
        self.t_dw = tb(0.74, "dw ", "" if not dw else dw); self.t_nw = tb(0.695, "nw ", "" if not nw else nw)
        self.t_ns = tb(0.65, "nsinc ", nsinc)
        self.t_fmin = tb(0.605, "fmin ", ""); self.t_fmax = tb(0.56, "fmax ", "")
        self.t_out = TextBox(self.fig.add_axes([0.13, 0.515, 0.07, 0.032]), "out ", initial="rectified.fits")
        _SAMP = ["linear", "log", "native"]
        axo = self.fig.add_axes([0.02, 0.405, 0.18, 0.09]); axo.set_title("output", fontsize=8)
        self.r_out = RadioButtons(axo, _SAMP, active=_SAMP.index(sampling) if sampling in _SAMP else 0)
        _INT = ["linear", "poly3", "poly5", "spline3", "sinc"]
        axi = self.fig.add_axes([0.02, 0.255, 0.18, 0.125]); axi.set_title("interp kernel (no-flux)", fontsize=8)
        self.r_int = RadioButtons(axi, _INT, active=_INT.index(interp) if interp in _INT else 0)
        axc = self.fig.add_axes([0.02, 0.19, 0.18, 0.055])
        self.c_chk = CheckButtons(axc, ["flux conserve", "save wave ext"],
                                  [bool(flux_conserve), bool(save_wave_ext)])
        self.b_run = Button(self.fig.add_axes([0.02, 0.125, 0.085, 0.045]), "Run preview")
        self.b_save = Button(self.fig.add_axes([0.115, 0.125, 0.085, 0.045]), "Save")
        # (status strip sits below y=0.06; this row stays clear of it)

        self.ax = self.fig.add_axes([0.30, 0.45, 0.64, 0.42])
        self.axs = self.fig.add_axes([0.30, 0.145, 0.64, 0.20])
        self.say = make_status(self.fig, (0.015, 0.002, 0.965, 0.058), lines=2)
        scroll_textbox(self.t_spec, self.t_out)
        if getattr(self, "_pending_msg", None):
            self.say(self._pending_msg); self._pending_msg = None
        self.b_run.on_clicked(self._guard(self._run)); self.b_save.on_clicked(self._guard(self._save))
        self._add_close()

    def _load_spec(self):
        path = self.t_spec.text.strip()
        if not path:
            self._set("enter a spectrum path"); self._draw(); return False
        ext = _i(self.t_ext, 0)
        try:
            self.spec = load_rss(path, ext)
        except Exception as e:
            self._set(f"load failed: {e}"); self._draw(); return False
        self._loaded = (path, ext)
        self.out = self.wm = None
        return True

    def _grid(self):
        g = []
        for tb in (self.t_w1, self.t_w2, self.t_dw):
            try:
                g.append(float(tb.text))
            except Exception:
                g.append(None)
        nw = int(self.t_nw.text) if self.t_nw.text.strip() else None
        return g[0], g[1], g[2], nw

    def _flux_scale(self):
        vmin = _f(self.t_fmin, None) if self.t_fmin.text.strip() else None
        vmax = _f(self.t_fmax, None) if self.t_fmax.text.strip() else None
        return vmin, vmax

    def _out_wave(self):
        w1, dw, nw = self.wcs["W1"], self.wcs["CDELT1"], self.wcs["NW"]
        if self.wcs["LOG"]:
            return 10 ** (np.log10(w1) + dw * np.arange(nw))
        return w1 + dw * np.arange(nw)

    def _run(self, _):
        if (self.spec is None
                or self._loaded != (self.t_spec.text.strip(), _i(self.t_ext, 0))):
            if not self._load_spec():
                return
        mode = self.r_out.value_selected
        vmin, vmax = self._flux_scale()
        cen = self.spec.shape[0] // 2
        self.ax.clear(); self.axs.clear()
        if mode == "native":
            self.wm = wavelength_map(self.sols, self.spec.shape[1], nfib=self.spec.shape[0])
            self.out = self.spec
            im = self.ax.imshow(self.wm, aspect="auto", origin="lower", cmap="viridis")
            self.fig.colorbar(im, ax=self.ax, fraction=0.04, label="wavelength (A)")
            self.ax.set_title("native WAVELENGTH map (A per pixel) - no resampling")
            self.ax.set_xlabel("pixel", fontsize=20); self.ax.set_ylabel("fiber", fontsize=20)
            self.axs.plot(self.wm[cen], self.spec[cen], lw=0.8)
            self.axs.set_title("central fiber (native, flux vs wavelength)")
        else:
            w1, w2, dw, nw = self._grid()
            cons = self.c_chk.get_status()[0]
            self.out, self.wcs = dispcor(self.spec, self.sols, w1=w1, w2=w2,
                                         dw=dw, nw=nw, log=(mode == "log"),
                                         flux_conserve=cons, interp=self.r_int.value_selected,
                                         nsinc=_i(self.t_ns, 21), verbose=False)
            wave = self._out_wave()
            self.ax.imshow(self.out, aspect="auto", origin="lower", cmap="magma",
                           vmin=vmin, vmax=vmax,
                           extent=[wave[0], wave[-1], 0, self.out.shape[0]])
            how = "flux-conserved" if cons else f"interp={self.r_int.value_selected}"
            scl = f", scale [{vmin},{vmax}]" if (vmin is not None or vmax is not None) else ""
            self.ax.set_title(f"rectified RSS ({mode}, {how}{scl})")
            self.ax.set_ylabel("fiber", fontsize=20)
            self.axs.plot(wave, self.out[cen], lw=0.8)
            self.axs.set_title("central fiber (rectified)", fontsize=20)
        self.axs.set_xlabel(r"wavelength ($\AA$)", fontsize=20)
        self.axs.set_ylabel("flux (ADU)", fontsize=20)
        if vmin is not None or vmax is not None:
            lo = vmin if vmin is not None else self.axs.get_ylim()[0]
            hi = vmax if vmax is not None else self.axs.get_ylim()[1]
            self.axs.set_ylim(lo, hi)
        self._set("preview ready -- click Save to write FITS"); self._draw()

    def _save(self, _):
        if self.out is None:
            self._run(None)
        if self.out is None:
            return
        outp = self.t_out.text.strip()
        try:
            src = _read_rss(self.t_spec.text.strip())
            fibermap = getattr(src, "fibermap", None)
            header = dict(getattr(src, "header", {}) or {})
            if self.r_out.value_selected == "native":
                rss = RSS(flux=self.spec, var=getattr(src, "var", None),
                          wavelength=self.wm, fibermap=fibermap, header=header)
            else:
                wave = self._out_wave()
                header.update({"CRVAL1": float(wave[0]), "CDELT1": float(self.wcs["CDELT1"]),
                               "CRPIX1": 1.0, "CTYPE1": "LOG" if self.wcs["LOG"] else "LINEAR"})
                rss = RSS(flux=self.out, var=None,
                          wavelength=(wave if self.c_chk.get_status()[1] else None),
                          fibermap=fibermap, header=header)
            rss.write(outp)
        except Exception as e:
            self._set(f"save failed: {e}"); self._draw(); return
        self.result = outp; self._set(f"saved -> {ellipsize(outp, 60)}"); self._draw()


# ==========================================================================
# entry point used by `fibra tune wavecal --arc ...`
# ==========================================================================
def save_identify_lines(out_dir, result):
    """Write the user's Identify marks to ``identify_lines.txt`` in *out_dir*
    (``pixel  wavelength`` per line, provenance in comments). Returns the file
    path. Pure I/O helper so the persist step is testable headlessly."""
    import os, datetime
    os.makedirs(out_dir or ".", exist_ok=True)
    path = os.path.join(out_dir or ".", "identify_lines.txt")
    mp, mw = result["lines"]
    with open(path, "w") as f:
        f.write("# fibra Identify — user-identified arc lines\n")
        f.write(f"# arc      : {result.get('arc_path', '')}\n")
        f.write(f"# ref_ap   : {result.get('ref_ap', '')}\n")
        f.write(f"# function : {result.get('function', '')}  order {result.get('order', '')}\n")
        f.write(f"# written  : {datetime.datetime.now().isoformat(timespec='seconds')}\n")
        f.write("# pixel        wavelength_A\n")
        for px, wl in zip(mp, mw):
            f.write(f"{float(px):12.4f}  {float(wl):12.4f}\n")
    return path


def launch(config, arc_path):
    """Run the 3-stage interactive workflow seeded from the config, then write the
    tuned identify parameters (function/order/cdelt/cdsearch/identify_method) back
    to the config so a subsequent `fibra run` uses them."""
    w = config.wavecal
    out_dir0 = getattr(getattr(config, "paths", None), "output_dir", "") or None
    g1 = IdentifyGUI(arc_path=arc_path, linelist=w.linelist, cdelt=w.cdelt,
                     cdsearch=w.cdsearch, function=w.kind, order=w.order,
                     method=w.identify_method, wmin=(w.wmin or None),
                     wmax=(w.wmax or None), min_snr=w.min_snr, fwhm=w.fwhm,
                     ref_ap=(int(w.ref_ap) if getattr(w, "ref_ap", -1) is not None
                             and int(getattr(w, "ref_ap", -1)) >= 0 else None),
                     out_dir=out_dir0, cddir=int(getattr(w, "cddir", 0)))
    g1.show()
    if g1.result is None:
        return
    r = g1.result
    # commit the tuned identify parameters
    w.kind = r["function"]; w.order = int(r["order"])
    w.cdelt = float(r["cdelt"]); w.cdsearch = float(r["cdsearch"])
    w.identify_method = "spacing" if r["method"] == "spacing" else "rascal"
    w.wmin = float(r.get("wmin", w.wmin) or 0.0)
    w.wmax = float(r.get("wmax", w.wmax) or 0.0)
    w.min_snr = float(r.get("min_snr", w.min_snr))
    w.fwhm = float(r.get("fwhm", w.fwhm))
    if r.get("ref_ap") is not None:              # persist the reference aperture picked
        try:
            w.ref_ap = int(r["ref_ap"])
        except (TypeError, ValueError):
            pass
    # persist the USER-identified lines: the batch pipeline will fit the
    # reference solution from exactly these pairs and skip Auto-ID entirely
    try:
        out_dir = getattr(getattr(config, "paths", None), "output_dir", "") or \
                  os.path.dirname(os.path.abspath(r["arc_path"] or "."))
        w.identify_lines = save_identify_lines(out_dir, r)
    except Exception as e:
        print(f"wavecal: could not persist identify lines: {e}")
    if getattr(config, "_path", None):
        try:
            config.save(config._path)
        except Exception:
            pass

    g2 = ReidentifyGUI(r["arc"], r["ref_ap"], r["sol"], r["lines"],
                       function=r["function"], order=r["order"], mode=w.reidentify_mode,
                       window=w.reidentify_window, max_shift=w.reidentify_max_shift,
                       nlost=w.reidentify_nlost, trace=w.reidentify_trace)
    g2.show()
    if g2.result is None:
        return
    allsol, _qa = g2.result
    # persist the reidentify choices the user made
    w.reidentify_mode = g2.r_mode.value_selected
    w.kind = g2.r_fun.value_selected
    w.order = _i(g2.t_ord, w.order)
    w.reidentify_window = _i(g2.t_win, w.reidentify_window)
    w.reidentify_max_shift = _i(g2.t_ms, w.reidentify_max_shift)
    w.reidentify_trace = bool(g2.c_trace.get_status()[0])
    try:
        w.reidentify_nlost = int(g2.t_nl.text) if g2.t_nl.text.strip() else -1
    except Exception:
        w.reidentify_nlost = -1

    g3 = DispcorGUI(allsol, spec_path=r["arc_path"], ext=r["ext"],
                    sampling=w.output_sampling, w1=w.output_w1, w2=w.output_w2,
                    dw=w.output_dw, nw=w.output_nw, nsinc=w.nsinc,
                    flux_conserve=w.flux_conserve, interp=w.interp,
                    save_wave_ext=w.save_wave_ext)
    g3.show()
    # persist the dispcor choices
    w.output_sampling = g3.r_out.value_selected
    w.interp = g3.r_int.value_selected
    w.nsinc = _i(g3.t_ns, w.nsinc)
    w.flux_conserve = bool(g3.c_chk.get_status()[0])
    w.save_wave_ext = bool(g3.c_chk.get_status()[1])
    w.output_w1 = _f(g3.t_w1, 0.0) if g3.t_w1.text.strip() else 0.0
    w.output_w2 = _f(g3.t_w2, 0.0) if g3.t_w2.text.strip() else 0.0
    w.output_dw = _f(g3.t_dw, 0.0) if g3.t_dw.text.strip() else 0.0
    w.output_nw = _i(g3.t_nw, 0) if g3.t_nw.text.strip() else 0
    if getattr(config, "_path", None):
        try:
            config.save(config._path)
        except Exception:
            pass
