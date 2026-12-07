"""
fibra.gui.display
-----------------
The **Display** tab: quick-look inspection of any FITS product — 1-D spectra,
2-D images/RSS, and 3-D cubes — with interactive row/column/spectrum plots,
wavelength slicing, colormaps, log/linear scales, gridlines, zoom (matplotlib
toolbar) and an splot-style Gaussian line fit.

Everything that does not need a screen lives in module-level functions
(:func:`load_display_data`, :func:`cube_white`, :func:`slice_image`,
:func:`robust_norm`, :func:`fit_gaussian_line`) so it is unit-testable
headlessly; :class:`DisplayPane` only assembles the Tk/matplotlib widgets
around them.
"""

from __future__ import annotations

import os
import glob

import numpy as np

CMAPS = ("viridis", "gray", "magma", "cividis")


# ---------------------------------------------------------------------------
# pure helpers (headless-testable)
# ---------------------------------------------------------------------------
def load_display_data(path):
    """Read a FITS file for display. Returns a dict with:

    ``kind``   '1d' | '2d' | '3d'
    ``data``   float ndarray (singleton axes squeezed)
    ``wave``   wavelength array or None — from a WAVE extension (RSS products)
               or, for cubes, the axis-3 WCS (AWAV/WAVE);
    ``wunit``  wavelength unit string
    ``labels`` dict(img_x, img_y, spec_x, spec_y) taken from the file's
               CTYPE/CUNIT/BUNIT where present
    ``is_rss`` True when the file looks like a fibra RSS product
    plus ``header``, ``path`` and ``name``.
    """
    from astropy.io import fits
    with fits.open(path, memmap=False) as hd:
        hdu = None
        for h in hd:
            d = getattr(h, "data", None)
            if d is None or isinstance(h, (fits.BinTableHDU, fits.TableHDU)):
                continue
            if getattr(d, "ndim", 0) in (1, 2, 3) and d.size > 1:
                hdu = h
                break
        if hdu is None:
            raise ValueError("no 1-3D image data in this FITS file")
        data = np.squeeze(np.asarray(hdu.data, float))
        hdr = hdu.header.copy()
        extnames = {getattr(h, "name", "").upper() for h in hd}
        wave = None
        for h in hd:
            if getattr(h, "name", "").upper() == "WAVE" and h.data is not None:
                wave = np.asarray(h.data, float).ravel()
                break

    kind = f"{data.ndim}d"
    wunit = str(hdr.get("CUNIT3", "") or "Angstrom").strip()
    if wave is None and kind in ("1d", "2d") and "CRVAL1" in hdr \
            and ("CDELT1" in hdr or "CD1_1" in hdr):
        # no WAVE extension (older std1d / rectified products): fall back to the
        # axis-1 WCS, honouring wavecal's CTYPE1='LOG' (log10 Angstrom) grids.
        # Spatial CTYPEs (RA---TAN etc.) are refused so raw frames keep pixels.
        ct1 = str(hdr.get("CTYPE1", "")).strip().upper()
        if ct1 in ("", "LINEAR", "LOG") or ct1.startswith(("AWAV", "WAVE")):
            n1 = data.size if kind == "1d" else data.shape[1]
            crval = float(hdr["CRVAL1"])
            cdelt = float(hdr.get("CDELT1", hdr.get("CD1_1", 1.0)))
            crpix = float(hdr.get("CRPIX1", 1.0))
            grid = crval + (np.arange(n1) - (crpix - 1)) * cdelt
            wave = 10.0 ** grid if ct1 == "LOG" else grid
    if kind == "3d" and wave is None:
        ctype3 = str(hdr.get("CTYPE3", "")).upper()
        if ctype3.startswith(("AWAV", "WAVE")) and "CRVAL3" in hdr:
            nw = data.shape[0]
            crpix = float(hdr.get("CRPIX3", 1.0))
            cdelt = float(hdr.get("CDELT3", hdr.get("CD3_3", 1.0)))
            wave = float(hdr["CRVAL3"]) + (np.arange(nw) + 1.0 - crpix) * cdelt
    if wave is not None and kind == "3d" and wave.size != data.shape[0]:
        wave = None
    is_rss = kind == "2d" and bool(extnames & {"FIBERMAP", "IVAR", "WAVE"})
    if is_rss and wave is not None and wave.size != data.shape[1]:
        wave = None

    def _ax(n, fallback):
        ct = str(hdr.get(f"CTYPE{n}", "")).strip()
        cu = str(hdr.get(f"CUNIT{n}", "")).strip()
        if ct and ct.upper() not in ("LINEAR", "PIXEL"):
            return f"{ct}" + (f" [{cu}]" if cu else "")
        if cu:
            return f"{fallback} [{cu}]"
        return f"{fallback} [pix]"

    bunit = str(hdr.get("BUNIT", "")).strip()
    spec_y = f"Flux [{bunit}]" if bunit else "Flux"
    sx = sy = None
    if kind == "3d":
        sx, sy = spatial_offsets(hdr, data.shape[1], data.shape[2])
        labels = dict(img_x=("X offset [arcsec]" if sx is not None else "X [spaxel]"),
                      img_y=("Y offset [arcsec]" if sy is not None else "Y [spaxel]"),
                      spec_x=(f"Wavelength [{wunit}]" if wave is not None
                              else "Channel"), spec_y=spec_y)
    elif kind == "2d":
        img_x = (f"Wavelength [{wunit}]" if (is_rss and wave is not None)
                 else _ax(1, "Column"))
        img_y = "Fiber (row)" if is_rss else _ax(2, "Row")
        labels = dict(img_x=img_x, img_y=img_y,
                      spec_x=img_x, spec_y=spec_y)
    else:
        labels = dict(img_x="", img_y="",
                      spec_x=(f"Wavelength [{wunit}]" if wave is not None
                              and wave.size == data.size else _ax(1, "X")),
                      spec_y=spec_y)
    return dict(kind=kind, data=data, wave=wave, wunit=wunit, header=hdr,
                labels=labels, is_rss=is_rss, path=str(path), sx=sx, sy=sy,
                name=os.path.basename(str(path)))


def spatial_offsets(hdr, ny, nx):
    """Arcsec offsets of the spaxel CENTRES along x and y, or (None, None).

    A cube's spatial axes should be shown as offsets from the IFU centre in
    arcsec, not as pixel indices -- and never as pixel indices labelled with
    the celestial CUNIT, which read as "50 x 50 degrees". Sources, in order:
    fibra's alternate OFFSET WCS ('A'); a LINEAR primary WCS in arcsec; a
    celestial CD matrix around CRPIX (its pixel scale, fiber-frame sense).
    """
    def lin(n, crpix, crval, cdelt):
        return crval + (np.arange(n) + 1.0 - crpix) * cdelt
    try:
        if "CRPIX1A" in hdr and "CDELT1A" in hdr and \
                str(hdr.get("CUNIT1A", "")).strip().lower() == "arcsec":
            return (lin(nx, float(hdr["CRPIX1A"]), float(hdr.get("CRVAL1A", 0.0)),
                        float(hdr["CDELT1A"])),
                    lin(ny, float(hdr["CRPIX2A"]), float(hdr.get("CRVAL2A", 0.0)),
                        float(hdr["CDELT2A"])))
        ct1 = str(hdr.get("CTYPE1", "")).strip().upper()
        if ct1 in ("LINEAR", "") and \
                str(hdr.get("CUNIT1", "")).strip().lower() == "arcsec" and "CDELT1" in hdr:
            return (lin(nx, float(hdr.get("CRPIX1", 1.0)), float(hdr["CRVAL1"]),
                        float(hdr["CDELT1"])),
                    lin(ny, float(hdr.get("CRPIX2", 1.0)), float(hdr["CRVAL2"]),
                        float(hdr["CDELT2"])))
        if ct1.startswith("RA") and "CD1_1" in hdr:
            sx = float(np.hypot(hdr["CD1_1"], hdr.get("CD2_1", 0.0))) * 3600.0
            sy = float(np.hypot(hdr.get("CD2_2", hdr["CD1_1"]), hdr.get("CD1_2", 0.0))) * 3600.0
            return (lin(nx, float(hdr["CRPIX1"]), 0.0, sx),
                    lin(ny, float(hdr["CRPIX2"]), 0.0, sy))
    except (KeyError, TypeError, ValueError):
        pass
    return None, None


def cube_white(cube):
    """White-light image: sum over the wavelength axis (NaN-safe)."""
    return np.nansum(np.nan_to_num(cube), axis=0)


def cube_brightest_channel(cube):
    """Index of the channel with the largest total flux."""
    tot = np.nansum(np.nan_to_num(cube), axis=(1, 2))
    return int(np.argmax(tot))


def slice_image(img, axis, index):
    """One row (``axis='row'``) or column of a 2-D image → (x, y, title)."""
    ny, nx = img.shape
    if axis == "row":
        i = int(np.clip(index, 0, ny - 1))
        return np.arange(nx), np.asarray(img[i, :], float), f"row {i}"
    i = int(np.clip(index, 0, nx - 1))
    return np.arange(ny), np.asarray(img[:, i], float), f"column {i}"


def robust_norm(img, log=False):
    """(vmin, vmax, use_log, msg) with percentile limits; a log request on data
    with no positive pixels falls back to linear with a message."""
    v = np.asarray(img, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return 0.0, 1.0, False, "image is all-NaN"
    vmin, vmax = np.nanpercentile(v, [1.0, 99.5])
    if vmax <= vmin:
        vmax = vmin + 1.0
    if not log:
        return float(vmin), float(vmax), False, ""
    pos = v[v > 0]
    if pos.size == 0:
        return float(vmin), float(vmax), False, "log stretch: no positive pixels; using linear"
    lo = float(np.nanpercentile(pos, 1.0))
    hi = float(max(np.nanpercentile(pos, 99.5), lo * 10))
    return lo, hi, True, ""


def fit_gaussian_line(x, y, x1, x2):
    """splot-style line fit inside [x1, x2]: linear continuum from the window
    edges + a Gaussian (scipy refinement when available, moment fallback).

    Returns a dict with ``ok``; on success: ``center``, ``sigma``, ``fwhm``,
    ``amplitude`` (peak above continuum, sign kept for absorption), ``flux``
    (Gaussian integral), ``ew`` (equivalent width; negative for emission),
    ``model`` (mx, my) for overplotting and a one-line ``msg``.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if x1 > x2:
        x1, x2 = x2, x1
    sel = (x >= x1) & (x <= x2) & np.isfinite(y) & np.isfinite(x)
    if int(sel.sum()) < 5:
        return dict(ok=False, msg="need at least 5 points inside the window")
    xs, ys = x[sel], y[sel]
    order = np.argsort(xs)
    xs, ys = xs[order], ys[order]
    k = max(2, int(0.15 * xs.size))
    # normalise the y scale internally: flux-calibrated data (~1e-17) must fit
    # exactly like counts. The line/continuum decision and curve_fit tolerances
    # are then scale-free; outputs are rescaled at the end.
    yscale = float(np.nanmax(np.abs(ys)))
    if not np.isfinite(yscale) or yscale <= 0:
        return dict(ok=False, msg="window contains no signal")
    yn = ys / yscale
    a, b = np.polyfit(np.r_[xs[:k], xs[-k:]], np.r_[yn[:k], yn[-k:]], 1)
    resid = yn - (a * xs + b)
    sign = 1.0 if abs(np.nanmax(resid)) >= abs(np.nanmin(resid)) else -1.0
    rr = np.clip(sign * resid, 0, None)
    tot = float(rr.sum())
    if tot <= 0 or float(rr.max()) <= 1e-8:
        return dict(ok=False, msg="no line above/below the continuum in the window")
    c0 = float((xs * rr).sum() / tot)
    s0 = float(np.sqrt(max(((xs - c0) ** 2 * rr).sum() / tot, 1e-12)))
    A0 = float(sign * rr.max())

    def g(xv, A, c, s, aa, bb):
        return A * np.exp(-0.5 * ((xv - c) / s) ** 2) + aa * xv + bb

    p = [A0, c0, s0, a, b]
    try:
        from scipy.optimize import curve_fit
        p, _ = curve_fit(g, xs, yn, p0=p, maxfev=8000)
    except Exception:
        pass
    A, c, s, aa, bb = [float(v) for v in p]
    A *= yscale
    aa *= yscale
    bb *= yscale
    s = abs(s)
    fwhm = 2.354820045 * s
    flux = A * s * np.sqrt(2.0 * np.pi)
    contc = aa * c + bb
    ew = (-flux / contc) if contc > 0 else float("nan")
    mx = np.linspace(xs[0], xs[-1], 300)
    return dict(ok=True, center=c, sigma=s, fwhm=fwhm, amplitude=A, flux=flux,
                ew=ew, cont=(aa, bb), model=(mx, g(mx, A, c, s, aa, bb)),
                msg=(f"center={c:.6g}  FWHM={fwhm:.5g}  peak={A:.5g}  "
                     f"flux={flux:.5g}  EW={ew:.5g}"))


def list_products(out_dir):
    """FITS files in the product folder, newest first (for the quick chooser)."""
    if not out_dir or not os.path.isdir(out_dir):
        return []
    files = glob.glob(os.path.join(out_dir, "*.fits")) + \
        glob.glob(os.path.join(out_dir, "*.fit")) + \
        glob.glob(os.path.join(out_dir, "*.fits.gz"))
    return sorted(set(files), key=os.path.getmtime, reverse=True)


# ---------------------------------------------------------------------------
# the Tk pane
# ---------------------------------------------------------------------------
class DisplayPane:
    """The Display tab. Viewing is read-only, so it is intentionally NOT
    behind the task gate — products can be inspected while a run works."""

    def __init__(self, parent, logln, get_default_dir):
        import tkinter as tk
        from tkinter import ttk, filedialog
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_tkagg import (FigureCanvasTkAgg,
                                                       NavigationToolbar2Tk)
        self.tk, self.ttk, self.filedialog = tk, ttk, filedialog
        self.logln = logln
        self.get_default_dir = get_default_dir
        self.dd = None
        self.cbar = None
        self._last_line = None          # (x, y, label) of the current 1-D plot
        self._fit_points = []
        self._marker = None
        self._prod_map = {}

        # ---- file bar ----------------------------------------------------
        bar = ttk.Frame(parent); bar.pack(fill="x", pady=(0, 4))
        ttk.Button(bar, text="Open file…", command=self._open_dialog).pack(side="left")
        ttk.Label(bar, text=" product:").pack(side="left")
        self.prod_cb = ttk.Combobox(bar, width=42, state="readonly",
                                    postcommand=self._refresh_products)
        self.prod_cb.pack(side="left", padx=4)
        self.prod_cb.bind("<<ComboboxSelected>>", self._open_product)
        self.path_lbl = ttk.Label(bar, text="no file loaded", foreground="gray25")
        self.path_lbl.pack(side="left", padx=8)

        # ---- options bar ---------------------------------------------------
        opt = ttk.Frame(parent); opt.pack(fill="x", pady=(0, 4))
        ttk.Label(opt, text="cmap:").pack(side="left")
        self.cmap_var = tk.StringVar(value=CMAPS[0])
        cb = ttk.Combobox(opt, width=8, state="readonly", values=list(CMAPS),
                          textvariable=self.cmap_var)
        cb.pack(side="left"); cb.bind("<<ComboboxSelected>>", lambda e: self._render_image())
        self.logimg = tk.BooleanVar(value=False)
        ttk.Checkbutton(opt, text="log image", variable=self.logimg,
                        command=self._render_image).pack(side="left", padx=6)
        self.xlog = tk.BooleanVar(value=False)
        self.ylog = tk.BooleanVar(value=False)
        ttk.Checkbutton(opt, text="log x", variable=self.xlog,
                        command=self._replot).pack(side="left")
        ttk.Checkbutton(opt, text="log y", variable=self.ylog,
                        command=self._replot).pack(side="left")
        self.grid_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(opt, text="grid", variable=self.grid_var,
                        command=self._grids).pack(side="left", padx=6)
        self.fit_btn = ttk.Button(opt, text="Fit line (pick 2 points)",
                                  command=self._toggle_fit)
        self.fit_btn.pack(side="left", padx=10)

        # ---- mode bars (2D / 3D), swapped per file kind --------------------
        self.mode2d = ttk.Frame(parent)
        self.rc_var = tk.StringVar(value="row")
        ttk.Label(self.mode2d, text="click plots a").pack(side="left")
        for v in ("row", "column"):
            ttk.Radiobutton(self.mode2d, text=v, value=v,
                            variable=self.rc_var).pack(side="left", padx=3)
        ttk.Label(self.mode2d, foreground="gray25",
                  text="   (click on the image to choose the coordinate)"
                  ).pack(side="left")

        self.mode3d = ttk.Frame(parent)
        ttk.Label(self.mode3d, text="frame:").pack(side="left")
        self.cmode = tk.StringVar(value="White light")
        mc = ttk.Combobox(self.mode3d, width=14, state="readonly",
                          values=["White light", "Brightest channel", "Channel"],
                          textvariable=self.cmode)
        mc.pack(side="left", padx=4)
        mc.bind("<<ComboboxSelected>>",
                lambda e: (self._stop_play(), self._render_image()))
        self.wslider = tk.Scale(self.mode3d, from_=0, to=0, orient="horizontal",
                                length=260, showvalue=True,
                                command=self._slider_moved)
        self.wslider.pack(side="left", padx=6)
        self.wl_lbl = ttk.Label(self.mode3d, text="")
        self.wl_lbl.pack(side="left")
        # channel playback: step one frame, play continuously (both
        # directions), stop -- in addition to the slider
        ttk.Button(self.mode3d, text="◀◀", width=3,
                   command=lambda: self._play(-1)).pack(side="left", padx=(10, 0))
        ttk.Button(self.mode3d, text="◀", width=3,
                   command=lambda: self._step_channel(-1)).pack(side="left")
        ttk.Button(self.mode3d, text="■", width=3,
                   command=self._stop_play).pack(side="left")
        ttk.Button(self.mode3d, text="▶", width=3,
                   command=lambda: self._step_channel(+1)).pack(side="left")
        ttk.Button(self.mode3d, text="▶▶", width=3,
                   command=lambda: self._play(+1)).pack(side="left")
        self._play_dir = 0            # -1 = backward, +1 = forward, 0 = stopped
        self._play_after = None       # pending after() id
        self.play_ms = 120            # playback speed (ms per channel)
        self._slider_guard = False    # True while code moves the slider itself
        # Tk runs a Scale's -command from the idle loop, i.e. AFTER set() has
        # returned, so the guard above is already cleared when the callback for
        # a programmatic set() arrives. Remember the value we set and ignore the
        # callback that reports exactly that value.
        self._slider_expect = None
        self._after = self.mode3d.after
        self._after_cancel = self.mode3d.after_cancel
        ttk.Label(self.mode3d, foreground="gray25",
                  text="   (click on the image for the spaxel's spectrum)"
                  ).pack(side="left")

        self.fit_lbl = ttk.Label(parent, text="", foreground="darkgreen",
                                 wraplength=760, justify="left")
        self.fit_lbl.pack(anchor="w")

        # ---- figure: image on top, 1-D plot below --------------------------
        self.fig = Figure(figsize=(7.8, 6.4), dpi=100)
        # a dedicated, FIXED colorbar axes: creating a colorbar with ax=...
        # steals width from the image axes every call and remove() does not
        # reliably give it back, so the image shrank a sliver per wavelength
        # step. A gridspec cell never moves.
        gs = self.fig.add_gridspec(2, 2, width_ratios=[1.0, 0.035],
                                   height_ratios=[2.1, 1.0],
                                   hspace=0.30, wspace=0.04)
        self.ax_im = self.fig.add_subplot(gs[0, 0])
        self.cax = self.fig.add_subplot(gs[0, 1])
        self.ax_pl = self.fig.add_subplot(gs[1, :])
        self.canvas = FigureCanvasTkAgg(self.fig, master=parent)
        self.toolbar = NavigationToolbar2Tk(self.canvas, parent, pack_toolbar=False)
        self.toolbar.update()
        self.toolbar.pack(fill="x")
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.canvas.mpl_connect("button_press_event", self._on_click)
        self._fit_mode = False
        self._pick_lines = []
        self.ax_im.set_visible(False)
        self.cax.set_visible(False)
        self.ax_pl.set_title("Open a FITS file to inspect it", fontsize=9)
        self.canvas.draw_idle()

    # ------------------------------------------------------------------ file
    def _refresh_products(self):
        files = list_products(self.get_default_dir() or ".")
        self._prod_map = {os.path.basename(p): p for p in files}
        self.prod_cb["values"] = list(self._prod_map)

    def _open_product(self, _evt=None):
        name = self.prod_cb.get()
        if name in self._prod_map:
            self.open_path(self._prod_map[name])

    def _open_dialog(self):
        p = self.filedialog.askopenfilename(
            title="Open a FITS file to display",
            initialdir=(self.get_default_dir() or "."),
            filetypes=[("FITS", "*.fits *.fit *.fits.gz"), ("All files", "*.*")])
        if p:
            self.open_path(p)

    def open_path(self, path):
        try:
            dd = load_display_data(path)
        except Exception as e:
            self.logln(f"! display: could not read {os.path.basename(str(path))}: "
                       f"{type(e).__name__}: {e}")
            return
        self._stop_play()                      # a new file ends any playback
        self.dd = dd
        self._fit_points = []
        self._marker = None
        self.fit_lbl.configure(text="")
        self.path_lbl.configure(text=f"{dd['name']}  ({dd['kind'].upper()}, "
                                     f"shape {dd['data'].shape})")
        self.mode2d.pack_forget(); self.mode3d.pack_forget()
        if dd["kind"] == "3d":
            self.mode3d.pack(fill="x", before=self.fit_lbl)
            self.wslider.configure(to=dd["data"].shape[0] - 1)
            self._set_slider(cube_brightest_channel(dd["data"]))
            self.cmode.set("White light")
        elif dd["kind"] == "2d":
            self.mode2d.pack(fill="x", before=self.fit_lbl)
        self.ax_pl.clear(); self._last_line = None
        if dd["kind"] == "1d":
            self.ax_im.set_visible(False)
            self.cax.set_visible(False)
            x = dd["wave"] if (dd["wave"] is not None and
                               dd["wave"].size == dd["data"].size) \
                else np.arange(dd["data"].size)
            self._plot_1d(x, dd["data"], dd["name"])
        else:
            self.ax_im.set_visible(True)
            self.cax.set_visible(True)
            self._render_image()           # requirement: show the 2-D view at once
            self.ax_pl.set_title("click on the image above", fontsize=9)
            self.canvas.draw_idle()
        self.logln(f"display: loaded {dd['name']} ({dd['kind']}, shape "
                   f"{dd['data'].shape})")
        self._reset_home()                     # Home now returns to THIS file's view

    # ----------------------------------------------------------------- image
    def _cube_summary(self, what):
        """White-light image / brightest channel, computed ONCE per loaded cube.

        Both sum the whole cube (~17 M values for a 6000-channel IFU cube);
        recomputing them on every redraw made each frame change slow."""
        dd = self.dd
        key = (id(dd["data"]), what)
        cache = getattr(self, "_summary_cache", None)
        if cache is None or cache.get("_owner") != id(dd["data"]):
            cache = {"_owner": id(dd["data"])}
            self._summary_cache = cache
        if key not in cache:
            cache[key] = (cube_white(dd["data"]) if what == "white"
                          else cube_brightest_channel(dd["data"]))
        return cache[key]

    def _current_frame(self):
        dd = self.dd
        if dd["kind"] == "2d":
            return dd["data"], dd["name"]
        mode = self.cmode.get()
        if mode == "White light":
            return self._cube_summary("white"), f"{dd['name']} — white light"
        if mode == "Brightest channel":
            k = self._cube_summary("bright")
            self._set_slider(k)
        else:
            k = int(self.wslider.get())
        lam = (f"{dd['wave'][k]:.2f} {dd['wunit']}" if dd["wave"] is not None
               else f"channel {k}")
        self.wl_lbl.configure(text=f"λ = {lam}")
        return dd["data"][k], f"{dd['name']} — {lam}"

    def _render_image(self, *_, fast=False):
        if not self.dd or self.dd["kind"] == "1d":
            return
        from matplotlib.colors import Normalize, LogNorm
        img, title = self._current_frame()
        vmin, vmax, use_log, msg = robust_norm(img, self.logimg.get())
        if msg:
            self.logln(f"display: {msg}")
        norm = LogNorm(vmin=vmin, vmax=vmax) if use_log else Normalize(vmin, vmax)
        # stepping through a cube changes only the pixel values: update the
        # existing image in place instead of clearing the axes and rebuilding the
        # image and colorbar, which made every slider tick a full redraw
        state = (id(self.dd["data"]), img.shape, self.cmap_var.get(), bool(use_log),
                 bool(self.grid_var.get()), self._marker)
        im0 = getattr(self, "_im_artist", None)
        if fast and im0 is not None and getattr(self, "_im_state", None) == state \
                and im0.axes is self.ax_im:
            im0.set_data(img)
            im0.set_norm(norm)
            if getattr(self, "cbar", None) is not None:
                try:
                    self.cbar.update_normal(im0)
                except Exception:
                    pass
            self.ax_im.set_title(title, fontsize=9)
            self.canvas.draw_idle()
            return
        self.ax_im.clear()
        wave_axis = (self.dd["kind"] == "2d" and self.dd["wave"] is not None
                     and np.asarray(self.dd["wave"]).ndim == 1
                     and np.asarray(self.dd["wave"]).size == img.shape[1])
        extent = None
        aspect = "auto"
        if wave_axis:
            wv = np.asarray(self.dd["wave"], float)
            extent = [float(wv[0]), float(wv[-1]), -0.5, img.shape[0] - 0.5]
        sx, sy = self.dd.get("sx"), self.dd.get("sy")
        if self.dd["kind"] == "3d" and sx is not None and sy is not None \
                and len(sx) == img.shape[1] and len(sy) == img.shape[0]:
            dx = float(sx[1] - sx[0]) if len(sx) > 1 else 1.0
            dy = float(sy[1] - sy[0]) if len(sy) > 1 else 1.0
            extent = [float(sx[0]) - dx / 2, float(sx[-1]) + dx / 2,
                      float(sy[0]) - dy / 2, float(sy[-1]) + dy / 2]
            aspect = "equal"                    # square spaxels on the sky
        im = self.ax_im.imshow(img, origin="lower", aspect=aspect,
                               cmap=self.cmap_var.get(), norm=norm,
                               interpolation="nearest", extent=extent)
        self._im_artist, self._im_state = im, state
        self.cax.clear()
        self.cbar = self.fig.colorbar(im, cax=self.cax)
        self.cbar.ax.tick_params(labelsize=7)
        lab = self.dd["labels"]
        self.ax_im.set_xlabel(lab["img_x"], fontsize=8)
        self.ax_im.set_ylabel(lab["img_y"], fontsize=8)
        self.ax_im.set_title(title, fontsize=9)
        self.ax_im.grid(self.grid_var.get(), alpha=0.25)
        if self._marker and self.dd["kind"] == "3d" and self.dd.get("sx") is not None:
            ixm, iym = self._marker
            self.ax_im.plot([float(self.dd["sx"][ixm])], [float(self.dd["sy"][iym])],
                            "r+", ms=12, mew=1.5)
        elif self._marker:
            xm = self._marker[0]
            if wave_axis:
                xm = float(np.asarray(self.dd["wave"], float)[int(self._marker[0])])
            self.ax_im.plot([xm], [self._marker[1]], "r+",
                            markersize=10, markeredgewidth=1.6)
        self.canvas.draw_idle()

    # ------------------------------------------------------------------ plot
    def _plot_1d(self, x, y, label):
        self._last_line = (np.asarray(x, float), np.asarray(y, float), label)
        self._pick_lines = []            # the axes clear below removes them
        self._fit_points = []
        lab = self.dd["labels"] if self.dd else dict(spec_x="X", spec_y="Y")
        self.ax_pl.clear()
        self.ax_pl.plot(x, y, lw=0.9, label=label)
        self.ax_pl.set_xlabel(lab["spec_x"], fontsize=8)
        self.ax_pl.set_ylabel(lab["spec_y"], fontsize=8)
        self.ax_pl.legend(fontsize=7, loc="upper right")
        self._apply_scales()
        self.ax_pl.grid(self.grid_var.get(), alpha=0.3)
        self._reset_home()                     # Home = this spectrum's full view
        self.canvas.draw_idle()

    def _apply_scales(self):
        for want, setter, name in ((self.xlog, self.ax_pl.set_xscale, "x"),
                                   (self.ylog, self.ax_pl.set_yscale, "y")):
            try:
                setter("log" if want.get() else "linear")
            except Exception:
                setter("linear")
                self.logln(f"display: log {name} not possible for these values; "
                           f"using linear")

    def _replot(self):
        if self._last_line is not None:
            self._plot_1d(*self._last_line)

    def _grids(self):
        self.ax_pl.grid(self.grid_var.get(), alpha=0.3)
        self.ax_im.grid(self.grid_var.get(), alpha=0.25)
        self.canvas.draw_idle()

    # ------------------------------------------------------------------- fit
    def _clear_picks(self):
        for ln in self._pick_lines:
            try:
                ln.remove()
            except Exception:
                pass
        self._pick_lines = []
        self._fit_points = []

    def _toggle_fit(self):
        if self._last_line is None:
            self.fit_lbl.configure(
                text="plot something first (click on the image), then Fit line",
                foreground="darkred")
            self.logln("display: plot a row/column/spectrum first, then fit")
            return
        self._fit_mode = not self._fit_mode
        self._clear_picks()
        if self._fit_mode:
            self.fit_btn.configure(text="…picking (click 2 points; press to cancel)")
            self.fit_lbl.configure(
                text="fit: click TWO points on the LOWER plot bracketing the line",
                foreground="gray25")
        else:
            self.fit_btn.configure(text="Fit line (pick 2 points)")
            self.fit_lbl.configure(text="")
        self.canvas.draw_idle()

    def _do_fit(self, x1, x2):
        x, y, label = self._last_line
        r = fit_gaussian_line(x, y, x1, x2)
        self._fit_mode = False
        self._clear_picks()
        self.fit_btn.configure(text="Fit line (pick 2 points)")
        if not r["ok"]:
            self.fit_lbl.configure(text=f"fit failed: {r['msg']}", foreground="darkred")
            self.logln(f"display: line fit failed on {label}: {r['msg']}")
            return
        mx, my = r["model"]
        self.ax_pl.plot(mx, my, "r--", lw=1.1, label="gaussian fit")
        self.ax_pl.legend(fontsize=7, loc="upper right")
        self.canvas.draw_idle()
        self.fit_lbl.configure(text=f"{label}:  {r['msg']}", foreground="darkgreen")
        self.logln(f"display: line fit on {label}: {r['msg']}")

    # ----------------------------------------------------------------- click
    def _on_click(self, ev):
        if self.dd is None or ev.xdata is None or ev.ydata is None:
            return
        if self._fit_mode:
            if ev.inaxes is self.ax_pl and self._last_line is not None:
                xw = float(ev.xdata)
                self._fit_points.append(xw)
                self._pick_lines.append(
                    self.ax_pl.axvline(xw, color="r", lw=0.8, ls=":"))
                if len(self._fit_points) >= 2:
                    self._do_fit(self._fit_points[0], self._fit_points[1])
                else:
                    self.fit_lbl.configure(
                        text=f"fit: first point at x = {xw:.6g} — click the "
                             f"second boundary", foreground="gray25")
                self.canvas.draw_idle()
            else:
                self.fit_lbl.configure(
                    text="fit: click on the LOWER plot (press the Fit button "
                         "to cancel)", foreground="darkred")
            return                       # in fit mode, image clicks do nothing
        if ev.inaxes is not self.ax_im or self.dd["kind"] == "1d":
            return
        img = self._current_frame()[0]
        ny, nx = img.shape
        wv = self.dd.get("wave")
        if (self.dd["kind"] == "2d" and wv is not None
                and np.asarray(wv).ndim == 1 and np.asarray(wv).size == nx):
            ix = int(np.argmin(np.abs(np.asarray(wv, float) - float(ev.xdata))))
        elif self.dd["kind"] == "3d" and self.dd.get("sx") is not None:
            ix = int(np.argmin(np.abs(np.asarray(self.dd["sx"]) - float(ev.xdata))))
        else:
            ix = int(np.clip(round(ev.xdata), 0, nx - 1))
        if self.dd["kind"] == "3d" and self.dd.get("sy") is not None:
            iy = int(np.argmin(np.abs(np.asarray(self.dd["sy"]) - float(ev.ydata))))
        else:
            iy = int(np.clip(round(ev.ydata), 0, ny - 1))
        self._marker = (ix, iy)
        if self.dd["kind"] == "2d":
            axis = self.rc_var.get()
            x, y, title = slice_image(self.dd["data"], axis,
                                      iy if axis == "row" else ix)
            if (axis == "row" and self.dd["wave"] is not None and
                    self.dd["wave"].size == y.size):
                x = self.dd["wave"]
            self._plot_1d(x, y, f"{title} @ ({ix},{iy})")
        else:
            spec = np.asarray(self.dd["data"][:, iy, ix], float)
            x = self.dd["wave"] if self.dd["wave"] is not None \
                else np.arange(spec.size)
            self._plot_1d(x, spec, f"spaxel ({ix},{iy})")
        self._render_image()

    def _reset_home(self):
        """Make the toolbar's Home button return to the CURRENT content's full
        view (not the stale limits captured when the pane was built, which made
        Home jump to an origin-anchored range like 0..500 nm)."""
        tb = getattr(self, "toolbar", None)
        if tb is not None:
            try:
                tb.update()                    # clears the nav stack; now = home
                tb.push_current()              # seed it: Home/Back need an entry
            except Exception:
                pass

    def _set_slider(self, k):
        """Move the wavelength slider from code without it counting as a user
        move (which would switch the frame mode to 'Channel')."""
        k = int(k)
        self._slider_expect = k
        self._slider_guard = True
        try:
            self.wslider.set(k)
        finally:
            self._slider_guard = False

    def _slider_moved(self, _val):
        if self._slider_guard:                 # our own set(), not the user's drag
            return
        if self._slider_expect is not None:
            expected, self._slider_expect = self._slider_expect, None
            try:
                if int(round(float(_val))) == expected:
                    return                     # deferred callback of our own set()
            except (TypeError, ValueError):
                pass
        if self.dd and self.dd["kind"] == "3d":
            if self.cmode.get() != "Channel":
                self.cmode.set("Channel")
                self._render_image()          # mode change: full redraw once
                return
            # a drag fires one event per channel; queueing a redraw for each let
            # them pile up faster than they could be drawn, so the window froze.
            # Coalesce: remember the latest request, draw it at most every ~30 ms.
            if getattr(self, "_render_pending", False):
                return
            self._render_pending = True
            def _go():
                self._render_pending = False
                try:
                    self._render_image(fast=True)
                except Exception as e:           # never leave the flag stuck
                    self.logln(f"display: {e}")
            self.wslider.after(30, _go)

    # ------------------------------------------------------- cube playback
    def _n_channels(self):
        return self.dd["data"].shape[0] if (self.dd and self.dd["kind"] == "3d") else 0

    def _goto_channel(self, k):
        """Show cube channel *k* (wrapping at the ends): sync the slider --
        guarded so the Scale's own command does not re-fire -- force the
        'Channel' frame mode, and render."""
        n = self._n_channels()
        if not n:
            return
        k = int(k) % n
        self._set_slider(k)
        if self.cmode.get() != "Channel":
            self.cmode.set("Channel")
            self._render_image()           # mode change: full redraw once
        else:
            self._render_image(fast=True)

    def _step_channel(self, delta):
        """One channel forward/backward (clamped at the cube ends). Stepping
        stops any running playback first."""
        self._stop_play()
        n = self._n_channels()
        if not n:
            return
        k = min(max(int(self.wslider.get()) + int(delta), 0), n - 1)
        self._goto_channel(k)

    def _play(self, direction):
        """Play continuously through the channels, forward (+1) or backward
        (-1), wrapping at the ends; ■ stops. Speed is ``self.play_ms`` per
        channel."""
        if not self._n_channels() or self._play_dir == direction:
            return
        self._stop_play()
        self._play_dir = int(direction)
        self._schedule_tick()

    def _schedule_tick(self):
        self._play_after = self._after(self.play_ms, self._play_tick)

    def _play_tick(self):
        if self._play_dir == 0 or not self._n_channels():
            return
        try:
            self._goto_channel(int(self.wslider.get()) + self._play_dir)
        except Exception as e:
            try:                               # local: module stays headless
                import tkinter as _tk
                is_tcl = isinstance(e, _tk.TclError)
            except Exception:                  # no tkinter at all -> match by name
                is_tcl = type(e).__name__ == "TclError"
            if is_tcl:                         # window closed mid-playback
                self._play_dir = 0
                return
            raise
        self._schedule_tick()

    def _stop_play(self):
        # getattr-defensive: harness-built panes (docs, tests) may not carry
        # the playback attributes, and open_path calls this unconditionally
        self._play_dir = 0
        pa = getattr(self, "_play_after", None)
        if pa is not None:
            try:
                getattr(self, "_after_cancel", lambda *_: None)(pa)
            except Exception:
                pass
            self._play_after = None
