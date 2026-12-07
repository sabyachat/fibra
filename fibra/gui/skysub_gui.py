"""
fibra.gui.skysub_gui
-----------------------
Localized atmospheric (sky) subtraction GUI -- a faithful port of the Tier-0
``LocalizedSkySubtractionPipeline`` in ``sky_sub.py``: a sequential, zone-by-zone
five-step workflow.

  Step 1  Non-telecentricity spatial zoning -- focal-plane footprint + the
          stacked non-telecentricity histogram, "Accept Spatial Zones".
  Step 2  (per zone) Continuum modelling -- "Polynomial Order" (1-30) and
          "Sigma Clip" (1-10) sliders, a Chebyshev/Legendre/Spline3 radio, and
          "Accept Continuum Fit".
  Step 3  (per zone) Spatial atmospheric-line modelling -- "Spatial Polynomial
          Order" (1-10) slider, a Sky-Fibers-Only / All-Fibers radio, and
          "Execute Line Subtraction".
  Step 4  (per zone) Master sky-continuum validation -- "Iterations" (1-10) and
          "Sigma Clip" (1-10) sliders, "Subtract Master Background".
  Step 5  Synthesis + export of the sky-subtracted RSS.

The numerics reuse the fibra core helpers (``_resolve_zones``, ``_continuum_fit``,
``_master_sky`` and the per-pixel Chebyshev spatial model) that are verified
bit-identical to the originals, so what the GUI builds equals the headless
``subtract_sky``. On export the tuned parameters are written back to the config.
"""

from __future__ import annotations

import os
import numpy as np
from numpy.polynomial import chebyshev

from ..containers import RSS
from ..config import ReductionConfig
from ..core import skysub as csky
from ..instrument import get_spectrograph, cluster_sky
from .base import InteractiveStage, name_window, make_status

_CTYPES = ("Chebyshev", "Legendre", "Spline3")


def _header_copy(hdr):
    """A real FITS header for the exported RSS. A plain ``dict`` copy lost the
    header type, so the provenance stamp (``add_history``) raised and the
    sky-subtracted frame was never written at the end of Step 5."""
    from astropy.io import fits
    if isinstance(hdr, fits.Header):
        return hdr.copy()
    out = fits.Header()
    for k, v in dict(hdr or {}).items():
        try:
            out[k] = v
        except Exception:
            pass
    return out


class SkysubTuner(InteractiveStage):
    section = "skysub"

    def __init__(self, config: ReductionConfig, rss: RSS, fibermap=None, out_path: str = None,
                 flat=None):
        super().__init__(config)
        self.rss = rss
        self.flat_rows = flat          # per-row extracted-flat level, for zoning='throughput'
        # Fiber-map precedence: an explicitly supplied map (e.g. the configured
        # paths.fibermap CSV) wins over the copy embedded in the RSS product --
        # the embedded FIBERMAP extension is a snapshot from extraction time and
        # goes stale when the CSV is updated.  Fall back to the embedded copy if
        # nothing is supplied or the supplied map doesn't match this RSS.
        embedded = getattr(rss, "fibermap", None)
        self.fm = fibermap if fibermap is not None else embedded
        try:
            n_rss = int(np.asarray(rss.flux).shape[0])
            if (fibermap is not None and embedded is not None
                    and len(np.atleast_1d(fibermap.trace)) != n_rss
                    and len(np.atleast_1d(embedded.trace)) == n_rss):
                print(f"[skysub] configured fiber map has "
                      f"{len(np.atleast_1d(fibermap.trace))} fibers but this RSS has "
                      f"{n_rss}; using the fiber map embedded in the RSS product")
                self.fm = embedded
        except Exception:
            pass
        self.spec = get_spectrograph(config.instrument)
        self.out_path = out_path
        p = config.skysub
        if self.fm is None:
            raise ValueError(
                "skysub needs a fiber map: this RSS product carries no FIBERMAP "
                "extension and paths.fibermap is not set (or unreadable) — set "
                "paths.fibermap on the General tab, or re-extract so the product "
                "embeds its map")
        self.wl_mask = []            # [[lo, hi], ...] Angstrom, like Identify's masks
        try:
            self.wl_mask = csky.parse_wave_mask(getattr(p, "mask", ""))
        except ValueError as e:
            print(f"[skysub] ignoring unparsable skysub.mask: {e}")
        self._wlspans = []           # (fig, [artists]) pairs
        self._wlarm = 0; self._wlfirst = None

        self.spectra = np.asarray(rss.flux, float)
        self.nfib, self.num_pixels = self.spectra.shape
        wl = getattr(rss, "wavelength", None)
        self.wavelengths = np.asarray(wl, float) if wl is not None else np.arange(self.num_pixels, dtype=float)
        self.num_zones = int(p.num_zones)
        self.min_sky = int(p.min_sky_per_zone)
        self.split_nt = bool(getattr(p, "split_nt_sign", False))

        is_sky = self.fm.sky_mask()                    # prefer is_sky, then a 'Type' column
        if not is_sky.any():                           # last resort: instrument sky trace ids
            sky_ids = set(getattr(self.spec, "sky_fibers", ()) or ())
            if sky_ids:
                is_sky = np.array([t in sky_ids for t in self.fm.trace], bool)
        self._is_sky_data = np.asarray(is_sky, bool)       # raw sky flags from the fiber map
        # 'sky fibers?' radio state: use them only if config allows AND the map has some.
        self.use_sky_fibers = bool(p.use_sky_fibers) and bool(self._is_sky_data.any())
        self.is_sky = self._is_sky_data if self.use_sky_fibers else np.zeros_like(self._is_sky_data)
        self.has_sky = bool(self.is_sky.any())
        self.fiber_id = np.asarray(self.fm.trace, int) - 1

        # Friends-of-friends linking length = fof_factor x the median nearest-sky
        # spacing (adapts per instrument; no hand-tuning). Populated by _sky_windows.
        self._fof_factor = 5.0
        self._n_sky = int(self.is_sky.sum())
        self._n_groups = 0
        self._n_offset = 0
        # number of sky groups: 0 => auto (friends-of-friends); >0 => force that many.
        self.n_sky_groups = int(p.n_sky_groups)
        # NT-per-arcsec radial calibration for the zone coordinate; config 0 => use
        # the instrument's built-in nt_scale.  Set in the main Parameters tab.
        self.nt_per_arcsec = float(p.nt_per_arcsec) or float(getattr(self.spec, "nt_scale", 76.0))

        # How zones are made (auto | none | database) and, for auto, what is
        # binned into zones (zone_by: nt = non-telecentricity / input angle,
        # radius, throughput, flux, slit, column). Legacy zoning values are
        # mapped by csky.normalize_zoning.
        self._zoning_modes = csky.ZONINGS
        self._zone_by_modes = csky.ZONE_BY
        self.zone_column = str(getattr(p, "zone_column", "") or "")
        self.zone_center = str(getattr(p, "zone_center", "") or "")
        self.zone_edges = list(getattr(p, "zone_edges", []) or [])
        self.zone_flux_window = str(getattr(p, "zone_flux_window", "") or "")
        self.zone_sky_assign = str(getattr(p, "zone_sky_assign", "auto") or "auto")
        try:
            self.active_zoning, self.zone_by = csky.normalize_zoning(
                p.zoning, getattr(p, "zone_by", "nt"))
        except ValueError as exc:
            print(f"[skysub] {exc}; starting from zoning auto by nt")
            self.active_zoning, self.zone_by = "auto", "nt"

        # chosen parameters (start from config defaults; updated as steps are accepted)
        self.cont_order = int(p.continuum_order); self.cont_type = p.continuum_type
        self.cont_sigma = float(p.continuum_sigma)
        self.sky_order = int(p.skyline_order); self.sky_use_all = bool(p.skyline_use_all)
        self.master_iter = int(p.master_iterations); self.master_sigma = float(p.master_sigma)
        # how fibers are averaged into the sky, which fibers, and the line model;
        # each can differ per zone (seeded from the saved per-zone lists)
        self.sky_combine = str(getattr(p, "sky_combine", "sigma_clip"))
        self.master_source = str(getattr(p, "master_source", "zone_sky"))
        self.skyline_model = str(getattr(p, "skyline_model", "fit"))
        self.sky_combine_by_zone = {}
        self.master_source_by_zone = {}
        self.skyline_model_by_zone = {}
        self._cfg_comb_by_zone = list(getattr(p, "sky_combine_by_zone", []) or [])
        self._cfg_src_by_zone = list(getattr(p, "master_source_by_zone", []) or [])
        self._cfg_lmod_by_zone = list(getattr(p, "skyline_model_by_zone", []) or [])
        # per-zone order overrides chosen this session (zone -> order), seeded from
        # any saved per-zone lists in the config so re-opening shows them.
        self.cont_order_by_zone = {}
        self.sky_order_by_zone = {}
        self.sky_use_all_by_zone = {}
        self._cfg_cont_by_zone = list(getattr(p, "continuum_order_by_zone", []) or [])
        self._cfg_sky_by_zone = list(getattr(p, "skyline_order_by_zone", []) or [])
        self._cfg_use_by_zone = list(getattr(p, "skyline_use_all_by_zone", []) or [])

        self.continuum_fits = np.zeros_like(self.spectra)
        self.continuum_subtracted = np.zeros_like(self.spectra)
        self.line_subtracted = np.zeros_like(self.spectra)
        self.master_sky_continuum = {}
        self.zone = None
        self._aborted = False           # Close/X pressed -> stop the step flow
        self._step_accepted = False     # set by Accept handlers so close != abort

    # -- driver ----------------------------------------------------------
    def run(self):
        try:
            zone, nz = self._resolve(self.active_zoning, self.num_zones, self.min_sky)
        except ValueError as exc:
            print(f"[skysub] zoning={self.active_zoning!r} unavailable ({exc}); "
                  f"starting from a single global zone")
            self.active_zoning = "none"
            zone, nz = self._resolve("none", 1, self.min_sky)
        self.zone, self.num_zones = zone, nz
        self.master_sky_continuum = {z: np.zeros(self.num_pixels) for z in range(self.num_zones)}
        self._step1_spatial_clustering()
        if self._aborted:
            return self._abort_finish()
        for z in range(self.num_zones):
            self._step2_continuum_gui(z)
            if self._aborted:
                return self._abort_finish()
            self._step3_skylines_gui(z)
            if self._aborted:
                return self._abort_finish()
            self._step4_skycontinuum_gui(z)
            if self._aborted:
                return self._abort_finish()
        self._step5_synthesis_and_export()

    def _abort_finish(self):
        """User closed a step early: still write the chosen parameters to config."""
        self.commit(save=True)

    def _wire_step_close(self, fig, rect=(0.88, 0.02, 0.10, 0.05)):
        """Add a Close button to a step window. Closing (or the window X) without
        first clicking that step's Accept aborts the remaining steps; either way
        the current parameters are committed to the config on close."""
        import matplotlib.pyplot as plt
        from .base import PressButton as Button   # acts on mouse-down
        btn = Button(fig.add_axes(list(rect)), "Close", color="mistyrose")

        def _do_close(_event=None):
            self._aborted = True
            plt.close(fig)

        def _on_evt(_e):
            if not self._step_accepted:
                self._aborted = True
        btn.on_clicked(_do_close)
        fig.canvas.mpl_connect("close_event", _on_evt)
        self._close_btn = btn
        return btn

    def _zone_rows(self, z):
        zmask = self.zone == z
        zrows = self.fiber_id[zmask]
        zrows = zrows[(zrows >= 0) & (zrows < self.nfib)]
        sky_rows = self.fiber_id[zmask & self.is_sky]
        sky_rows = sky_rows[(sky_rows >= 0) & (sky_rows < self.nfib)]
        return zrows, sky_rows

    def _resolve(self, zoning, num_zones, min_sky):
        return csky._resolve_zones(self.rss, self.fm, self.is_sky, self.spec,
                                   zoning, int(num_zones), int(min_sky),
                                   nt_per_arcsec=self.nt_per_arcsec,
                                   n_sky_groups=self.n_sky_groups,
                                   split_sign=self.split_nt,
                                   zone_by=self.zone_by,
                                   zone_column=self.zone_column,
                                   zone_center=self.zone_center,
                                   zone_edges=self.zone_edges or None,
                                   zone_flux_window=self.zone_flux_window,
                                   zone_sky_assign=self.zone_sky_assign,
                                   flat=self.flat_rows)

    def _zone_coord(self):
        """The quantity the current zoning bins on, and its axis label, for the
        Step-1 histogram (non-telecentricity for auto / none / database)."""
        mode = self.zone_by if self.active_zoning == "auto" else "nt"
        try:
            c, lab = csky.zone_coordinate(mode, self.rss, self.fm, self.is_sky, self.spec,
                                          nt_per_arcsec=self.nt_per_arcsec,
                                          n_sky_groups=self.n_sky_groups,
                                          zone_column=self.zone_column,
                                          zone_center=self.zone_center,
                                          flux_window=self.zone_flux_window,
                                          flat=self.flat_rows)
        except ValueError:
            c, lab = None, ""
        if c is None:
            c = np.hypot(np.asarray(self.fm.sky_x, float), np.asarray(self.fm.sky_y, float))
            lab = "radius (arcsec)"
        return np.asarray(c, float), lab

    def _seed_choice(self, z, session, cfg_list, scalar):
        if z in session:
            return str(session[z])
        if z < len(cfg_list) and cfg_list[z] not in (None, ""):
            return str(cfg_list[z])
        return str(scalar)

    def _seed_comb(self, z):
        return self._seed_choice(z, self.sky_combine_by_zone, self._cfg_comb_by_zone,
                                 self.sky_combine)

    def _seed_src(self, z):
        return self._seed_choice(z, self.master_source_by_zone, self._cfg_src_by_zone,
                                 self.master_source)

    def _seed_lmod(self, z):
        return self._seed_choice(z, self.skyline_model_by_zone, self._cfg_lmod_by_zone,
                                 self.skyline_model)

    def _sky_kw(self):
        p = self.config.skysub
        return dict(iterations=int(self.master_iter), sigma=float(self.master_sigma),
                    center=p.sky_clip_center, scale=p.sky_clip_scale,
                    clip_combine=p.sky_clip_combine, nlow=int(p.sky_nlow),
                    nhigh=int(p.sky_nhigh))

    def _var(self, rows, cols=None):
        """Variances of ``rows`` (and ``cols``) when ivar weighting is on."""
        if not bool(getattr(self.config.skysub, "ivar_weight", True)) or self.rss.var is None:
            return None
        v = np.asarray(self.rss.var, float)[rows]
        return v if cols is None else v[:, cols]

    def _seed_cont_order(self, z):
        """Continuum order to pre-fill zone ``z``: this session's choice, else the
        saved per-zone config value, else the scalar default."""
        if z in self.cont_order_by_zone:
            return int(self.cont_order_by_zone[z])
        if z < len(self._cfg_cont_by_zone) and self._cfg_cont_by_zone[z]:
            return int(self._cfg_cont_by_zone[z])
        return int(self.cont_order)

    def _seed_sky_order(self, z):
        if z in self.sky_order_by_zone:
            return int(self.sky_order_by_zone[z])
        if z < len(self._cfg_sky_by_zone) and self._cfg_sky_by_zone[z]:
            return int(self._cfg_sky_by_zone[z])
        return int(self.sky_order)

    def _seed_sky_use(self, z):
        if z in self.sky_use_all_by_zone:
            return bool(self.sky_use_all_by_zone[z])
        if z < len(self._cfg_use_by_zone) and self._cfg_use_by_zone[z] is not None:
            return bool(self._cfg_use_by_zone[z])
        return bool(self.sky_use_all)

    # -- STEP 1: spatial zoning -----------------------------------------
    def _sky_clusters(self):
        """Group the sky fibers by focal-plane position.

        Returns ``(clusters, n_groups)``: a list of fiber-map index arrays (one per
        group, ordered left-to-right by mean sky_x) and their count.  Uses
        ``cluster_sky``: friends-of-friends when ``self.n_sky_groups <= 0`` (auto),
        otherwise exactly ``self.n_sky_groups`` groups."""
        idx = np.where(self.is_sky)[0]
        if idx.size == 0:
            return [], 0
        sx = np.asarray(self.fm.sky_x, float)
        sy = np.asarray(self.fm.sky_y, float)
        if idx.size == 1:
            return [idx], 1
        pts = np.column_stack((sx[idx], sy[idx]))
        labels = cluster_sky(pts, self.n_sky_groups, self._fof_factor)
        groups = [idx[labels == lab] for lab in np.unique(labels)]
        groups.sort(key=lambda c: float(sx[c].mean()))
        return groups, len(groups)

    def _sky_windows(self, pad=8.0):
        """Panels for Step 1: one **object** panel plus one panel per **sky group**.

        Returns a list of ``(x_lo, x_hi, y_lo, y_hi, label, mask)`` where ``mask`` is
        a boolean fiber-map-length array selecting exactly the fibers that panel is
        about, so panels never mix objects and sky:

        * the first panel frames the real object fibers (non-sky, and skipping any
          parked fibers with trace 0 that carry no spectrum) and shows **only** those;
        * then one panel per sky group (``_sky_clusters`` -> friends-of-friends when
          ``n_sky_groups=0``, else exactly ``n_sky_groups`` groups), each framed on
          its own sky fibers and showing **only** those sky fibers.

        So ``# sky groups = k`` gives ``1 + k`` panels.  With no sky fibers only the
        object panel is shown."""
        sx = np.asarray(self.fm.sky_x, float)
        sy = np.asarray(self.fm.sky_y, float)
        trace = np.asarray(getattr(self.fm, "trace", np.arange(1, sx.size + 1)), int)
        obj = (~np.asarray(self.is_sky, bool)) & (trace != 0)   # real object fibers only
        if obj.any():                                      # snug frame on the object bundle
            oxl, oxh = np.percentile(sx[obj], 1), np.percentile(sx[obj], 99)
            oyl, oyh = np.percentile(sy[obj], 1), np.percentile(sy[obj], 99)
            mx = max(1.5, 0.06 * (oxh - oxl)); my = max(1.5, 0.06 * (oyh - oyl))
        else:
            oxl, oxh = float(sx.min()), float(sx.max())
            oyl, oyh = float(sy.min()), float(sy.max()); mx = my = pad
        wins = [(oxl - mx, oxh + mx, oyl - my, oyh + my, "object fibers", obj)]

        clusters, ngroups = self._sky_clusters()
        self._n_sky = int(np.asarray(self.is_sky, bool).sum())
        self._n_groups = int(ngroups)
        self._n_offset = int(ngroups)

        multi = ngroups > 1
        for k, c in enumerate(clusters):                   # one panel per sky group
            mask = np.zeros(sx.size, bool); mask[c] = True
            cx, cy = sx[c], sy[c]
            xlo, xhi = float(cx.min()) - pad, float(cx.max()) + pad
            ylo, yhi = float(cy.min()) - pad, float(cy.max()) + pad
            if xhi - xlo < 2 * pad:                        # keep a single-fiber group readable
                cxm = 0.5 * (xlo + xhi); xlo, xhi = cxm - pad, cxm + pad
            if yhi - ylo < 2 * pad:
                cym = 0.5 * (ylo + yhi); ylo, yhi = cym - pad, cym + pad
            wins.append((xlo, xhi, ylo, yhi,
                         f"sky group {k + 1}" if multi else "sky group", mask))
        return wins

        multi = ngroups > 1
        for k, c in enumerate(clusters):                   # one panel per sky group
            mask = np.zeros(sx.size, bool); mask[c] = True
            cx, cy = sx[c], sy[c]
            xlo, xhi = float(cx.min()) - pad, float(cx.max()) + pad
            ylo, yhi = float(cy.min()) - pad, float(cy.max()) + pad
            if xhi - xlo < 2 * pad:                        # keep a single-fiber group readable
                cxm = 0.5 * (xlo + xhi); xlo, xhi = cxm - pad, cxm + pad
            if yhi - ylo < 2 * pad:
                cym = 0.5 * (ylo + yhi); ylo, yhi = cym - pad, cym + pad
            wins.append((xlo, xhi, ylo, yhi,
                         f"sky group {k + 1}" if multi else "sky group", mask))
        return wins

    def _build_scatter_panels(self):
        """(Re)compute the sky windows and (re)create the scatter subplots to match.

        Called on first build and on every Re-zone, because the number of windows
        depends on the current sky state (sky on/off, number of sky groups)."""
        self._s1_windows = self._sky_windows()
        nwin = len(self._s1_windows)
        for ax in getattr(self, "_scatter_axes", []) or []:
            try:
                ax.remove()
            except Exception:
                pass
        gl = self._s1_gs[0].subgridspec(1, nwin, wspace=0.12)
        self._scatter_axes = [self.fig1.add_subplot(gl[i]) for i in range(nwin)]
        self._s1_axes = (self._scatter_axes, self._ax_hist)

    def _step1_spatial_clustering(self):
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Slider, RadioButtons
        from .base import PressButton as Button   # acts on mouse-down

        sx = np.asarray(self.fm.sky_x, float); sy = np.asarray(self.fm.sky_y, float)
        nt, lab = self._zone_coord()
        self._s1 = {"sx": sx, "sy": sy, "nt": nt, "label": lab}
        self.fig1 = plt.figure(figsize=(16, 6))
        name_window(self.fig1, "skysub", "Step 1: Spatial Zoning")
        self.fig1.subplots_adjust(left=0.04, right=0.98, top=0.86, bottom=0.26)  # titles clear of the status strip
        self._s1_gs = self.fig1.add_gridspec(1, 2, width_ratios=[3, 1], wspace=0.15)
        self._ax_hist = self.fig1.add_subplot(self._s1_gs[1])
        self._scatter_axes = []
        self._build_scatter_panels()                 # windows + scatter panels
        self._draw_step1_zones()
        self.fig1.suptitle("Step 1: Spatial Zoning", fontweight="bold", y=0.98)
        self.say1 = make_status(self.fig1, (0.03, 0.895, 0.94, 0.052), lines=2)
        self._step_accepted = False

        # -- controls -------------------------------------------------------
        # 'sky fibers?' radio: are the fiber map's sky fibers used at all
        n_sky_data = int(self._is_sky_data.sum())
        ax_sky = plt.axes([0.005, 0.175, 0.075, 0.062], facecolor="whitesmoke")
        self.radio_sky = RadioButtons(ax_sky, ("Yes", "No"),
                                      active=(0 if self.use_sky_fibers else 1))
        ax_sky.set_title(f"sky fibers? ({n_sky_data})", fontsize=8)
        self.radio_sky.on_clicked(self._on_sky_toggle)

        # zoning strategy
        _Z = self._zoning_modes
        ax_zoning = plt.axes([0.005, 0.008, 0.075, 0.10], facecolor="whitesmoke")
        self.radio_zoning = RadioButtons(ax_zoning, _Z, active=_Z.index(self.active_zoning))
        ax_zoning.set_title("zoning", fontsize=8)
        self.radio_zoning.on_clicked(lambda lbl: setattr(self, "active_zoning", lbl))
        # what 'auto' bins into zones
        _B = self._zone_by_modes
        _Blab = [("nt (input angle)" if b == "nt" else b) for b in _B]
        ax_by = plt.axes([0.085, 0.008, 0.085, 0.23], facecolor="whitesmoke")
        self.radio_by = RadioButtons(ax_by, _Blab, active=_B.index(self.zone_by))
        ax_by.set_title("zone by (auto)", fontsize=8)
        self.radio_by.on_clicked(lambda lbl: setattr(self, "zone_by", lbl.split()[0]))
        for _r in (self.radio_zoning, self.radio_by):
            for _lbl in _r.labels:
                _lbl.set_fontsize(8)

        # parameters of the coordinate zonings (Enter or Re-zone applies them)
        from matplotlib.widgets import TextBox
        self.t_zcol = TextBox(plt.axes([0.235, 0.190, 0.085, 0.035]), "column ",
                              initial=self.zone_column)
        self.t_zcen = TextBox(plt.axes([0.235, 0.145, 0.085, 0.035]), "centre x,y ",
                              initial=self.zone_center)
        self.t_zedge = TextBox(plt.axes([0.235, 0.100, 0.085, 0.035]), "edges ",
                               initial=", ".join(f"{v:g}" for v in self.zone_edges))
        self.t_zwin = TextBox(plt.axes([0.235, 0.055, 0.085, 0.035]), "flux window A ",
                              initial=self.zone_flux_window)
        self.t_zsky = TextBox(plt.axes([0.235, 0.010, 0.085, 0.035]), "sky fibers ",
                              initial=self.zone_sky_assign)
        for _t in (self.t_zcol, self.t_zcen, self.t_zedge, self.t_zwin, self.t_zsky):
            _t.label.set_fontsize(8)
            _t.on_submit(lambda _v: self._rezone(None))

        # sliders: zone count, min sky/zone, number of sky groups (0 = auto)
        grp_max = max(1, min(n_sky_data, 8))
        self.slider_nz = Slider(plt.axes([0.44, 0.135, 0.13, 0.025], facecolor="whitesmoke"),
                                "num zones", 1, 8, valinit=self.num_zones, valstep=1)
        self.slider_ms = Slider(plt.axes([0.44, 0.085, 0.13, 0.025], facecolor="whitesmoke"),
                                "min sky/zone", 1, 20, valinit=self.min_sky, valstep=1)
        self.slider_groups = Slider(plt.axes([0.44, 0.035, 0.13, 0.025], facecolor="whitesmoke"),
                                    "# sky groups (0=auto)", 0, grp_max,
                                    valinit=min(self.n_sky_groups, grp_max), valstep=1)

        from matplotlib.widgets import CheckButtons
        ax_split = plt.axes([0.585, 0.125, 0.115, 0.045], frameon=False)
        self.chk_split = CheckButtons(ax_split, ["split +/- NT"], [self.split_nt])
        for _lbl in self.chk_split.labels:
            _lbl.set_fontsize(8)
        self.btn_rezone = Button(plt.axes([0.585, 0.065, 0.115, 0.05]), "Re-zone",
                                 color="lightsteelblue", hovercolor="cornflowerblue")
        self.btn_accept1 = Button(plt.axes([0.715, 0.065, 0.175, 0.05]), "Accept Spatial Zones")
        self.btn_rezone.on_clicked(self._rezone)

        def _acc1(_e):
            self._step_accepted = True
            self._safe_commit()      # persist zoning / num_zones / min_sky / sky settings
            plt.close(self.fig1)
        self.btn_accept1.on_clicked(_acc1)
        self._wire_step_close(self.fig1, rect=(0.905, 0.065, 0.075, 0.05))
        plt.show()

    def _on_sky_toggle(self, label):
        """'sky fibers?' radio: flip the effective sky flags and re-zone."""
        self.use_sky_fibers = (label == "Yes") and bool(self._is_sky_data.any())
        self.is_sky = self._is_sky_data if self.use_sky_fibers else np.zeros_like(self._is_sky_data)
        self.has_sky = bool(self.is_sky.any())
        self._n_sky = int(self.is_sky.sum())
        self._rezone(None)

    def _draw_step1_zones(self):
        import matplotlib.pyplot as plt
        axes, ax_hist = self._s1_axes
        sx, sy, nt = self._s1["sx"], self._s1["sy"], self._s1["nt"]
        zone = np.asarray(self.zone)
        cmap = plt.get_cmap("tab10")
        vmax = max(1, self.num_zones - 1)
        for i, ax in enumerate(axes):
            ax.clear()
            xlo, xhi, ylo, yhi, kind, mask = self._s1_windows[i]
            mask = np.asarray(mask, bool)
            if mask.any():                               # only this panel's own fibers
                ax.scatter(sx[mask], sy[mask], c=zone[mask], cmap=cmap, vmin=0, vmax=vmax,
                           s=90, marker="o", edgecolors="none", alpha=0.85)
            ax.set_xlim(xlo, xhi); ax.set_ylim(ylo, yhi)  # each panel frames its own region
            ax.set_aspect("equal", adjustable="box")      # true field shape: x and y in the same arcsec
            n_here = int(mask.sum())
            ax.set_title(f"{kind} ({n_here})", fontsize=9)
            ax.tick_params(labelsize=8)
        axes[0].set_ylabel("Sky Y Coordinate (arcsec)", fontsize=12)
        axes[len(axes) // 2].set_xlabel("Sky X Coordinate (arcsec)", fontsize=12)
        norm = plt.Normalize(vmin=0, vmax=vmax)
        ax_hist.clear()
        hist_data = [nt[zone == z] for z in range(self.num_zones)]
        colors = [cmap(norm(z)) for z in range(self.num_zones)]
        labels = [f"Zone {z}" for z in range(self.num_zones)]
        ax_hist.hist(hist_data, bins=30, stacked=True, color=colors, label=labels, edgecolor="black")
        ax_hist.set_xlabel(self._s1.get("label") or "zoning quantity", fontsize=11)
        ax_hist.set_ylabel("Number of Optical Fibers", fontsize=13)
        ax_hist.legend(fontsize=9)

    def _rezone(self, _e):
        # (result reported in the Step-1 status strip after recompute)
        self.active_zoning = self.radio_zoning.value_selected
        if getattr(self, "radio_by", None) is not None:
            self.zone_by = self.radio_by.value_selected.split()[0]
        self.min_sky = int(self.slider_ms.val)
        self.n_sky_groups = int(self.slider_groups.val)      # 0 => auto (FoF)
        req = int(self.slider_nz.val)
        try:
            if getattr(self, "chk_split", None) is not None:
                self.split_nt = bool(self.chk_split.get_status()[0])
            if getattr(self, "t_zcol", None) is not None:
                self.zone_column = self.t_zcol.text.strip()
                self.zone_center = self.t_zcen.text.strip()
                self.zone_flux_window = self.t_zwin.text.strip()
                self.zone_sky_assign = (self.t_zsky.text.strip().lower() or "auto")
                txt = self.t_zedge.text.replace(";", ",").replace("[", "").replace("]", "")
                try:
                    self.zone_edges = sorted(float(v) for v in txt.split(",") if v.strip())
                except ValueError:
                    raise ValueError(f"edges must be numbers separated by commas, not {txt!r}")
            zone, nz = self._resolve(self.active_zoning, req, self.min_sky)
        except Exception as exc:                     # e.g. fibermap without zone_coord
            self.say1(f"zoning='{self.active_zoning}' unavailable — {exc}; "
                      f"the previous zones are kept", error=True)
            return
        self.zone, self.num_zones = zone, int(nz)
        # the resolver may collapse zones (e.g. zoning='none' -> 1); rebuild per-zone state
        self.master_sky_continuum = {z: np.zeros(self.num_pixels) for z in range(self.num_zones)}
        # recompute the zoning quantity so the histogram reflects the current grouping
        self._s1["nt"], self._s1["label"] = self._zone_coord()
        self._build_scatter_panels()                 # sky on/off or #groups changed the windows
        self.fig1.suptitle("Step 1: Spatial Zoning", fontweight="bold")
        self._draw_step1_zones()
        sky = np.asarray(self.is_sky, bool)
        counts = ", ".join(f"{int(((self.zone == z) & ~sky).sum())}/{int(((self.zone == z) & sky).sum())}"
                           for z in range(self.num_zones))
        how = (f"auto by {self.zone_by}" if self.active_zoning == "auto" else self.active_zoning)
        self.say1(f"re-zoned ({how}): {self.num_zones} zone(s), "
                  f"object/sky fibers per zone {counts}; min sky/zone {self.min_sky}, "
                  f"sky groups {self.n_sky_groups or 'auto'}")
        self.fig1.canvas.draw_idle()

    # -- STEP 2: continuum modelling ------------------------------------
    def _step2_continuum_gui(self, current_zone):
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Slider, RadioButtons
        from .base import PressButton as Button   # acts on mouse-down

        self.current_zone = current_zone
        zrows, _ = self._zone_rows(current_zone)
        if zrows.size == 0:
            return
        self.demo_row = int(zrows[0])
        self.demo_spectrum = self.spectra[self.demo_row]

        self.fig2, self.ax2 = plt.subplots(figsize=(10, 6))
        self.say2 = make_status(self.fig2, (0.015, 0.002, 0.845, 0.045), lines=2, fontsize=8.2)
        name_window(self.fig2, "skysub", "Step 2: Continuum Modeling")
        plt.subplots_adjust(left=0.25, bottom=0.4)
        (self.plot_data,) = self.ax2.plot(self.wavelengths, self.demo_spectrum, label="Original Spectrum")
        (self.plot_fit,) = self.ax2.plot(self.wavelengths, np.zeros_like(self.demo_spectrum),
                                         "r-", label="Iterative Polynomial Fit")
        self.ax2.legend()
        self.ax2.set_title(f"Step 2: Continuum Modeling (Optical Zone {current_zone})")
        axc = "lightgoldenrodyellow"
        self.slider_order = Slider(plt.axes([0.25, 0.25, 0.65, 0.03], facecolor=axc),
                                   "Polynomial Order", 1, 30,
                                   valinit=self._seed_cont_order(current_zone), valstep=1)
        self.slider_sigma = Slider(plt.axes([0.25, 0.18, 0.65, 0.03], facecolor=axc),
                                   "Sigma Clip", 1.0, 10.0, valinit=self.cont_sigma, valstep=0.1)
        self.radio_poly = RadioButtons(plt.axes([0.025, 0.5, 0.15, 0.15], facecolor=axc),
                                       _CTYPES, active=_CTYPES.index(self.cont_type))
        self.slider_order.on_changed(self._update_continuum_fit)
        self.slider_sigma.on_changed(self._update_continuum_fit)
        self.radio_poly.on_clicked(self._update_continuum_fit)
        self.btn_accept2 = Button(plt.axes([0.4, 0.05, 0.2, 0.075]), "Accept Continuum Fit")
        self.btn_wlmask = Button(plt.axes([0.025, 0.40, 0.15, 0.055]), "Mask range")
        self.btn_wlclear = Button(plt.axes([0.025, 0.33, 0.15, 0.055]), "Clear masks")
        from matplotlib.widgets import TextBox
        self.t_wlmask = TextBox(plt.axes([0.075, 0.10, 0.10, 0.045]), "mask A ",   # below the sliders (was on top of the order-slider label)
                                initial="")
        self.btn_wlmask.on_clicked(self._mask_arm)
        self.btn_wlclear.on_clicked(self._mask_clear)
        self.t_wlmask.on_submit(self._mask_from_text)
        self.fig2.canvas.mpl_connect("button_press_event", self._mask_click)
        self.btn_accept2.on_clicked(self._accept_step2)
        self._draw_wl_spans()
        self._step_accepted = False
        self._wire_step_close(self.fig2)
        self._update_continuum_fit(None)
        plt.show()

    # -- wavelength masking (like Identify's pixel masks) ----------------
    def _keep(self):
        k = np.ones(self.num_pixels, bool)
        for lo, hi in self.wl_mask:
            k[(self.wavelengths >= lo) & (self.wavelengths <= hi)] = False
        return k

    def _mask_targets(self):
        out = []
        for fg, ax in (("fig2", "ax2"), ("fig3", "ax3"), ("fig4", "ax4_1")):
            f = getattr(self, fg, None); a = getattr(self, ax, None)
            if f is not None and a is not None and getattr(f, "canvas", None):
                out.append((f, a))
        return out

    def _draw_wl_spans(self):
        for _f, arts in self._wlspans:
            for a in arts:
                try:
                    a.remove()
                except Exception:
                    pass
        self._wlspans = []
        for f, ax in self._mask_targets():
            arts = [ax.axvspan(lo, hi, color="0.82", alpha=0.55, zorder=0)
                    for lo, hi in self.wl_mask]
            self._wlspans.append((f, arts))
            f.canvas.draw_idle()

    def _mask_changed(self):
        self.wl_mask = csky.parse_wave_mask(
            ",".join(f"{lo:g}:{hi:g}" for lo, hi in self.wl_mask))
        self.config.skysub.mask = ",".join(f"{lo:g}:{hi:g}" for lo, hi in self.wl_mask)
        self._draw_wl_spans()
        if getattr(self, "plot_fit", None) is not None:
            self._update_continuum_fit(None)
        if getattr(self, "plot_after", None) is not None:
            try:
                self._update_skyline_preview(None)
            except Exception:
                pass
        txt = ", ".join(f"[{lo:g}:{hi:g}]" for lo, hi in self.wl_mask) or "none"
        self.say2(f"{len(self.wl_mask)} masked range(s): {txt} — excluded from "
                  f"continuum and sky-line fits")

    def _mask_from_text(self, _):
        raw = (self.t_wlmask.text or "").strip()
        if not raw:
            return
        try:
            add = csky.parse_wave_mask(raw)
        except ValueError as e:
            self.say2(str(e)); self.fig2.canvas.draw_idle(); return
        self.wl_mask.extend(add)
        self.t_wlmask.set_val("")
        self._mask_changed()

    def _mask_arm(self, _):
        self._wlarm = 1; self._wlfirst = None
        self.say2("mask: click the LEFT edge of the range on the spectrum")
        self.fig2.canvas.draw_idle()

    def _mask_clear(self, _):
        if not self.wl_mask:
            self.say2("no masked ranges"); self.fig2.canvas.draw_idle(); return
        self.wl_mask = []
        self._mask_changed()

    def _mask_click(self, ev):
        if not self._wlarm or ev.inaxes is not self.ax2 or ev.xdata is None:
            return
        x = float(ev.xdata)
        if self._wlarm == 1:
            self._wlfirst = x; self._wlarm = 2
            self.say2(f"mask: left edge {x:.1f} A — now click the RIGHT edge")
            self.fig2.canvas.draw_idle(); return
        self.wl_mask.append([min(self._wlfirst, x), max(self._wlfirst, x)])
        self._wlarm = 0; self._wlfirst = None
        self._mask_changed()

    def _update_continuum_fit(self, _val):
        self.cont_order = int(self.slider_order.val)
        self.cont_sigma = float(self.slider_sigma.val)
        self.cont_type = self.radio_poly.value_selected
        self.say2(f"zone {self.current_zone}: continuum preview — "
                  f"{self.cont_type}, order {self.cont_order}, "
                  f"sigma {self.cont_sigma:g}")
        fit = csky._continuum_fit(self.wavelengths, self.demo_spectrum,
                                  self.cont_order, self.cont_type, self.cont_sigma,
                                  keep=self._keep())
        self.plot_fit.set_ydata(fit)
        self.fig2.canvas.draw_idle()

    def _accept_step2(self, _event):
        import matplotlib.pyplot as plt
        self._step_accepted = True
        self.cont_order_by_zone[self.current_zone] = int(self.cont_order)
        zrows, _ = self._zone_rows(self.current_zone)
        for r in zrows:
            fit = csky._continuum_fit(self.wavelengths, self.spectra[r],
                                      self.cont_order, self.cont_type, self.cont_sigma,
                                      keep=self._keep())
            self.continuum_fits[r] = fit
            self.continuum_subtracted[r] = self.spectra[r] - fit
        self._safe_commit()          # persist this zone's continuum order immediately
        self.say2(f"zone {self.current_zone}: continuum locked "
                  f"(order {int(self.cont_order)}, sigma {self.cont_sigma:g}) "
                  f"for {len(zrows)} fibers")
        plt.close(self.fig2)

    # -- STEP 3: spatial sky-line modelling -----------------------------
    def _step3_skylines_gui(self, current_zone):
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Slider, RadioButtons
        from .base import PressButton as Button   # acts on mouse-down

        self.current_zone = current_zone
        zrows, _ = self._zone_rows(current_zone)
        if zrows.size == 0:
            return
        self.demo_row = int(zrows[0])
        self.fig3, self.ax3 = plt.subplots(figsize=(10, 6))
        self.say3 = make_status(self.fig3, (0.015, 0.002, 0.845, 0.045), lines=2, fontsize=8.2)
        name_window(self.fig3, "skysub", "Step 3: Sky-Line Modeling")
        plt.subplots_adjust(left=0.25, bottom=0.35)
        self.ax3.set_title(f"Step 3: Spatial Atmospheric Line Modeling (Zone {current_zone})")
        (self.plot_before,) = self.ax3.plot(self.wavelengths, self.continuum_subtracted[self.demo_row],
                                            alpha=0.5, label="Pre-Subtraction")
        (self.plot_after,) = self.ax3.plot(self.wavelengths, self.continuum_subtracted[self.demo_row],
                                           "g-", label="Preview Subtraction")
        self.ax3.legend()
        axc = "lightgoldenrodyellow"
        self.slider_sky_order = Slider(plt.axes([0.25, 0.2, 0.65, 0.03], facecolor=axc),
                                       "Spatial Polynomial Order", 1, 10,
                                       valinit=max(1, self._seed_sky_order(current_zone)),
                                       valstep=1)
        self.sky_use_all = self._seed_sky_use(current_zone)
        self.radio_fibers = RadioButtons(plt.axes([0.025, 0.5, 0.15, 0.15], facecolor=axc),
                                         ("Sky Fibers Only", "All Fibers"),
                                         active=1 if self.sky_use_all else 0)
        self.line_model = self._seed_lmod(current_zone)
        self.zone_comb = self._seed_comb(current_zone)
        ax_lm = plt.axes([0.025, 0.36, 0.15, 0.10], facecolor=axc)
        self.radio_lmodel = RadioButtons(ax_lm, csky.SKYLINE_MODELS,
                                         active=csky.SKYLINE_MODELS.index(self.line_model))
        ax_lm.set_title("line model", fontsize=8)
        ax_cb = plt.axes([0.025, 0.69, 0.15, 0.20], facecolor=axc)
        self.radio_comb3 = RadioButtons(ax_cb, csky.SKY_COMBINES,
                                        active=csky.SKY_COMBINES.index(self.zone_comb))
        ax_cb.set_title("average (model = average)", fontsize=8)
        for _r in (self.radio_lmodel, self.radio_comb3):
            for _lbl in _r.labels:
                _lbl.set_fontsize(8)
        self.slider_sky_order.on_changed(self._update_skyline_preview)
        self.radio_fibers.on_clicked(self._update_skyline_preview)
        self.radio_lmodel.on_clicked(self._update_skyline_preview)
        self.radio_comb3.on_clicked(self._update_skyline_preview)
        self.btn_accept3 = Button(plt.axes([0.4, 0.05, 0.2, 0.075]), "Execute Line Subtraction")
        self.btn_accept3.on_clicked(self._accept_step3)
        self._draw_wl_spans()
        self._step_accepted = False
        self._wire_step_close(self.fig3)
        self._update_skyline_preview(None)
        plt.show()

    def _skyline_model(self, zrows, fit_rows):
        """Sky-line model for every fiber of the zone. 'fit': a polynomial in the
        fiber's row across the fitting fibers (rows scaled to [-1, 1] over the
        zone, as in the pipeline); 'average': a single line spectrum for the zone,
        the chosen average of the fitting fibers."""
        models = np.zeros((zrows.size, self.num_pixels))
        kp = self._keep()
        cols = np.where(kp)[0]
        if getattr(self, "line_model", "fit") == "average":
            m = csky.combine_sky(self.continuum_subtracted[np.ix_(fit_rows, cols)],
                                 self.zone_comb, var=self._var(fit_rows, cols),
                                 **self._sky_kw())
            models[:, cols] = m[None, :]
            return models
        r0, r1 = float(zrows.min()), float(zrows.max())
        span = (r1 - r0) or 1.0
        spatial = 2.0 * (fit_rows.astype(float) - r0) / span - 1.0
        evalpts = 2.0 * (zrows.astype(float) - r0) / span - 1.0
        order = int(min(int(self.sky_order), max(0, fit_rows.size - 1)))
        coeffs = chebyshev.chebfit(spatial, self.continuum_subtracted[np.ix_(fit_rows, cols)], order)
        models[:, cols] = chebyshev.chebval(evalpts, coeffs).T
        return models

    def _update_skyline_preview(self, _val):
        self.sky_order = int(self.slider_sky_order.val)
        self.sky_use_all = (self.radio_fibers.value_selected == "All Fibers")
        self.line_model = self.radio_lmodel.value_selected
        self.zone_comb = self.radio_comb3.value_selected
        how = (f"order {self.sky_order}" if self.line_model == "fit"
               else f"{self.zone_comb} of the fibers")
        self.say3(f"zone {self.current_zone}: sky-line preview — {self.line_model}, {how}, "
                  f"{'all fibers' if self.sky_use_all else 'sky fibers only'}")
        zrows, sky_rows = self._zone_rows(self.current_zone)
        fit_rows = zrows if (self.sky_use_all or sky_rows.size == 0) else sky_rows
        models = self._skyline_model(zrows, fit_rows)
        di = int(np.where(zrows == self.demo_row)[0][0])
        self.plot_after.set_ydata(self.continuum_subtracted[self.demo_row] - models[di])
        self.fig3.canvas.draw_idle()

    def _accept_step3(self, _event):
        import matplotlib.pyplot as plt
        self._step_accepted = True
        self.sky_order_by_zone[self.current_zone] = int(self.sky_order)
        self.sky_use_all_by_zone[self.current_zone] = bool(self.sky_use_all)
        self.skyline_model_by_zone[self.current_zone] = str(self.line_model)
        self.sky_combine_by_zone[self.current_zone] = str(self.zone_comb)
        zrows, sky_rows = self._zone_rows(self.current_zone)
        fit_rows = zrows if (self.sky_use_all or sky_rows.size == 0) else sky_rows
        models = self._skyline_model(zrows, fit_rows)
        for k, r in enumerate(zrows):
            self.line_subtracted[r] = self.continuum_subtracted[r] - models[k]
        self._safe_commit()          # persist this zone's sky-line order immediately
        self.say3(f"zone {self.current_zone}: sky lines subtracted "
                  f"({self.line_model}, order {int(self.sky_order)}, "
                  f"{fit_rows.size} fitting fibers -> {len(zrows)} fibers)")
        plt.close(self.fig3)

    # -- STEP 4: master sky continuum -----------------------------------
    def _step4_skycontinuum_gui(self, current_zone):
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Slider
        from .base import PressButton as Button   # acts on mouse-down

        self.current_zone = current_zone
        zrows, sky_rows = self._zone_rows(current_zone)
        if zrows.size == 0:
            return
        self.demo_row = int(zrows[0])
        self.zone_comb = self._seed_comb(current_zone)
        self.zone_src = self._seed_src(current_zone)
        self._set_master_rows()

        self.fig4, (self.ax4_1, self.ax4_2) = plt.subplots(2, 1, figsize=(10, 8))
        self.say4 = make_status(self.fig4, (0.015, 0.002, 0.845, 0.045), lines=2, fontsize=8.2)
        self.say4(f"zone {current_zone}: sky lines subtracted — verify the master background, then Subtract")
        name_window(self.fig4, "skysub", "Step 4: Master Background")
        plt.subplots_adjust(left=0.25, bottom=0.35, hspace=0.3)
        self._stack_lines = []
        self._draw_master_stack()
        (self.plot_master_sky,) = self.ax4_1.plot(self.wavelengths, np.zeros(self.num_pixels),
                                                  "r-", linewidth=2, label="Local Master Background")
        self.ax4_1.set_title(f"Step 4: Master Background Verification (Zone {current_zone})")
        self.ax4_1.legend()
        self.ax4_2.set_title("Scientific Array Result (Background Subtracted)")
        self.pre_bg = self.line_subtracted[self.demo_row] + self.continuum_fits[self.demo_row]
        (self.plot_pre_bg,) = self.ax4_2.plot(self.wavelengths, self.pre_bg, alpha=0.5,
                                              label="Pre-Background Subtraction")
        (self.plot_post_bg,) = self.ax4_2.plot(self.wavelengths, np.zeros(self.num_pixels),
                                               label="Post-Background Subtraction")
        self.ax4_2.legend()
        axc = "lightgoldenrodyellow"
        self.slider_sky_iter = Slider(plt.axes([0.25, 0.2, 0.65, 0.03], facecolor=axc),
                                      "Iterations", 1, 10, valinit=self.master_iter, valstep=1)
        self.slider_sky_sigma = Slider(plt.axes([0.25, 0.15, 0.65, 0.03], facecolor=axc),
                                       "Sigma Clip", 1.0, 10.0, valinit=self.master_sigma, valstep=0.1)
        self.slider_sky_iter.on_changed(self._update_master_sky)
        self.slider_sky_sigma.on_changed(self._update_master_sky)
        from matplotlib.widgets import RadioButtons
        ax_c4 = plt.axes([0.025, 0.12, 0.13, 0.17], facecolor=axc)
        self.radio_comb4 = RadioButtons(ax_c4, csky.SKY_COMBINES,
                                        active=csky.SKY_COMBINES.index(self.zone_comb))
        ax_c4.set_title("average", fontsize=8)
        ax_s4 = plt.axes([0.025, 0.55, 0.13, 0.14], facecolor=axc)
        self.radio_src4 = RadioButtons(ax_s4, csky.MASTER_SOURCES,
                                       active=csky.MASTER_SOURCES.index(self.zone_src))
        ax_s4.set_title("fibers averaged", fontsize=8)
        for _r in (self.radio_comb4, self.radio_src4):
            for _lbl in _r.labels:
                _lbl.set_fontsize(8)
        self.radio_comb4.on_clicked(self._update_master_sky)
        self.radio_src4.on_clicked(self._on_source4)
        self.btn_accept4 = Button(plt.axes([0.4, 0.05, 0.2, 0.075]), "Subtract Master Background")
        self.btn_accept4.on_clicked(self._accept_step4)
        # pick which fiber of the zone is shown in the lower panel (by trace number)
        from matplotlib.widgets import TextBox
        self._zone4_rows = zrows
        self.txt_fiber4 = TextBox(plt.axes([0.10, 0.47, 0.08, 0.04]), "show trace ",
                                  initial=str(self._row_trace(self.demo_row)))
        self.txt_fiber4.on_submit(self._set_demo_trace)
        # optionally blank the sky-emission columns in the post-subtraction curve
        from matplotlib.widgets import CheckButtons
        self._hide_lines4 = False; self._hide_5577 = False; self._show_pre4 = True
        self.chk_lines4 = CheckButtons(plt.axes([0.04, 0.33, 0.17, 0.11]),
                                       ["pre-subtraction", "hide sky lines (post)", "hide 5577 A (post)"], [True, False, False])
        self.chk_lines4.on_clicked(self._toggle_hide_lines4)
        self._step_accepted = False
        self._wire_step_close(self.fig4)
        self._update_master_sky(None)
        self._draw_wl_spans()
        plt.show()

    def _wl_blank(self, y):
        y = np.array(y, float, copy=True)
        wl = np.asarray(self.wavelengths, float)
        for lo, hi in (getattr(self, "wl_mask", None) or []):
            y[(wl >= lo) & (wl <= hi)] = np.nan
        return y

    def _sky_line_cols(self):
        """Columns holding sky emission: median over all sky fibers of (data - own continuum),
        above 3x its MAD noise, grown by 3 px."""
        if getattr(self, "_skyline_cols", None) is not None:
            return self._skyline_cols
        rows = self.fiber_id[np.asarray(self.is_sky, bool)]
        rows = np.asarray(rows[(rows >= 0) & (rows < self.nfib)], int)        # all sky fibers
        if rows.size == 0:
            self._skyline_cols = np.zeros(self.num_pixels, bool); return self._skyline_cols
        from scipy.ndimage import median_filter
        sky = np.nanmedian(np.asarray(self.rss.flux, float)[rows], axis=0)
        sky = np.where(np.isfinite(sky), sky, np.nanmedian(sky))
        lm = sky - median_filter(sky, size=101, mode="nearest")           # sky-line spectrum
        sig = 1.4826 * np.nanmedian(np.abs(lm - np.nanmedian(lm)))
        cols = lm > 3.0 * max(sig, 1e-12)
        grown = cols.copy()
        for k in range(1, 4):
            grown[k:] |= cols[:-k]; grown[:-k] |= cols[k:]
        self._skyline_cols = grown
        return grown

    def _toggle_hide_lines4(self, label):
        if label.startswith("pre"):
            self._show_pre4 = not self._show_pre4
            self.plot_pre_bg.set_visible(self._show_pre4)
        elif "5577" in label:
            self._hide_5577 = not self._hide_5577
        else:
            self._hide_lines4 = not self._hide_lines4
        self._update_master_sky(None)
        self.ax4_2.relim(visible_only=True); self.ax4_2.autoscale_view()
        self.fig4.canvas.draw_idle()

    def _row_trace(self, row):
        tr = np.asarray(getattr(self.fm, "trace", np.arange(self.num_pixels) + 1), int)
        fid = tr - 1
        hit = np.where(fid == int(row))[0]
        return int(tr[hit[0]]) if hit.size else int(row) + 1

    def _set_demo_trace(self, text):
        """Show another fiber of the current zone (given by trace number) in Step 4."""
        try:
            row = int(str(text).strip()) - 1
        except ValueError:
            self.say4(f"trace '{text}' is not a number"); return
        if row not in set(int(r) for r in self._zone4_rows):
            self.say4(f"trace {row + 1} is not in zone {self.current_zone}"); return
        self.demo_row = row
        self.pre_bg = self.line_subtracted[row] + self.continuum_fits[row]
        self.plot_pre_bg.set_ydata(self.pre_bg)
        self.ax4_2.set_title(f"Scientific Array Result (Background Subtracted) - trace {row + 1}")
        self._update_master_sky(None)
        self.ax4_2.relim(); self.ax4_2.autoscale_view()
        self.say4(f"zone {self.current_zone}: showing trace {row + 1}")

    def _set_master_rows(self):
        """Rows averaged into this zone's master sky, from the chosen source
        (same rules as the pipeline, including the min_sky_per_zone fallback)."""
        zrows, sky_rows = self._zone_rows(self.current_zone)
        all_rows = self.fiber_id[(self.fiber_id >= 0) & (self.fiber_id < self.nfib)]
        all_sky = self.fiber_id[np.asarray(self.is_sky, bool)]
        all_sky = all_sky[(all_sky >= 0) & (all_sky < self.nfib)]
        src = self.zone_src
        if src == "zone_sky":
            rows = sky_rows if sky_rows.size >= max(1, int(self.min_sky)) else all_sky
        elif src == "zone_all":
            rows = zrows
        elif src == "global_sky":
            rows = all_sky
        else:
            rows = all_rows
        self.sky_fibers = np.asarray(rows, int)

    def _draw_master_stack(self):
        for ln in getattr(self, "_stack_lines", []):
            try:
                ln.remove()
            except Exception:
                pass
        step = max(1, self.sky_fibers.size // 60)      # at most ~60 grey curves
        self._stack_lines = [self.ax4_1.plot(self.wavelengths, self.continuum_fits[r],
                                             alpha=0.3, color="gray", zorder=1)[0]
                             for r in self.sky_fibers[::step]]

    def _on_source4(self, label):
        self.zone_src = str(label)
        self._set_master_rows()
        self._draw_master_stack()
        self._update_master_sky(None)

    def _update_master_sky(self, _val):
        self.master_iter = int(self.slider_sky_iter.val)
        self.master_sigma = float(self.slider_sky_sigma.val)
        if getattr(self, "radio_comb4", None) is not None:
            self.zone_comb = self.radio_comb4.value_selected
        if self.sky_fibers.size:
            try:
                msky = csky.combine_sky(self.continuum_fits[self.sky_fibers], self.zone_comb,
                                        var=self._var(self.sky_fibers), **self._sky_kw())
            except ValueError as exc:
                self.say4(f"zone {self.current_zone}: {exc}")
                return
        else:
            msky = np.zeros(self.num_pixels)
        if hasattr(self, "say4"):
            self.say4(f"zone {self.current_zone}: master sky = {self.zone_comb} of "
                      f"{self.sky_fibers.size} fibers ({self.zone_src})")
        self.master_sky_continuum[self.current_zone] = msky
        self.plot_master_sky.set_ydata(msky)
        # masked wavelength ranges (chip gaps, defects) are blanked in the display only
        self.plot_pre_bg.set_ydata(self._wl_blank(self.pre_bg))
        post = self._wl_blank(self.pre_bg - msky)
        if getattr(self, "_hide_lines4", False):
            post[self._sky_line_cols()] = np.nan
        if getattr(self, "_hide_5577", False):                   # [O I] 5577 next to the first chip gap
            wl = np.asarray(self.wavelengths, float)
            post[self._sky_line_cols() & (wl > 5560) & (wl < 5595)] = np.nan
        self.plot_post_bg.set_ydata(post)
        self.fig4.canvas.draw_idle()

    def _accept_step4(self, _event):
        import matplotlib.pyplot as plt
        self._step_accepted = True
        zrows, _ = self._zone_rows(self.current_zone)
        msky = self.master_sky_continuum[self.current_zone]
        self.sky_combine_by_zone[self.current_zone] = str(self.zone_comb)
        self.master_source_by_zone[self.current_zone] = str(self.zone_src)
        for r in zrows:
            self.line_subtracted[r] = self.line_subtracted[r] + self.continuum_fits[r] - msky
        self._safe_commit()          # persist master-sky iterations / sigma immediately
        self.say4(f"zone {self.current_zone}: master background subtracted "
                  f"from {len(zrows)} fibers")
        plt.close(self.fig4)

    # -- STEP 5: synthesis + export -------------------------------------
    def _step5_synthesis_and_export(self):
        final = self.line_subtracted
        out = RSS(flux=final, var=self.rss.var, mask=self.rss.mask,
                  wavelength=getattr(self.rss, "wavelength", None), fibermap=self.fm,
                  header=_header_copy(getattr(self.rss, "header", None)))
        if hasattr(out, "log"):
            out.log(f"skysub (GUI) zones={self.num_zones} cont={self.cont_type}"
                    f"({self.cont_order}) skyline_order={self.sky_order} use_all={self.sky_use_all}")
        self.result = out
        if self.out_path:
            out.write(self.out_path)
        self.commit(save=True)
        return out

    # -- config write-back ----------------------------------------------
    def collect(self):
        # resolve the order each zone ended up with (accepted, else seeded default)
        cont = {z: int(self.cont_order_by_zone.get(z, self._seed_cont_order(z)))
                for z in range(self.num_zones)}
        sky = {z: int(self.sky_order_by_zone.get(z, self._seed_sky_order(z)))
               for z in range(self.num_zones)}
        use = {z: bool(self.sky_use_all_by_zone.get(z, self._seed_sky_use(z)))
               for z in range(self.num_zones)}
        scalar_cont = cont.get(0, int(self.cont_order))
        scalar_sky = sky.get(0, int(self.sky_order))
        # keep the override list empty when every zone matches the scalar default,
        # so unused per-zone control never clutters the YAML
        cont_list = ([] if all(v == scalar_cont for v in cont.values())
                     else [cont[z] for z in range(self.num_zones)])
        sky_list = ([] if all(v == scalar_sky for v in sky.values())
                    else [sky[z] for z in range(self.num_zones)])
        scalar_use = use.get(0, bool(self.sky_use_all))
        use_list = ([] if all(v == scalar_use for v in use.values())
                    else [use[z] for z in range(self.num_zones)])
        def _per_zone(seed, scalar_default):
            vals = {z: str(seed(z)) for z in range(self.num_zones)}
            scalar = vals.get(0, str(scalar_default))
            lst = ([] if all(v == scalar for v in vals.values())
                   else [vals[z] for z in range(self.num_zones)])
            return scalar, lst
        comb_s, comb_l = _per_zone(self._seed_comb, self.sky_combine)
        src_s, src_l = _per_zone(self._seed_src, self.master_source)
        lmod_s, lmod_l = _per_zone(self._seed_lmod, self.skyline_model)
        # persist 0 (=> follow the instrument) when the user did not move the NT slider
        _nt_default = float(getattr(self.spec, "nt_scale", 76.0))
        nt_val = (0.0 if abs(float(self.nt_per_arcsec) - _nt_default) < 1e-9
                  else float(self.nt_per_arcsec))
        return {"split_nt_sign": bool(self.split_nt),
                "num_zones": int(self.num_zones),
                "zoning": self.active_zoning,
                "zone_by": self.zone_by,
                "min_sky_per_zone": int(self.min_sky),
                "nt_per_arcsec": nt_val,
                "use_sky_fibers": bool(self.use_sky_fibers),
                "n_sky_groups": int(self.n_sky_groups),
                "continuum_order": int(scalar_cont),
                "continuum_order_by_zone": cont_list,
                "continuum_type": self.cont_type,
                "continuum_sigma": float(self.cont_sigma),
                "skyline_order": int(scalar_sky),
                "skyline_order_by_zone": sky_list,
                "skyline_use_all": bool(scalar_use),
                "skyline_use_all_by_zone": use_list,
                "master_iterations": int(self.master_iter),
                "master_sigma": float(self.master_sigma),
                "zone_column": self.zone_column,
                "zone_center": self.zone_center,
                "zone_edges": [float(v) for v in self.zone_edges],
                "zone_flux_window": self.zone_flux_window,
                "zone_sky_assign": self.zone_sky_assign,
                "sky_combine": comb_s, "sky_combine_by_zone": comb_l,
                "master_source": src_s, "master_source_by_zone": src_l,
                "skyline_model": lmod_s, "skyline_model_by_zone": lmod_l}


def _fibermap_from_config(config):
    """The configured ``paths.fibermap`` CSV, or ``None`` if unset/unreadable."""
    path = (getattr(getattr(config, "paths", None), "fibermap", "") or "").strip()
    if not path or not os.path.exists(path):
        return None
    try:
        from ..containers import FiberMap
        return FiberMap.from_csv(path)
    except Exception as e:
        print(f"[skysub] configured fiber map {path!r} unreadable: {e}")
        return None


def launch(config: ReductionConfig, rss_path: str, out_path: str = None,
           fibermap=None):
    rss = RSS.read(rss_path)
    if fibermap is None:
        fibermap = _fibermap_from_config(config)
        if fibermap is not None:
            print(f"[skysub] using the configured paths.fibermap "
                  f"({len(np.atleast_1d(fibermap.trace))} fibers)")
    out = out_path or (os.path.splitext(rss_path)[0] + "_c_ss.fits")
    flat = None
    fpath = os.path.join(os.path.dirname(os.path.abspath(rss_path)), "flat_rss.fits")
    if os.path.exists(fpath):
        try:
            f = np.asarray(RSS.read(fpath).flux, float)
            if f.shape[0] == np.asarray(rss.flux).shape[0]:
                flat = np.nanmedian(f, axis=1)
        except Exception as e:
            print(f"[skysub] flat_rss.fits unreadable ({e}); throughput zoning needs a "
                  f"throughput column instead")
    SkysubTuner(config, rss, fibermap=fibermap, out_path=out, flat=flat).run()
