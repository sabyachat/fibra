"""
fibra.instrument
----------------
Instrument abstraction (Tier 2: instrument-agnosticism).

A ``Spectrograph`` holds the instrument facts the cores need -- detector gain,
read noise, plate scale, sky-fiber list, the (optional) non-telecentricity law,
a header-keyword map for frame typing, and a block of default stage parameters.

**Instruments are data, not code.** A new instrument is added by dropping a YAML
file in ``fibra/instruments/`` (or anywhere and passing its path) -- no Python
subclass and no change to any core. ``get_spectrograph`` resolves a name to:

1. a YAML file path, if the name points at one;
2. a bundled ``fibra/instruments/<name>.yaml`` (the definitions are the source of
   truth);
3. a registered Python class (``GENERIC``, ``SMI`` -- back-compat fallback);
4. otherwise a ``GENERIC`` telecentric default.

The non-telecentricity that used to be hard-coded for SMI is now a declared law
(``nt_law: radial`` + ``nt_scale``/``nt_sky_offset``); the base class implements
it, so any YAML instrument can switch field-dependent sky on or off.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from typing import Optional

import numpy as np
import yaml

from .containers import FiberMap


def fof_labels(points: np.ndarray, linking_length: float) -> np.ndarray:
    """Friends-of-friends cluster labels for 2-D ``points`` at ``linking_length``.

    Two points are friends when within the linking length, and friends-of-friends
    chain into one cluster.  Returns an integer label per point (0..k-1)."""
    pts = np.asarray(points, float)
    n = len(pts)
    if n <= 1:
        return np.zeros(n, int)
    d = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1))
    parent = np.arange(n)

    def _find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    ii, jj = np.where(np.triu(d <= linking_length, 1))
    for a, b in zip(ii.tolist(), jj.tolist()):
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[ra] = rb
    lab = np.empty(n, int)
    seen = {}
    for k in range(n):
        r = _find(k)
        lab[k] = seen.setdefault(r, len(seen))
    return lab


def adaptive_linking_length(points: np.ndarray, factor: float) -> float:
    """Linking length = ``factor`` x the median nearest-neighbour spacing.

    Adapts to the fiber scale so tightly-packed offset bundles come out as
    separate clusters while a uniform sky set stays a single cluster."""
    pts = np.asarray(points, float)
    n = len(pts)
    if n < 2:
        return 0.0
    d = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1))
    nn = (d + np.eye(n) * (d.max() + 1.0)).min(axis=1)
    return float(np.median(nn)) * float(factor)


def _agglomerative_labels(points: np.ndarray, k: int) -> np.ndarray:
    """Single-linkage agglomerative labels giving exactly ``k`` clusters.

    Start with every point its own cluster and repeatedly merge the two closest
    clusters (nearest pair of members) until ``k`` remain.  Deterministic and
    dependency-free; ``k`` sky groups is small so the cost is negligible."""
    pts = np.asarray(points, float)
    n = len(pts)
    if n <= k or k <= 1:
        return np.zeros(n, int) if k <= 1 else np.arange(n)
    d = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1))
    members = {i: [i] for i in range(n)}
    active = list(range(n))
    while len(active) > k:
        best, bd = None, np.inf
        for ai in range(len(active)):
            for bi in range(ai + 1, len(active)):
                a, b = active[ai], active[bi]
                dd = float(d[np.ix_(members[a], members[b])].min())
                if dd < bd:
                    bd, best = dd, (a, b)
        a, b = best
        members[a].extend(members[b]); del members[b]
        active.remove(b)
    labels = np.empty(n, int)
    for ci, a in enumerate(active):
        for i in members[a]:
            labels[i] = ci
    return labels


def cluster_sky(points: np.ndarray, n_groups: int = 0, fof_factor: float = 5.0) -> np.ndarray:
    """Cluster sky-fiber positions into groups, returning a label per point.

    ``n_groups <= 0`` -> automatic friends-of-friends grouping (adaptive linking
    length).  ``n_groups > 0`` -> exactly that many groups via single-linkage
    agglomeration (capped at the number of points)."""
    pts = np.asarray(points, float)
    n = len(pts)
    if n <= 1:
        return np.zeros(n, int)
    if n_groups and int(n_groups) > 0:
        return _agglomerative_labels(pts, int(min(int(n_groups), n)))
    return fof_labels(pts, adaptive_linking_length(pts, fof_factor))

_INSTRUMENT_DIR = os.path.join(os.path.dirname(__file__), "instruments")


@dataclass
class Spectrograph:
    name: str = "GENERIC"
    gain: float = 1.0                 # e-/ADU
    read_noise: float = 3.5           # e-
    plate_scale: float = 0.1267       # arcsec / pixel (focal-plane sampling)
    default_fibermap: Optional[str] = None
    # --- fiber-domain sky variation -----------------------------------
    has_nontelecentricity: bool = False   # does sky vary with field position?
    nt_law: str = "none"              # "none" | "radial"
    nt_scale: float = 76.0            # focal-plane radius -> arcsec
    nt_sky_offset: float = 70.0       # sky-fiber radial offset (legacy fixed offset; superseded by per-cluster offsets)
    nt_fof_factor: float = 5.0        # friends-of-friends linking length = factor x median sky spacing
    sky_fibers: tuple = ()            # 1-based trace ids that view blank sky
    # --- frame typing + per-instrument defaults -----------------------
    header_keys: dict = field(default_factory=dict)   # frame-typing keyword map
    defaults: dict = field(default_factory=dict)       # per-stage parameter overrides
    # --- cross-dispersion profile: Lorentzian wing of the trace (SMI Paper II) ----
    # P(y) = exp(-y^2/2 sigma^2) + wing_fl / (1 + (y / wing_gamma)^2); used by the
    # extract.profile 'flat+wings' option (optimal, legacy joint) and by the fixed
    # wings of the joint G+L fit. 0 = not described. Never measured on a pinhole.
    wing_fl: float = 0.0              # Lorentzian peak / core peak (Paper II f_l = eta / (1 - eta))
    wing_gamma: float = 0.0           # Lorentzian half width at half maximum (detector rows)
    chip_gaps: object = None          # chip gaps: [[lo, hi], ...] unbinned raw-frame pixels | 'auto' | None
    chip_gap_axis: int = 1            # raw-frame axis the gaps run across (1 = columns)
    chip_gap_pad: int = 2             # pixels masked on each side of every gap
    binning_keyword: str = "CCDSUM"   # header card with the on-chip binning ('x y')

    # -- construction from data ----------------------------------------
    @classmethod
    def from_dict(cls, d: dict) -> "Spectrograph":
        valid = {f.name for f in fields(cls)}
        clean = {k: v for k, v in (d or {}).items() if k in valid}
        if "sky_fibers" in clean and clean["sky_fibers"] is not None:
            clean["sky_fibers"] = tuple(clean["sky_fibers"])
        return cls(**clean)

    @classmethod
    def from_yaml(cls, path: str) -> "Spectrograph":
        with open(path) as fh:
            return cls.from_dict(yaml.safe_load(fh) or {})

    # -- fiber map ------------------------------------------------------
    def load_fibermap(self, path: Optional[str] = None) -> FiberMap:
        p = path or self.default_fibermap
        if not p:
            raise ValueError(f"{self.name}: no fiber map path provided.")
        return FiberMap.from_csv(p)

    # -- sky zoning coordinate -----------------------------------------
    def sky_zone_coordinate(self, fibermap: FiberMap, is_sky,
                            *, nt_per_arcsec: Optional[float] = None,
                            n_sky_groups: int = 0) -> Optional[np.ndarray]:
        """Per-fiber non-telecentricity coordinate (arcmin) that sky zoning uses,
        or ``None`` for a telecentric instrument (-> a single global sky model).

        The ``radial`` law makes the magnitude proportional to focal-plane radius
        from the **object-array centre**, and the **sign comes from ``sky_x``**
        (fibers left of centre are negative, right of centre positive) -- so the two
        sides of the field, whose non-telecentricity tilts in opposite directions,
        are distinguishable.  Object fibers use ``sign * radius * scale`` directly.

        Each sky bundle sits far out at the field edge and only spans a narrow radial
        range, so its fibers are grouped (``cluster_sky``) and **mapped onto the
        object non-telecentricity distribution** by radius rank (closest-to-centre
        fiber -> smallest object |NT|, farthest -> largest), keeping the bundle's
        side sign.  Because the zones are equal-object-population, spreading each
        bundle over that distribution gives every zone a similar number of sky
        fibers from every bundle instead of the bundle piling up at one radius.
        Zones are formed on |NT| (see ``_zones_by_coord``), so the signed value is
        only for display/side while zoning stays radial.  ``nt_per_arcsec``
        overrides the instrument ``nt_scale``.
        """
        if not self.has_nontelecentricity or self.nt_law == "none":
            return None
        if self.nt_law != "radial":
            raise ValueError(f"{self.name}: unknown nt_law {self.nt_law!r} "
                             f"(expected 'none' or 'radial')")
        scale = float(nt_per_arcsec) if nt_per_arcsec else float(self.nt_scale)
        sx = np.asarray(fibermap.sky_x, float)
        sy = np.asarray(fibermap.sky_y, float)
        is_sky = np.asarray(is_sky, bool)
        obj = ~is_sky
        cx = float(np.median(sx[obj])) if obj.any() else 0.0     # object-array centre
        cy = float(np.median(sy[obj])) if obj.any() else 0.0
        dx = sx - cx
        r = np.hypot(dx, sy - cy)                                # radius from object centre
        sign = np.where(dx >= 0.0, 1.0, -1.0)                    # sign from sky_x
        nt = sign * r * scale                                    # objects: signed radial NT
        if is_sky.any():
            # object |NT| distribution (sorted) to spread each bundle across evenly
            obj_mag = np.sort(np.abs(nt[obj])) if obj.any() else None
            sky_idx = np.where(is_sky)[0]
            pts = np.column_stack((sx[sky_idx], sy[sky_idx]))
            labels = cluster_sky(pts, n_sky_groups, self.nt_fof_factor)
            for lab in np.unique(labels):
                members = sky_idx[labels == lab]
                s = np.where(dx[members] >= 0.0, 1.0, -1.0)      # bundle side (from sky_x)
                rm = r[members]
                m = rm.size
                if obj_mag is not None and m > 0:
                    ranks = np.argsort(np.argsort(rm))           # 0 = closest to centre
                    q = (ranks + 0.5) / m                        # even quantiles by radius rank
                    mag = np.quantile(obj_mag, q)                # -> object |NT| distribution
                else:
                    mag = rm * scale
                nt[members] = s * mag                            # spread across all zones, signed
        return nt / 60.0


@dataclass
class SMI(Spectrograph):
    """SMI defaults as a Python class (kept for back-compat); the same content
    is also shipped as ``instruments/smi.yaml``."""
    name: str = "SMI"
    gain: float = 1.0
    read_noise: float = 3.5
    plate_scale: float = 0.1267
    has_nontelecentricity: bool = True
    nt_law: str = "radial"
    nt_scale: float = 76.0
    nt_sky_offset: float = 70.0
    wing_fl: float = 0.03             # SMI Paper II, SMI-300 (f_l = 0.03 +- 0.01)
    wing_gamma: float = 13.0          # SMI Paper II, SMI-300 (rows); SMI-200: 11
    chip_gaps: object = "auto"        # RSS mosaic: zero-filled gap columns
    # Sky fibers are defined by the fiber map (an is_sky/Type column), not hard-coded
    # here: the previous fixed trace list did not match the real sky fibers and, when
    # a map lacked is_sky, mislabelled object fibers as sky.  Leave empty.
    sky_fibers: tuple = ()


# Registry -------------------------------------------------------------------
_REGISTRY = {
    "GENERIC": Spectrograph,
    "SMI": SMI,
}


def register_spectrograph(name: str, klass) -> None:
    _REGISTRY[name.upper()] = klass


def list_instruments() -> list:
    """Names available from the registry plus bundled YAML definitions."""
    names = set(_REGISTRY)
    if os.path.isdir(_INSTRUMENT_DIR):
        for f in os.listdir(_INSTRUMENT_DIR):
            if f.endswith((".yaml", ".yml")):
                names.add(os.path.splitext(f)[0].upper())
    return sorted(names)


def get_spectrograph(name: str, **overrides) -> Spectrograph:
    """Resolve a name (or YAML path) to a Spectrograph. See module docstring."""
    inst = None
    # 1. explicit YAML path
    if isinstance(name, str) and name.lower().endswith((".yaml", ".yml")) \
            and os.path.exists(name):
        inst = Spectrograph.from_yaml(name)
    if inst is None:
        # 2. bundled instruments/<name>.yaml (data is the source of truth)
        for ext in (".yaml", ".yml"):
            cand = os.path.join(_INSTRUMENT_DIR, f"{str(name).lower()}{ext}")
            if os.path.exists(cand):
                inst = Spectrograph.from_yaml(cand)
                break
    if inst is None:
        # 3. registered Python class (fallback / back-compat)
        klass = _REGISTRY.get(str(name).upper())
        if klass is not None:
            inst = klass()
    if inst is None:
        # 4. generic telecentric default
        inst = Spectrograph(name=str(name))
    for k, v in overrides.items():
        if v is not None and hasattr(inst, k):
            setattr(inst, k, v)
    return inst
