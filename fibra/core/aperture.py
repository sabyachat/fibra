"""
fibra.core.aperture
-------------------
Per-fiber extraction apertures.

The default aperture is one pair of offsets from the trace, ``(lower, upper)``,
applied to every fiber at every wavelength (``extract.lower`` / ``extract.upper``).
An :class:`ApertureSet` refines that per fiber:

* an asymmetric pair of bounds and a centre offset from the trace, constant in
  wavelength (one *knot* with no column), or
* up to :data:`MAX_KNOTS` knots ``(column, centre, lower, upper)`` along the
  dispersion axis; between knots the three quantities are interpolated
  linearly, and beyond the first/last knot they are held constant.

Fibers without an entry fall back to the defaults. Conventions: fiber indices are
0-based in code and 1-based in files; ``centre`` is an offset (px) added to the
trace; ``lower`` is negative and ``upper`` positive, both relative to the shifted
centre; a knot column of ``-1`` in a file means "all wavelengths".

File format (CSV, ``#`` comments allowed, optional header line)::

    fiber, col, centre, lower, upper      asymmetric
    fiber, col, centre, half              symmetric: lower = -half, upper = +half
    fiber, exclude                        the fiber is masked in the extracted spectra

Excluding a fiber or shrinking its aperture to a small half-width is the
mitigation for a fiber whose profile width differs from the flat's (the width
check of :mod:`fibra.core.tracereg`); in a joint extraction an excluded fiber
stays in the model, so its light is still not given to its neighbours.

:func:`aperture_bounds` turns a set into the per-column ``(centre, lo, hi)``
arrays the extraction uses, with the optional neighbour-midpoint clipping
evaluated column by column.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

MAX_KNOTS = 50                      # per fiber, along dispersion
_KNOT_MERGE_PX = 3.0                # a knot within this distance of another replaces it

Knot = Tuple[Optional[float], float, float, float]     # (col or None, centre, lower, upper)


class ApertureSet:
    """Per-fiber aperture knots on top of a uniform ``(lower, upper)`` default."""

    def __init__(self, nfib: int, lower: float = -5.0, upper: float = 5.0):
        if upper <= lower:
            raise ValueError(f"aperture upper ({upper}) must exceed lower ({lower})")
        self.nfib = int(nfib)
        self.lower = float(lower)
        self.upper = float(upper)
        self.fibers: Dict[int, List[Knot]] = {}
        self.excluded: set = set()

    # -- queries ---------------------------------------------------------
    def is_uniform(self) -> bool:
        """True when every fiber uses the default pair (the pre-existing behaviour)."""
        return not self.fibers and not self.excluded

    def exclude(self, i: int) -> None:
        self.excluded.add(self._check_fiber(i))

    def has_entry(self, i: int) -> bool:
        return int(i) in self.fibers

    def varies_with_wavelength(self, i: int) -> bool:
        k = self.fibers.get(int(i), [])
        return len(k) > 1 or (len(k) == 1 and k[0][0] is not None)

    def any_varies_with_wavelength(self) -> bool:
        return any(self.varies_with_wavelength(i) for i in self.fibers)

    def knots(self, i: int) -> List[Knot]:
        return list(self.fibers.get(int(i), []))

    def n_knots(self, i: int) -> int:
        return len(self.fibers.get(int(i), []))

    def at(self, i: int, col: float) -> Tuple[float, float, float]:
        """``(centre, lower, upper)`` of fiber ``i`` at dispersion column ``col``."""
        c, lo, hi = self.bounds(i, np.array([float(col)]))
        return float(c[0]), float(lo[0]), float(hi[0])

    def bounds(self, i: int, cols: np.ndarray):
        """Arrays ``(centre, lower, upper)`` over ``cols`` for fiber ``i``."""
        cols = np.asarray(cols, float)
        k = self.fibers.get(int(i))
        if not k:
            return (np.zeros_like(cols), np.full_like(cols, self.lower),
                    np.full_like(cols, self.upper))
        if len(k) == 1 and k[0][0] is None:
            _, c, lo, hi = k[0]
            return np.full_like(cols, c), np.full_like(cols, lo), np.full_like(cols, hi)
        kk = sorted((float(x), c, lo, hi) for x, c, lo, hi in k)
        xs = np.array([x for x, *_ in kk])
        out = []
        for j in (1, 2, 3):
            v = np.array([t[j] for t in kk])
            out.append(np.interp(cols, xs, v))       # held constant beyond the ends
        return tuple(out)

    # -- edits -----------------------------------------------------------
    @staticmethod
    def _check(centre, lower, upper):
        centre, lower, upper = float(centre), float(lower), float(upper)
        if not (np.isfinite(centre) and np.isfinite(lower) and np.isfinite(upper)):
            raise ValueError("aperture values must be finite")
        if lower >= 0 or upper <= 0:
            raise ValueError(f"aperture needs lower < 0 < upper (got {lower}, {upper})")
        return centre, lower, upper

    def _check_fiber(self, i):
        i = int(i)
        if not 0 <= i < self.nfib:
            raise IndexError(f"fiber index {i} outside 0..{self.nfib - 1}")
        return i

    def set_uniform(self, i: int, centre: float, lower: float, upper: float) -> None:
        """One aperture for fiber ``i`` at every wavelength (replaces any knots)."""
        i = self._check_fiber(i)
        self.fibers[i] = [(None,) + self._check(centre, lower, upper)]

    def set_knot(self, i: int, col: float, centre: float, lower: float, upper: float) -> None:
        """Insert or replace the knot of fiber ``i`` at ``col`` (merging knots closer
        than :data:`_KNOT_MERGE_PX`). A fiber that was uniform keeps its old values
        as the starting point for other columns only through this new knot, i.e.
        the first knot defines the whole fiber until more are added."""
        i = self._check_fiber(i)
        col = float(col)
        vals = self._check(centre, lower, upper)
        k = [t for t in self.fibers.get(i, []) if t[0] is not None
             and abs(float(t[0]) - col) > _KNOT_MERGE_PX]
        if len(k) >= MAX_KNOTS:
            raise ValueError(f"fiber {i + 1} already has {MAX_KNOTS} wavelength knots")
        k.append((col,) + vals)
        self.fibers[i] = sorted(k, key=lambda t: t[0])

    def remove_knot(self, i: int, col: float) -> bool:
        i = self._check_fiber(i)
        k = self.fibers.get(i, [])
        keep = [t for t in k if t[0] is None or abs(float(t[0]) - float(col)) > _KNOT_MERGE_PX]
        changed = len(keep) != len(k)
        if keep:
            self.fibers[i] = keep
        else:
            self.fibers.pop(i, None)
        return changed

    def flatten(self, i: int, col: Optional[float] = None) -> None:
        """Make fiber ``i`` the same at all wavelengths: the values at ``col`` (or
        at its middle knot when ``col`` is None) become its single aperture."""
        i = self._check_fiber(i)
        if i not in self.fibers:
            return
        k = self.fibers[i]
        if col is None:
            cols = [t[0] for t in k if t[0] is not None]
            col = float(np.median(cols)) if cols else 0.0
        c, lo, hi = self.at(i, col)
        self.fibers[i] = [(None, c, lo, hi)]

    def flatten_all(self, col: Optional[float] = None) -> None:
        for i in list(self.fibers):
            self.flatten(i, col)

    def reset(self, i: Optional[int] = None) -> None:
        """Drop the entry of fiber ``i`` (or every entry) -> default pair."""
        if i is None:
            self.fibers.clear()
        else:
            self.fibers.pop(self._check_fiber(i), None)

    def copy(self) -> "ApertureSet":
        a = ApertureSet(self.nfib, self.lower, self.upper)
        a.fibers = {i: list(k) for i, k in self.fibers.items()}
        a.excluded = set(self.excluded)
        return a

    # -- tables ----------------------------------------------------------
    def rows(self) -> List[Tuple[int, float, float, float, float]]:
        """``(fiber_1based, col_or_-1, centre, lower, upper)`` for every knot."""
        out = []
        for i in sorted(self.fibers):
            for col, c, lo, hi in self.fibers[i]:
                out.append((i + 1, -1.0 if col is None else float(col), c, lo, hi))
        return out

    def template_rows(self):
        """One row per fiber (uniform fibers filled with the defaults) -- the
        starting point for a user-edited table."""
        out = []
        for i in range(self.nfib):
            k = self.fibers.get(i)
            if not k:
                out.append((i + 1, -1.0, 0.0, self.lower, self.upper))
            else:
                for col, c, lo, hi in k:
                    out.append((i + 1, -1.0 if col is None else float(col), c, lo, hi))
        return out

    def to_text(self, template: bool = False) -> str:
        rows = self.template_rows() if template else self.rows()
        lines = ["# fibra extraction apertures",
                 f"# defaults: lower {self.lower:g}  upper {self.upper:g}  (fibers absent from this table use them)",
                 "# fiber: 1-based; col: dispersion column of the knot, -1 = all wavelengths;",
                 "# centre: offset from the trace (px); lower < 0 < upper: bounds from the shifted centre (px)",
                 "# symmetric alternative: 4 columns  fiber, col, centre, half",
                 "# a row 'fiber, exclude' masks that fiber in the extracted spectra",
                 "fiber,col,centre,lower,upper"]
        for f, col, c, lo, hi in rows:
            lines.append(f"{f},{col:g},{c:.3f},{lo:.3f},{hi:.3f}")
        for i in sorted(self.excluded):
            lines.append(f"{i + 1},exclude")
        return "\n".join(lines) + "\n"

    def load_text(self, text: str, *, replace: bool = True) -> int:
        """Parse a table (see module docstring). Returns the number of knots read.
        ``replace=False`` merges into the existing entries."""
        new: Dict[int, List[Knot]] = {}
        excl = set()
        names = None
        n = 0
        for ln, raw in enumerate(text.splitlines(), start=1):
            s = raw.split("#", 1)[0].strip()
            if not s:
                continue
            parts = [p.strip() for p in s.replace(";", ",").replace("\t", ",").split(",")]
            parts = [p for p in parts if p != ""] if "," in s else s.split()
            if len(parts) == 2 and _isnum(parts[0]) and parts[1].lower() in ("exclude", "excluded", "mask"):
                i = int(round(float(parts[0]))) - 1
                if not 0 <= i < self.nfib:
                    raise ValueError(f"aperture table line {ln}: fiber {parts[0]} outside 1..{self.nfib}")
                excl.add(i)
                n += 1
                continue
            if names is None and any(not _isnum(p) for p in parts):
                names = [p.lower() for p in parts]           # header line
                continue
            vals = [float(p) for p in parts]
            if names:
                d = dict(zip(names, vals))
                fib = d.get("fiber", d.get("fibre", d.get("aperture")))
                col = d.get("col", d.get("column", d.get("x", -1.0)))
                cen = d.get("centre", d.get("center", d.get("shift", 0.0)))
                if "half" in d or "halfwidth" in d or "width" in d:
                    h = d.get("half", d.get("halfwidth", d.get("width", 0.0) / 2.0))
                    lo, hi = -abs(h), abs(h)
                else:
                    lo, hi = d.get("lower"), d.get("upper")
                if fib is None or lo is None or hi is None:
                    raise ValueError(f"aperture table line {ln}: need fiber and lower/upper or half")
            else:
                if len(vals) == 5:
                    fib, col, cen, lo, hi = vals
                elif len(vals) == 4:
                    fib, col, cen, h = vals
                    lo, hi = -abs(h), abs(h)
                elif len(vals) == 3:
                    fib, lo, hi = vals; col, cen = -1.0, 0.0
                else:
                    raise ValueError(f"aperture table line {ln}: expected 3, 4 or 5 numbers, got {len(vals)}")
            i = int(round(fib)) - 1
            if not 0 <= i < self.nfib:
                raise ValueError(f"aperture table line {ln}: fiber {int(fib)} outside 1..{self.nfib}")
            cen, lo, hi = self._check(cen, lo, hi)
            key = None if col is None or col < 0 else float(col)
            new.setdefault(i, []).append((key, cen, lo, hi))
            n += 1
        for i, k in new.items():
            uni = [t for t in k if t[0] is None]
            per = sorted([t for t in k if t[0] is not None], key=lambda t: t[0])
            if per and uni:
                raise ValueError(f"fiber {i + 1}: mixes an all-wavelength row (col -1) with knots")
            if len(per) > MAX_KNOTS:
                raise ValueError(f"fiber {i + 1}: {len(per)} knots exceed the limit of {MAX_KNOTS}")
            new[i] = per if per else uni[-1:]
        if replace:
            self.fibers = new
            self.excluded = excl
        else:
            self.fibers.update(new)
            self.excluded |= excl
        return n

    def write(self, path: str, template: bool = False) -> str:
        with open(path, "w") as fh:
            fh.write(self.to_text(template=template))
        return path

    @classmethod
    def read(cls, path: str, nfib: int, lower: float, upper: float) -> "ApertureSet":
        a = cls(nfib, lower, upper)
        with open(path) as fh:
            a.load_text(fh.read())
        return a

    @classmethod
    def from_config(cls, p, nfib: int, *, base_dir: str = "") -> "ApertureSet":
        """Build from an ``ExtractParams``: the slider defaults plus the optional
        ``aperture_file`` table (resolved against ``base_dir`` when relative)."""
        a = cls(nfib, float(p.lower), float(p.upper))
        path = str(getattr(p, "aperture_file", "") or "").strip()
        if path:
            if not os.path.isabs(path) and base_dir:
                cand = os.path.join(base_dir, path)
                path = cand if os.path.exists(cand) else path
            if not os.path.exists(path):
                raise FileNotFoundError(f"extract.aperture_file not found: {path!r}")
            with open(path) as fh:
                a.load_text(fh.read())
        return a

    def summary(self) -> str:
        ex = (f"; {len(self.excluded)} excluded: "
              + ", ".join(str(i + 1) for i in sorted(self.excluded)[:20])) if self.excluded else ""
        if not self.fibers:
            return f"uniform aperture {self.lower:g}..{self.upper:g} px on all {self.nfib} fibers{ex}"
        nvar = sum(1 for i in self.fibers if self.varies_with_wavelength(i))
        nk = sum(len(k) for k in self.fibers.values())
        return (f"{len(self.fibers)} of {self.nfib} fibers with their own aperture "
                f"({nvar} varying with wavelength, {nk} knots); others {self.lower:g}..{self.upper:g} px{ex}")


def _isnum(s: str) -> bool:
    try:
        float(s); return True
    except ValueError:
        return False


# ---------------------------------------------------------------------------
# geometry used by the extraction
# ---------------------------------------------------------------------------
def aperture_bounds(coeffs, cols, lower: float, upper: float, *,
                    clip_neighbours: bool = True,
                    apertures: Optional[ApertureSet] = None):
    """Per-fiber, per-column aperture geometry.

    Returns ``(centre, lo, hi)``, each ``(nfib, len(cols))``: the aperture centre in
    detector rows (trace plus the per-fiber centre offset) and the bounds as
    offsets from that centre. With ``clip_neighbours`` each bound is limited to
    the midpoint to the neighbouring centre *in that column*, so packed fibers
    never overlap even where traces converge or an aperture was widened by hand.
    """
    coeffs = np.asarray(coeffs, float)
    cols = np.asarray(cols, float)
    nfib = len(coeffs)
    ncol = cols.size
    trace = np.array([np.polyval(c, cols) for c in coeffs]) if nfib else np.zeros((0, ncol))
    cen = trace.copy()
    lo = np.full((nfib, ncol), float(lower))
    hi = np.full((nfib, ncol), float(upper))
    if apertures is not None and not apertures.is_uniform():
        for i in apertures.fibers:
            if 0 <= i < nfib:
                c, l_, h_ = apertures.bounds(i, cols)
                cen[i] = trace[i] + c
                lo[i], hi[i] = l_, h_
    if clip_neighbours and nfib > 1:
        order = np.argsort(cen[:, ncol // 2])
        s = cen[order]                                   # (nfib, ncol) sorted by position
        left = np.empty_like(s); right = np.empty_like(s)
        left[0] = np.inf; left[1:] = 0.5 * (s[1:] - s[:-1])
        right[-1] = np.inf; right[:-1] = 0.5 * (s[1:] - s[:-1])
        lo_s = np.maximum(lo[order], -left)
        hi_s = np.minimum(hi[order], right)
        lo[order] = lo_s; hi[order] = hi_s
    return cen, lo, hi
