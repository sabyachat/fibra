"""
fibra.containers
-------------------
Typed data containers that form the spine of the pipeline.  Every container
carries, in addition to the science array, an explicit *variance* and *mask*
array and a small provenance log.  This is the key Tier-1 change relative to the
original scripts, which passed bare FITS arrays (and an accreting CSV) with no
threaded error model.

Containers
    Image2D   a detector frame              (ny, nx)
    RSS       row-stacked fiber spectra      (n_fiber, n_wave)
    Cube      reconstructed datacube         (n_wave, ny, nx)
    FiberMap  fiber -> sky position table

All FITS readers/writers use multi-extension files so that flux, inverse
variance, mask, wavelength and the fiber map travel together.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from astropy.io import fits
from astropy.table import Table


# ---------------------------------------------------------------------------
# Provenance helper
# ---------------------------------------------------------------------------
# extensions that accompany the spectra rather than hold them
AUX_EXTNAMES = {"IVAR", "VAR", "VARIANCE", "ERR", "ERROR", "SIGMA", "MASK", "BPM", "DQ",
                "WAVE", "WAVELENGTH", "FIBERMAP", "ARC", "COV", "COVAR", "COVARIANCE"}


def _hdu_label(hdul, k) -> str:
    name = str(hdul[k].name or "").strip()
    return f"{k}" + (f" {name}" if name and name != "PRIMARY" else "")


def fits_image_hdus(path_or_hdul):
    """The image HDUs of a FITS file that can hold spectra: ``[{'index',
    'name', 'shape', 'nframes'}]``, 2-D or 3-D, auxiliary extensions (IVAR,
    MASK, WAVE, FIBERMAP, ...) excluded. Reads headers only. ``nframes`` is the
    number of 2-D planes (1 for a 2-D image)."""
    own = not hasattr(path_or_hdul, "__getitem__") or isinstance(path_or_hdul, (str, bytes, os.PathLike))
    hdul = fits.open(path_or_hdul) if own else path_or_hdul
    try:
        out = []
        for k, h in enumerate(hdul):
            if not isinstance(h, (fits.PrimaryHDU, fits.ImageHDU, fits.CompImageHDU)):
                continue
            n = int(h.header.get("NAXIS", 0) or 0)
            if n < 2 or n > 3:
                continue
            name = str(h.name or "").strip().upper()
            if name in AUX_EXTNAMES:
                continue
            shape = tuple(int(h.header.get(f"NAXIS{i}", 0)) for i in range(n, 0, -1))
            if 0 in shape:
                continue
            out.append({"index": k, "name": name or ("PRIMARY" if k == 0 else ""), "shape": shape,
                        "nframes": shape[0] if n == 3 else 1})
        return out
    finally:
        if own:
            hdul.close()


def _match_hdu(hdul, ext):
    """HDU index for ``ext``: an index, or an EXTNAME (case ignored)."""
    e = str(ext).strip()
    if e.lstrip("-").isdigit():
        k = int(e)
        if not (0 <= k < len(hdul)):
            raise ValueError(f"extension {k} does not exist (the file has {len(hdul)} HDUs)")
        return k
    for k, h in enumerate(hdul):
        if str(h.name or "").strip().upper() == e.upper():
            return k
    raise ValueError(f"no extension named {e!r}")


def _pick_image_hdu(hdul, path, ext=None) -> int:
    base = os.path.basename(str(path))
    if ext not in (None, ""):
        try:
            return _match_hdu(hdul, ext)
        except ValueError as err:
            cands = fits_image_hdus(hdul)
            raise ValueError(f"{base}: {err}. Image HDUs: "
                             + ", ".join(f"{c['index']} {c['name']} {c['shape']}" for c in cands)) from None
    d0 = hdul[0].header.get("NAXIS", 0)
    if d0 == 2:
        return 0
    cands = fits_image_hdus(hdul)
    if len(cands) == 1:
        return cands[0]["index"]
    if not cands:
        raise ValueError(f"{base} holds no 2-D or 3-D image to read spectra from")
    raise ValueError(f"{base} has no spectra in its primary HDU and {len(cands)} image "
                     f"extensions: " + ", ".join(f"{c['index']} {c['name']} {c['shape']}" for c in cands)
                     + ". Choose one (the 'ext' setting, e.g. combine.ext).")


def fibermap_from_hdul(hdul):
    """The FIBERMAP extension of an open FITS file as a :class:`FiberMap`, or None."""
    if "FIBERMAP" not in hdul:
        return None
    t = Table(hdul["FIBERMAP"].data)
    cd = hdul["FIBERMAP"].header.get("COREDIAM", 1.0)
    is_sky = np.asarray(t["is_sky"]).astype(bool) if "is_sky" in t.colnames else None
    reserved = {"trace", "sky_x", "sky_y", "is_sky"}
    extra = {c: np.asarray(t[c]) for c in t.colnames if c not in reserved}
    return FiberMap(trace=np.asarray(t["trace"]).astype(int),
                    sky_x=np.asarray(t["sky_x"]).astype(float),
                    sky_y=np.asarray(t["sky_y"]).astype(float),
                    core_diameter=cd, is_sky=is_sky, extra=extra)


def _stamp(header: fits.Header, message: str) -> None:
    """Append a provenance record to a FITS header (idempotent-ish)."""
    header.add_history(f"fibra: {message}")


def _ivar_from_var(var: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if var is None:
        return None
    with np.errstate(divide="ignore", invalid="ignore"):
        ivar = np.where((var > 0) & np.isfinite(var), 1.0 / var, 0.0)
    return ivar


def _var_from_ivar(ivar: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if ivar is None:
        return None
    with np.errstate(divide="ignore", invalid="ignore"):
        var = np.where((ivar > 0) & np.isfinite(ivar), 1.0 / ivar, np.inf)
    return var


# ---------------------------------------------------------------------------
# FiberMap
# ---------------------------------------------------------------------------
@dataclass
class FiberMap:
    """Mapping from fiber/trace id to focal-plane (sky) coordinates.

    Attributes
    ----------
    trace : (n_fiber,) int      1-based fiber identifiers (IRAF convention).
    sky_x, sky_y : (n_fiber,)    focal-plane coordinates, arcsec.
    core_diameter : float or (n_fiber,)   fiber core diameter, arcsec.
    is_sky : (n_fiber,) bool or None       sky-fiber flag (for sky subtraction).
    extra : dict of named columns carried verbatim (e.g. relative_throughput).
    """

    trace: np.ndarray
    sky_x: np.ndarray
    sky_y: np.ndarray
    core_diameter: float = 1.0
    is_sky: Optional[np.ndarray] = None
    extra: dict = field(default_factory=dict)

    @property
    def n_fiber(self) -> int:
        return len(self.trace)

    def sky_mask(self) -> np.ndarray:
        """Boolean sky-fiber flag of length ``n_fiber``.

        Precedence: the explicit ``is_sky`` array if present; otherwise a
        ``Type`` column (``== 'sky'``, case-insensitive) carried in ``extra`` --
        which survives an RSS round-trip even when the boolean ``is_sky`` column
        does not; otherwise all-``False``.  This keeps sky detection tied to the
        fiber map itself rather than to any hard-coded per-instrument trace list.
        """
        n = len(np.asarray(self.trace))
        if self.is_sky is not None:
            arr = np.asarray(self.is_sky, bool)
            if arr.size == n:
                return arr
        for key in ("Type", "type", "TYPE", "kind", "class"):
            col = (self.extra or {}).get(key)
            if col is not None:
                col = np.asarray(col)
                if col.size == n:
                    return np.array([str(v).strip().lower() == "sky" for v in col], bool)
        return np.zeros(n, bool)

    @classmethod
    def from_csv(cls, path: str) -> "FiberMap":
        t = Table.read(path, format="csv")
        cols = {c.lower(): c for c in t.colnames}

        def pick(*names, default=None):
            for n in names:
                if n in cols:
                    return np.asarray(t[cols[n]])
            return default

        trace = pick("trace").astype(int)
        sky_x = pick("sky_x", "x").astype(float)
        sky_y = pick("sky_y", "y").astype(float)
        is_sky = None
        if "is_sky" in cols:
            is_sky = np.asarray(t[cols["is_sky"]]).astype(bool)
        elif "type" in cols:
            # many fiber maps flag sky fibers via a 'Type' column (object/sky/...)
            # rather than a boolean is_sky; honour it so sky fibers are recognised.
            is_sky = np.array([str(v).strip().lower() == "sky"
                               for v in t[cols["type"]]], bool)
        reserved = {"trace", "sky_x", "x", "sky_y", "y", "is_sky"}
        extra = {c: np.asarray(t[c]) for c in t.colnames if c.lower() not in reserved}
        return cls(trace=trace, sky_x=sky_x, sky_y=sky_y, is_sky=is_sky, extra=extra)

    def to_table(self) -> Table:
        lens = {"trace": np.atleast_1d(self.trace).size,
                "sky_x": np.atleast_1d(self.sky_x).size,
                "sky_y": np.atleast_1d(self.sky_y).size}
        if self.is_sky is not None:
            lens["is_sky"] = np.atleast_1d(self.is_sky).size
        for k, v in self.extra.items():
            lens[k] = np.atleast_1d(v).size
        if len(set(lens.values())) > 1:
            raise ValueError(
                f"fiber-map columns have different lengths {lens}; every column "
                f"must have one entry per fiber. A mixed set usually means a map "
                f"was stacked or renumbered against a different number of rows.")
        t = Table()
        t["trace"] = self.trace
        t["sky_x"] = self.sky_x
        t["sky_y"] = self.sky_y
        if self.is_sky is not None:
            t["is_sky"] = self.is_sky
        for k, v in self.extra.items():
            t[k] = v
        return t

    def as_bintable_hdu(self) -> fits.BinTableHDU:
        hdu = fits.BinTableHDU(self.to_table().as_array(), name="FIBERMAP")
        cd = np.atleast_1d(self.core_diameter)
        hdu.header["COREDIAM"] = (float(cd.flat[0]), "fiber core diameter [arcsec]")
        return hdu


# ---------------------------------------------------------------------------
# Image2D
# ---------------------------------------------------------------------------
@dataclass
class Image2D:
    """A detector frame with variance and mask (mask True == bad/flagged)."""

    data: np.ndarray
    var: Optional[np.ndarray] = None
    mask: Optional[np.ndarray] = None
    header: fits.Header = field(default_factory=fits.Header)

    def __post_init__(self):
        self.data = np.asarray(self.data, dtype=float)
        if self.var is not None:
            self.var = np.asarray(self.var, dtype=float)
        if self.mask is not None:
            self.mask = np.asarray(self.mask, dtype=bool)

    @property
    def shape(self):
        return self.data.shape

    @property
    def ivar(self) -> Optional[np.ndarray]:
        return _ivar_from_var(self.var)

    def log(self, message: str) -> "Image2D":
        _stamp(self.header, message)
        return self

    @classmethod
    def read(cls, path: str, ext: int = 0) -> "Image2D":
        with fits.open(path) as hdul:
            data = hdul[ext].data
            hdr = hdul[ext].header
            if data is None:  # fall back to first image HDU
                for j, h in enumerate(hdul):
                    if h.data is not None and np.ndim(h.data) >= 2:
                        data, hdr, ext = h.data, h.header, j
                        break
            hdr = hdr.copy()
            # MEF products (e.g. SALT) keep the observation metadata in the
            # PRIMARY header while the data live in an extension. Losing these
            # cards silently breaks fluxcal (EXPTIME/AIRMASS default to 1.0)
            # and the celestial WCS (RA/DEC), so inherit any that are missing.
            if ext != 0:
                p = hdul[0].header
                for k in ("EXPTIME", "EXPOSURE", "TELAPSE", "AIRMASS", "SECZ",
                          "ZD", "OBJECT", "RA", "DEC", "EQUINOX", "DATE-OBS",
                          "TIME-OBS", "UTC-OBS", "MJD-OBS", "JD", "INSTRUME",
                          "OBSERVAT", "PROPID"):
                    if k not in hdr and k in p:
                        hdr[k] = (p[k], p.comments[k])
            var = hdul["IVAR"].data if "IVAR" in hdul else None
            var = _var_from_ivar(var)
            mask = hdul["MASK"].data.astype(bool) if "MASK" in hdul else None
        return cls(data=np.asarray(data, float), var=var, mask=mask, header=hdr)

    def write(self, path: str) -> None:
        hdus = [fits.PrimaryHDU(self.data, header=self.header)]
        if self.var is not None:
            hdus.append(fits.ImageHDU(self.ivar, name="IVAR"))
        if self.mask is not None:
            hdus.append(fits.ImageHDU(self.mask.astype(np.uint8), name="MASK"))
        fits.HDUList(hdus).writeto(path, overwrite=True)


# ---------------------------------------------------------------------------
# RSS  (row-stacked spectra)
# ---------------------------------------------------------------------------
@dataclass
class RSS:
    """Row-stacked fiber spectra (n_fiber, n_wave) with variance and mask."""

    flux: np.ndarray
    var: Optional[np.ndarray] = None
    mask: Optional[np.ndarray] = None
    wavelength: Optional[np.ndarray] = None     # (n_wave,) or (n_fiber, n_wave)
    fibermap: Optional[FiberMap] = None
    header: fits.Header = field(default_factory=fits.Header)

    def __post_init__(self):
        self.flux = np.asarray(self.flux, dtype=float)
        if self.flux.ndim == 1:
            self.flux = self.flux[None, :]
        if self.var is not None:
            self.var = np.asarray(self.var, dtype=float)
        if self.mask is not None:
            self.mask = np.asarray(self.mask, dtype=bool)

    @property
    def n_fiber(self):
        return self.flux.shape[0]

    @property
    def n_wave(self):
        return self.flux.shape[1]

    @property
    def ivar(self):
        return _ivar_from_var(self.var)

    def wave_axis(self, fiber: int = 0) -> Optional[np.ndarray]:
        if self.wavelength is None:
            # derive from a linear WCS if present
            h = self.header
            # a detector's own pixel keywords (CTYPE1 = PIXEL, CRVAL1 = 1,
            # CDELT1 = 1) are not a wavelength solution: an extracted but
            # uncalibrated RSS must report NO wavelength, or products built
            # from it claim pixel indices are Angstrom
            ct1 = str(h.get("CTYPE1", "")).strip().upper()
            if ct1 in ("PIXEL", "PIX") or ct1.startswith(("RA-", "DEC-", "RA--", "DEC-")):
                return None
            if "CRVAL1" in h and ("CDELT1" in h or "CD1_1" in h):
                cdelt = h.get("CDELT1", h.get("CD1_1", 1.0))
                crpix = h.get("CRPIX1", 1.0)
                grid = h["CRVAL1"] + (np.arange(self.n_wave) - (crpix - 1)) * cdelt
                if str(h.get("CTYPE1", "")).upper().startswith("LOG"):
                    return 10.0 ** grid          # wavecal log-rectified convention
                return grid
            return None
        return self.wavelength if self.wavelength.ndim == 1 else self.wavelength[fiber]

    def log(self, message: str) -> "RSS":
        _stamp(self.header, message)
        return self

    @classmethod
    def read(cls, path: str, ext=None) -> "RSS":
        """Read an RSS. The spectra are in the primary HDU of fibra products;
        ``ext`` (an HDU index or EXTNAME) selects another image HDU. When the
        primary HDU holds no 2-D image and ``ext`` is not given, the single
        2-D image extension is used, and a file with several is refused with
        their list (see :func:`fits_image_hdus`)."""
        with fits.open(path) as hdul:
            k = _pick_image_hdu(hdul, path, ext)
            flux = np.asarray(hdul[k].data, float)
            if flux.ndim != 2:
                raise ValueError(f"{os.path.basename(str(path))}[{_hdu_label(hdul, k)}] holds a "
                                 f"{flux.ndim}-D image {flux.shape}; an RSS is 2-D (fibers x "
                                 f"wavelength). For a stack of frames use fibra.core.combine."
                                 f"read_exposures, which reads each plane as a frame.")
            hdr = hdul[k].header.copy()
            if k != 0:
                for card in ("OBJECT", "EXPTIME", "DATE-OBS", "AIRMASS"):
                    if card not in hdr and card in hdul[0].header:
                        hdr[card] = hdul[0].header[card]

            def _aux(name):
                if name in hdul and hdul[name].data is not None and np.shape(hdul[name].data) == flux.shape:
                    return hdul[name].data
                return None
            iv = _aux("IVAR")
            var = _var_from_ivar(iv) if iv is not None else None
            if var is None and _aux("VAR") is not None:
                var = np.asarray(_aux("VAR"), float)
            mk = _aux("MASK")
            mask = mk.astype(bool) if mk is not None else None
            wavelength = None
            if "WAVE" in hdul and hdul["WAVE"].data is not None:
                w = np.asarray(hdul["WAVE"].data, float)
                if w.shape == flux.shape or w.shape == (flux.shape[1],):
                    wavelength = w
            fibermap = fibermap_from_hdul(hdul)
        return cls(flux=flux, var=var, mask=mask, wavelength=wavelength,
                   fibermap=fibermap, header=hdr)

    def write(self, path: str) -> None:
        hdus = [fits.PrimaryHDU(self.flux, header=self.header)]
        if self.var is not None:
            hdus.append(fits.ImageHDU(self.ivar, name="IVAR"))
        if self.mask is not None:
            hdus.append(fits.ImageHDU(self.mask.astype(np.uint8), name="MASK"))
        if self.wavelength is not None:
            hdus.append(fits.ImageHDU(np.asarray(self.wavelength, float), name="WAVE"))
        if self.fibermap is not None:
            hdus.append(self.fibermap.as_bintable_hdu())
        fits.HDUList(hdus).writeto(path, overwrite=True)


# ---------------------------------------------------------------------------
# Cube
# ---------------------------------------------------------------------------
def _sanitize_1d_wcs(hdr, wavelength, n):
    """Make a 1-D spectrum header tell the truth about its wavelength axis.

    The header is typically inherited from the parent 2-D frame, so its axis-2
    WCS and any stale axis-1 cards (raw spatial WCS, pre-rectification grids)
    describe the WRONG geometry. Axis-2 cards are stripped; when a wavelength
    array is available the axis-1 cards are restamped from it (LINEAR, or the
    wavecal 'LOG' convention for log-uniform grids); a non-uniform grid removes
    the axis-1 cards entirely rather than let the WCS lie.
    """
    for k in ("CRVAL2", "CRPIX2", "CDELT2", "CTYPE2", "CUNIT2",
              "CD1_2", "CD2_1", "CD2_2"):
        hdr.pop(k, None)
    if wavelength is None or np.asarray(wavelength).size != n:
        return
    w = np.asarray(wavelength, float)
    dw = np.diff(w)
    if w.size > 1 and np.all(dw > 0) and np.allclose(dw, dw[0], rtol=1e-6):
        hdr["CRVAL1"] = float(w[0])
        hdr["CDELT1"] = float(dw.mean())
        hdr["CRPIX1"] = 1.0
        hdr["CTYPE1"] = "LINEAR"
        hdr["CUNIT1"] = "Angstrom"
        hdr.pop("CD1_1", None)
    elif (w.size > 1 and np.all(w > 0)
          and np.allclose(np.diff(np.log10(w)), np.diff(np.log10(w))[0],
                          rtol=1e-6)):
        hdr["CRVAL1"] = float(np.log10(w[0]))
        hdr["CDELT1"] = float(np.diff(np.log10(w)).mean())
        hdr["CRPIX1"] = 1.0
        hdr["CTYPE1"] = "LOG"                  # matches the wavecal convention
        hdr["CUNIT1"] = "Angstrom"
        hdr.pop("CD1_1", None)
    else:                                      # non-uniform: don't let the WCS lie
        for k in ("CRVAL1", "CRPIX1", "CDELT1", "CTYPE1", "CD1_1"):
            hdr.pop(k, None)
        hdr["COMMENT"] = "non-uniform wavelength grid: see the WAVE extension"


@dataclass
class Spectrum:
    """A 1-D spectrum (flux vs wavelength) with variance and mask."""

    flux: np.ndarray
    wavelength: Optional[np.ndarray] = None
    var: Optional[np.ndarray] = None
    mask: Optional[np.ndarray] = None
    header: fits.Header = field(default_factory=fits.Header)

    def __post_init__(self):
        self.flux = np.asarray(self.flux, dtype=float).ravel()
        if self.var is not None:
            self.var = np.asarray(self.var, dtype=float).ravel()

    @property
    def ivar(self):
        return _ivar_from_var(self.var)

    def log(self, message: str) -> "Spectrum":
        _stamp(self.header, message)
        return self

    def write(self, path: str) -> None:
        hdr = self.header.copy()
        _sanitize_1d_wcs(hdr, self.wavelength, self.flux.size)
        hdus = [fits.PrimaryHDU(self.flux, header=hdr)]
        if self.var is not None:
            hdus.append(fits.ImageHDU(self.ivar, name="IVAR"))
        if self.wavelength is not None:
            hdus.append(fits.ImageHDU(np.asarray(self.wavelength, float), name="WAVE"))
        if self.mask is not None:
            hdus.append(fits.ImageHDU(np.asarray(self.mask, np.uint8), name="MASK"))
        fits.HDUList(hdus).writeto(path, overwrite=True)

    @classmethod
    def read(cls, path: str) -> "Spectrum":
        """Read a 1-D spectrum. The WAVE extension is authoritative when
        present; otherwise the primary-header WCS is used, honouring
        ``CTYPE1='LOG'`` (wavecal's log-rectified grids store log10 A there)."""
        with fits.open(path) as h:
            flux = np.squeeze(np.asarray(h[0].data, float))
            hdr = h[0].header.copy()
            wave = None
            var = None
            mask = None
            for ext in h[1:]:
                name = (ext.name or "").upper()
                if name == "MASK" and ext.data is not None:
                    mask = np.squeeze(np.asarray(ext.data)).astype(bool)
                if name == "WAVE" and ext.data is not None:
                    wave = np.squeeze(np.asarray(ext.data, float))
                elif name == "IVAR" and ext.data is not None:
                    iv = np.squeeze(np.asarray(ext.data, float))
                    with np.errstate(divide="ignore"):
                        var = np.where(iv > 0, 1.0 / np.where(iv > 0, iv, 1.0), np.inf)
            if wave is None and "CRVAL1" in hdr and ("CDELT1" in hdr or "CD1_1" in hdr):
                crval = float(hdr["CRVAL1"])
                cdelt = float(hdr.get("CDELT1", hdr.get("CD1_1", 1.0)))
                crpix = float(hdr.get("CRPIX1", 1.0))
                grid = crval + (np.arange(flux.size) - (crpix - 1)) * cdelt
                wave = 10.0 ** grid if str(hdr.get("CTYPE1", "")).upper().startswith("LOG") else grid
        # a WAVE extension is the truth: rewrite any stale inherited WCS cards
        # in the returned header so nothing downstream can resurrect them
        _sanitize_1d_wcs(hdr, wave, flux.size)
        return cls(flux=flux, wavelength=wave, var=var, mask=mask, header=hdr)


@dataclass
class Cube:
    """Reconstructed datacube (n_wave, ny, nx) with an inverse-variance cube."""

    flux: np.ndarray
    ivar: Optional[np.ndarray] = None
    wavelength: Optional[np.ndarray] = None
    header: fits.Header = field(default_factory=fits.Header)
    arc: Optional[np.ndarray] = None            # arc cube on the SAME grid, same shape as flux

    def __post_init__(self):
        self.flux = np.asarray(self.flux, dtype=float)
        if self.ivar is not None:
            self.ivar = np.asarray(self.ivar, dtype=float)
        if self.arc is not None:
            self.arc = np.asarray(self.arc, dtype=float)

    @property
    def shape(self):
        return self.flux.shape

    def log(self, message: str) -> "Cube":
        _stamp(self.header, message)
        return self

    def write(self, path: str, *, write_variance: bool = True,
              write_error: bool = False) -> None:
        """Write the cube. IVAR is always written when present; ``write_variance``
        adds an explicit VAR extension and ``write_error`` an ERR (sigma) one,
        because most downstream tools look for a variance or error cube by name
        and do not recognise inverse variance."""
        hdus = [fits.PrimaryHDU(self.flux, header=self.header)]
        if self.ivar is not None:
            iv = np.asarray(self.ivar, float)
            hdus.append(fits.ImageHDU(iv, name="IVAR"))
            if write_variance or write_error:
                with np.errstate(divide="ignore", invalid="ignore"):
                    var = np.where(iv > 0, 1.0 / iv, np.nan)
                if write_variance:
                    h = fits.ImageHDU(var, name="VAR")
                    h.header["BUNIT"] = (str(self.header.get("BUNIT", "")) + "**2",
                                         "variance = 1/IVAR")
                    hdus.append(h)
                if write_error:
                    h = fits.ImageHDU(np.sqrt(var), name="ERR")
                    h.header["BUNIT"] = (str(self.header.get("BUNIT", "")),
                                         "1-sigma error = sqrt(1/IVAR)")
                    hdus.append(h)
        if self.arc is not None:
            arr = np.asarray(self.arc, float)
            if arr.shape != np.asarray(self.flux, float).shape:
                raise ValueError(
                    f"the ARC extension must be a cube on the same grid as the "
                    f"flux: got {arr.shape} vs {np.asarray(self.flux).shape}. A "
                    f"1-D or mis-shaped arc means it was not built through "
                    f"rss_to_cube on the science grid.")
            h = fits.ImageHDU(arr, name="ARC")
            h.header["BUNIT"] = ("electron", "arc lamp counts, same grid as SCI")
            hdus.append(h)
        if self.wavelength is not None:
            hdus.append(fits.ImageHDU(np.asarray(self.wavelength, float), name="WAVE"))
        fits.HDUList(hdus).writeto(path, overwrite=True)
