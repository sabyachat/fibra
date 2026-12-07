# Per-fiber apertures and aperture-loss correction (Nov 2026)

New: `fibra/core/aperture.py`, `fibra/core/aploss.py`, `fibra/tests/test_apertures.py`.
Changed: `core/extract.py`, `gui/extract_gui.py`, `config.py` (ExtractParams), `pipeline.py`,
`provenance.py`, `cli.py` (`fibra apertures`), `gui/app.py` (file pickers), `helpsys.py`,
`HOW_TO_RUN.md` (extract section), `README.md`.

## Apertures
* Default: `extract.lower` / `extract.upper` on every fiber at every wavelength (unchanged;
  a uniform `ApertureSet` reproduces the previous extraction bit for bit).
* Per fiber: centre offset from the trace, asymmetric `lower < 0 < upper`; constant in
  wavelength or up to 50 knots `(column, centre, lower, upper)` with linear interpolation
  between knots. `clip_neighbours` is evaluated column by column.
* Extract tuner: `Edit apertures` (click to select, drag lower/upper edge or the middle;
  `symmetric` mirrors; Delete / r keys), `per-λ knots`, `Fiber: same at all λ`,
  `All: same at all λ`, `Load table…`, `Edit table…` (text window with Apply / Save as),
  `Reset aperture(s)`, `Pinhole profile…`. Apertures are written to `apertures.csv` in the
  output directory and referenced by `extract.aperture_file`.
* Table formats: `fiber, col, centre, lower, upper` (col −1 = all wavelengths) or the
  symmetric `fiber, col, centre, half`. `fibra apertures <config> [--symmetric] [--set]`
  writes a template with every fiber.
* Provenance: the table's content hash is part of the extract key, so an edited table
  re-keys extract and every later stage.

## Aperture-loss correction (`extract.aploss_*`)
* Profile source: pinhole frame (FITS) or saved model `.npz` (the cross-talk model: `P`
  per slit zone and dispersion bin). Zones and fiber positions come from the traces.
* Profiles are normalised; the central `aploss_ee` (98 %) of the integral defines the total
  light; the enclosed fraction of the fiber's aperture divides the flux (variance by its
  square). Per wavelength (bin-wise profiles, per-column bounds) for fibers whose aperture
  varies with wavelength, one value per fiber otherwise (`aploss_wavelength: auto`).
* Applied at extraction to science, standard, flat and arc, so flat-fielding and the
  sensitivity function see consistently corrected inputs. Header: `APLOSS`, `APLOSSEE`,
  `APLOSMED/MIN/MAX`, `APLOSWAV`, `APLOSSRC`; fractions written as `<frame>_apfrac.fits`.

## Tests
`python tests/test_apertures.py` (synthetic Gaussian fibers and pinhole; uniform equivalence,
asymmetric/offset/knot extraction against the analytic enclosed fraction, neighbour clipping,
table round trips and rejections, 98 % extent, correction recovery, modes, optimal method).
The real pinhole exposure, where one is used for the boxcar corrections, is set
in `extract.aploss_profile` (or `crosstalk.pinhole`).
