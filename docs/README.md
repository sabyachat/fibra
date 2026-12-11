# fibra manuals

| Manual | File | Describes | Built from |
|---|---|---|---|
| Beginner's Guide | [`manuals/FIBRA_Beginners_Guide.pdf`](manuals/FIBRA_Beginners_Guide.pdf) | fibra 0.2.10 GUI and concepts | [`build_guide.py`](build_guide.py), figures by [`make_figures.py`](make_figures.py) into [`figures/`](figures) |
| User Manual | [`manuals/fibra_user_manual.pdf`](manuals/fibra_user_manual.pdf) | fibra 0.2.10: every stage, equation and parameter, measured on the practice set | [`user_manual/`](user_manual) |
| Practice Manual | [`manuals/fibra_practice_manual.pdf`](manuals/fibra_practice_manual.pdf), interactive [`manuals/fibra_practice_manual.html`](manuals/fibra_practice_manual.html) | fibra 0.2.10, practice set MaNGA 12510-9102 | [`practice_manual/`](practice_manual) |
| Reduction Studio (interactive) | [`manuals/fibra_reduction_studio.html`](manuals/fibra_reduction_studio.html) | fibra 0.2.10, practice set | [`reduction_studio/`](reduction_studio) |

The HTML manuals are self-contained pages: download them and open them in a
browser. The Practice Manual and the Reduction Studio work on the practice
data set (SMI-300 on SALT RSS, MaNGA 12510-9102, 2026-04-25), which is
distributed separately because of its size (about 50 MB). The answers of the
Practice Manual are fibra 0.2.10 runs of the practice set with its
`practice.yaml` (which sets `traceflex.apply: auto`, so every run takes the
same decision).

## Rebuilding

All scripts run from the repository root or from their own folder. The order
matters, because later builds read the data of earlier ones.

1. **Practice set.** `fibra run practice.yaml --target standard`, then
   `--target science`, in the practice folder.
2. **Practice Manual data.**
   `FIBRA_PRACTICE=/path/to/fibra_practice python docs/practice_manual/build_data.py`
   runs fibra's own functions on the practice set and on the products of
   step 1, and writes `docs/practice_manual/data/` (a part per section in
   `data/parts/`, then `answers.json`, `manual_data.json`, `expected.json`,
   `params.json` and `skyruns/skyruns.json`). Sections can be rebuilt alone
   (`build_data.py sky answers`); `timing` reruns the science target twice in
   a scratch copy to time it.
3. **Practice Manual.** `python docs/practice_manual/build_html.py` and
   `python docs/practice_manual/build_pdf.py` (XeLaTeX). The text is
   [`practice_manual/content.py`](practice_manual/content.py); every number
   in it is a `{{key|fmt}}` placeholder filled from `data/answers.json`, and a
   missing value stops the build. The explorers are
   [`practice_manual/app.js`](practice_manual/app.js) (the browser ports of
   fibra's computations come first in that file) and
   [`practice_manual/style.css`](practice_manual/style.css).
4. **User Manual.** `bash docs/user_manual/run_sweeps.sh` measures the effect
   of the parameters on the practice set (`user_manual/data/sw_*.json`);
   `python docs/user_manual/um_figures.py` draws the figures and
   `python docs/user_manual/build.py` fills the placeholders of
   `user_manual/tex/*.tex` and runs XeLaTeX. Every parameter needs an entry in
   `pdoc_a.py` to `pdoc_d.py` (the build stops otherwise).
5. **Reduction Studio.** `python docs/reduction_studio/export_data.py`
   (needs the User Manual build), `node docs/reduction_studio/render_math.cjs`
   (KaTeX, `npm install` in that folder), then
   `python docs/reduction_studio/build_studio.py`.
6. **Beginner's Guide.** `python docs/make_figures.py` then
   `python docs/build_guide.py` (needs `fpdf2` and the DejaVu fonts).

The build scripts find their inputs through environment variables:

| Variable | Default | Location |
|---|---|---|
| `FIBRA_SRC` | the repository root | the fibra checkout |
| `FIBRA_PRACTICE` | `fibra_practice` | the practice data set (with `practice.yaml` and the products of step 1) |
| `FIBRA_PRACTICE_MANUAL` | `docs/practice_manual` | the Practice Manual sources and data |
| `FIBRA_USER_MANUAL` | `docs/user_manual` | the User Manual sources |

The PDFs use TeX Gyre Pagella and Heros, and Noto Sans Mono where it is
installed (DejaVu Sans Mono otherwise).

Data credit: SALT programme 2024-2-COM-002 (SMI-300 commissioning). Please
acknowledge the Southern African Large Telescope when using these data.
