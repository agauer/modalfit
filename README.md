# ModalFit

A web application for model prediction and refinement across five
characterization techniques on a shared slab-model description of a sample:

- **SE** — Spectroscopic Ellipsometry
- **SPR** — Surface Plasmon Resonance
- **QCM** — Quartz Crystal Microbalance
- **XRR** — X-ray Reflectometry
- **NR** — Neutron Reflectometry

You can load a slab model (JSON, produced by `slab_model_builder.py`), swap in
a standard substrate (Si wafer, QCM sensor variants, Au-coated fused silica)
without disturbing your deposited film layers, overlay experimental data, see
live chi-squared, toggle which parameters are free, and refine a single
technique or co-refine any subset of them together with a choice of five
optimization algorithms. A DataFed integration lets you pull all
technique-tagged experiment data for a sample by Sample ID (typed or scanned
from a QR code).

### Physics backends

Each technique's forward model is delegated to a purpose-built package,
rather than reimplemented from scratch:

| Technique | Package | What it computes |
|---|---|---|
| **SE** | [`refellips`](https://github.com/refnx/refellips) | Ψ/Δ from a multilayer optical-dispersion stack (transfer-matrix ellipsometry), same modeling family as `refnx`. |
| **SPR** | [`PyMoosh`](https://github.com/AnMoreau/PyMoosh) | R(angle) via a rigorous scattering-matrix electromagnetic solver, used here in a Kretschmann prism-coupling geometry. |
| **QCM** | none — implemented directly in `physics.py` | Butterworth-Van Dyke / small-load-approximation acoustic multilayer model (Δf, ΔΓ per overtone) built from `numpy`/`scipy` directly; there isn't an off-the-shelf Python QCM package this app depends on. |
| **XRR** | [`refnx`](https://github.com/refnx/refnx) | R(Q) via the Abelès/Parratt matrix method, with optional footprint correction (`ReflectModelTL`) when available. |
| **NR** | [`refnx`](https://github.com/refnx/refnx) | Same reflectometry engine as XRR (X-ray and neutron reflectivity share the same matrix-method physics; the difference is SLD source and Q-range conventions), including optional `MaterialSLD` composition-derived SLD. |

Two more packages sit underneath the app rather than any one technique:

- [`scipy.optimize`](https://docs.scipy.org/doc/scipy/reference/optimize.html)
  supplies four of the five refinement algorithms (`L-BFGS-B`,
  `Nelder-Mead`, `Differential Evolution`, `Basin-Hopping`); the fifth,
  `DREAM (emcee)`, uses [`emcee`](https://emcee.readthedocs.io/) for MCMC
  sampling, with [`corner`](https://corner.readthedocs.io/) available for
  posterior corner plots.
- [`periodictable`](https://periodictable.readthedocs.io/) resolves chemical
  formulas (via each layer's `molecular.formula`) to X-ray/neutron SLD when a
  model uses composition-derived SLD instead of a manually entered value.

`refnx`/`refellips` and `PyMoosh` are required for any XRR/NR/SE and SPR
prediction respectively — QCM has no such dependency and works with just
`numpy`/`scipy`. `emcee`/`corner` are only needed for the "DREAM (emcee)"
optimizer, and `periodictable` only when a model leans on composition-derived
SLD rather than manually entered SLD values.

---

## 1. Install

```bash
cd modalfit
pip install -r requirements.txt
```

`refnx`, `refellips`, and `PyMoosh` are required for every prediction. `emcee`/`corner` are only
needed for the "DREAM (emcee)" optimizer. `datafed` is only needed for the
DataFed panel. `opencv-python`/`Pillow` are only needed for the "Scan QR"
button — without them you can still type a Sample ID by hand.

## 2. Run

```bash
python server.py
```

This starts the server **and automatically opens your default browser** to
the app (like `refl1d`'s launcher) — there's nothing to click or copy/paste.
If you don't want that (e.g. running headless on a remote lab machine you
access another way), set `MODALFIT_NO_BROWSER=1`. A few environment
variables control startup:

| Variable | Default | Purpose |
|---|---|---|
| `MODALFIT_HOST` | `127.0.0.1` | Bind address. Set to `0.0.0.0` to also accept connections from other machines on your lab network. |
| `MODALFIT_PORT` | `5000` | Port. |
| `MODALFIT_NO_BROWSER` | unset | Set to `1` to skip the automatic browser launch. |
| `MODALFIT_SECRET` | dev default | Flask session secret — set this to a real random value for any shared deployment. |

The dev server in `server.py` is for local / lab-network use; for a shared
multi-user deployment, put it behind a real WSGI server (gunicorn/uWSGI) and
a reverse proxy instead.

## 3. DataFed setup (one-time, server-side)

The DataFed panel calls the `datafed` Python package on the server. Before it
will work, run DataFed's own one-time setup on the machine running
`server.py` (this writes local credentials/keys under `~/.datafed/`):

```bash
globus login
globus ep default set [UUID]
datafed setup
```

If this hasn't been done, the app degrades gracefully: `/api/datafed/available`
reports `false`, and the DataFed modal shows a clear message instead of
failing. The DataFed scan/pull logic assumes the tree shape:

```
Sample (root)
  └─ Experiment            metadata: {"instrument": "SE" | "XRR" | "QCM" | "SPR" | "NR"}
       └─ Data file(s)
```

**The DataFed panel is single-action.** Type or QR-scan a Sample ID and hit
"Fetch sample" (or just press Enter) — the app scans the sample's experiment
tree, identifies every linked SE/XRR/QCM/NR experiment by its `instrument`
metadata, pulls all of their data, and loads it straight into the fitter in
one request. There's no separate "select experiments, then click pull" step;
the experiment list shown is a live status readout (queued → fetching →
loaded) of what's already happening, not a form you need to act on again.
NXS/HDF5 containers are automatically unwrapped to the original instrument
file if DataFed stored them that way.

---

## 4. Slab model JSON

Models are produced by `slab_model_builder.py` (not included in this
package — see your existing tooling) and follow this shape:

```jsonc
{
  "stack_id": "20260101_mysample_v1",
  "sample_id": "mysample",
  "stack": [
    {"role": "ambient", "label": "air", ...},
    {"role": "layer", "label": "film_1", ...},
    {"role": "layer", "label": "film_2", ...},
    {"role": "substrate", "label": "silicon", ...}
  ]
}
```

Each entry carries the per-technique blocks the physics engine reads:
`structural` (thickness/roughness, each `{value, min, max}`), `optical`
(dispersion model + params, for SE), `xray`/`neutron` (SLD real/imag, for
XRR/NR), `viscoelastic` (density/modulus/viscosity, for QCM, and density is
shared with XRR/NR via `molecular.density` for `MaterialSLD`), and
`molecular` (chemical formula + density, lets XRR/NR derive SLD directly from
composition instead of a manually entered SLD value).

`min`/`max` on each parameter become that parameter's fit bounds; the value
becomes the starting point. Uploading a model via "Load model…" parses this
file and immediately extracts every fittable parameter into the right-hand
parameter table.

## 5. Substrate library

`app/substrates/library.json` is the local store of standard substrate
"undersides" that can be swapped onto any model without touching your
deposited film layers. Bundled:

| Key | Description |
|---|---|
| `silicon` | Si(100) wafer + thin native oxide |
| `qcm_sensor_CrAu` | AT-cut quartz, Cr (50 Å) / Au (500 Å) electrode |
| `qcm_sensor_TiAu` | AT-cut quartz, Ti (50 Å) / Au (500 Å) electrode |
| `qcm_sensor_CrAuSiO2` | as CrAu, + sputtered SiO₂ (500 Å) overlayer |
| `qcm_sensor_TiAuSiO2` | as TiAu, + sputtered SiO₂ (500 Å) overlayer |
| `gold_coated_fused_silica` | Au/Cr on fused silica (SPR-style coverslip; usable today for SE/XRR reference, will back the future PyMoosh SPR model) |

Quartz is treated as the semi-infinite bottom layer with ρ = 2.65 g/cm³ and
acoustic impedance Z = 8.80×10⁶ kg/m²/s, per the standard AT-cut convention.
"Apply substrate" replaces everything from the model's substrate boundary
down, and re-stacks your existing film layers on top — so the same deposited
film can be quickly evaluated as if it were measured on a Si wafer (NR), a
QCM sensor (QCM), or a Au-coated coverslip (SE/XRR reference) without
rebuilding the whole model each time.

⚠️ **Optical constants for Si/Au/Cr/Ti are placeholders**, not digitized
literature values — see `app/substrates/nk_data/README.md`. They make SE
predictions render out of the box, but should be swapped for real reference
data (from literature or your own measured n,k) before any SE fit
result from these substrates is treated as final.

## 6. Workflow

The app opens to a usable base screen with nothing loaded — there is no
required first step. Loading a model and loading experimental data are both
optional and can happen in any order, including not at all (e.g. you can
open the app just to browse the substrate library). A typical session looks
like:

1. **Load a model** — upload a slab-model JSON. (Optional, but most other
   panels are inert until one is loaded, since there's no stack to predict
   from yet.)
2. **(optional) Apply substrate** — pick a standard substrate; your deposited
   film layers are preserved.
3. **Enable technique(s)** — toggle SE/XRR/QCM/NR on in the left rail. Each
   becomes a card in the center plot grid showing the model prediction.
4. **(optional) Load experimental data** per technique ("Load data…" on that
   technique's card) — predictions render from the model alone without it.
   Supported formats:
   - SE: JA Woollam VASE `.dat`
   - XRR: Rigaku `.ras`, or generic whitespace/comma `Q R [dR]` text
   - QCM: IMES per-overtone CSVs (filenames ending `n1`, `n3`, …), or a
     single `frequency,Rs,Xs` CSV
   - NR: generic whitespace/comma `Q R [dR]` text
   Once loaded, the plot overlays data vs. model and chi-squared appears on
   the card and in the technique list.
5. **Toggle parameters** to vary in the right-hand parameter table (checkbox
   per parameter), and edit bounds inline if needed. "All" / "None" buttons
   bulk-toggle.
6. **(optional) Set co-refine weights** — the left-rail sliders set each
   active technique's relative contribution to the combined objective when
   refining more than one at once.
7. **Pick an algorithm and run refinement.** Available: `L-BFGS-B`,
   `Nelder-Mead`, `Differential Evolution`, `Basin-Hopping`,
   `DREAM (emcee)` (MCMC; exposes walker/step count). Fitting runs in a
   background thread; the log streams live and the parameter table /
   stack diagram update when it finishes.
8. **Export** the fitted model back to JSON at any point.

Refining is scoped to whichever techniques are both *active* (toggled on)
and have *data loaded* — so "refine SE alone," "co-refine XRR+NR," or
"co-refine all four" are all just a matter of which technique toggles and
data uploads are currently in place.

---

## 7. Project layout

```
app/
  server.py                 Flask app — all HTTP routes
  physics.py                 Forward models (SE/XRR/NR/QCM), chi-squared,
                              parameter extraction, FitEngine (5 optimizers),
                              substrate-apply logic
  loaders.py                  Experimental data file parsers
  datafed_integration.py      DataFed sample-tree scan / pull / NXS unwrap
  session_store.py            In-memory per-session state
  substrates/
    library.json               Substrate property library
    nk_data/                    Bundled placeholder optical constants
  templates/index.html        Single-page UI shell
  static/css/style.css        Design system
  static/js/app.js             Frontend logic (vanilla JS, no build step)
examples/
  example_PS_film_slab_model.json     A minimal model to try the app with
  example_synthetic_xrr_data.txt       Matching synthetic XRR data
uploads/                       Per-session uploaded files (runtime, gitignored)
requirements.txt
```

## 8. Notes on scope / known limitations

- **SPR does not currently apply layer roughness.** XRR/NR use Nevot-Croce
  roughness factors; the SPR/PyMoosh path does not, so roughness values set
  on a model's layers have no effect on SPR predictions today.
- **XRR/NR do not apply any angular-resolution (constant-dθ) smearing.**
  The underlying `refnx` model is constructed with `dq=0.0` (or, with the
  footprint-aware model, only beam-footprint intensity normalization is
  applied — a different effect from resolution smearing). Data loaders also
  don't read a dQ/dθ column even if one is present in a file. Fit results
  will show sharper features (e.g. Kiessig fringe contrast) than a real
  finite-divergence instrument would measure.
- **Session state is in-process memory**, keyed by a browser cookie — fine
  for a small lab/team tool on one machine, not a multi-worker production
  deployment. For that, move `session_store.py`'s state to Redis or a
  database and run behind a real WSGI server.
