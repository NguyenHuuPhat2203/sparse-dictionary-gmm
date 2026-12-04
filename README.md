# Sparse dictionary learning + GMM: segmenting Flemish households by electricity use

Data Mining course project. Data: Fluvius Open Data, "Verbruiksprofielen digitale elektriciteitsmeters:
kwartierwaarden voor een volledig jaar" (2,400 anonymised residential meters in Flanders, 15-minute import and
export of 2024, eight samples of 300 meters by heat pump, home-charged EV and PV). Daily weather from the
Open-Meteo archive (ERA5). The earlier version of the project on Low Carbon London (2013) is on branch `main`.

Each household-day (48 local half-hours of import) is split into a level (kWh/day) and a relative shape, and the
shape is represented by a few non-negative "activity atoms" learned from the data (sparse dictionary learning).
The one problem of the project is household segmentation.

| Step | Experiment | Compared with |
|---|---|---|
| Feature extraction | E2: non-negative sparse dictionary | PCA, VQ (k-means), NMF |
| Segmentation | E3: stability of household clusters between odd and even weeks | k-means, GMM (spherical, diag, tied, full), agglomerative clustering (Ward, complete, average, single); atom vs curve fingerprints |
| Tuning | E4: GridSearchCV over k and covariance type, held-out BIC; the system's segments | k-means at the selected k |
| Describing the segments | E5: association rules between atoms, use level, context and equipment; target rule per segment | Apriori vs FP-Growth; atoms vs 3-hour blocks |
| Checking the segments | E6: segments vs equipment; detecting a heat pump or an EV | logistic regression, random forest, gradient boosting; 6 feature sets; permutation importance |
| Cost | E7: time and memory, households and household-days | k-means, GMM, Ward |

E1 is the preprocessing. Hypotheses and decision rules were committed before running, in
`experiments/*/protocol.md`; results and interpretation in `experiments/*/analysis.md`; synthesis in `findings.md`.

Course report: `latex/Data-Mining-Report.pdf` (Vietnamese) and `latex/Data-Mining-Report-EN.pdf` (English).

## Main results

| | Result |
|---|---|
| Feature extraction (E2) | 48 atoms (alpha 2, pilot rule), ~5 per day, explain 70.0% of the shape variance of test-household days; PCA with 5 components 39.3%, VQ 46.0% |
| Segmentation (E3) | GMM full is the least stable (retest ARI 0.587 vs 0.763 for k-means, -0.176 [-0.212, -0.139]); GMM tied matches k-means (+0.015); Ward within 0.05 except by 0.0001; single and average linkage chain |
| Tuning (E4) | GridSearchCV selects GMM tied with k = 2, but it is less stable than k-means at k = 2 (0.665 vs 0.870); the two segments (morning-and-evening peaks 57%, late-night load 43%) are two ends of a continuum |
| Rules (E5) | identical 2,880 itemsets for Apriori and FP-Growth; 98.2% of 508 rules replicate; winter days with the night block are high-use days (confidence 0.83) |
| Equipment (E6) | atoms add 0.078 AUC (heat pump) and 0.046 (EV) to the level features; best 0.963 and 0.838; segments add nothing |
| Cost (E7) | household-level fits under 1.5 s; on 100,000 days a GMM-full iteration costs 61 k-means iterations; Ward needs n^2 memory |

## Setup

Python 3.12, CPU only, no Docker.

```bash
py -3.12 -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt   # pinned versions; installs this package too
```

`.env` (template `.env.example`): `SDGMM_MAX_RAM_GB` (RAM cap per process, Windows only).

## Run

The system (everything the demo uses) is the package in `src/sparse_dictionary_gmm/`:

```bash
.venv/Scripts/python -m sparse_dictionary_gmm prepare      # download the Fluvius archives and weather, clean 2024, split 70/30
.venv/Scripts/python -m sparse_dictionary_gmm dictionary   # learn the 48 atoms, code every day -> data/processed/sd_codes.npz
.venv/Scripts/python -m sparse_dictionary_gmm train        # fit every model -> app/model.joblib, app/samples/
```

Each experiment is a thin adapter: `run.py` holds the experiment's configuration, calls the package and writes the
tables to its own `results/`; every figure goes straight into `latex/figures/`, so the report always shows the last
run and `latex/` stays self-contained:

```bash
.venv/Scripts/python experiments/e1-preprocessing/run.py
.venv/Scripts/python experiments/e2-dictionary/pilot.py                 # choose K and alpha on train households
.venv/Scripts/python experiments/e2-dictionary/run.py --atoms 48 --alpha 2  # also writes sd_codes.npz
.venv/Scripts/python experiments/e3-clustering/run.py                   # ~27 min under a 30% CPU cap
.venv/Scripts/python experiments/e4-gmm-gridsearch/run.py
.venv/Scripts/python experiments/e5-association-rules/run.py
.venv/Scripts/python experiments/e6-equipment/run.py
.venv/Scripts/python experiments/e7-compute-cost/run.py                 # needs E3's runs
.venv/Scripts/python latex/build.py                                     # both reports (XeLaTeX, BibTeX)
```

## Demo

```bash
.venv/Scripts/streamlit run app/streamlit_app.py
```

Input: a CSV in the Fluvius format (`EAN_ID`, `Datum_Startuur`, `Volume_Afname_KWh`), e.g. one file of the 2024 sample
or a file in `app/samples/` (one test household per segment, never used for fitting). The app cleans the readings
exactly as `prepare` does, codes every day with the 48 atoms, and shows the household's segment (GMM tied,
posterior), the probability of a heat pump and of an EV, and the mined high-use-day rules re-counted on its days with
a suggested demand-response target. It needs only `app/model.joblib`, not the raw data; `sdgmm train` rebuilds it.

## Layout

```
src/sparse_dictionary_gmm/   the system
  fluvius.py     download + clean the Fluvius 2024 data (local half-hours), cache data/processed/fluvius_*; E1 summary
  features.py    relative shapes, dictionary learning and sparse codes, level and habit features
  dictionary.py  the 48-atom dictionary (learn, cache codes), household fingerprints; E2 pilot, baselines, catalogue
  segments.py    GMM household segments (tied, k = 2, chosen by GridSearchCV in E4), the compared clustering
                 methods, retest ARI, held-out BIC search, fit cost (E3, E4, E7)
  rules.py       association rules: items, FP-Growth / Apriori, 'behaviour -> high-use day' rules, per segment (E5)
  equipment.py   heat pump and EV detectors: feature sets, GridSearchCV, test scores, importance (E6)
  plots.py       every experiment figure, drawn into latex/figures/
  train.py       fit every model, write app/model.joblib and app/samples/
  demo.py        one household: clean, code and apply the saved models (used by the app)
  cli.py         `prepare`, `dictionary`, `train` commands
  resources.py   RAM cap (Windows job object)
  settings.py    paths, .env loading
app/                   streamlit_app.py (UI only), model.joblib, samples/
experiments/<eN-...>/  protocol.md (committed before running), run.py (adapter), results/ (tables), analysis.md
literature/            paper notes
latex/                 Overleaf-ready: Data-Mining-Report.tex (Vietnamese), Data-Mining-Report-EN.tex (English),
                       references.bib, figures/ (written by the experiments; demo screenshot), latexmkrc (XeLaTeX), PDFs
slides/                Beamer presentation, figures (make_figs.py), speaker notes (notes.md)
research-state.yaml, findings.md, research-log.md   research state
```

## Tests

```bash
.venv/Scripts/python -m pytest
```
