# Sparse dictionary learning + GMM: mining the electricity use of London households

Data Mining course project. Half-hourly smart-meter data from the Low Carbon London project
(UK Power Networks, 5,566 households, 2011-2014; Kaggle copy `jeanmidev/smart-meters-in-london`).
Only a subset is used: 28 of the 112 raw blocks (blocks 0, 4, ..., 108; about 25% of the households, 1.9 GB of
CSV instead of 7.9 GB). Blocks are sorted by ACORN letter, so taking every fourth block keeps all groups.

Each household-day (48 kWh values) is split into a level (kWh/day) and a relative shape, and the shape is
represented by a few non-negative "activity atoms" learned from the data (sparse dictionary learning).
On that representation:

| Technique group | Experiment | Compared with |
|---|---|---|
| Representation | E2: non-negative sparse dictionary | PCA, VQ (k-means), NMF |
| Clustering | E3, E3b, E3c, E3d, E3e, E3f: household segments | k-means, GMM (spherical, diag, tied, full) and agglomerative hierarchical clustering (Ward, complete, average, single linkage); sparse codes vs raw shapes; re-test on 2012; time and memory |
| Classification | E4, E4b: predicting the ACORN group (Affluent / Comfortable / Adversity) | logistic regression, random forest, gradient boosting; 8 feature sets incl. hand-crafted load-profiling features; trivial baselines; permutation importance |
| Association rules | E5: rules between atoms, consumption level and context (day type, season, temperature) | Apriori vs FP-Growth; atoms vs 3-hour blocks |
| Forecasting | E6: which 2013 days will be high-use days, from weather, calendar and the household's 2012 profile | logistic regression, random forest, gradient boosting; 6 feature sets; context-only and all-winter-days baselines |

E1 is the preprocessing (missing values, noise, outliers, normalisation, attribute selection). Hypotheses and decision
rules were locked (git commit) before running, in `experiments/*/protocol.md`; results and interpretation are in
`experiments/*/analysis.md`; the synthesis is in `findings.md`.

Course report: `latex/Data-Mining-Report.pdf` (Vietnamese, following the course rubric) and its English version
`latex/Data-Mining-Report-EN.pdf`. Demo application: `app/` (see [Demo](#demo)).

## Main results

| | Result |
|---|---|
| Representation (E2) | ~6 atoms per day explain 59.6% of the shape variance of test-household days; PCA with the same number of coefficients 40.2%, VQ 32.9% |
| Clustering (E3-E3c, E3f) | the full-covariance GMM is the least reliable (odd/even-week ARI 0.61 vs 0.83 for k-means; 2012 difference -0.32); the tied GMM at least matches k-means, and its assignments with posterior >= 0.9 change in only 1.8% of cases; Ward hierarchical clustering is as stable as k-means (2013 -0.02, 2012 +0.02), while single and average linkage put 94-100% of households in one cluster |
| Compute cost (E3e, E3f) | household-level fits take under 1 s; on 336,182 days one GMM-full iteration costs 52-72 times a k-means iteration; Ward needs memory growing as n^2 (429 MiB at 10,000 days, ~452 GB for all days) |
| Classification (E4, E4b) | ACORN is only weakly predictable: 0.487 balanced accuracy, AUC 0.632 (chance 0.333 / 0.5; consumption level alone 0.442); ten hand-crafted load-profiling features do no better (0.450-0.479), so the area-level label is the limit |
| Association rules (E5) | 98.8-100% of the rules replicate on test households, e.g. "15:00 event + winter -> high-use day" (lift 2.4); Apriori and FP-Growth find the same frequent itemsets |
| Forecasting (E6) | high-use days of 2013 are predictable from the weather, the calendar and the household's 2012 habits: AUC 0.79 vs 0.70 with weather and calendar only; targeting 25% of household-days, 53% of the requests hit a high-use day vs 42% (40% for "every winter day"); atoms and GMM segments add nothing here |

## Setup

Python 3.12, CPU only, no Docker.

```bash
py -3.12 -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt   # pinned versions; installs this package too
```

`.env` (template `.env.example`): `KAGGLEHUB_CACHE=data/raw/kaggle`, `SDGMM_MAX_RAM_GB` (RAM cap per process,
Windows only).

## Run

```bash
.venv/Scripts/python -m sparse_dictionary_gmm prepare              # download 28 blocks, clean 2013, split households 70/30
.venv/Scripts/python experiments/e1-preprocessing/code/run.py
.venv/Scripts/python experiments/e2-dictionary/code/pilot.py         # choose K and alpha on train households
.venv/Scripts/python experiments/e2-dictionary/code/run.py --atoms 24 --alpha 1
.venv/Scripts/python experiments/e3-clustering/code/run.py
.venv/Scripts/python experiments/e3b-gmm-reliability/code/run.py
.venv/Scripts/python -m sparse_dictionary_gmm prepare --year 2012  # re-test data, keeps the 2013 split
.venv/Scripts/python experiments/e3c-replication-2012/code/run.py
.venv/Scripts/python experiments/e3d-segments/code/run.py
.venv/Scripts/python experiments/e3e-compute-cost/code/run.py      # time and memory: k-means vs GMM (~36 min)
.venv/Scripts/python experiments/e3f-hierarchical/code/run.py      # third clustering algorithm: hierarchical (Ward)
.venv/Scripts/python experiments/e4-classification/code/run.py
.venv/Scripts/python experiments/e4b-acorn-features/code/run.py    # ACORN: hand-crafted features, baselines, importance
.venv/Scripts/python experiments/e5-association-rules/code/run.py
.venv/Scripts/python experiments/e6-high-use-forecast/code/run.py  # high-use day forecast (needs the 2012 data)
.venv/Scripts/python app/export_model.py                         # demo model + sample households -> app/
.venv/Scripts/python latex/build.py                                # both reports (needs XeLaTeX, BibTeX)
```

The order matters: E3-E6 use `data/processed/sd_codes.npz` from E2, E4 uses `segments.npz` from E3, and the
export needs the results of E4-E6. With `--replot`, the E2, E3, E3b, E3c, E3e, E3f, E4, E4b and E6 scripts only
redraw their figures from the saved results (E2: the atom and reconstruction figures).

## Demo

```bash
.venv/Scripts/streamlit run app/streamlit_app.py
```

Input: a CSV in the Low Carbon London format (`LCLid`, `tstp`, `energy(kWh/hh)`), e.g. one half-hourly block of the
Kaggle dataset or a file in `app/samples/` (three test households with their 2012 and 2013 readings, never used for
fitting). The app cleans the readings exactly as `prepare` does, codes every day with the 24 atoms, and shows the
household's segment (tied GMM, posterior), its predicted ACORN group with per-feature contributions (coefficient x
standardised value, the SHAP value of a linear model), the mined high-use-day rules re-counted on its days with a
suggested demand-response target, and a forecast of the selected year's high-use days from the previous year's
profile (E6's best model), checked against the actual days when the file covers that year. It needs only
`app/model.joblib` (committed, 1.1 MB), not the 1.9 GB raw data; `app/export_model.py` rebuilds it from the
experiment results.

## Layout

```
src/sparse_dictionary_gmm/
  lcl.py        download + clean the LCL data of one year (local time), cache data/processed/lcl<year>_*
  features.py   relative shapes, non-negative dictionary learning, sparse codes, household features
  resources.py  RAM cap (Windows job object)
  settings.py   paths, .env loading
  cli.py        `prepare` command
  demo.py       one household: clean, code and apply the saved models (used by the app)
app/                   streamlit_app.py, export_model.py, model.joblib, samples/, screenshots/
experiments/<eN-...>/  protocol.md (locked before running), code/, results/, analysis.md
literature/            paper notes, survey.md, references.bib
latex/                 Data-Mining-Report.tex (Vietnamese), Data-Mining-Report-EN.tex (English), build.py, PDFs
to_human/              progress presentation (HTML)
research-state.yaml, findings.md, research-log.md   research state
```

## Tests

```bash
.venv/Scripts/python -m pytest
```
