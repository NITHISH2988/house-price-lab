# House Price Lab

Reproducible classical ML experiments for housing price regression, with leakage-safe pipelines and a prediction API. This tabular regression lab focuses on reproducible splits, train-only preprocessing, candidate comparison, error analysis, and a local prediction endpoint.

## Problem

The project compares regression baselines without allowing learned preprocessing to leak across validation folds. Two experiments are reported:

1. A seeded synthetic generator used to verify the workflow.
2. A mapped subset of the public Ames Housing sales file, used as a real-data check of the same protocol.

The synthetic scores verify the experiment code. The Ames scores measure held-out error on 2006–2010 Ames, Iowa residential sales after mapping five source columns onto the lab schema. Neither model is a general property valuation tool.

## Features

- Deterministic synthetic data generator for pipeline verification.
- On-demand Ames Housing loader with a pinned source URL and SHA-256 check.
- Mean baseline, Ridge and Random Forest compared with five-fold training-only CV.
- Imputation, scaling and one-hot encoding contained in estimator pipelines.
- Holdout metrics, residual summaries and model-specific feature magnitudes.
- Persisted synthetic pipeline served through a validated local FastAPI endpoint.

## Architecture

```mermaid
flowchart LR
  A[Synthetic data or mapped Ames sales] --> B[80/20 holdout split]
  B --> C[Training partition]
  C --> D[5-fold CV of baseline, Ridge and forest pipelines]
  D --> E[Select by mean CV MAE]
  E --> F[Refit selected pipeline on training partition]
  F --> G[Single holdout evaluation]
  F --> H[model.joblib]
  G --> I[metrics.json]
  H --> J[FastAPI /predict]
```

**Stack:** Python, pandas/NumPy, scikit-learn pipelines and metrics, joblib persistence, FastAPI/Pydantic, pytest and Ruff.

## Implementation details

For module-by-module walkthroughs, reproduction steps, and interview concepts, see [DEVELOPER_GUIDE.md](DEVELOPER_GUIDE.md).

`data.py` provides the synthetic generator and the Ames loader. `train.py` reserves one 20% holdout test split, runs five-fold CV only on the remaining training split, compares a mean baseline, Ridge regression, and Random Forest, and selects the best candidate by CV MAE. Numeric and categorical imputation/encoding are fitted inside a scikit-learn pipeline, so CV folds do not share learned preprocessing. The selected model and a JSON report are written under the chosen output directory.

`api.py` validates the synthetic feature ranges and categories before applying the trained pipeline. It returns a 503 until `artifacts/model.joblib` exists. The API is wired to the synthetic schema (`central` / `suburban` / `rural` and `apartment` / `house` / `townhouse`).

## Reproduce the experiments

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -m house_price_lab.train --rows 1200 --seed 42 --output artifacts
python -m house_price_lab.train --dataset ames --seed 42 --output artifacts/ames
python -m pytest -q
uvicorn house_price_lab.api:app --reload
```

PowerShell activation is `.venv\Scripts\Activate.ps1`.

Open `http://127.0.0.1:8000/docs`. A prediction request contains `area_sqft`, `bedrooms`, `age_years`, `location` (`central`, `suburban`, or `rural`), and `property_type` (`apartment`, `house`, or `townhouse`). Train the synthetic command above before calling `/predict`.

`metrics.json` records the dataset identity, seed, split policy, CV MAE for all candidates, held-out MAE/RMSE/R², residual summaries, and model-specific feature magnitudes. Ridge magnitudes are absolute standardized coefficients; Random Forest magnitudes are impurity-based importance. Neither is a causal explanation.

The measured reports from the runs below are stored in [`reports/synthetic_metrics.json`](reports/synthetic_metrics.json) and [`reports/ames_metrics.json`](reports/ames_metrics.json).

## Dataset provenance and measured results

All numbers in this section were produced by running the commands above on 29 December 2026. They are rounded from the JSON reports.

### Synthetic workflow check

The default data generator encodes a known synthetic price equation with added noise. Command: `python -m house_price_lab.train --rows 1200 --seed 42 --output artifacts`.

Setup: 1,200 generated rows, seed 42, 960 training rows and 240 holdout rows. Target units are synthetic dollars.

| Candidate | 5-fold CV MAE |
| --- | ---: |
| Mean baseline | $126,705.59 |
| Ridge (`alpha=10`) | $22,646.60 |
| Random Forest | $26,162.80 |

Ridge was selected by CV MAE. Holdout metrics: MAE **$20,994.18**, RMSE **$26,430.58**, R² **0.9686**. Mean signed error was **-$565.59**, median absolute error **$16,664.77**, and 90th percentile absolute error **$43,201.09**. These values are reproducible workflow checks on generated data.

### Ames Housing real-data experiment

Command: `python -m house_price_lab.train --dataset ames --seed 42 --output artifacts/ames`.

The loader downloads [AmesHousing.txt](https://jse.amstat.org/v19n3/decock/AmesHousing.txt) from the Journal of Statistics Education archive for De Cock (2011), checks SHA-256 `6cfe6cb525ba437de428653a1040e2aed7d696640bf75203786a6d7a0e67cfcc`, and maps:

| Lab column | Ames source column |
| --- | --- |
| `area_sqft` | `Gr Liv Area` |
| `bedrooms` | `Bedroom AbvGr` |
| `age_years` | `Yr Sold - Year Built` |
| `location` | `Neighborhood` |
| `property_type` | `Bldg Type` |
| `price` | `SalePrice` |

The raw file is cached under `data/` and is not redistributed in this repository. The mapped table has 2,930 sales, 28 neighborhoods, and building types `1Fam`, `2fmCon`, `Duplex`, `Twnhs`, and `TwnhsE`. Sale prices range from $12,789 to $755,000, with mean $180,796.06. One sale has `Year Built` after `Yr Sold`, so derived `age_years` is -1; that row is retained. This experiment uses the five mapped fields only.

Setup: seed 42, 2,344 training rows and 586 holdout rows. Target unit is USD sale price.

| Candidate | 5-fold CV MAE |
| --- | ---: |
| Mean baseline | $56,104.00 |
| Ridge (`alpha=10`) | $24,042.30 |
| Random Forest | $22,042.62 |

Random Forest was selected by CV MAE. Holdout metrics: MAE **$22,362.20**, RMSE **$33,680.13**, R² **0.8585**. Mean signed error was **$1,244.07**, median absolute error **$14,442.79**, and 90th percentile absolute error **$54,296.93**.

These Ames scores describe this mapped five-feature protocol on one random holdout. They are not a full Ames model, and they do not transfer to other cities or years.

scikit-learn's California Housing dataset was not used. Its loader documentation describes 20,640 census block-group samples and points to StatLib, without a clear data license grant, and the rows are district medians rather than individual sales. [scikit-learn dataset documentation](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html)

## Tests

```bash
python -m pytest -q
```

Tests check deterministic data generation, Ames column mapping, rejection of a corrupted Ames cache file, persisted model/report, repeated-seed consistency, API validation, health, prediction output, and the missing-model error. The training tests use small samples and do not establish model quality.

CI on Python 3.11 runs Ruff lint and formatting checks, the test suite, and a pip-audit scan of runtime dependencies. CI does not download the Ames file.

## Current limitations

The Ames experiment uses five mapped columns, so it leaves out quality, basement, garage, and other sale fields. The API still serves the synthetic schema and synthetic artifact. The project does not include EDA plots, hyperparameter search beyond the fixed Ridge/forest settings, or permutation-importance analysis. The API loads a local joblib artifact; only load artifacts you created yourself. It is intended for local development, not public deployment.

## Roadmap

- Add a held-out permutation-importance report and residual plots.
- Add an API integration test using the trained pipeline artifact.
- Optionally extend the Ames experiment to additional documented source columns.

See [DEVELOPER_GUIDE.md](DEVELOPER_GUIDE.md) for a module walkthrough and interview concepts.

## License

MIT for this code. Dataset rights are separate. The Ames Housing file is downloaded from the JSE archive for local experiments and is not redistributed here. Cite De Cock, D. (2011), *Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project*, Journal of Statistics Education 19(3).
