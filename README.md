# Demand Forecasting Intelligence: Next-day Bike Rental Planning

## Problem statement
Mobility operations teams need to anticipate next-day system demand to plan staffing and fleet readiness. Can calendar and historical usage features improve on simple seasonal forecasts?

## Why it matters
Forecasts must reflect the information available when a prediction is issued. Random splits and observed future weather can produce misleading estimates of real-world predictive performance.

## Business / research questions
- Does weekly seasonality help explain demand?
- Can lag-based machine learning beat a seven-day seasonal-naive baseline?
- How does the model perform on later days?

## Audience
Operations analysts, logistics planners and applied data scientists.

## Dataset and attribution
Fanaee-T, H. Bike Sharing, UCI: https://doi.org/10.24432/C5W894 ; https://archive.ics.uci.edu/dataset/275/bike-sharing-dataset (CC BY 4.0).

## Approach
Daily rentals, weekday and month cycles, calendar holidays, lagged counts and past rolling mean; ordered CV; last 20% test; rolling one-day-ahead prediction with actual earlier observations available each day; baseline comparison and error analysis.

## Scope and limitations
Historical Washington DC system-level demand; no station inventory or constraint data. Actual previous-day counts assumed available; this is not a multi-day recursive forecast. Calendar information known ahead; observed same-day weather and count components excluded. No external validation.

## Start here: read the executed notebook
Open **analysis.ipynb** directly on GitHub. It contains actual tables, plots, numbered code cells, step-by-step explanations and reference findings. The notebook is the primary workflow. The retained command-line pipeline reproduces the core analysis; the expanded notebook adds visualizations and diagnostics.

## Run locally
Python 3.10+ recommended. Run from this project directory.
```bash
python -m pip install -r requirements.txt
python run.py
python -m unittest discover -s tests
```
Or upload `analysis.ipynb` to Google Colab and run all cells (CPU). Four UCI notebooks download their datasets automatically; you can also set PORTFOLIO_DATA_FILE to a local source file before loading. The diabetes dataset is bundled with scikit-learn. If automatic download fails, download day.csv or the Bike Sharing UCI ZIP and pass --data PATH.

## Outputs
CSV audit and analytical tables, PNG visualizations, JSON evaluation metrics, and a serialized model when applicable. Review the notebook for method choices and evidence. Do not unpickle files from untrusted sources.

## Repository organization
- `analysis.ipynb`: narrative, executable workflow
- `run.py`: reproducible command-line pipeline
- `requirements.txt`: dependencies
- `tests/`: basic regression/validation tests
- `reference_results/`: outputs from an actual run against public data
- `.github/workflows/check.yml`: offline syntax/unit check

## Reference results
The forward-CV-selected **ridge** achieved held-out next-day MAE **887.5 rentals/day**, compared with 1210.5 for the weekly seasonal-naive benchmark (26.7% reduction). Test R² was 0.608. This supports further evaluation of rolling next-day planning, but does not prove improvement at different locations or in multi-step forecasts.

Reference outputs were generated from the real public dataset.

## Responsible use
This independent educational portfolio project is not a production or clinical/financial decision system. Dataset owners retain their respective rights. Cite the data source above.


## Notebook execution evidence
### Reference findings

The training-CV-selected **ridge** achieved chronological holdout MAE **887.5 rentals/day**, compared with 1210.5 from the same-weekday seasonal-naive method (26.7% lower). Holdout R² = 0.608. The improvement is evidence for this historical rolling next-day protocol, not a guarantee of accuracy on another network. Check the time-series error profile for dates where predictions fail.


The expanded notebook's outputs were captured from actual execution in Python. The included results are educational benchmark evidence, not products validated for deployment.
