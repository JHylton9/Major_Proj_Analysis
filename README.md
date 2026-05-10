# AI Usage Regression Analysis

This project includes both:

- a terminal script that runs the analysis and saves artifacts
- a Streamlit dashboard that reads those saved outputs, shows the models and charts, and lets you edit the source data before rerunning the analysis

## Project Files

- `analysis.py`: terminal entry point
- `analysis_core.py`: shared analysis logic used by both the script and the app
- `streamlit_app.py`: Streamlit dashboard
- `requirements.txt`: Python dependencies needed to run the project
- `ai_regression_analysis.png`: saved six-panel chart generated after each run
- `artifacts/`: saved analysis outputs, dataset snapshots, and console report

## What the Analysis Does

The shared analysis pipeline:

- builds a `pandas` DataFrame from the embedded survey data
- derives AI usage, CRT, and factual accuracy composite scores
- runs:
  - 3 OLS regression models
  - 1 logistic regression model
- saves:
  - `ai_regression_analysis.png`
  - `artifacts/analysis_results.json`
  - `artifacts/console_report.txt`
  - `artifacts/latest_dataset.csv`
  - `artifacts/latest_derived_dataset.csv`

## Environment

- Python `3.12+` is recommended

## Setup

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

## Run the Terminal Script

```powershell
python analysis.py
```

This prints the regression output to the terminal and refreshes the saved artifacts that the Streamlit app reads.

## Run the Streamlit App

```powershell
streamlit run streamlit_app.py
```

## Dashboard Features

The Streamlit app can:

- show the latest saved analysis without rerunning anything
- display the saved six-panel figure
- show fit statistics, coefficients, and full model summaries
- let you edit the raw dataset in the browser
- rerun the analysis on edited values
- explore additional charts with filters and chart controls

## Output

After a successful run you should see:

- regression summaries in the terminal
- summary statistics in the terminal
- a saved figure at `ai_regression_analysis.png`
- refreshed files in `artifacts/`

## Notes on Fixes

The project was expanded to make it easier to run and inspect:

- removed unused imports that caused avoidable dependency errors
- replaced `sklearn` label encoding with `pandas` categorical encoding
- used a non-interactive Matplotlib backend so the script can run in terminal/headless environments
- fixed garbled arrow characters in the printed output
- moved the analysis logic into a reusable shared module
- added saved artifacts so the dashboard can load previous results without recalculating
- added a Streamlit app with editable data and variable chart views
