# Demand Forecasting Intelligence: Next-Day Bike Rental Planning

## Project Overview

An end-to-end data analytics and machine learning project focused on forecasting next-day bike rental demand using historical rental patterns and calendar-based features.

This project combines exploratory data analysis, time-series analysis, feature engineering, regression modelling and forecasting evaluation to address a real-world mobility and operational planning problem.

## Problem Statement

Bike-sharing systems require accurate demand forecasts to support operational planning, staffing, fleet availability and resource allocation.

Unexpected changes in rental demand may result in inefficient resource utilization and reduced service availability.

Can historical rental patterns and calendar-based features improve next-day demand forecasts compared with a simple weekly seasonal baseline?

## Why It Matters

Data-driven demand forecasting can potentially support:

- Operational planning
- Fleet management
- Resource allocation
- Staffing optimization
- Transportation analytics
- Demand and capacity planning
- Business intelligence
- Supply chain and logistics analytics

Reliable forecasting requires models to use only information available at the time a prediction is made.

Random train-test splitting and the use of unavailable future information may produce misleading estimates of forecasting performance.

## Business and Research Questions

- How does weekly seasonality influence bike rental demand?
- Are there identifiable daily, monthly and seasonal demand patterns?
- Which historical and calendar-based features contribute to demand forecasting?
- Can machine learning outperform a seven-day seasonal-naive baseline?
- How accurately does the selected model forecast demand on later, unseen days?
- How can demand forecasts potentially support operational planning?

## Dataset

**Source:** UCI Machine Learning Repository — Bike Sharing Dataset.

**Author:** Hadi Fanaee-T.

**Data type:** Historical bike-sharing rental records.

**Geographical coverage:** Washington, D.C., United States.

**Time period:** 2011–2012.

**Target variable:** Total daily bike rental count.

**License:** CC BY 4.0.

- Dataset: https://archive.ics.uci.edu/dataset/275/bike-sharing-dataset
- DOI: https://doi.org/10.24432/C5W894

The project uses daily rental records from the publicly available Bike Sharing Dataset.

## Methodology

1. Data acquisition and validation
2. Data quality assessment
3. Exploratory data analysis
4. Historical demand analysis
5. Weekly and monthly seasonality analysis
6. Calendar-based feature engineering
7. Lagged demand feature generation
8. Historical rolling-average calculation
9. Chronological training and test dataset separation
10. Seasonal-naive baseline development
11. Time-series cross-validation
12. Machine learning model selection
13. Rolling next-day demand forecasting
14. Forecast error analysis
15. Operational insight generation

## Feature Engineering

The forecasting workflow uses historical demand and calendar information available before the forecast date.

| Feature Category | Description |
|---|---|
| Historical demand | Previously observed bike rental counts |
| Lagged features | Rental demand from earlier days |
| Rolling averages | Average demand calculated from past observations |
| Weekday features | Weekly demand patterns |
| Month features | Monthly and seasonal demand patterns |
| Holiday features | Known calendar holidays |
| Cyclical features | Representation of recurring calendar patterns |

Observed same-day weather and rental count components are excluded to reduce the risk of data leakage.

## Forecasting Approach

### Seasonal-Naive Baseline

The seven-day seasonal-naive method predicts next-day demand using the observed rental count from the corresponding day of the previous week.

This provides a practical benchmark for evaluating whether machine learning improves forecasting performance.

### Machine Learning Model

Ridge regression was selected through forward cross-validation.

The model uses historical demand patterns and calendar-based features to estimate next-day rental demand.

### Time-Series Validation

Unlike conventional random train-test splitting, the forecasting workflow preserves the chronological order of observations.

- Model selection uses ordered cross-validation.
- The final 20% of chronological observations is reserved for testing.
- Predictions are generated using a rolling one-day-ahead forecasting approach.
- Actual earlier rental observations are assumed to be available before each new forecast.

This approach more closely represents the information available during operational next-day forecasting.

## Evaluation Metrics

| Metric | Purpose |
|---|---|
| Mean Absolute Error (MAE) | Measures average absolute forecasting error in rentals per day |
| R² Score | Measures predictive performance relative to a constant-mean prediction |
| Seasonal-naive baseline | Provides a benchmark for weekly demand forecasting |
| Forward cross-validation | Evaluates model performance while preserving temporal order |
| Forecast error analysis | Identifies differences between observed and predicted demand |

## Results

Ridge regression was selected through forward cross-validation.

| Evaluation Metric | Result |
|---|---:|
| Selected model | Ridge regression |
| Forecast horizon | One day |
| Chronological test dataset | Final 20% |
| Seasonal-naive baseline MAE | 1,210.5 rentals/day |
| Ridge regression MAE | 887.5 rentals/day |
| Absolute MAE reduction | 323.0 rentals/day |
| Relative MAE reduction | 26.7% |
| Test R² | 0.608 |

The selected Ridge regression model reduced mean absolute forecasting error by approximately 26.7% compared with the seven-day seasonal-naive baseline.

The held-out R² of 0.608 indicates that the model explains approximately 60.8% of the variation in rental demand relative to a constant-mean prediction on the test dataset.

These results demonstrate the potential value of historical demand and calendar-based features for rolling next-day forecasting.

However, substantial forecasting error remains, and further validation is required before operational implementation.

## Results Visualization

### Forecast vs. Actual Bike Rental Demand

![Forecast vs Actual Bike Rental Demand](reference_results/forecast_vs_actual.png)

This visualization compares predicted and observed daily bike rental demand during the held-out chronological test period.

It provides insight into forecasting accuracy, temporal demand patterns and differences between actual and predicted rental counts.

## Key Business Insights

| Finding | Potential Business Application |
|---|---|
| Ridge regression outperformed the seasonal-naive baseline | Evaluate machine learning for demand planning |
| Forecasting MAE decreased by 26.7% | Potential improvement in operational forecasting |
| Historical rental counts provide predictive information | Develop rolling daily demand forecasts |
| Calendar features capture recurring demand patterns | Support weekly and seasonal planning |
| Test R² was 0.608 | Historical and calendar features provide useful predictive information |
| Forecasting errors remain substantial | Incorporate uncertainty and operational contingency planning |

These findings support further evaluation of data-driven operational planning. Actual business benefits would require prospective validation and operational testing.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Jupyter Notebook
- Google Colab
- Exploratory Data Analysis
- Time-Series Analysis
- Feature Engineering
- Ridge Regression
- Machine Learning
- Demand Forecasting
- Statistical Analysis

## Run the Project Using Google Colab

The Jupyter notebook provides the primary analytical workflow and can be executed using Google Colab.

1. Download `analysis.ipynb` from this repository.
2. Open https://colab.research.google.com/
3. Select **File → Upload notebook**.
4. Upload the downloaded notebook.
5. Select **Runtime → Run all**.
6. Review the generated analytical tables, demand visualizations, forecasting results and model evaluation metrics.

The notebook is designed to retrieve the public dataset automatically.

If automatic retrieval fails, download `day.csv` or the Bike Sharing Dataset ZIP file from the official UCI Machine Learning Repository and configure the notebook to use the downloaded dataset.

The notebook can be executed using a standard CPU runtime.

## Run Locally (Alternative)

Python 3.10 or later is recommended.

```bash
python -m pip install -r requirements.txt
python run.py
python -m unittest discover -s tests
```

If automatic dataset retrieval fails:

```bash
python run.py --data PATH
```

Replace `PATH` with the location of the downloaded dataset.

## Repository Structure

```text
Demand-Forecasting-Intelligence/
├── analysis.ipynb
├── README.md
├── run.py
├── requirements.txt
├── tests/
├── reference_results/
└── .github/
    └── workflows/
        └── check.yml
```

## Project Outputs

- Dataset quality assessment
- Exploratory data analysis
- Historical rental demand analysis
- Weekly and monthly demand patterns
- Time-series feature engineering
- Forecasting model evaluation
- Seasonal-naive baseline comparison
- Actual versus predicted demand visualizations
- Forecast error analysis
- CSV analytical results
- JSON evaluation metrics

Reference outputs were generated using the real public dataset.

## Limitations

- The dataset represents a single historical bike-sharing system.
- Historical demand patterns may not reflect current transportation behaviour.
- The model forecasts system-level demand rather than individual station demand.
- Station-level inventory and operational constraints are unavailable.
- Actual earlier rental observations are assumed to be available before each forecast.
- The model is designed for rolling one-day-ahead forecasting rather than multi-day recursive forecasting.
- Observed same-day weather is excluded because it is not available at forecast issuance.
- Forecasting performance has not been externally validated across other locations.
- Reduced forecasting error does not directly establish operational cost savings.

## Future Improvements

- Advanced time-series forecasting using ARIMA and SARIMA
- Prophet-based seasonal forecasting
- XGBoost and LightGBM forecasting models
- Multi-day demand forecasting
- Forecast uncertainty and prediction intervals
- Weather forecast integration
- Station-level demand forecasting
- Automated forecasting pipelines
- Interactive demand forecasting dashboards using Streamlit or Power BI
- Model drift monitoring
- External validation across different transportation systems

## Responsible Use

This independent educational portfolio project uses publicly available historical transportation data.

It is intended to demonstrate data analytics, time-series forecasting, machine learning, statistical evaluation and operational analytics skills.

The model is not a production-ready forecasting or transportation management system. Operational implementation would require additional validation, uncertainty assessment and business-specific evaluation.

Dataset owners retain their respective rights.

## Author

**Anurag Yadav**

M.Tech Bioinformatics | University of Hyderabad

Research interests: Data Science, Machine Learning, Artificial Intelligence, Predictive Analytics and Business Intelligence.
