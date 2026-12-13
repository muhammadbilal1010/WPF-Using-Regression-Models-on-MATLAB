# WPF Using Regression Models on MATLAB

Wind Power Forecasting (WPF) using five regression models implemented in MATLAB, as part of a Final Year Project on wind power forecasting with a hybrid AI/ML + WAsP model.

## Overview

This project forecasts wind turbine power output from meteorological and time-based inputs, and compares five regression models on the same chronological train/test split:

1. Linear Regression
2. Polynomial Regression (degree 2)
3. Ridge Regression (L2 regularization, lambda = 0.01)
4. Lasso Regression (L1 regularization, 5-fold cross-validation)
5. Elastic Net Regression (alpha = 0.5, 5-fold cross-validation)

## Dataset

The dataset is confidential and is not included in this repository.

- Columns: `Time`, `Speed`, `Power`, `Direction`
- Target variable: `Power` (kW)
- Total samples: 108,000
- Training samples: 86,400 (first 80%, chronological)
- Testing samples: 21,600 (last 20%, chronological)

To run the code, place your own dataset file in the project folder with the columns above and set the `filename` variable at the top of `Regression5models.m` to your file name.

## Feature Engineering

- Wind direction is converted to cyclic features using sine and cosine, so 359 degrees and 1 degree are treated as close values.
- Hour of day and day of year are converted to sine/cosine features to capture daily and seasonal patterns.
- Polynomial Regression uses standardized wind speed, its square, and interactions with direction features.
- Ridge Regression standardizes all input features using training-set statistics only.

## Evaluation Metrics

Models are compared using R-squared, Adjusted R-squared, MSE, RMSE, MAE, MAPE and Mean Bias Error (MBE). Full numbers are in [results.md](results.md).

## Results Summary

| Rank (by RMSE) | Model | R2 | RMSE (kW) | MAE (kW) |
|---|---|---:|---:|---:|
| 1 | Ridge Regression | 0.94415 | 3.7939 | 3.1244 |
| 2 | Elastic Net Regression | 0.94404 | 3.7977 | 3.1187 |
| 3 | Lasso Regression | 0.94400 | 3.7990 | 3.1179 |
| 4 | Linear Regression | 0.94398 | 3.7997 | 3.1183 |
| 5 | Polynomial Regression | 0.94352 | 3.8153 | 2.9517 |

Ridge Regression achieved the best overall balance, with the highest R2 (0.94415) and lowest RMSE (3.7939 kW). Polynomial Regression had the lowest MAE but the highest RMSE, suggesting a few larger errors.

## Output Screenshots

### Actual vs Predicted Power

![Actual vs Predicted Power](images/actual-vs-predicted-power.png)

### R-Squared and Error Comparison

![R-Squared and Error Comparison](images/r-squared-and-error-comparison.png)

### Scatter Plots and Mean Bias Error

![Scatter Plots and Mean Bias Error](images/scatter-and-mean-bias-error.png)

## How to Run

1. Open `Regression5models.m` in MATLAB.
2. Place your dataset file in the same folder and update the `filename` variable.
3. Run the script. It trains all five models, prints the comparison table, generates the figures, and saves `Regression_Comparison_Results.csv` and `Wind_Power_Predictions.csv`.

Requires MATLAB with the Statistics and Machine Learning Toolbox (`fitlm`, `fitrlinear`, `lasso`).

## Author

Muhammad Bilal — Final-year Computer Engineering, COMSATS University. Final Year Project: Wind Power Forecasting using a hybrid AI/ML + WAsP model.
