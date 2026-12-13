# Results — WPF Using Regression Models on MATLAB

Real MATLAB run output provided by Muhammad Bilal. The dataset is confidential and not included in this repository.

## Dataset Split

- Total samples: 108,000
- Training samples: 86,400 (first 80%, chronological)
- Testing samples: 21,600 (last 20%, chronological)
- Inputs: wind speed, wind direction (sine/cosine), hour of day (sine/cosine), day of year (sine/cosine)
- Target: Power (kW)

## Regression Model Comparison

| Model | R2 | Adjusted R2 | MSE | RMSE | MAE | MAPE | MBE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Linear Regression | 0.94398 | 0.94396 | 14.438 | 3.7997 | 3.1183 | 364.73 | -0.096251 |
| Polynomial Regression | 0.94352 | 0.94349 | 14.556 | 3.8153 | 2.9517 | 280.98 | 0.13069 |
| Ridge Regression | 0.94415 | 0.94413 | 14.393 | 3.7939 | 3.1244 | 350.14 | -0.09826 |
| Lasso Regression | 0.94400 | 0.94398 | 14.433 | 3.7990 | 3.1179 | 364.51 | -0.095338 |
| Elastic Net Regression | 0.94404 | 0.94402 | 14.422 | 3.7977 | 3.1187 | 362.17 | -0.095643 |

## Models Ranked by RMSE

1. Ridge Regression — RMSE 3.7939 kW, R2 0.94415
2. Elastic Net Regression — RMSE 3.7977 kW, R2 0.94404
3. Lasso Regression — RMSE 3.7990 kW, R2 0.94400
4. Linear Regression — RMSE 3.7997 kW, R2 0.94398
5. Polynomial Regression — RMSE 3.8153 kW, R2 0.94352

## Interpretation

- All five models explain about 94.4% of the variance in wind power output, so the linear relationship between wind speed, direction, time features and power is already very strong in this dataset.
- Ridge Regression is the best overall model by R2 and RMSE. The differences between Ridge, Elastic Net, Lasso and Linear Regression are very small, which suggests the features are not causing serious overfitting.
- Polynomial Regression has the lowest MAE (2.9517 kW) but the highest RMSE, meaning its typical error is smaller while a smaller number of larger errors pull its RMSE up. Its positive MBE (+0.13069 kW) also shows slight underprediction on average, while the other four models slightly overpredict.
- MAPE values are very large because actual power is often close to zero, which makes percentage errors explode even when absolute errors are only a few kW. RMSE and MAE in kW are the more meaningful metrics here.

## Figures

See the `images/` folder for the MATLAB output screenshots: actual vs predicted power, R-squared comparison, MSE/RMSE/MAE comparison, mean bias error comparison, and actual vs predicted scatter plots.
