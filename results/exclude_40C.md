# Results: exclude_40C

Source: `outputs\archive_no_40C`. RMSE / MAE / max error in SOC percentage points; mean ± std over seeds (ridge is deterministic, one run).

## RMSE

| scope | Ridge | FNN | LSTM |
|---|---|---|---|
| validation | 6.08 | 1.65 ± 0.02 | 0.99 ± 0.06 |
| test (all) | 6.42 | 1.90 ± 0.09 | 1.38 ± 0.05 |
| test -20 °C | 13.43 | 3.24 ± 0.09 | 1.71 ± 0.06 |
| test -10 °C | 6.17 | 2.10 ± 0.09 | 1.62 ± 0.06 |
| test 0 °C | 3.01 | 1.41 ± 0.06 | 1.41 ± 0.08 |
| test 10 °C | 3.60 | 1.50 ± 0.12 | 1.37 ± 0.05 |
| test 25 °C | 4.19 | 1.28 ± 0.14 | 0.76 ± 0.09 |

## MAE

| scope | Ridge | FNN | LSTM |
|---|---|---|---|
| validation | 4.26 | 1.21 ± 0.03 | 0.69 ± 0.04 |
| test (all) | 4.38 | 1.35 ± 0.09 | 0.97 ± 0.05 |
| test -20 °C | 10.62 | 2.29 ± 0.10 | 1.23 ± 0.05 |
| test -10 °C | 4.79 | 1.63 ± 0.07 | 1.19 ± 0.07 |
| test 0 °C | 2.57 | 1.07 ± 0.05 | 1.00 ± 0.07 |
| test 10 °C | 2.97 | 1.16 ± 0.11 | 0.98 ± 0.03 |
| test 25 °C | 3.36 | 1.00 ± 0.14 | 0.56 ± 0.07 |

## Max absolute error

| scope | Ridge | FNN | LSTM |
|---|---|---|---|
| validation | 44.86 | 17.33 ± 0.30 | 5.48 ± 0.83 |
| test (all) | 38.94 | 18.23 ± 0.72 | 11.62 ± 2.13 |
| test -20 °C | 38.94 | 18.23 ± 0.72 | 11.62 ± 2.13 |
| test -10 °C | 17.88 | 9.12 ± 0.26 | 8.55 ± 0.72 |
| test 0 °C | 9.34 | 5.92 ± 0.20 | 8.27 ± 0.55 |
| test 10 °C | 13.16 | 7.38 ± 0.22 | 7.24 ± 0.47 |
| test 25 °C | 15.32 | 4.02 ± 0.32 | 3.63 ± 0.31 |

## Runs

| model | params | seeds |
|---|---|---|
| Ridge | 10 | 5 |
| FNN | 6913 | 1 2 3 4 5 |
| LSTM | 51009 | 1 2 3 4 5 |
