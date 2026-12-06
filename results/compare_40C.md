# Effect of excluding 40 °C

Test/validation RMSE in SOC percentage points, mean ± std over seeds 1–5 (ridge: one deterministic run).
'Without 40 °C': 40 °C excluded from training and test (results/exclude_40C.md).
'With 40 °C': all six temperatures (results/include_40C.md).
'Same 19 runs' leaves the four 40 °C test runs out of the with-40 °C score, so both columns cover the same runs.

## Ridge

| scope | without 40 °C | with 40 °C |
|---|---|---|
| validation (same 5 runs) | 6.08 | 6.20 |
| test, same 19 runs | 6.42 | 6.56 |
| test, all runs | 6.42 (19) | 6.19 (23) |
| test -20 °C | 13.43 | 13.81 |
| test -10 °C | 6.17 | 6.54 |
| test 0 °C | 3.01 | 3.14 |
| test 10 °C | 3.60 | 3.61 |
| test 25 °C | 4.19 | 3.73 |
| test 40 °C | – | 4.46 |

## FNN

| scope | without 40 °C | with 40 °C |
|---|---|---|
| validation (same 5 runs) | 1.65 ± 0.02 | 1.69 ± 0.04 |
| test, same 19 runs | 1.90 ± 0.09 | 1.97 ± 0.05 |
| test, all runs | 1.90 ± 0.09 (19) | 1.90 ± 0.04 (23) |
| test -20 °C | 3.24 ± 0.09 | 3.32 ± 0.07 |
| test -10 °C | 2.10 ± 0.09 | 2.17 ± 0.11 |
| test 0 °C | 1.41 ± 0.06 | 1.43 ± 0.04 |
| test 10 °C | 1.50 ± 0.12 | 1.44 ± 0.05 |
| test 25 °C | 1.28 ± 0.14 | 1.53 ± 0.12 |
| test 40 °C | – | 1.58 ± 0.11 |

## LSTM

| scope | without 40 °C | with 40 °C |
|---|---|---|
| validation (same 5 runs) | 0.99 ± 0.06 | 1.03 ± 0.08 |
| test, same 19 runs | 1.38 ± 0.05 | 1.45 ± 0.11 |
| test, all runs | 1.38 ± 0.05 (19) | 1.57 ± 0.08 (23) |
| test -20 °C | 1.71 ± 0.06 | 1.76 ± 0.14 |
| test -10 °C | 1.62 ± 0.06 | 1.68 ± 0.12 |
| test 0 °C | 1.41 ± 0.08 | 1.51 ± 0.12 |
| test 10 °C | 1.37 ± 0.05 | 1.42 ± 0.09 |
| test 25 °C | 0.76 ± 0.09 | 0.81 ± 0.12 |
| test 40 °C | – | 1.96 ± 0.18 |
