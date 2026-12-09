# State-of-Charge Estimation for the LG 18650HG2 Cell Across −20 °C to 40 °C

![Python](https://img.shields.io/badge/python-3.12-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![Course](https://img.shields.io/badge/UBCO-ENGR%20418-002145)

Machine-learning estimation of a lithium-ion battery's **state of charge (SOC)** from measured
**voltage, current and cell temperature**, using the public McMaster LG 18650HG2 drive-cycle
dataset. We compare three models (ridge regression, a feed-forward neural network and an LSTM)
across six ambient temperatures, and diagnose **where, when and why** the error grows in the cold.

> **ENGR 418 (Applied Machine Learning), UBC Okanagan.**
> Siam Ibne Nasir (sub-zero temperature analysis) · Aryan Roshan (warm-temperature analysis, feature experiments, LSTM)

## 🎥 Video presentation

[![Watch the presentation on YouTube](https://img.youtube.com/vi/GDkyuXR2anw/hqdefault.jpg)](https://youtu.be/GDkyuXR2anw)

▶️ **[Watch on YouTube](https://youtu.be/GDkyuXR2anw)**

---

## Contents

- [Key results](#key-results)
- [Repository layout](#repository-layout)
- [Setup](#setup)
- [Get the data](#get-the-data)
- [Quick start](#quick-start)
- [Reproduce every result](#reproduce-every-result)
- [How the pipeline works](#how-the-pipeline-works)
- [Diagnostic findings](#diagnostic-findings)
- [Configuration reference](#configuration-reference)
- [Troubleshooting](#troubleshooting)
- [Limitations](#limitations)
- [Contributing](#contributing)
- [Credits and references](#credits-and-references)

---

## Key results

Test set: 23 held-out standard drive cycles (UDDS, HWFET, LA92, US06) at six temperatures.
RMSE in **SOC percentage points**, mean ± standard deviation over seeds 1–5 (ridge regression is
deterministic, so it is a single run). Source: [`results/include_40C.md`](results/include_40C.md).

| Test set | Ridge | FNN | LSTM |
|---|---:|---:|---:|
| **All runs** | 6.19 | 1.90 ± 0.04 | **1.57 ± 0.08** |
| −20 °C | 13.81 | 3.32 ± 0.07 | **1.76 ± 0.14** |
| −10 °C | 6.54 | 2.17 ± 0.11 | **1.68 ± 0.12** |
| 0 °C | 3.14 | **1.43 ± 0.04** | 1.51 ± 0.12 |
| 10 °C | 3.61 | 1.44 ± 0.05 | **1.42 ± 0.09** |
| 25 °C | 3.73 | 1.53 ± 0.12 | **0.81 ± 0.12** |
| 40 °C | 4.46 | **1.58 ± 0.11** | 1.96 ± 0.18 |
| Parameters | 10 | 6,913 | 51,009 |

**In one paragraph:** the FNN cuts the ridge error by about 3×, but its error at −20 °C is about
twice its error at 0–40 °C. Half of the −20 °C squared error happens in the **first 10 minutes**
of each run, which is only about 12 % of the data. Three engineered feature groups did not help.
An LSTM, which sees the last 120 s of raw measurements, cuts the −20 °C RMSE by 47 %, but it is
**worse than the FNN at 40 °C**, where there are only three training runs.

---

## Repository layout

```text
battery-life-cycle/
├── configs/
│   ├── default.yaml              # shared baseline: data paths, split, features, model settings
│   └── exp_charge_windows.yaml   # example experiment config (long charge-history windows)
├── data/                         # NOT in git: download it yourself (see "Get the data")
│   ├── raw/LG_HG2_data/          # original Digatron CSV files, one folder per temperature
│   └── processed/                # built by scripts/prepare_data.py
├── notebooks/
│   ├── neg_temp_analysis.ipynb   # cold diagnosis (−20, −10, 0 °C)
│   ├── pos_temp_analysis.ipynb   # warm diagnosis (10, 25, 40 °C) + with/without 40 °C
│   ├── feature_group_a.ipynb     # experiment A: charge moved over trailing windows
│   ├── feature_group_b.ipynb     # experiment B: cell warming
│   └── feature_group_c.ipynb     # experiment C: resistance and compensated voltage
├── outputs/                      # training outputs (mostly ignored by git)
│   ├── diagnosis/                # committed figures used below and in the report
│   └── fnn/seed*/                # committed FNN metrics for seeds 1–4 + seed_summary.csv
├── results/                      # committed summary tables (Markdown + CSV)
│   ├── include_40C.md            # final baseline: ridge / FNN / LSTM, six temperatures
│   ├── exclude_40C.md            # same models trained and tested without 40 °C
│   └── compare_40C.md            # side-by-side effect of 40 °C
├── scripts/
│   ├── prepare_data.py           # raw CSV → one labelled 1 Hz parquet file
│   ├── check_processed.py        # read-only data audit (gaps, ranges, capacities, …)
│   ├── train.py                  # train + evaluate ridge / FNN / LSTM
│   ├── summarize_seeds.py        # mean ± std across seeds
│   ├── results_table.py          # builds results/*.md tables
│   ├── compare_40C.py            # with vs without 40 °C comparison
│   ├── compare_lstm_fnn.py       # FNN vs LSTM by run segment + restart (shortcut) check
│   └── make_report_figures.py    # redraws the report figures in one style
├── src/soc/                      # the Python package used by every script and notebook
│   ├── io.py                     # read Digatron CSV exports
│   ├── labeling.py               # reference SOC (coulomb counting)
│   ├── features.py               # 1 Hz resampling, rolling means, experiment features
│   ├── data.py                   # file-level split, standardizer, PyTorch datasets
│   ├── models.py                 # FNN and LSTM definitions
│   └── metrics.py                # RMSE / MAE / max error
└── requirements.txt
```

---

## Setup

**Requirements:** Python 3.12 (3.10+ should work), Git, about 2 GB of free disk space, and no GPU
(everything was trained on a laptop CPU).

### 1. Clone the repository

```bash
git clone https://github.com/arynrosh/battery-life-cycle.git
cd battery-life-cycle
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

| Shell | Activate command |
|---|---|
| Windows: Git Bash | `source .venv/Scripts/activate` |
| Windows: PowerShell | `.venv\Scripts\Activate.ps1` |
| Windows: Command Prompt | `.venv\Scripts\activate.bat` |
| macOS / Linux | `source .venv/bin/activate` |

Your prompt should now start with `(.venv)`.

### 3. Install the dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

This installs numpy (≥ 2.0), pandas, pyarrow, scikit-learn, PyTorch, matplotlib, PyYAML and
ipykernel (for the notebooks).

> [!TIP]
> Check that you are using the environment's Python with `python -c "import sys; print(sys.executable)"`.
> The path should end in `.venv/...`. On Windows, if it points to `C:/msys64/...`, the environment
> is not active (see [Troubleshooting](#troubleshooting)).

---

## Get the data

The dataset (~600 MB) is **not stored in this repository**.

1. Download **LG 18650HG2 Li-ion Battery Data** from Mendeley Data:
   <https://data.mendeley.com/datasets/b5mj79w5w9/2> (DOI: 10.17632/b5mj79w5w9.2).
2. Unzip it and move the six temperature folders so the layout is exactly:

```text
data/raw/LG_HG2_data/
├── n20degC/    # −20 °C   (n = negative)
├── n10degC/    # −10 °C
├── 0degC/
├── 10degC/
├── 25degC/
└── 40degC/
    └── 556_UDDS.csv, 556_HWFET.csv, 562_Mixed1.csv, … (Digatron CSV exports)
```

If you keep the data somewhere else, change `raw_root` in [`configs/default.yaml`](configs/default.yaml).

> [!NOTE]
> The official dataset readme and the LG HG2 technical PDF are included in the download.
> They describe the charging protocol and the test order, and why drive cycles stop at 95 % of the 1C capacity.

---

## Quick start

From the repository root, with the environment active:

```bash
# 1. Build the processed dataset (~20 s)
python scripts/prepare_data.py

# 2. (optional) audit the processed data; prints checks, writes nothing
python scripts/check_processed.py

# 3. Train one model of each type
python scripts/train.py --model linear            # seconds
python scripts/train.py --model fnn --seed 5      # ~3 min on a laptop CPU
python scripts/train.py --model lstm --seed 5     # ~15–20 min on a laptop CPU
```

**What you should see**

- `prepare_data.py` prints the 1C capacity of every test session and a list of skipped
  incomplete runs (25 °C HWFET, 40 °C Mixed4–8), and it ends with
  `Wrote 443,030 rows from 64 runs -> data/processed/drive_cycles_1hz.parquet`.
- `train.py` prints the training progress, then validation and test RMSE overall and per temperature.
  The seed-5 FNN should give a test RMSE of about **1.92** (−20 °C ≈ 3.42).

**Where the outputs go**

```text
outputs/<model>/seed<N>/
├── metrics.json     # validation/test RMSE, MAE, max error, overall and per temperature
├── per_run.csv      # metrics for every test drive cycle
├── model.pt         # trained weights + scaler + config (not committed to git)
└── plots/test_<T>C.png   # true vs predicted SOC for each test run
```

Without `--seed`, results go to `outputs/<model>/` and use the `seed` value in the config.

---

## Reproduce every result

The commands below use Git Bash / macOS / Linux syntax. In PowerShell, run each `for` loop as
separate commands (one per seed).

### 1. Final baseline (six temperatures, seeds 1–5)

```bash
python scripts/prepare_data.py
python scripts/train.py --model linear
for s in 1 2 3 4 5; do python scripts/train.py --model fnn  --seed $s; done
for s in 1 2 3 4 5; do python scripts/train.py --model lstm --seed $s; done

# mean ± std tables
python scripts/summarize_seeds.py outputs/fnn --save outputs/fnn/seed_summary.csv
python scripts/results_table.py outputs results/include_40C
```

Expected total time on a CPU: about 15 min for the FNN and 1.5 h for the LSTM.

### 2. Sensitivity check: without 40 °C

40 °C has only three complete training runs and no validation run, so we also trained every
model without it. Create a separate config so the two setups do not overwrite each other:

```bash
cp configs/default.yaml configs/no40C.yaml
```

Edit `configs/no40C.yaml` and change two lines:

```yaml
outputs_dir: outputs/archive_no_40C
split:
  temps: [-20, -10, 0, 10, 25]
```

Then train and compare:

```bash
python scripts/train.py --model linear --config configs/no40C.yaml
for s in 1 2 3 4 5; do python scripts/train.py --model fnn  --seed $s --config configs/no40C.yaml; done
for s in 1 2 3 4 5; do python scripts/train.py --model lstm --seed $s --config configs/no40C.yaml; done

python scripts/results_table.py outputs/archive_no_40C results/exclude_40C
python scripts/compare_40C.py          # writes results/compare_40C.md
```

### 3. FNN vs LSTM in detail

Needs the seed-5 FNN and LSTM from step 1.

```bash
python scripts/compare_lstm_fnn.py
```

This prints:
- RMSE per run segment (first 0–5 min, 5–10 min, middle, final rest) for both models
- the bias near full charge (95–100 % SOC)
- the training-set error (an overfitting check)
- a **restart check**: every test run is restarted 20 minutes in, to test whether the LSTM simply learned "start of run = 100 %"

It also saves `outputs/lstm/lstm_vs_fnn_error_vs_time.png`.

### 4. Notebooks (diagnosis and feature experiments)

```bash
python -m ipykernel install --user --name soc-venv    # one-time: register the environment
```

Open a notebook in VS Code or Jupyter, select the `.venv` / `soc-venv` kernel, and use **Run All**.

| Notebook | Needs | What it does |
|---|---|---|
| `neg_temp_analysis.ipynb` | seed-5 FNN | Cold diagnosis: error by run segment, HWFET deep dive, tester limits, start-up recovery |
| `pos_temp_analysis.ipynb` | seed-5 FNN | Warm diagnosis, capacity relabelling, with/without 40 °C |
| `feature_group_a/b/c.ipynb` | baseline FNN seeds 1–5 | Trains and caches feature-experiment models in `outputs/feature_group_*/` |

Each diagnosis notebook first reloads the saved model and checks that it reproduces the saved
test metrics exactly. If that cell fails, retrain the model (step 1).

### 5. Report figures

```bash
python scripts/make_report_figures.py     # → outputs/report_figures/fig01_*.png … fig12_*.png
```

Needs the seed-5 FNN and LSTM **and** the feature-experiment checkpoints, so run the three
`feature_group_*` notebooks first.

---

## How the pipeline works

```mermaid
flowchart LR
    A["Raw Digatron CSVs<br/>10 Hz, 6 temperatures"] --> B["prepare_data.py<br/>reference SOC + 1 Hz resampling<br/>+ rolling means"]
    B --> C[("drive_cycles_1hz.parquet<br/>443,030 rows · 64 runs")]
    C --> D["File-level split<br/>train Mixed1–7 · val Mixed8<br/>test UDDS/HWFET/LA92/US06"]
    D --> E1["Ridge"]
    D --> E2["FNN 64-64-32"]
    D --> E3["LSTM 2×64, 120 s"]
    E1 & E2 & E3 --> F["metrics.json / per_run.csv<br/>→ results/*.md"]
    F --> G["Diagnosis notebooks<br/>+ report figures"]
```

### 1. Reference SOC (labels)

Every drive-cycle file starts right after a full charge (1C to 4.2 V, 50 mA cut-off), and the
tester's charge counter `Ah(t)` resets at the start of each file. Drive cycles stop once **95 %
of the cell's 1C capacity at that temperature** has been removed. So for each run:

```text
C_ref  = (total Ah removed in the run) / 0.95
SOC(t) = 1 + Ah(t) / C_ref          (Ah is negative while discharging)
```

Every run therefore starts at 100 % and ends at 5 % by construction. SOC is **relative to the
capacity available at that temperature**: about 2.71 Ah at 25 °C but only about 1.64 Ah at −20 °C.
`C_ref` uses end-of-run information, so it is used only to build labels, never as a model input.

### 2. Data cleaning and resampling

- Raw 10 Hz data is binned to **1 Hz**: the mean of voltage, current and temperature, and the last value of the charge counter.
- **Incomplete files are skipped:** `25degC/551_HWFET` (a 10-minute pause with no discharge) and `40degC/562_Mixed4–8` (each stops after about 0.19 Ah).
- `check_processed.py` confirms there are no missing values and no physically implausible samples, so no outliers are removed. One 416 s logging gap (in a −10 °C training run) is kept.

### 3. Train / validation / test split, by whole files

| Split | Drive cycles | Runs | Samples |
|---|---|---:|---:|
| Train | Mixed1–7 | 36 | 231,428 |
| Validation | Mixed8 (early stopping) | 5 | 35,728 |
| Test | UDDS, HWFET, LA92, US06 | 23 | 175,874 |

We **never split by random rows**: neighbouring 1 Hz samples are almost identical, so a random
split leaks information and gives unrealistically good scores. All temperatures are in every
split, and temperature is a model input. 40 °C has no validation run (its Mixed4–8 files are
incomplete), and 25 °C has no HWFET test run.

### 4. Features and models

| Model | Inputs | Architecture and training |
|---|---|---|
| **Ridge** | 9 features | L2 regularization (α = 1); predictions clipped to [0, 1] |
| **FNN** | 9 features | 64 → 64 → 32, Leaky ReLU, sigmoid output; Adam (lr 0.001, weight decay 0.0001), batch 512, up to 60 epochs, early stopping (patience 10) |
| **LSTM** | raw V, I, T, last 120 s | 2 layers × 64 units, sigmoid output; Adam (lr 0.001), batch 256, up to 30 epochs, early stopping (patience 6), every 2nd window used in training |

- **The 9 features:** voltage, current and cell temperature, plus the trailing (causal) means of voltage and current over **30 s, 120 s and 300 s**. The rolling means tell a memoryless model about recent load. They are row-based on the 1 Hz grid, so a window can span a logging gap.
- **Common to all models:** inputs are standardized with training-set statistics only, both networks minimize mean squared error, and the weights from the best validation epoch are kept.
- **LSTM start of run:** windows never cross between runs. The first 119 samples of a run are padded by repeating its first sample.

### 5. Metrics

Errors are in **SOC percentage points** (`e = 100 × (predicted − true)`; positive means the model
over-estimates). RMSE, MAE and maximum absolute error are pooled over all samples, including the
600 s rest at the end of every test run. Neural-network results are the mean ± sample standard
deviation over seeds 1–5.

---

## Diagnostic findings

These figures are committed in [`outputs/diagnosis/`](outputs/diagnosis/). They come from the
seed-5 FNN on the final six-temperature baseline (`neg_temp_analysis.ipynb` and `pos_temp_analysis.ipynb`).

### The cold error is concentrated at the start of each run

![FNN mean absolute error against time from the start of each test run, for every temperature](https://raw.githubusercontent.com/arynrosh/battery-life-cycle/main/outputs/diagnosis/error_vs_time_all.png)

At −20 °C, the **first 10 minutes hold 50.2 % of the squared error** while covering about 12 % of
the −20 °C test data. The first-five-minute RMSE is 8.38 points, about 4.6× the 25 °C value. A
second, independently trained FNN (seed 42) gives 50.0 %.

| Temperature | RMSE 0–5 min | RMSE 5–10 min | RMSE middle | RMSE final rest | First-10-min share of squared error |
|---|---:|---:|---:|---:|---:|
| −20 °C | 8.38 | 5.06 | 2.64 | 2.16 | **50.2 %** |
| −10 °C | 3.43 | 3.27 | 2.16 | 1.57 | 19.6 % |
| 25 °C | 1.84 | 1.74 | 1.50 | 1.33 | 8.5 % |

### Recovery is not explained by the cell warming up

![−20 °C test runs: signed error, 60 s rolling error with the recovery threshold, and cell temperature rise](https://raw.githubusercontent.com/arynrosh/battery-life-cycle/main/outputs/diagnosis/recovery_m20C.png)

Three of the four −20 °C test runs recover (60 s error stays below 3 points) after about
**8.5–9 minutes**, with the same timing on two trained models:

| Run (−20 °C) | Seed 42 (min) | Seed 5 (min) |
|---|---:|---:|
| HWFET | 8.50 | 8.47 |
| LA92 | 8.88 | 8.92 |
| UDDS | 8.55 | 9.02 |
| US06 | 15.43 | 15.43 |

In UDDS, the error shrinks while the cell is **cooling**, so self-heating alone cannot explain
recovery. US06 is different: its start-up error ends early and is followed by a separate
over-estimate.

### The same drive cycle gets much worse below 0 °C

![HWFET test runs at every available temperature: signed error, 300 s mean voltage and cell warming](https://raw.githubusercontent.com/arynrosh/battery-life-cycle/main/outputs/diagnosis/hwfet_compare_temps.png)

The HWFET current profile is almost identical at every temperature (correlation ≥ 0.97), but the
voltage sag in the first 10 minutes grows from 0.30 V at 10 °C to 0.91 V at −20 °C. The largest
single error is −18.5 points, 2.25 minutes into the −20 °C HWFET run.

### Other findings

- **Tester limits are not the main cause.** At −20 °C, only about 10 % of the squared error happens at the 2.8 V voltage floor or at a current limit.
- **Cold error is not a labelling problem.** Relabelling the test runs with the training-session capacity helps at 10–40 °C (≈ 0.25 points) but makes −20 °C *worse*.
- **The final rest flips direction.** During the 600 s rest at the end of each run, the prediction drifts upward in the cold (+0.93 points at −20 °C) and downward when warm (−1.6 points at 25 °C).
- **Engineered features did not help** (validation RMSE, paired seeds):

  | Feature group | Seeds | Baseline | With group | Δ RMSE |
  |---|---:|---:|---:|---:|
  | A: charge moved over trailing windows | 2 | 1.68 | 1.94 | +0.26 |
  | B: cell warming | 5 | 1.69 | 2.01 | +0.32 |
  | C: resistance and compensated voltage | 5 | 1.69 | 2.03 | +0.34 |

- **Dropping 40 °C changes little.** On the 19 test runs both setups share, including 40 °C raises the FNN RMSE from 1.90 to 1.97 and the LSTM RMSE from 1.38 to 1.45 (about one seed's spread). See [`results/compare_40C.md`](results/compare_40C.md).

![Test RMSE by temperature with and without 40 °C, for the FNN and the LSTM](https://raw.githubusercontent.com/arynrosh/battery-life-cycle/main/outputs/diagnosis/remove_40C_rmse_by_temp.png)

---

## Configuration reference

All settings live in [`configs/default.yaml`](configs/default.yaml). **Do not edit the shared
`default.yaml` for experiments.** Copy it to a new file in `configs/`, give it its own
`outputs_dir` (and its own `processed_path`, if you change preprocessing), and pass it with
`--config`.

| Key | Default | Meaning |
|---|---|---|
| `raw_root` | `data/raw/LG_HG2_data` | Folder with the six temperature folders |
| `processed_path` | `data/processed/drive_cycles_1hz.parquet` | Output of `prepare_data.py` |
| `outputs_dir` | `outputs` | Where `train.py` writes results |
| `resample_hz` | `1.0` | Resampling rate |
| `rolling_windows_s` | `[30, 120, 300]` | Rolling-mean windows for ridge / FNN |
| `charge_windows_s` | `[]` | Experiment A: trailing charge windows, e.g. `[120, 300, 600]` |
| `warming_features` | `[]` | Experiment B: any of `dT_start`, `dT_amb`, `dTdt_120s` |
| `response_features` | `[]` | Experiment C: any of `r_step`, `v_ocv` |
| `split.train / val / test` | Mixed1–7 / Mixed8 / standard cycles | File-level split by drive-cycle name |
| `split.temps` | `[-20, -10, 0, 10, 25, 40]` | Ambient temperatures to include |
| `fnn.*`, `lstm.*` | see file | Architecture and training settings |
| `seed` | `5` | Default seed when `--seed` is not given |

Useful `train.py` options:

```bash
python scripts/train.py --model {linear,fnn,lstm} --seed N --config configs/<file>.yaml
python scripts/train.py --model fnn --epochs 2          # quick smoke test
```

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `No CSVs found under data/raw/LG_HG2_data` | The data is missing or in the wrong place. Check the folder layout in [Get the data](#get-the-data) |
| `FileNotFoundError: data/processed/drive_cycles_1hz.parquet` | Run `python scripts/prepare_data.py` first |
| `FileNotFoundError: outputs/.../seed5/model.pt` | Model files are not in git. Train them: `python scripts/train.py --model fnn --seed 5` (and `--model lstm`) |
| `ModuleNotFoundError: soc` in a notebook | Start Jupyter / VS Code from the repository root, and select the `.venv` kernel |
| `python` points to `C:/msys64/...` (Windows) | Reactivate the environment (`source .venv/Scripts/activate`) or recreate it with a standard Python installation |
| `np.trapezoid` not found | numpy is too old. Run `python -m pip install "numpy>=2.0"` |
| LSTM training is slow | Expected on CPU (about 15–20 min per seed). Use `--epochs 2` for a quick test |
| Your numbers differ slightly from the tables | Small differences in the second decimal between machines are normal. Compare against the mean ± std |
| `git status` shows many modified files you didn't change | Usually only line endings. `git diff --ignore-cr-at-eol` shows whether anything really changed |

---

## Limitations

- **One cell and one chemistry**, tested in a lab chamber. The results may not transfer to other cells, aged cells or changing outdoor conditions.
- **40 °C is under-represented**: 3 training runs and no validation run. The LSTM's weakness at 40 °C is likely related.
- **Every run starts fully charged after a rest.** History-based models can partly learn "start of run = 100 %"; `compare_lstm_fnn.py` includes a restart check for this.
- **Test-set diagnosis** informed later model choices, so the final test scores may be slightly optimistic.
- **The LSTM may be under-trained**: 2 of 5 seeds reached the 30-epoch cap. It also has about 7× more parameters than the FNN.
- Per-seed LSTM and ridge metrics are **not committed**, only the summary tables in `results/`. Retrain to regenerate them.

---

## Contributing

1. Create a branch from `main`: `git checkout -b <short-topic-name>`.
2. Put experiments in a **new config file** and a separate `outputs_dir`. Do not change `configs/default.yaml` or remove shared results without agreeing as a team.
3. Generated files (`data/`, `outputs/`, `*.pt`) are ignored. To commit a result file on purpose, use `git add -f <file>`.
4. Open a pull request with a short description: **what changed, why, and the key results (before → after)**.

---

## Credits and references

**Dataset:** P. Kollmeyer, M. Naguib and M. Skells, "LG 18650HG2 Li-ion battery data," Mendeley Data,
v2, 2020, doi: [10.17632/b5mj79w5w9.2](https://doi.org/10.17632/b5mj79w5w9.2). Tests performed at
McMaster University, Hamilton, Ontario.

**Further reading**

1. C. Vidal, O. Gross, R. Gu, P. J. Kollmeyer and A. Emadi, "xEV Li-ion battery low-temperature effects—Review," *IEEE Trans. Veh. Technol.*, vol. 68, no. 5, pp. 4560–4572, 2019.
2. E. Chemali, P. J. Kollmeyer, M. Preindl and A. Emadi, "State-of-charge estimation of Li-ion batteries using deep neural networks: A machine learning approach," *J. Power Sources*, vol. 400, pp. 242–255, 2018.
3. C. Vidal, P. Kollmeyer, E. Chemali and A. Emadi, "Li-ion battery state of charge estimation using long short-term memory recurrent neural network with transfer learning," in *Proc. IEEE ITEC*, 2019.
4. A. Bhattacharjee, A. Verma, S. Mishra and T. K. Saha, "Estimating state of charge for xEV batteries using 1D convolutional neural networks and transfer learning," arXiv preprint arXiv:2011.00841, 2020.
5. C. J. G. Vidal, "Deep neural networks for improved terminal voltage and state-of-charge estimation of lithium-ion batteries for traction applications," Ph.D. dissertation, McMaster Univ., 2020.

Developed for ENGR 418 at UBC Okanagan. Parts of the code and documentation were written with AI
assistance (Claude); see the course AI-usage declaration.
