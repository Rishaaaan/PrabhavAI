# PrabhavAI — Step 1: Dataset and baseline model

This starter project constructs an initial district-level research table from the IPI workbook and runs an exploratory ADP baseline. It is **not an Unsloth fine-tuning project yet**. First we must validate the data and establish a transparent causal-analysis baseline.

## Contents

- `data/raw/adp_official_list.csv`: the 112 names extracted from the NITI Aayog list you supplied.
- `data/processed/adp_official_list_crosswalk.csv`: audit trail linking each official-list name to an IPI district ID, with aliases explicitly recorded.
- `data/processed/ipi_nutrition_analysis_candidates.csv`: 720 rows with 2016/2021 child underweight, stunting and wasting outcomes, 95% credible intervals, and candidate 2016 covariates.
- `data/processed/data_audit.txt`: summary of row counts and missing values.
- `src/01_prepare_dataset.py`: rebuilds the derived dataset from the original IPI workbook using Python's standard library.
- `src/02_baseline_did.py`: runs a simple unadjusted and an adjusted first-difference baseline.
- `results/`: results from the exploratory run on the supplied workbook.

## Step A — review treatment mapping before trusting results

Open `data/processed/adp_official_list_crosswalk.csv` in Excel. It contains 112 rows; verify every mapped district ID. Aliases are explicit rather than hidden. Pay extra attention to historical names and the Sikkim mapping (`Soreng` to `West District`). The IPI geography and current official district names do not always share the same boundaries. Treat the results as provisional until the launch-era treatment mapping is independently checked.

## Step B — recreate the prepared dataset on your PC

1. Copy your `IPI_District_Data.xlsx` into `data/raw/`.
2. From this project directory, run:

   ```powershell
   py src/01_prepare_dataset.py --ipi-xlsx data/raw/IPI_District_Data.xlsx --adp-list-csv data/raw/adp_official_list.csv
   ```

This recreates `data/processed/ipi_nutrition_analysis_candidates.csv`, the crosswalk and the audit report. It does not overwrite the source workbook.

## Step C — run the baseline model (Windows PowerShell)

Install Python 3.11 or later if needed, then open PowerShell in this folder and run:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python src/02_baseline_did.py
```

Outputs appear in `results/baseline_results.txt` and `results/baseline_results.json`.

## How to interpret the baseline

The primary outcome is `child_underweight_change_pp = 2021 prevalence - 2016 prevalence`; a negative change means prevalence fell. The `adp_treated` coefficient compares the outcome change in mapped ADP districts with the change in comparison districts. A negative coefficient indicates a larger fall in treated districts under the model assumptions.

The first-difference regression is algebraically related to a two-period DiD, but this is only an exploratory baseline. There is one pre-period and one post-period, so parallel pre-trends cannot be tested. The NFHS-5 survey overlaps COVID-era fieldwork, and the IPI district prevalence values are model-based estimates with their own credible intervals. The simple regression currently does not propagate that estimate uncertainty or fully address spatial dependence. Never call this a proven causal effect.

## Why we are not starting with Unsloth

Unsloth fine-tunes an LLM for language tasks; it does not estimate causal effects from district tables. Once the research dataset and baseline are validated, we can add causal-ML methods such as EconML's `LinearDML` and `CausalForestDML`. A separate language assistant can later explain their outputs using evidence, but it should not invent estimates.
