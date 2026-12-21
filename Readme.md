# Python program for Master Thesis

This repository contains the Python code used in the master's thesis, including Heston model calibration, sensitivity analysis and related experiments.

## Requirements

- Python 3.12.8  (version used in this project)

The required Python packages are listed in `requirements.txt`.
To install the dependencies, run:

```bash
pip install -r requirements.txt
```

## Project Workflow

The experiments are organized into separate tasks. Each task can be executed independently, provided that its required input data is available.


### Task 1. Data Preparation

**Directory:** `data_preparing/`

The following scripts must be executed in the specified order:

1. `prepare_market_data.py`
2. `generate_initial_parameter.py`
3. `generate_heston_synthetic_data.py`
4. `generate_sensitivity_data.py`

The generated files are saved in the directory: `data/`.

Details about each script and its output files are provided in the documentation at the beginning of the corresponding Python file.


### Task 2. Heston Calibration with COS Pricing

**Directory:** `calibration/`

Run the following script:

1. `calibration_market_cos.py` – Calibrates the Heston model to market option data from July 13, 2026, using COS pricing and 15 LHS initial guesses. The best calibrated parameters are evaluated on July 13 (in-sample) and July 14 (out-of-sample) through implied volatility fitting.

Calibration results, IV fitting evaluations, and visualization plots are saved in the `results/market_cos/` directory.

### Task 3. Parameter Sensitivity Analysis

**Directory:** `iv/`

Run the following script:

1. `iv_sensitivity.py` – Conducts two sensitivity experiments using synthetic Heston option data:
   - **One-at-a-Time (OAT) Sensitivity:** Examines the effects of individual Heston parameters on implied volatility curves across three variance regimes and different maturities.
   - **Two-Parameter Sensitivity:** Analyzes four parameter pairs using global implied volatility MSE landscapes.

The sensitivity analysis results, including IV comparison plots, MSE landscape data, and figures, are saved in the `results/heston_sensitivity_from_csv/` directory.

### Task 4. Calibration with Synthetic Data

**Directory:** `calibration/`

Run the following script:

1. `calibration_Synthetic_data.py` – Calibrates the Heston model to six synthetic option datasets using COS pricing and 15 LHS initial guesses per scenario. Evaluates parameter recovery accuracy by comparing estimated parameters with their known true values.

The calibration results, including individual runs, mean parameter recovery errors, and best-loss recovery summaries, are saved in the `results/synetic_resluts/` directory.

### Task 5. Heston vs. Black-Scholes Benchmark Comparison

**Directory:** `compare_BS_Heston/`

Run the following scripts **in order**:

1. `moment.py` – Calculates Heston cumulants and risk-neutral moments for July 14, 2026, using parameters calibrated on July 13.
2. `bs_price_compare.py` – Compares Heston and variance-matched Black-Scholes pricing performance, including risk-neutral moments and pricing errors across moneyness and maturities.
3. `bs_pdf_compare.py` – Compares risk-neutral log-return densities and analyzes the effects of correlation and vol-of-vol on density shapes and pricing differences.

The comparison results, including moment calculations, pricing error tables, density analyses, and visualization plots, are saved in the `results/heston_vs_bs/` directory.



### Task 6. Extension: Numerical Accuracy and Calibration Efficiency Analysis

**Directory:** `extension/`

Run the following scripts:

1. `COS_L.py` – Evaluates the numerical accuracy and convergence of the Heston COS pricing method by varying the truncation parameter L and the number of expansion terms N. Compares direct COS and put-call parity pricing errors against published reference prices.

2. `competition.py` – Compares the calibration efficiency of three Heston pricing methods (COS, FFT, and Original Heston) using market data from July 13, 2026. Performs 36 calibration runs with different numerical configurations and initial guesses, comparing computation time, objective loss, and function evaluations (NFEV).

The results, including pricing error tables, convergence plots, and calibration efficiency comparisons, are saved in the `results/extension/COS_L/` and `results/extension/competition/` directories, respectively.
## Notes

- Scripts within each task should be executed in the specified order where applicable.
- Tasks can be run separately if their required input files are available.
- The scripts should be executed from the project root directory.
- Experimental results are stored in the `results/` directory.

## AI Assistance

ChatGPT (OpenAI) was used to transfer market data from Barchart screenshots into Excel files and
to assist with code debugging.