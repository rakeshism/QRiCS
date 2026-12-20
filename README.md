# QRiCS: Quantum-Inspired Risk-Aware Cloud Service Selection

Code and notebooks for the paper
**"QRiCS: Quantum-Inspired Risk-Aware Cloud Service Selection Under Normal, Peak and Failure Conditions"**
(P. Kuleshwar, R. R. Kumar, B. Kumari; submitted to IEEE Access).

## What is here

| Folder | Content |
|---|---|
| `notebooks/` | Eight Jupyter notebooks that run the whole study, in order |
| `src/` | The Python modules (`qcs_*.py`). The notebooks also write these files themselves, so `src/` is a reference copy |
| `tests/` | Unit tests for the scoring code (15) and the quantum step (10) |

## Data

The study uses **WS-DREAM dataset #2** (142 users x 4,500 services x 64 time slices of 15 min).
Download it from the WS-DREAM project page and place `rtdata.txt` and `tpdata.txt` in the folder that holds the notebooks
(any sub-folder also works; Step 1 searches for them). The data are not redistributed here.

## How to run

1. Use Python 3.13 and install the packages in `requirements.txt` (versions used in the paper).
2. Put all notebooks and the two data files in one folder.
3. Run the notebooks in this order, each with *Run All*:

| Notebook | Paper section | Output folder |
|---|---|---|
| `Step1_WSDREAM_loader_v3` | V (cohort, candidate services, situations) | `step1_output/` |
| `Step2_classical_scoring_v2` | III (Steps 0-5), unit tests | `step2_output/` |
| `Step3_quantum_aggregation` | IV (Step 6, circuit), unit tests | `step3_output/` |
| `Step4_experiments` | VI (calibration, baselines, ablation, bootstrap, sensitivity, circuit accuracy) | `step4_output/` |
| `Step4b_validation` | VI (hold-out validation, first protocol) | `step4b_output/` |
| `Step4c_review_checks` | VI (leakage-free re-run, provider-aware statistics, sensitivity to illustrative inputs) | `step4c_output/` |
| `Step4d_robustness` | VI (parameter and setting robustness) | `step4d_output/` |
| `Step4e_persistence` | VI (pre-specified test: does the quantum step help when inconsistency persists?) | `step4e_output/` |

Step 1 converts the text files to NumPy caches once (a few minutes); later steps reuse them.

## Fixed settings and seeds

* Bootstrap: 500 resamples of time slices within each situation, seed 2026.
* Hold-out: forward = decide on slices 0-31, judge on 32-63; reverse = the opposite. 200 sets of five services, seed 2026.
* Provider (pigeonhole) bootstrap: seed 0 (2,000 replicates in Step 4c, 1,000 in Step 4d).
* Circuits: Qiskit Aer, 20 runs per setting, run seed = 1000 x shots + run; readout calibration seed = run seed + 7; transpiler seed 7.
* Noise model: depolarising 1e-3 (sx, x), 1e-2 (cx), symmetric readout error 2 %.
* All circuits ran on simulators; none ran on quantum hardware.

The full list is Table "Settings needed to reproduce the experiments" in the paper.

## Running the tests

```
cd tests
python -m pytest -q        # needs src/ on the path, e.g. PYTHONPATH=../src
```
