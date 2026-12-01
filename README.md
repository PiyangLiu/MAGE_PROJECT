# A finite-support convex Massieu approximation for global phase equilibrium

**Authors:** Piyang Liu, Kai Zhang, Shuyu Sun, Xia Yan and Jun Yao  
**arXiv preprint:** [https://arxiv.org/abs/2611.35026](https://arxiv.org/abs/2611.35026)  
**Initial public release:** v1.0.0

This repository contains the Python implementation and frozen support models for the study. MAGE represents each phase with a smooth convex approximation to its Massieu potential. The potential value gives pressure, its gradient gives thermodynamic density states, and competition between phase branches supplies equilibrium closure. The implementation covers binary and nonisothermal Peng-Robinson equilibrium, GERG-2008 compatibility, analytic liquid-liquid demixing, composite gas-brine equilibrium, fully implicit ternary flow, six-component timing and intrinsic-dimension controls.

## Contents

- `reproduce.py` builds the selected support representations and evaluates the equilibrium benchmarks.
- `plot_figures.py` creates the main and supplementary figures with Python and Matplotlib.
- `supplementary_tables.py` and `paper_tables.py` assemble numerical tables from calculated or archived results.
- `validate.py`, `flow_run.py`, and `pr_equilibrium_checks.py` evaluate equilibrium, flow and reference-state checks.
- `models/`, `libraries/`, and `reference_gerg/` contain the frozen support representations and independent reference states used for reproduction.
- `figure_data/` contains the tabulated values used by the plotting and table scripts.
- `reference_repository/` contains the common Massieu implementation, fully implicit flow solvers and the six-component benchmark.
- `figures/` provides figure assets used by the Python plotting routines.

## Software environment

The scripts use Python 3.10 or later on a 64-bit system. Install the pinned dependencies with

```sh
python -m pip install -r requirements.txt
```

The GERG-2008 benchmark uses Thermopack 2.2.3. The six-component timing benchmark additionally uses a C++17 compiler.

## Reproduction commands

Run all equilibrium cases and write results to a new directory.

```sh
python -B reproduce.py --out results
```

Run selected cases with `binary`, `noniso`, `lle`, `gerg`, `brine`, `flow`, `six` or `embedding`.

```sh
python -B reproduce.py binary flow --out results_binary_flow
```

Generate numerical tables and figures from calculated results.

```sh
python -B paper_tables.py --results results --out numerical_data
python -B plot_figures.py --data numerical_data --out plots_from_calculations
python -B supplementary_tables.py --data numerical_data --out tables_from_calculations
```

Regenerate the published panels and supplementary tables from the archived source data.

```sh
python -B plot_figures.py --out plots
python -B supplementary_tables.py --out tables
```

## Manuscript correspondence

| Manuscript result | Reproduction entry point | Data directory |
|---|---|---|
| Figure 2 and Supplementary Figures 2, 3 | `reproduce.py binary`, `support_study.py` | `figure_data/Figure2`, `figure_data/SupportCount` |
| Figure 3 and Supplementary Figure 4 | `reproduce.py noniso` | `figure_data/Figure3`, `figure_data/Supplementary_Note_3` |
| Figure 4 and Supplementary Figures 5, 7 | `reproduce.py gerg lle` | `figure_data/Figure4`, `figure_data/Supplementary_Note_2` |
| Figure 5 and Supplementary Figures 1, 6 | `reproduce.py flow` | `figure_data/Figure5`, `figure_data/FlowTiming` |
| Supplementary Note 5 | `reproduce.py brine flow` | `figure_data/Supplementary_Note_5_1`, `figure_data/Supplementary_Note_5_2` |
| Supplementary Note 6 | `reproduce.py six` | `figure_data/Supplementary_Note_6` |
| Supplementary Note 7 | `reproduce.py embedding` | `figure_data/Supplementary_Note_7` |
| Supplementary Note 8 | `lle_bound.py` | `figure_data/Supplementary_Note_8` |

`figure_data/panel_index.csv` records the source file and observable for every figure panel and quantitative supplementary result.

## Data access

The complete numerical data archive is supplied in the accompanying Zenodo Dataset record. Dataset DOI: `[TO_BE_FILLED_ZENODO_DATA_DOI]`.

## Citation

Please cite the arXiv preprint and this software release when using these materials.

> Liu, P., Zhang, K., Sun, S., Yan, X. & Yao, J. A finite-support convex Massieu approximation for global phase equilibrium. arXiv:2611.35026 (2026). https://arxiv.org/abs/2611.35026

GitHub repository URL: `[https://github.com/PiyangLiu/MAGE_NC]`  \  
Code DOI: `[10.5281/zenodo.24097456]`  \  
Data DOI: `[10.5281/zenodo.24095790]`

## Licences

The software is distributed under the MIT License. Numerical data are distributed under CC BY 4.0 in the accompanying Zenodo Dataset record.
