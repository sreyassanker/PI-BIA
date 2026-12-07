# Physics-Informed Censored Bayesian Spatial Fusion of Shallow Ground Ice in Arcadia Planitia, Mars (PI-BIA)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python: 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![Target: Advances in Space Research (Elsevier / COSPAR)](https://img.shields.io/badge/Target-Advances%20in%20Space%20Research%20(Elsevier%20%2F%20COSPAR)-orange.svg)](https://www.sciencedirect.com/journal/advances-in-space-research)
[![Reproducibility: End-to-End](https://img.shields.io/badge/Reproducibility-End--to--End-brightgreen.svg)](run_pipeline.sh)
[![Data: NASA PDS](https://img.shields.io/badge/Data-NASA%20PDS-orange.svg)](https://pds-geosciences.wustl.edu/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24913364.svg)](https://doi.org/10.5281/zenodo.24913364)

This repository holds the data ingestion, censored Bayesian modeling, validation audit and figure pipeline for the manuscript:

> **"Physics-informed censored Bayesian spatial fusion of shallow ground ice in Arcadia Planitia, Mars"**  
  
> **Author:** Sreyas S. S.  
> **Affiliation:** Amity Institute of Geoinformatics and Remote Sensing (AIGIRS), Amity University, Sector 125, Noida, 201313, Uttar Pradesh, India  
> **Email:** `sreyassanker001@gmail.com`  
> **ORCID:** [0009-0008-2893-5146](https://orcid.org/0009-0008-2893-5146)  
> **Target Journal:** *Advances in Space Research* (Elsevier / COSPAR)

---

## Table of Contents

- [Scientific target and model](#scientific-target-and-model)
- [Key numerical results](#key-numerical-results)
- [Data and preprocessing](#data-and-preprocessing)
- [Validation and interpretation](#validation-and-interpretation)
- [Reproduce the pipeline](#reproduce-the-pipeline)
- [Main generated products](#main-generated-products)
- [Project layout](#project-layout)
- [Key references](#key-references)
- [Citation and license](#citation-and-license)

---

## Scientific target and model

<p align="justify">PI-BIA combines MOLA topography, Mars Odyssey GRS neutron measurements, MGS TES thermal inertia and albedo, and a curated impact-crater catalog to estimate the probability that ground ice would be exposed by excavation to a specified depth. The primary Arcadia Planitia map is <strong>exposure by 0.5 m</strong>; exposure by 1.0 m is a secondary scenario.</p>

<p align="justify">The mapped values are conditional on the curated benchmark sampling frame. The catalog contains 38 ice-positive sites and 71 dry controls chosen for interpretation of crater observations; it is not a probability sample of Martian terrain. PI-BIA does not estimate natural ice prevalence. Its values are not calibrated probabilities for an arbitrary pixel.</p>

<p align="justify">For covariates <code>x</code>, excavation depth <code>d</code>, latent ice occurrence factor <code>p(x)</code>, and ice-table depth <code>D | ice,x ~ LogNormal(μ(x), σ²)</code>, the mapped exposure quantity is</p>

`P(exposure by d | x, benchmark sampling frame) = p(x) Φ((ln d − μ(x)) / σ)`

<p align="justify">Here <code>p(x)</code> is a latent model factor. It is not a natural-prevalence probability. For a dry crater, the joint likelihood allows either no ice or ice buried below the observed excavation depth:</p>

`P(dry observation | x, d_cav) = 1 − p(x) + p(x) P(D > d_cav | ice,x)`

<p align="justify">The primary model uses all seven physical predictors: MOLA elevation and block-averaged slope, GRS CEPI, TES nightside thermal inertia, day–night thermal-inertia contrast, TES albedo, and mean temperature. The configuration, ridge penalties, and intercept prior are fixed in the model specification; no predictor or hyperparameter was selected by maximizing the benchmark-label validation score. The repository does not contain a dated pre-registration artifact, so the manuscript describes the configuration as fixed rather than as prospectively pre-registered. Every validation fold estimates feature scaling on its training partition only.</p>

<p align="justify">The primary excavation-scaling scatter is zero (<code>tau_exc = 0</code>). A 30% log-depth scatter is retained as a sensitivity case; it is not applied as an assumed transferable per-crater error. Direct-depth anchors use a working log-scale observation error assembled from the reported within-site depth range and the paper’s approximate ±30% individual-crater morphology error, reduced by √N under an independent-error assumption. The reported range is the observed spread across craters, not a confidence interval; this error model is approximate and is varied in the audit.</p>

<p align="justify">For the GRS summer stack, tables are weighted by the reported SEPI dispersion as <code>1/SEPI²</code>, without multiplying by NEPI. Since independence among the short counting intervals and repeated orbit tracks is unknown, the resulting <code>SEPI_stack</code> is a working scale, not a formal sampling standard error. NEPI-scaled weighting is reported as a sensitivity analysis.</p>

<p align="justify">Parameter uncertainty uses a local Laplace approximation to the fitted posterior. For fixed-depth exposure, bounded probabilities are evaluated over joint Laplace parameter draws, with GRS CEPI input error sampled on the same draw for occurrence and depth. The maps report posterior means, pointwise standard deviations, and 5th/16th/84th percentiles; these are conditional on the Laplace approximation and working CEPI error model. The 5th percentile enters only the heuristic candidate-ranking index; it is not a safety probability.</p>

---

## Key numerical results

All scores below come from the saved run. Cross-validation scores exposure at each held-out crater's recorded excavation depth, not at a fixed depth.

| Metric | Value | Source file |
|---|---|---|
| Crater exposure, pooled 5-fold CV (`n = 107`) | ROC-AUC `0.890`; PR-AUC `0.784`; Brier `0.133`; Brier skill `0.404` | `evaluation_metrics.json` |
| Crater exposure, 100 × repeated 5-fold CV | ROC-AUC `0.884 ± 0.012` | `ablation_audit_results.json` |
| Latitude-only model, 100 × repeated 5-fold CV | ROC-AUC `0.907 ± 0.006` | `ablation_audit_results.json` |
| Simple logistic model, same predictors plus `log d_cav` (`n = 107`) | ROC-AUC `0.893` | `publication_audit_results.json` |
| `d_cav`-only baseline (`n = 107`) | ROC-AUC `0.686` | `evaluation_metrics.json` |
| Crater exposure, in-sample (descriptive only) | ROC-AUC `0.931` | `evaluation_metrics.json` |
| Buffered spatial CV, 5° × 10° blocks | ROC-AUC `0.888` | `ablation_audit_results.json` |
| Buffered spatial CV, 10° × 20° blocks | ROC-AUC `0.883` | `ablation_audit_results.json` |
| Direct-depth fit, in-sample (`n = 6`) | RMSE `0.100 m`; R² `0.837` | `evaluation_metrics.json` |
| Direct-depth LOOCV (`n = 6`) | RMSE `0.134 m`; MAE `0.092 m`; R² `0.706` | `evaluation_metrics.json` |
| Direct-depth LOOCV without Phoenix (`n = 5`) | RMSE `0.147 m`; R² `0.349` | `ablation_audit_results.json` |
| Censoring bound check (`36` icy, `71` dry) | Median violation `25.0%` icy and `11.3%` dry; `1σ` rates `2.8%` and `5.6%` | `evaluation_metrics.json` |
| Arcadia exposure by 0.5 m (`208 × 400`) | Range `0.009–0.835`; median `0.495` | `evaluation_metrics.json` |
| Arcadia ice-table depth (`208 × 400`) | Range `0.066–1.113 m`; median `0.431 m` | `evaluation_metrics.json` |
| Piqueux et al. (2019) comparison (`n = 1,068`) | `r = −0.182`; `ρ = −0.179` | `evaluation_metrics.json` |

---

## Data and preprocessing

<p align="justify">The benchmark catalog is compiled from Dundas et al. (2021) Table S4 and direct-depth anchors in Table 1, with the Phoenix trench as an in-situ depth anchor. Table 1 reports the spread of morphology-derived depths across craters at each site; that range does not include measurement uncertainty, and the paper gives an approximate ±30% error for an individual crater. Ambiguous “Possible” and “Probable” catalog entries are excluded from the primary benchmark. The observation likelihood distinguishes direct depth ranges, two-sided excavation intervals, left-censored icy observations, presence-only observations, and right-censored dry observations.</p>

<p align="justify">TES TIMAP products use the product’s documented 5–5000 TIU numeric range. The product mask marks locations already infilled in the distributed grids; those PDS-provided values are retained. There are zero out-of-range values in this catalog, so a masked-versus-unmasked fit is numerically identical. The useful check drops every flagged site (93 sites remain; 92 craters are scored), which is reported in the audit output. This preprocessing is implemented in <a href="scripts/02_preprocessing/build_processed_cube.py"><code>build_processed_cube.py</code></a>.</p>

<p align="justify">Piqueux et al. (2019) ice-depth products are used as a cross-map comparison, not independent validation: their MCS temperature retrieval is a distinct signal, but some ancillary albedo/topography inputs overlap with PI-BIA, and both maps carry their own model assumptions. Likewise, the crater catalog’s selection and interpretation limit how far held-out scores can be generalized to terrain pixels.</p>

---

## Validation and interpretation

<p align="justify">Cross-validation scores <strong>exposure at each held-out crater’s recorded excavation depth</strong>. Fixed 0.5 m and 1.0 m maps are scenarios and are not scored against labels observed at heterogeneous crater depths. The 0.5 m map is the primary mapped estimand; the retrospective, variable-depth crater scores answer a separate validation question.</p>

<p align="justify">The likelihood treats catalog sites as conditionally independent given their covariates; spatial dependence is a working assumption, not guaranteed away by random folds. The catalog is case-control sampled. ROC-AUC, Brier score, log loss, and calibration summaries are therefore conditional on this curated sample and do not establish natural-prevalence calibration. Random-fold scores are reported alongside two distinct spatial diagnostics: <em>unbuffered</em> leave-one-block-out values, which are spatially optimistic, and <em>buffered</em> values that exclude training sites within 5° (~296 km on Mars) great-circle distance of the held-out block. The buffered stress test retains 92–108 of 109 training sites, so it is a weak test of transfer. Leave-province-out and leave-Arcadia-out results are also reported. In-sample scores are descriptive only. Direct-depth cross-validation uses six anchors and is necessarily imprecise. No single score proves map accuracy.</p>

<p align="justify">Because the excavation target <code>d_cav</code> is built with a class-conditioned rule (shallowest icy crater, deepest dry crater), the reported exposure score is retrospective: the held-out crater's <code>d_cav</code> is supplied at prediction time. The rule is conservative for absolute AUC, but it also lowers the univariate baseline, so the reported "orbital gain" is larger than under a neutral rule. The audit reports the rule sensitivity explicitly, together with a simple logistic-regression benchmark on the same predictors, a <code>tau_exc</code> sweep, a leave-Phoenix-out direct-depth check, and a local Arcadia reference-depth check. None of these analyses changes the fitted map.</p>

<p align="justify">The landing-site index combines the 5th posterior percentile for 0.5 m exposure with explicit slope and elevation factors. It only ranks sites for review. It does not measure landing safety, engineering feasibility, or site suitability.</p>

---

## Reproduce the pipeline

<p align="justify">Use Python 3.11 or later and the exact package versions in <a href="requirements.txt"><code>requirements.txt</code></a>. Figure 2 export also requires the <code>drawio</code>, <code>pdftoppm</code> and <code>pdffonts</code> command-line tools on <code>PATH</code>.</p>

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

<p align="justify">Download and verify the required source data once:</p>

```bash
python3 scripts/01_data_acquisition/download_pipeline.py --target all
python3 scripts/01_data_acquisition/download_pipeline.py --verify-only
```

<p align="justify">Then run all preprocessing, fitting, audits, source-data exports, and figures in dependency order:</p>

```bash
./run_pipeline.sh
```

<p align="justify">The pipeline stops on missing inputs, failed integrity checks, missing Python packages, missing Figure 2 export tools, or a missing publication-audit artifact. It does not skip a figure or write an empty table. The download command may require network access and several large source archives.</p>

---

## Main generated products

- `data/processed/evaluation_metrics.json`: fixed model specification, exposure validation, fitted parameters, and the Arcadia map summary.
- `data/processed/ablation_audit_results.json`: feature/modality ablations, spatially blocked predictions, and sensitivity analyses. Ablations are diagnostics; they do not select the primary model.
- `data/processed/publication_audit_results.json`: fast post-hoc audits of the `d_cav` aggregation rule, a simple logistic benchmark, the Arcadia reference-depth check, Piqueux latitude-residualized correlation, buffer coverage, strict infill exclusion, and direct-anchor diagnostics. `scripts/03_modeling/publication_audit.py` writes it in Stage 4; the Source Data export stops if it is absent.
- `data/processed/arcadia_inversion_results.npz`: exposure-by-depth maps, uncertainty arrays, depth predictions, and the heuristic candidate index.
- `data/source_data/`: CSV tables and `SourceData_Master.xlsx` used to build the figures.
- `figures/`: publication PDFs and PNGs. The pipeline also writes PNG submission copies under the `asr-submission/` directory.

<p align="justify">The primary map arrays are named <code>exposure_probability_at_0p5m</code> and <code>exposure_probability_at_1p0m</code>. The legacy <code>ice_probability</code> array is retained for compatibility and is explicitly the uncalibrated latent occurrence factor, not the manuscript’s primary map.</p>

---

## Project layout

```text
scripts/
├── 01_data_acquisition/   # Download, checksum, and archive verification
├── 02_preprocessing/      # Catalog compilation and gridded feature cubes
├── 03_modeling/           # Fixed joint censored model and validation audits
└── 04_visualization/      # Source-data exports and publication figures
data/
├── ground_truth/          # Curated labels, anchors, and source catalog
├── raw/                   # Downloaded PDS, ASU, and external comparison inputs
├── processed/             # Feature cubes, fitted maps, and evaluation outputs
└── source_data/           # Figure and table source data
figures/                   # Generated publication figures
```

---

## Key references

- Dundas, C. M. et al. (2021), *Widespread exposures of extensive clean shallow ice in the midlatitudes of Mars*, Journal of Geophysical Research: Planets, 126, e2020JE006617. [https://doi.org/10.1029/2020JE006617](https://doi.org/10.1029/2020JE006617)
- Putzig, N. E. and Mellon, M. T. (2007), *Apparent thermal inertia and the surface heterogeneity of Mars*, Icarus, 191, 68–94. [https://doi.org/10.1016/j.icarus.2007.05.013](https://doi.org/10.1016/j.icarus.2007.05.013)
- Piqueux, S. et al. (2019), *Widespread shallow water ice on Mars at high latitudes and midlatitudes*, Geophysical Research Letters, 46, 14290–14298. [https://doi.org/10.1029/2019GL083947](https://doi.org/10.1029/2019GL083947)

---

## Citation and license

<p align="justify">Cite the manuscript above, and the archived input data record:</p>

> S S, S. (2026). *PI-BIA v1.0: Primary Multi-Sensor Planetary Raw Archives for Shallow Ground-Ice Fusion in Arcadia Planitia, Mars* (Version 1.0.0) [Dataset]. Zenodo. https://doi.org/10.5281/zenodo.24913364

<p align="justify">The code in this repository is released under the MIT License. See <a href="LICENSE"><code>LICENSE</code></a>.</p>
