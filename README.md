# Machine Learning for Pre-Culture ESBL Risk Stratification to Guide Empiric Antibiotic Selection

A 12-Hospital Study of Enterobacteriaceae Cultures (AMIA 2026 submission).

Empiric antibiotic choices for suspected Gram-negative infection are made at culture
**order time**, days before susceptibility results return. This project trains a
cost-sensitive, isotonically calibrated XGBoost model to predict phenotypic ESBL
production from **45 pre-culture EHR features** available the moment a culture is
ordered — prior resistant-organism history, recent antibiotic exposure, comorbidities,
care setting, demographics, and area-level deprivation. On a held-out test set of
26,591 cultures the model reaches **AUROC 0.776 / AUPRC 0.477**, and at a
90%-sensitivity "alert" threshold (p ≥ 0.28) it delivers **95.7% NPV** — supporting
carbapenem-sparing de-escalation in screen-negative, non-critical patients while
flagging high-risk cultures for broader empiric coverage. Cohort: **132,955**
Enterobacteriaceae cultures from the ARMD-MGB PhysioNet dataset (12 Mass General
Brigham hospitals, 2015–2024), **14.41%** ESBL prevalence.

![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
![License: TBD](https://img.shields.io/badge/license-TBD-lightgrey)
![AMIA 2026](https://img.shields.io/badge/AMIA-2026%20submission-brightgreen)

> **Research code — not a validated clinical device.** See
> [Ethical / Responsible Use](#ethical--responsible-use).

---

## Key Results

Numbers are as reported in the manuscript (Tables 1–2), held-out test set
(N = 26,591; ESBL prevalence 14.41%). Cost-sensitive learning throughout;
95% CIs from 2,000-iteration bootstrap.

### Model comparison (manuscript Table 1)

| Model               | AUROC (95% CI)        | AUPRC (95% CI)        | Brier (cal.) |
|---------------------|-----------------------|-----------------------|:------------:|
| Logistic Regression | 0.736 (0.726–0.745)   | 0.401 (0.384–0.417)   | 0.197 |
| Random Forest       | 0.747 (0.738–0.756)   | 0.426 (0.409–0.443)   | 0.194 |
| XGBoost             | 0.773 (0.765–0.782)   | 0.472 (0.455–0.489)   | 0.174 |
| **XGBoost (tuned)** | **0.776 (0.768–0.785)** | **0.477 (0.459–0.494)** | **0.099**\* |

Cost-sensitive learning beat SMOTE across all families (XGBoost AUROC 0.773 vs 0.739,
Δ = +0.034). DeLong tests: XGBoost > LR (z = 14.92, p < 1e-50) and > RF (z = 12.46,
p < 1e-35). 5-fold CV confirmed stability (AUROC 0.772 ± 0.003).

\* The **Brier (cal.)** column follows the manuscript: LR/RF/XGBoost show uncalibrated
Brier, while the final tuned model is reported after **isotonic calibration** (0.174
uncalibrated → **0.099**; intercept +0.047, slope 1.033).

### Clinical operating points (manuscript Table 2)

Tuned XGBoost, N = 26,591 (3,832 ESBL+):

| Operating point            |  p    | Sens  | Spec  | PPV   | NPV   |
|----------------------------|:-----:|:-----:|:-----:|:-----:|:-----:|
| Alert (≥90% sensitivity)   | 0.28  | 90.0% | 37.7% | 19.6% | 95.7% |
| Balanced (max F1)          | 0.59  | 48.4% | 89.2% | 42.9% | 91.1% |
| Conservative (≥80% spec.)  | 0.45  | 63.2% | 80.4% | 35.2% | 93.0% |

At the **alert** threshold the model flags 17,625 of 26,591 cultures and misses 383
ESBL cases; the 95.7% NPV implies a post-test ESBL probability of **4.3%**. Decision-curve
analysis estimates **337 avoided broad-spectrum courses per 1,000 cultures** (net benefit
exceeding treat-all by 0.111).

### Robustness

- **Temporal validation** (chronological 80/20): XGBoost AUROC 0.760 vs 0.773 random split (Δ = −0.013).
- **Organism-stratified** (pooled model): E. coli 0.774, K. pneumoniae 0.789, other Enterobacteriaceae 0.754.
- **ESBL-naive subset** (no prior ESBL; 22,191 cultures, 83.5% of test, 10.27% prevalence): AUROC 0.702 (0.691–0.713), AUPRC 0.236 (Δ AUROC = −0.074).
- **Enzyme-class sensitivity analysis** (molecular definition, 6.09% prevalence, n = 8,091): AUROC 0.894 — a narrower, easier case definition.
- **NRI vs LR**: category-based +0.189 (0.173–0.205), continuous +0.058 (0.054–0.062).

---

## Data

**No data is included in this repository.** The ARMD-MGB dataset is distributed under a
PhysioNet **credentialed-access** Data Use Agreement that **prohibits redistribution**.
You must obtain it yourself.

- **Dataset:** Antibiotic Resistance Microbiology Dataset — Mass General Brigham (ARMD-MGB), PhysioNet v1.0.0 (2025)
- **Scope:** 225,000+ patients across 12 MGB-affiliated hospitals, 2015–2024
- **Access:** PhysioNet credentialed access (CITI "Data or Specimens Only Research" training + signed DUA)
- **DOI:** [10.13026/2r5k-b955](https://doi.org/10.13026/2r5k-b955)

### Expected local layout

The notebook reads from an absolute `DATA_DIR` (Cell 2) — edit it to your download path:

```
DATA_DIR = "/data0/armd-mgb/physionet.org/files/armd-mgb/1.0.0"
```

```
<DATA_DIR>/
├── microbiology_cohort_deid_tj_updated.csv   # cohort + AST + CLSI phenotypes (outcome)
├── demographics_deid_tj.csv                  # age band, sex
├── ADI_deid_tj.csv                           # Area Deprivation Index (score, state rank)
├── comorbidity_deid_tj.csv                   # Elixhauser categories
├── ward_type_deid_tj.csv                     # IP / OP / ER / UC setting flags
├── prior_abx_deid_tj.csv                     # prior antibiotic exposure (drug class, timing)
├── prior_org_deid_tj.csv                     # prior organisms (ESBL / MRSA / VRE, timing)
├── prior_micro_deid_tj.csv                   # prior micro (read in 2M-row chunks → prior_CRE)
├── prior_procedures_deid_tj.csv              # CVC, vent, dialysis, catheter, surgery
└── nursing_home_visits_deid_tj.csv           # nursing-home exposure (≤90d)
```

Outputs are written under a working `HOME = "AMIA/armd_project"` (relative to the
notebook's CWD) → `outputs/` and `outputs/figures/`. The saved model goes to
`~/AMIA/saved_model/`. Adjust these paths in Cells 1–2 and 39 for your environment.

---

## Repository Structure

```
.
├── AMIA26_esbl-amr.ipynb                       # end-to-end pipeline (49 cells)
├── Machine Learning for Pre-Culture_Kuruvikkattil.pdf   # submission manuscript
├── requirements.txt                            # pinned dependencies
├── README.md
└── results/                                    # Committed subset of notebook outputs (no patient-level data)
    ├── figures/                                # mirrors outputs/figures/
    │   ├── calibration_plot_final.png          # Figure 2 (calibration reliability diagram, isotonic vs uncalibrated)
    │   ├── shap_beeswarm_esbl_final.png        # Figure 3 (SHAP beeswarm, tuned model)
    │   ├── fig_ESBL_prediction_FINAL.png       # 6-panel composite (ROC/PR/SHAP/ADI/thresholds/calibration)
    │   ├── calibration_comparison.png          # Platt vs isotonic vs uncalibrated (method-selection working figure)
    │   ├── reliability_curve_final.png
    │   ├── decision_curve_analysis.png, decision_curve_analysis_annotated.png, dca_final.png, dca_clinical_impact.png
    │   ├── learning_curves.png
    │   └── shap_beeswarm_esbl.png, shap_beeswarm_esbl_pub.png   # earlier SHAP-figure iterations
    └── tables/                                 # mirrors outputs/*.csv
        ├── model_performance_clean.csv         # AUROC/AUPRC/Brier table
        ├── operating_points_canonical.csv      # 3 clinical thresholds (single source of truth)
        ├── enzyme_threshold_analysis.csv, enzyme_threshold_fixed.csv   # threshold sweep (+ corrected pass)
        ├── bootstrap_ci_results.csv            # 95% CIs
        ├── delong_test_results.csv             # pairwise AUROC tests
        ├── enzyme_shap_v2.csv / shap_tuned.csv # SHAP importances (default / tuned)
        ├── enzyme_subgroup_full.csv            # subgroup AUROC/AUPRC/Brier
        ├── enzyme_fn_vs_tp.csv                 # missed-vs-caught failure profile
        ├── esbl_naive_subgroup.csv             # ESBL-naive analysis
        ├── adi_ablation.csv                    # 45- vs 42-feature (ADI-free) model
        ├── cohort_characteristics.csv          # Table 1 (with SMDs)
        ├── adi_missingness_bias.csv            # ungeocoded-address bias analysis
        ├── nri_results.csv                     # net reclassification improvement
        ├── sensitivity_enzyme_class.csv        # phenotypic vs enzyme-class definition comparison
        ├── decision_curve_analysis.csv         # net-benefit curve data
        └── learning_curves.csv

# Regenerated at runtime (not committed) under AMIA/armd_project/ :
outputs/figures/cohort_flowchart.png            # Figure 1 (CONSORT/TRIPOD cohort flowchart) — not present in the
                                                 # current run's outputs/; re-run the notebook to regenerate

~/AMIA/saved_model/                             # model artifacts — not committed
├── xgb_calibrated.pkl                          # tuned XGBoost (~9.9 MB, joblib)
├── mgb_features.json                           # 45 feature names
└── mgb_thresholds.json                         # alert / balanced / conservative
```

---

## Methods Overview

- **Cohort:** microbiology cultures with organism + AST, filtered to 8 Enterobacteriaceae
  genera (Escherichia, Klebsiella, Enterobacter, Citrobacter, Serratia, Proteus,
  Morganella, Providencia) → 132,955 cultures, one row per `order_proc_id_coded`.
- **Outcome (phenotypic ESBL, CLSI 2022):** resistant to **≥1 of** ceftriaxone (CRO),
  ceftazidime (CAZ), cefepime (FEP), or piperacillin-tazobactam (TZP). Prevalence 14.41%.
- **Features — 45 across 6 domains:** demographics; socioeconomic (ADI score + high-
  deprivation + missingness indicator); comorbidities (Elixhauser); ward / care setting;
  prior antibiotics (90-day window, 7 classes); prior resistant organisms
  (ESBL/CRE/MRSA/VRE, counts, recency) — plus engineered interaction terms.
- **ADI handling:** 42.6% of addresses are ungeocoded; ADI is filled with 0 **plus** an
  explicit `adi_missing` indicator (replacing an earlier median-fill artifact).
- **Split:** stratified 80/20 (train 106,364 / test 26,591), `random_state=42`.
- **Imbalance:** cost-sensitive weighting (`scale_pos_weight` ≈ 5.9×) **vs** SMOTE —
  cost-sensitive wins and is used throughout.
- **Tuning:** Optuna TPE, 50 trials, 3-fold CV maximizing AUPRC (Cell 7).
- **Calibration:** isotonic vs Platt (5-fold), selected on intercept/slope; isotonic
  chosen (intercept +0.047, slope 1.033, Brier 0.174 → 0.099).
- **Validation:** temporal (chronological split), organism-stratified (pooled vs
  organism-specific), 5-fold CV, bootstrap 95% CIs, DeLong tests, NRI, learning curves.
- **Interpretation & utility:** SHAP (TreeExplainer), decision-curve analysis (net benefit),
  and an **ADI ablation** (45- vs 42-feature model).

---

## Reproduction

Runs top-to-bottom; no CLI entry point.

```bash
# 1. Environment (Python 3.11)
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Obtain ARMD-MGB from PhysioNet (credentialed) and set DATA_DIR in Cell 2.

# 3. Run
jupyter lab   # open AMIA26_esbl-amr.ipynb → Run All
```

- **Data path:** edit `DATA_DIR` (Cell 2) and, if desired, `HOME` / `SAVE_DIR`
  (Cells 1, 2, 39). Cell 0 also runs `pip install` for xgboost/shap/imbalanced-learn/optuna
  with `--break-system-packages`; remove that line if you installed via `requirements.txt`.
- **Runtime:** preprocessing ≈ 55 s; the dominant cost is Optuna tuning ≈ **388 s** (50
  trials) on GPU; SHAP ≈ 2 min; two 2,000-iteration bootstraps ≈ 1 min each. End-to-end
  ~15–20 min on the reference GPU machine, longer on CPU.
- **Hardware:** developed on an **NVIDIA RTX 3090** (`tree_method="gpu_hist"`,
  `gpu_id=1`). Cell 5 auto-detects the GPU and **falls back to CPU** (`tree_method="hist"`)
  with identical results, only slower.
- **XGBoost note:** the code uses the legacy GPU API (`tree_method="gpu_hist"`, `gpu_id`),
  which is deprecated in XGBoost 2.x (superseded by `device="cuda"`); it still runs with
  deprecation warnings on the pinned 2.0.3.

---

## Requirements

See [`requirements.txt`](requirements.txt). Packages the notebook actually imports:
`numpy`, `pandas`, `scipy`, `matplotlib`, `scikit-learn`, `xgboost`, `imbalanced-learn`
(`imblearn`), `optuna`, `shap`, `joblib`. Python 3.11.

Python 3.11 with scikit-learn 1.4, XGBoost 2.0, SHAP 0.43, and Optuna 3.6 are the versions
stated in the manuscript (Methods). Pins for numpy/pandas/scipy/matplotlib/joblib are
best-effort for that era (the notebook does not record exact versions).

---

## Outputs

Running the notebook produces (under `AMIA/armd_project/`):

- **Figures** (`outputs/figures/`): Figure 1 — CONSORT/TRIPOD cohort flowchart; Figure 2 —
  calibration reliability diagram (isotonic vs uncalibrated); Figure 3 — SHAP beeswarm (tuned
  model). Plus a 6-panel results composite (`fig_ESBL_prediction_FINAL.png`), decision-curve,
  and learning-curve plots.
- **Result tables** (`outputs/*.csv`): model performance, canonical operating points, full
  threshold sweep, bootstrap CIs, DeLong tests, SHAP importances, subgroup & failure
  analyses, ESBL-naive & ADI-ablation results, Table 1, ADI-missingness bias, NRI.
- **Saved model** (`~/AMIA/saved_model/`): `xgb_calibrated.pkl` (~9.9 MB), `mgb_features.json`
  (45 features), `mgb_thresholds.json`.

Figures 1–3 match the manuscript captions. **Figure 2 is `calibration_plot_final.png`**
(not `calibration_comparison.png`): the notebook writes two calibration-related PNGs —
`calibration_comparison.png` (Cell 11) is a 3-panel *method-selection* figure comparing
Platt vs isotonic vs uncalibrated, used to justify picking isotonic; `calibration_plot_final.png`
(Cells 30–33, each overwriting the same file, last written in Cell 33) is the single-panel,
explicitly "Publication-Ready | AMIA 2026" reliability diagram plotting isotonic vs
uncalibrated with an intercept/slope stats box and Brier badge — its stats (Brier
0.174 → 0.099, intercept +0.047, slope 1.033) match the manuscript numbers quoted above.
File mtimes on the last full run are also consistent with this order: `calibration_comparison.png`
at 12:34 precedes `calibration_plot_final.png` at 12:36, i.e. the comparison plot runs
first and the final publication plot is generated afterward, top-to-bottom.

---

## Ethical / Responsible Use

**Equity — the ADI finding.** Area Deprivation Index ranks **#2 by mean |SHAP|** (0.283,
behind prior-ESBL history, 0.440). As an *epidemiological* finding this indicates
neighborhood-level structural determinants contribute independently to ESBL risk. For
*bedside deployment*, however, incorporating where a patient lives into an empiric-therapy
recommendation risks encoding algorithmic bias. The manuscript resolves this tension via
ablation: **removing all three ADI features costs only ΔAUROC = −0.027** (0.776 → 0.749,
ΔAUPRC = −0.030), because ADI's signal is largely recaptured by correlated clinical
features. The recommended two-track stance: **report ADI as a modifiable community-level
risk factor for population-health strategy, but deploy the 42-feature ADI-free model at the
bedside** to preserve equity in individual treatment decisions.

**Not a medical device.** This is research code accompanying an AMIA submission. It is
**not** FDA-cleared, **not** clinically validated, and **must not be used for patient care
or to withhold therapy.** An AUROC of 0.776 is decision *support*, not autonomy. The high
(~96%) NPV supports de-escalation **only** in non-ICU settings; never withhold escalation in
ICU, sepsis, or bloodstream infection on a screen-negative result. Site-specific
re-validation and recalibration are required before any deployment, and the de-identified
release exposes no stable hospital identifier, so cross-site invariance is untested
(Cell 42).

---

## Citation

```bibtex
@inproceedings{kuruvikkattil2026esbl,
  title     = {Machine Learning for Pre-Culture ESBL Risk Stratification to Guide
               Empiric Antibiotic Selection: A 12-Hospital Study of
               Enterobacteriaceae Cultures},
  author    = {Kuruvikkattil, Aravind V. and Pulavarthy, Lalitha Pranathi and
               Kudamala, Rashmita and Purkayastha, Saptarshi},
  booktitle = {AMIA Annual Symposium Proceedings},
  year      = {2026},
  address   = {Luddy School of Informatics, Computing, and Engineering,
               Indiana University Indianapolis, IN},
  note      = {Submission}
}
```

```bibtex
@misc{wei2025armdmgb,
  title        = {Antibiotic Resistance Microbiology Dataset Mass General Brigham (ARMD-MGB)},
  author       = {Wei, Z. and Kanjilal, S.},
  year         = {2025},
  month        = {Dec},
  howpublished = {PhysioNet},
  version      = {1.0.0},
  doi          = {10.13026/2r5k-b955},
  url          = {https://doi.org/10.13026/2r5k-b955}
}
```

Please also cite PhysioNet: Goldberger AL, et al. *Circulation* 2000;101(23):e215–e220.

---

## License

**TBD.** No license file is present; add one before public release (code and repository
license only — it does **not** cover ARMD-MGB data, which stays under the PhysioNet DUA).

## Contact

Aravind V. Kuruvikkattil — Indiana University Indianapolis. *(akuruvik@iu.edu)*
