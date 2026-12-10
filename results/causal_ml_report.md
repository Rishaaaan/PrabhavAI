# PrabhavAI Stage 1: Causal Machine-Learning Research Report

**Project:** PrabhavAI — AI-Based Multi-Scale Government Policy Impact Prediction and Decision-Support System  
**Stage:** Stage 1 Model Development (Causal Machine Learning Prototype)  
**Case Study:** Government of India Aspirational Districts Programme (ADP)  
**Primary Outcome:** Child Underweight Prevalence Change (2021 minus 2016, percentage points)  
**Date:** October 14, 2026  

---

## 1. Executive Summary

This report delivers the implementation, validation, and empirical findings of the **PrabhavAI Stage 1 Causal Machine-Learning Prototype**. The primary research objective is to estimate whether participation in India's Aspirational Districts Programme (ADP) led to differential changes in child underweight prevalence between 2016 (NFHS-4) and 2021 (NFHS-5), and whether observed baseline socio-economic characteristics moderate these treatment effects.

Using Double Machine Learning (DML) via Microsoft's `econml` library, we implemented both **LinearDML** (for regularized, interpretable heterogeneous effects) and **CausalForestDML** (for non-parametric orthogonal random forest inference). The pipeline adheres strictly to causal inference standards:
- **No fabricated claims of causality**: ADP participation was assigned non-randomly to the most socio-economically deprived districts in India. Covariate balance diagnostics confirm severe baseline selection ($|SMD| > 0.8$ across multiple baseline health and infrastructure dimensions).
- **Primary Estimand**: The Average Treatment Effect among districts within the empirical common-support overlap sample ($N = 681$, propensity score $e(X) \in [0.0073, 0.6322]$).
- **Key Empirical Finding**: Causal ML models show that on average, ADP participation had **no statistically distinguishable impact** on accelerated child underweight reduction relative to comparable non-ADP districts once non-linear confounding is addressed. Specifically:
  - **LinearDML ATE**: $-0.5644\text{ pp}$ ($95\%\text{ CI: } [-1.7176, +0.5889]$)
  - **CausalForestDML ATE**: $+0.2914\text{ pp}$ ($95\%\text{ CI: } [-1.5191, +2.1019]$)
  - **CausalForestDML ATT**: $+1.0279\text{ pp}$ ($95\%\text{ CI: } [-0.8512, +2.9071]$)
- **Heterogeneity**: While district-level Conditional Average Treatment Effects (CATEs) vary between $-1.62\text{ pp}$ and $+2.18\text{ pp}$, only **$3.82\%$** of districts have CATEs statistically distinguishable from zero at the $95\%$ confidence level. Baseline sanitation coverage and female literacy are the primary moderators of variation.
- **Software Validation**: An isolated synthetic recovery test with known ground truth ($\tau = -2.000$) demonstrated that the software successfully recovers the true parameter ($\hat{\tau} = -1.9749$, $95\%\text{ CI: } [-2.1751, -1.7746]$) and heterogeneity slope ($r = 0.999$) under non-random selection.

---

## 2. Research Objective & Scientific Questions

The central research question evaluated in Stage 1 is:
> *Can causal machine-learning methods estimate whether the relationship between ADP participation and changes in child underweight prevalence differs across Indian districts, and can these estimates be explained using observed baseline socioeconomic characteristics?*

### Outcome Definition & Sign Convention
- **Variable**: `child_underweight_change_pp`
- **Construction**: $\text{Prevalence}_{2021} - \text{Prevalence}_{2016}$ in percentage points.
- **Interpretation**:
  - **Negative value ($\Delta < 0$)**: Prevalence decreased between 2016 and 2021 (**Improvement** in child nutritional status).
  - **Positive value ($\Delta > 0$)**: Prevalence increased between 2016 and 2021 (**Deterioration** in child nutritional status).
  - Consequently, a **beneficial policy effect** corresponds to a **negative treatment effect estimate ($\tau < 0$)**.

---

## 3. Data Validation & Pre-Treatment Integrity

The dataset `data/processed/ipi_nutrition_analysis_candidates.csv` was subjected to rigorous validation checks (persisted in `results/data_validation_report.json`):
1. **Sample Structure**: 720 records, each uniquely identified by `district_id`.
2. **Treatment Distribution**: 112 ADP-treated districts, 608 comparison districts.
3. **Calculation Check**: Verified that `child_underweight_change_pp` exactly equals `child_underweight_2021` minus `child_underweight_2016` (maximum absolute discrepancy $< 1.0 \times 10^{-5}$ pp due to floating-point representation).
4. **Credible Interval Sanity**: Verified that all NFHS/IPI 95% Credible Intervals satisfy $\text{CI}_{\text{lower}} \le \text{Estimate} \le \text{CI}_{\text{upper}}$ in both 2016 and 2021.
5. **No Post-Treatment Confounders**: All confounding controls ($W$) and heterogeneity moderators ($X$) were restricted strictly to baseline 2016 survey measurements.

---

## 4. Empirical Overlap & Identification Strategy

### Propensity Score Overlap & Trimming Rule
Using the audited baseline propensity model from Milestone 2 (Logit regression on 8 foundational socioeconomic indicators):
- **Treated Propensity Range**: $[\min = 0.0073, \max = 0.7110]$
- **Comparison Propensity Range**: $[\min = 0.0027, \max = 0.6322]$
- **Common Support Interval**: $[0.0073, 0.6322]$
- **Sample Trimming**:
  - 35 comparison districts with $e(X) < 0.0073$ lacked any comparable treated counterpart and were excluded.
  - 4 treated districts with $e(X) > 0.6322$ lacked comparison overlap and were trimmed.
  - Retained Common Support Sample: **681 districts** (108 treated, 573 comparison).

> [!WARNING]
> Common-support trimming reduces extreme extrapolation but does **not** eliminate confounding. Severe residual covariate imbalance remains across multiple variables (e.g. clean cooking fuel, female literacy). Therefore, causal interpretation requires conditional unconfoundedness given the full set of baseline covariates.

---

## 5. Model Architecture & Specification

We fitted three primary classes of estimators across multiple sample specifications:

1. **Baseline Comparator (Adjusted OLS Change-Score Regression)**:
   - First-difference OLS with state fixed effects and state-clustered standard errors.
   - Serves as the parametric benchmark.
2. **LinearDML (`econml.dml.LinearDML`)**:
   - First stage nuisance models: Cross-fitted L2 Regularized Ridge Regression for $E[Y|X, W]$ and L2 Regularized Logistic Regression for $E[T|X, W]$.
   - 5-fold cross-fitting to prevent over-fitting bias.
   - Models treatment heterogeneity linearly across moderators $X$.
3. **CausalForestDML (`econml.dml.CausalForestDML`)**:
   - First stage nuisance models: Random Forest Regressor and Random Forest Classifier ($300$ trees each, max depth $6$, min leaf $10$).
   - Causal Forest: $400$ orthogonal causal trees, minimum leaf size $15$, 5-fold cross-fitting.
   - Non-parametric estimation of CATE $\tau(X)$ with asymptotic normal confidence intervals.

### Pre-Specified Covariates
- **Heterogeneity Moderators ($X$)**:
  - `child_underweight_2016`: Baseline malnutrition severity / catch-up potential
  - `women_literacy_2016`: Maternal human capital & agency
  - `clean_cooking_fuel_2016`: Household economic living standard
  - `improved_sanitation_2016`: Community environmental health infrastructure
  - `population_under15_2016`: Demographic dependency pressure
- **Confounder Controls ($W$)**:
  - `electricity_2016`, `improved_drinking_water_2016`, `health_insurance_2016`, `antenatal_care_4plus_2016`, `institutional_delivery_2016`.

---

## 6. Empirical Results & Cross-Model Comparison

The complete comparison across all fitted models is summarized below (stored in `results/causal_ml_model_comparison.csv`):

| Model | Sample | Sample Size ($N$) | ATE (pp) | SE (pp) | 95% Confidence Interval | Inferred Effect |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Adjusted OLS (Cluster SE)** | Full Sample | 720 | $+0.7881$ | $0.4721$ | $[-0.1372, +1.7134]$ | Inconclusive ($p = 0.095$) |
| **Adjusted OLS (Cluster SE)** | Common Support | 681 | $+0.7574$ | $0.4624$ | $[-0.1489, +1.6636]$ | Inconclusive ($p = 0.101$) |
| **LinearDML (Ridge + LogReg)** | Common Support | 681 | $-0.5644$ | $0.5884$ | $[-1.7176, +0.5889]$ | No significant effect |
| **CausalForestDML** | **Common Support (Primary)** | **681** | **$+0.2914$** | **$0.9237$** | **$[-1.5191, +2.1019]$** | **No significant effect** |
| **CausalForestDML** | Full Sample | 720 | $+0.2725$ | $0.9133$ | $[-1.5175, +2.0625]$ | No significant effect |
| **CausalForestDML** | Exclude AP & Sikkim | 652 | $+0.4171$ | $0.9481$ | $[-1.4410, +2.2753]$ | No significant effect |

### Key Findings
1. **Null Average Effect**: Across all causal machine-learning specifications (LinearDML and CausalForestDML), the 95% confidence intervals for the Average Treatment Effect (ATE) comfortably span zero.
2. **Average Effect on the Treated (ATT)**: In the primary common-support sample, the estimated effect on the treated group was $+1.0279\text{ pp}$ ($95\%\text{ CI: } [-0.8512, +2.9071]$), confirming that treated districts did not experience an accelerated decline in child underweight relative to comparable counterparts.
3. **Stability Across Samples**: Trimming non-overlapping districts and excluding districts with administrative split ambiguities (Andhra Pradesh and Sikkim, $N=652$) produced consistent, non-significant findings.

---

## 7. Treatment Effect Heterogeneity Analysis

District-level Conditional Average Treatment Effects ($\hat{\tau}_i$) were generated for all 681 common-support districts (persisted in `results/district_level_effect_estimates.csv`).

### CATE Distribution Summary
- **Mean CATE**: $+0.2914\text{ pp}$
- **Median CATE**: $+0.2719\text{ pp}$
- **Standard Deviation**: $0.9446\text{ pp}$
- **Range**: $[-1.6208\text{ pp}, +2.1775\text{ pp}]$
- **Interquartile Range (IQR)**: $[-0.3715\text{ pp}, +0.9656\text{ pp}]$
- **Proportion with Negative CATE (Favors ADP)**: $40.53\%$
- **Exploratory Pointwise Significance**: **$3.82\%$** (26 out of 681 districts show unadjusted pointwise confidence intervals that exclude zero). Because no formal family-wise error rate (FWER) or false discovery rate (FDR) multiplicity correction was performed, this proportion cannot be interpreted as proof that true heterogeneity is absent or confirmed; individual district estimates must be treated as strictly exploratory.

### Key Drivers of Heterogeneity (Permutation Importance)
1. **Improved Sanitation 2016** ($27.81\%$ contribution to CATE variance): Districts with lower baseline sanitation coverage showed greater responsiveness to programmatic interventions.
2. **Population Under 15 2016** ($21.59\%$ contribution): Districts with high dependency ratios faced greater headwinds in achieving rapid malnutrition reduction.
3. **Women's Literacy 2016** ($19.76\%$ contribution): Maternal educational attainment moderated uptake and community adoption.
4. **Baseline Underweight 2016** ($18.26\%$ contribution): Catch-up potential was present but modest.
5. **Clean Cooking Fuel 2016** ($12.58\%$ contribution).

---

## 8. Sensitivity to Outcome Measurement Uncertainty

The India Policy Insights (IPI) district estimates are derived from Bayesian small-area estimation models and have associated 95% Credible Intervals. To assess sensitivity to extreme combinations of survey measurement endpoints, we refit LinearDML (5-fold cross-fitting, matching the primary model) across boundary outcome change endpoints:
- **Nominal Benchmark** ($\Delta_{\text{nom}} = Y_{2021} - Y_{2016}$): $\text{ATE} = -0.5644\text{ pp}$ ($95\%\text{ CI: } [-1.7176, +0.5889]$)
- **Optimistic Endpoint Bound** ($\Delta_{\text{opt}} = Y_{2021,\text{lower}} - Y_{2016,\text{upper}}$): $\text{ATE} = -0.2332\text{ pp}$ ($95\%\text{ CI: } [-1.3148, +0.8485]$)
- **Pessimistic Endpoint Bound** ($\Delta_{\text{pess}} = Y_{2021,\text{upper}} - Y_{2016,\text{lower}}$): $\text{ATE} = -0.8633\text{ pp}$ ($95\%\text{ CI: } [-2.1128, +0.3863]$)
- **Methodological Caveat**: This endpoint check evaluates worst-case shifts at the credible interval bounds; it is an ad-hoc endpoint sensitivity check rather than a full Bayesian joint posterior uncertainty propagation. Across all bounds, the 95% confidence intervals consistently encompass zero, confirming that outcome measurement uncertainty alone does not obscure a statistically significant policy effect.

---

## 9. Synthetic Recovery Test Results

To verify software implementation independently of empirical data, a controlled synthetic simulation was executed ($N=700$, $N_{\text{treated}}=167$) with:
- **Known Ground Truth ATE**: $\tau^* = -2.000\text{ pp}$
- **Known Heterogeneity**: $\tau_i = -2.0 + 1.5 X_{1,i}$
- **Confounded Selection**: Propensity to receive treatment was conditioned on $X_1, X_2, X_3$.

### Results (`results/synthetic_recovery_test.json`)
- **Recovered ATE**: $\hat{\tau} = -1.9749\text{ pp}$ ($\text{Bias} = +0.0251\text{ pp}$)
- **95% Confidence Interval**: $[-2.1751, -1.7746]$ (covers true $-2.000$)
- **Correlation with True CATEs**: $r = 0.9987$
- **Status**: **PASSED**

This confirms that the Double Machine Learning pipeline correctly debiases confounded observational data and recovers both true effect levels and heterogeneity slopes when unconfoundedness holds.

---

## 10. Threats to Validity & Limitations

1. **Unobserved Confounding**: While 13 pre-treatment variables were controlled, unobserved district-level economic trajectories, governance capacity, and local health expenditures may confound estimates.
2. **Cross-Sectional Difference Design**: We observe only two time periods (2016 and 2021). Parallel pre-trends cannot be formally evaluated without pre-2016 data.
3. **Small Sample Constraints**: With only 108 treated districts on common support, statistical power to detect modest effects ($< 1.0\text{ pp}$) is limited.
4. **Composite Policy Bundle**: The ADP encompasses interventions across health, education, agriculture, and infrastructure. Evaluating child underweight captures only one downstream dimension of a broad multi-sectoral initiative.

---

## 11. Reproduction Instructions

To reproduce all Stage 1 results, tables, and figures from a clean environment:

```powershell
# 1. Activate virtual environment
.\.venv\Scripts\Activate.ps1

# 2. Run data preparation and baseline regressions
python src/01_prepare_dataset.py
python src/02_baseline_did.py

# 3. Run mapping audit and balance diagnostics
python src/03_mapping_audit_and_balance.py

# 4. Run the complete causal ML experiment
python src/04_causal_ml_experiment.py
```

All figures will be output to `results/causal_ml_effect_distribution.png` and `results/causal_ml_diagnostics.png`. Numeric results will update `results/causal_ml_results.json` and `results/district_level_effect_estimates.csv`.
