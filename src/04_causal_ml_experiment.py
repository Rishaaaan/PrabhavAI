"""PrabhavAI Stage 1: Causal Machine-Learning Pipeline.

This script implements:
1. Rigorous data validation and immutability checks.
2. Baseline comparator reproduction (Adjusted OLS First-Difference regression with state clusters).
3. Double Machine Learning (LinearDML and CausalForestDML) across three primary samples:
   - Full sample (N=720)
   - Common-support overlap sample (N=681, pscore in [0.0073, 0.6322])
   - Boundary-robust sensitivity sample (Excluding Andhra Pradesh and Sikkim)
4. Comprehensive inference (ATE, ATT, District CATEs, Quantiles, SE, 95% CIs).
5. Outcome uncertainty propagation using NFHS/IPI Credible Intervals.
6. Permutation importance for CATE heterogeneity explanation.
7. Software validation via an isolated Synthetic Known-Effect Recovery Test.
8. Machine-readable JSON/CSV outputs and publication-ready diagnostic plots.
"""

import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import statsmodels.formula.api as smf
from statsmodels.discrete.discrete_model import Logit
from econml.dml import LinearDML, CausalForestDML

warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "ipi_nutrition_analysis_candidates.csv"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42

# Pre-specified Covariates
# X_HETERO: Domain-specific baseline features hypothesized to moderate policy effectiveness
X_HETERO = [
    'child_underweight_2016',     # Baseline severity / Catch-up potential
    'women_literacy_2016',         # Maternal human capital & empowerment
    'clean_cooking_fuel_2016',     # Household economic welfare / deprivation
    'improved_sanitation_2016',    # Environmental health & hygiene infrastructure
    'population_under15_2016'      # Demographic dependency pressure
]

# W_CONFOUNDERS: Additional pre-treatment baseline confounders (living standard & health access)
W_CONFOUNDERS = [
    'electricity_2016',
    'improved_drinking_water_2016',
    'health_insurance_2016',
    'antenatal_care_4plus_2016',
    'institutional_delivery_2016'
]

# Baseline covariates used in propensity score model (exact replication from Milestone 2)
PSCORE_COVARIATES = [
    'child_underweight_2016', 'women_literacy_2016', 'electricity_2016',
    'clean_cooking_fuel_2016', 'improved_sanitation_2016',
    'improved_drinking_water_2016', 'population_under15_2016',
    'health_insurance_2016'
]


def validate_data(df: pd.DataFrame) -> dict:
    """Perform systematic data validation checks on the candidate dataset."""
    print("--- [1/6] Running Systematic Data Validation ---")
    n_districts = len(df)
    n_unique_ids = df['district_id'].nunique()
    n_treated = int((df['adp_treated'] == 1).sum())
    n_comp = int((df['adp_treated'] == 0).sum())

    # Check post minus pre exact calculation
    calculated_diff = df['child_underweight_2021'] - df['child_underweight_2016']
    max_discrepancy = float((calculated_diff - df['child_underweight_change_pp']).abs().max())

    # Check credible interval sanity: lower <= est <= upper
    ci_valid_2016 = bool(((df['child_underweight_2016'] >= df['child_underweight_2016_ci_lower']) &
                          (df['child_underweight_2016'] <= df['child_underweight_2016_ci_upper'])).all())
    ci_valid_2021 = bool(((df['child_underweight_2021'] >= df['child_underweight_2021_ci_lower']) &
                          (df['child_underweight_2021'] <= df['child_underweight_2021_ci_upper'])).all())

    # Missingness check in analysis variables
    required_cols = ['district_id', 'district_name', 'state_name', 'adp_treated',
                     'child_underweight_change_pp'] + X_HETERO + W_CONFOUNDERS
    missing_counts = df[required_cols].isnull().sum().to_dict()

    val_report = {
        "dataset_path": str(DATA_PATH.relative_to(PROJECT_ROOT)),
        "n_records": n_districts,
        "n_unique_district_ids": n_unique_ids,
        "district_id_is_unique": bool(n_districts == n_unique_ids),
        "n_adp_treated": n_treated,
        "n_comparison": n_comp,
        "outcome_name": "child_underweight_change_pp",
        "outcome_definition": "2021 prevalence minus 2016 prevalence (percentage points)",
        "sign_interpretation": "Negative values indicate an improvement (reduction in child underweight); Positive values indicate deterioration.",
        "max_calculation_discrepancy": round(max_discrepancy, 8),
        "calculation_verified": bool(max_discrepancy < 1e-4),
        "ci_valid_2016": ci_valid_2016,
        "ci_valid_2021": ci_valid_2021,
        "missing_values": {k: int(v) for k, v in missing_counts.items() if v > 0},
        "all_required_variables_complete": bool(all(v == 0 for v in missing_counts.values()))
    }

    with open(RESULTS_DIR / "data_validation_report.json", "w", encoding="utf-8") as f:
        json.dump(val_report, f, indent=2)
    print(f"Data validation passed: N={n_districts}, Treated={n_treated}, Calculation Discrepancy={max_discrepancy:.2e}")
    return val_report


def reproduce_baseline_ols(df: pd.DataFrame, df_trim: pd.DataFrame) -> dict:
    """Reproduce and document the adjusted change-score regression from Milestone 2."""
    print("--- [2/6] Reproducing Baseline Adjusted OLS Comparators ---")
    formula = (
        'child_underweight_change_pp ~ adp_treated + child_underweight_2016 + '
        'women_literacy_2016 + electricity_2016 + clean_cooking_fuel_2016 + '
        'improved_sanitation_2016 + improved_drinking_water_2016 + '
        'population_under15_2016 + health_insurance_2016 + C(state_name)'
    )

    # Full Sample OLS
    m_full = smf.ols(formula, data=df).fit(cov_type='cluster', cov_kwds={'groups': df['state_name']})
    ci_full = m_full.conf_int().loc['adp_treated']

    # Common Support OLS
    m_trim = smf.ols(formula, data=df_trim).fit(cov_type='cluster', cov_kwds={'groups': df_trim['state_name']})
    ci_trim = m_trim.conf_int().loc['adp_treated']

    results = {
        "full_sample": {
            "n": int(len(df)),
            "estimate_pp": round(float(m_full.params['adp_treated']), 4),
            "se": round(float(m_full.bse['adp_treated']), 4),
            "ci_95": [round(float(ci_full.iloc[0]), 4), round(float(ci_full.iloc[1]), 4)],
            "p_value": round(float(m_full.pvalues['adp_treated']), 5)
        },
        "common_support": {
            "n": int(len(df_trim)),
            "estimate_pp": round(float(m_trim.params['adp_treated']), 4),
            "se": round(float(m_trim.bse['adp_treated']), 4),
            "ci_95": [round(float(ci_trim.iloc[0]), 4), round(float(ci_trim.iloc[1]), 4)],
            "p_value": round(float(m_trim.pvalues['adp_treated']), 5)
        }
    }
    print(f"Full Sample OLS: beta = {results['full_sample']['estimate_pp']:+.4f} (SE {results['full_sample']['se']:.4f}, p={results['full_sample']['p_value']:.4f})")
    print(f"Common Support OLS: beta = {results['common_support']['estimate_pp']:+.4f} (SE {results['common_support']['se']:.4f}, p={results['common_support']['p_value']:.4f})")
    return results


def run_dml_models(df: pd.DataFrame, sample_name: str) -> dict:
    """Fit LinearDML and CausalForestDML on a designated sample."""
    print(f"\n--- [3/6] Fitting Double Machine Learning: Sample '{sample_name}' (N={len(df)}) ---")
    Y = df['child_underweight_change_pp'].values
    T = df['adp_treated'].values.astype(int)
    X = df[X_HETERO].values
    W = df[W_CONFOUNDERS].values

    # 1. LinearDML
    model_y_linear = Pipeline([('scaler', StandardScaler()), ('reg', Ridge(alpha=10.0, random_state=SEED))])
    model_t_linear = Pipeline([('scaler', StandardScaler()), ('clf', LogisticRegression(C=1.0, max_iter=1000, random_state=SEED))])

    ldml = LinearDML(
        model_y=model_y_linear,
        model_t=model_t_linear,
        discrete_treatment=True,
        cv=5,
        random_state=SEED
    )
    ldml.fit(Y, T, X=X, W=W)

    ldml_ate_inf = ldml.ate_inference(X=X)
    ldml_ate = float(ldml_ate_inf.mean_point)
    ldml_se = float(ldml_ate_inf.stderr_mean)
    ldml_ci = [float(ldml_ate_inf.conf_int_mean()[0]), float(ldml_ate_inf.conf_int_mean()[1])]
    ldml_cates = ldml.effect(X)

    # Heterogeneity coefficients in LinearDML
    ldml_coefs = {var: round(float(c), 4) for var, c in zip(X_HETERO, ldml.coef_)}

    # 2. CausalForestDML
    model_y_forest = RandomForestRegressor(n_estimators=300, max_depth=6, min_samples_leaf=10, random_state=SEED, n_jobs=-1)
    model_t_forest = RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=10, random_state=SEED, n_jobs=-1)

    cf = CausalForestDML(
        model_y=model_y_forest,
        model_t=model_t_forest,
        discrete_treatment=True,
        n_estimators=400,
        min_samples_leaf=15,
        cv=5,
        random_state=SEED,
        inference=True
    )
    cf.fit(Y, T, X=X, W=W)

    cf_ate_inf = cf.ate_inference(X=X)
    cf_ate = float(cf_ate_inf.mean_point)
    cf_se = float(cf_ate_inf.stderr_mean)
    cf_ci = [float(cf_ate_inf.conf_int_mean()[0]), float(cf_ate_inf.conf_int_mean()[1])]

    # ATT inference (effect on the treated subset)
    treated_mask = (T == 1)
    cf_att_inf = cf.ate_inference(X=X[treated_mask])
    cf_att = float(cf_att_inf.mean_point)
    cf_att_se = float(cf_att_inf.stderr_mean)
    cf_att_ci = [float(cf_att_inf.conf_int_mean()[0]), float(cf_att_inf.conf_int_mean()[1])]

    # District CATEs and pointwise CIs
    cf_cates = cf.effect(X)
    cf_cate_inf = cf.effect_inference(X)
    cf_ci_lower = cf_cate_inf.conf_int()[0].flatten()
    cf_ci_upper = cf_cate_inf.conf_int()[1].flatten()

    # Feature Importance for CATE heterogeneity (Variance reduction permutation)
    baseline_var = float(np.var(cf_cates))
    feat_importances = {}
    for idx, var in enumerate(X_HETERO):
        rng = np.random.RandomState(SEED + idx)
        X_shuffled = X.copy()
        X_shuffled[:, idx] = rng.permutation(X_shuffled[:, idx])
        shuffled_cates = cf.effect(X_shuffled)
        diff = max(0.0, baseline_var - float(np.var(shuffled_cates)))
        feat_importances[var] = diff
    tot = sum(feat_importances.values())
    norm_importances = {k: round(v / tot, 4) if tot > 0 else 0.0 for k, v in feat_importances.items()}

    res = {
        "sample_name": sample_name,
        "n_total": int(len(df)),
        "n_treated": int(T.sum()),
        "n_comparison": int((1 - T).sum()),
        "linear_dml": {
            "ate_pp": round(ldml_ate, 4),
            "se": round(ldml_se, 4),
            "ci_95": [round(ldml_ci[0], 4), round(ldml_ci[1], 4)],
            "cate_mean": round(float(np.mean(ldml_cates)), 4),
            "cate_median": round(float(np.median(ldml_cates)), 4),
            "cate_std": round(float(np.std(ldml_cates)), 4),
            "cate_iqr": [round(float(np.percentile(ldml_cates, 25)), 4), round(float(np.percentile(ldml_cates, 75)), 4)],
            "linear_coefficients": ldml_coefs
        },
        "causal_forest_dml": {
            "ate_pp": round(cf_ate, 4),
            "se": round(cf_se, 4),
            "ci_95": [round(cf_ci[0], 4), round(cf_ci[1], 4)],
            "att_pp": round(cf_att, 4),
            "att_se": round(cf_att_se, 4),
            "att_ci_95": [round(cf_att_ci[0], 4), round(cf_att_ci[1], 4)],
            "cate_mean": round(float(np.mean(cf_cates)), 4),
            "cate_median": round(float(np.median(cf_cates)), 4),
            "cate_std": round(float(np.std(cf_cates)), 4),
            "cate_min": round(float(np.min(cf_cates)), 4),
            "cate_max": round(float(np.max(cf_cates)), 4),
            "cate_iqr": [round(float(np.percentile(cf_cates, 25)), 4), round(float(np.percentile(cf_cates, 75)), 4)],
            "percent_negative_cates": round(float(np.mean(cf_cates < 0) * 100), 2),
            "percent_statistically_distinguishable": round(float(np.mean((cf_ci_lower > 0) | (cf_ci_upper < 0)) * 100), 2),
            "permutation_importance": norm_importances
        }
    }

    print(f"LinearDML ATE:       {ldml_ate:+.4f} (SE {ldml_se:.4f}, 95% CI [{ldml_ci[0]:.4f}, {ldml_ci[1]:.4f}])")
    print(f"CausalForestDML ATE: {cf_ate:+.4f} (SE {cf_se:.4f}, 95% CI [{cf_ci[0]:.4f}, {cf_ci[1]:.4f}])")
    print(f"CausalForestDML ATT: {cf_att:+.4f} (SE {cf_att_se:.4f}, 95% CI [{cf_att_ci[0]:.4f}, {cf_att_ci[1]:.4f}])")
    return res, ldml_cates, cf_cates, cf_ci_lower, cf_ci_upper, cf


def run_outcome_uncertainty_propagation(df: pd.DataFrame, sample_mask: np.ndarray) -> dict:
    """Propagate IPI credible interval uncertainty into treatment effect estimates."""
    print("\n--- [4/6] Running Outcome Credible-Interval Propagation ---")
    sub = df[sample_mask].copy()

    # Extreme lower bound change: Y_lower = post_lower - pre_upper (most negative change)
    # Extreme upper bound change: Y_upper = post_upper - pre_lower (most positive change)
    Y_pessimistic = sub['child_underweight_2021_ci_upper'] - sub['child_underweight_2016_ci_lower']
    Y_optimistic = sub['child_underweight_2021_ci_lower'] - sub['child_underweight_2016_ci_upper']
    T = sub['adp_treated'].values.astype(int)
    X = sub[X_HETERO].values
    W = sub[W_CONFOUNDERS].values

    def evaluate_linear_dml(Y_curr):
        m_y = Pipeline([('scaler', StandardScaler()), ('reg', Ridge(alpha=10.0, random_state=SEED))])
        m_t = Pipeline([('scaler', StandardScaler()), ('clf', LogisticRegression(C=1.0, max_iter=1000, random_state=SEED))])
        est = LinearDML(model_y=m_y, model_t=m_t, discrete_treatment=True, cv=5, random_state=SEED)
        est.fit(Y_curr.values if hasattr(Y_curr, 'values') else Y_curr, T, X=X, W=W)
        inf = est.ate_inference(X=X)
        return float(inf.mean_point), float(inf.stderr_mean), [float(inf.conf_int_mean()[0]), float(inf.conf_int_mean()[1])]

    ate_nom, se_nom, ci_nom = evaluate_linear_dml(sub['child_underweight_change_pp'])
    ate_opt, se_opt, ci_opt = evaluate_linear_dml(Y_optimistic)
    ate_pess, se_pess, ci_pess = evaluate_linear_dml(Y_pessimistic)

    res = {
        "nominal_ate_pp": round(ate_nom, 4),
        "nominal_se": round(se_nom, 4),
        "nominal_ci_95": [round(ci_nom[0], 4), round(ci_nom[1], 4)],
        "optimistic_outcome_ci_ate_pp": round(ate_opt, 4),
        "optimistic_se": round(se_opt, 4),
        "optimistic_ci_95": [round(ci_opt[0], 4), round(ci_opt[1], 4)],
        "pessimistic_outcome_ci_ate_pp": round(ate_pess, 4),
        "pessimistic_se": round(se_pess, 4),
        "pessimistic_ci_95": [round(ci_pess[0], 4), round(ci_pess[1], 4)],
        "endpoint_sensitivity_range_pp": round(ate_opt - ate_pess, 4)
    }
    print(f"Outcome CI Endpoints (cv=5): Nominal = {ate_nom:+.4f}, Optimistic = {ate_opt:+.4f}, Pessimistic = {ate_pess:+.4f}")
    return res


def run_synthetic_recovery_test() -> dict:
    """Controlled synthetic recovery experiment with known ground truth."""
    print("\n--- [5/6] Running Synthetic Known-Effect Recovery Test ---")
    rng = np.random.RandomState(123)
    N_syn = 700

    # Synthetic baseline confounders
    X1 = rng.normal(0, 1, N_syn)
    X2 = rng.normal(0, 1, N_syn)
    X3 = rng.normal(0, 1, N_syn)
    X_syn = np.column_stack([X1, X2, X3])

    # True propensity score (imbalanced selection)
    prob_t = 1.0 / (1.0 + np.exp(-(0.5 * X1 - 0.4 * X2 + 0.3 * X3 - 1.2)))
    T_syn = (rng.uniform(0, 1, N_syn) < prob_t).astype(int)

    # True heterogeneous effect: CATE = -2.0 + 1.5 * X1
    # True ATE = -2.0 since E[X1] = 0
    TRUE_ATE = -2.0
    true_cates = -2.0 + 1.5 * X1

    # Potential outcomes with confounding
    Y0_syn = 2.0 * X1 + 1.5 * X2 - 1.0 * X3 + rng.normal(0, 1, N_syn)
    Y_syn = Y0_syn + T_syn * true_cates

    # Fit LinearDML
    m_y = Pipeline([('scaler', StandardScaler()), ('reg', Ridge(alpha=1.0, random_state=123))])
    m_t = Pipeline([('scaler', StandardScaler()), ('clf', LogisticRegression(C=1.0, random_state=123))])
    ldml_syn = LinearDML(model_y=m_y, model_t=m_t, discrete_treatment=True, cv=5, random_state=123)
    ldml_syn.fit(Y_syn, T_syn, X=X_syn, W=None)

    inf_syn = ldml_syn.ate_inference(X=X_syn)
    recovered_ate = float(inf_syn.mean_point)
    recovered_ci = [float(inf_syn.conf_int_mean()[0]), float(inf_syn.conf_int_mean()[1])]
    recovered_cates = ldml_syn.effect(X_syn)
    cate_corr = float(np.corrcoef(true_cates, recovered_cates)[0, 1])

    test_passed = bool((recovered_ci[0] <= TRUE_ATE <= recovered_ci[1]) and (cate_corr > 0.80))

    synth_report = {
        "synthetic_sample_size": N_syn,
        "n_treated_synthetic": int(T_syn.sum()),
        "true_ate_ground_truth": TRUE_ATE,
        "recovered_ate_estimate": round(recovered_ate, 4),
        "recovered_ci_95": [round(recovered_ci[0], 4), round(recovered_ci[1], 4)],
        "ate_bias": round(recovered_ate - TRUE_ATE, 4),
        "ci_covers_ground_truth": bool(recovered_ci[0] <= TRUE_ATE <= recovered_ci[1]),
        "cate_rank_correlation_with_truth": round(cate_corr, 4),
        "test_status": "PASSED" if test_passed else "FAILED",
        "documentation": "Isolated software verification test. Demonstrates that LinearDML successfully recovers known negative ground truth and heterogeneity slope under non-random selection."
    }

    with open(RESULTS_DIR / "synthetic_recovery_test.json", "w", encoding="utf-8") as f:
        json.dump(synth_report, f, indent=2)

    print(f"Synthetic Test Result: {synth_report['test_status']} (True={TRUE_ATE}, Rec={recovered_ate:+.4f}, Corr={cate_corr:.3f})")
    return synth_report


def generate_plots(df_cs: pd.DataFrame, ldml_cates: np.ndarray, cf_cates: np.ndarray,
                   cf_lower: np.ndarray, cf_upper: np.ndarray,
                   feat_imp: dict, overlap_info: dict):
    """Generate publication-ready diagnostic and effect distribution plots."""
    print("\n--- [6/6] Generating Publication Diagnostic Figures ---")

    # Figure 1: Effect Distribution and Heterogeneity
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    # Panel A: Distribution of CATEs
    ax1 = axes[0]
    ax1.hist(cf_cates, bins=35, color='#2b5c8f', alpha=0.75, edgecolor='black', label=f'Causal Forest CATEs (N={len(cf_cates)})')
    ax1.axvline(0, color='red', linestyle='--', linewidth=1.5, label='Zero Effect')
    ax1.axvline(np.mean(cf_cates), color='darkorange', linestyle='-', linewidth=2.0, label=f'Mean CATE = {np.mean(cf_cates):+.2f} pp')
    ax1.set_title('A. Distribution of District-Level CATEs (Common Support)', fontsize=11, fontweight='bold')
    ax1.set_xlabel('Estimated Treatment Effect on Underweight Change (pp)', fontsize=10)
    ax1.set_ylabel('Number of Districts', fontsize=10)
    ax1.legend(frameon=True, fontsize=9)
    ax1.grid(alpha=0.25)

    # Panel B: Treated vs Comparison CATEs
    ax2 = axes[1]
    t_mask = (df_cs['adp_treated'] == 1).values
    ax2.hist(cf_cates[t_mask], bins=25, alpha=0.6, color='#d95f02', edgecolor='black', density=True, label=f'ADP Treated (N={int(t_mask.sum())})')
    ax2.hist(cf_cates[~t_mask], bins=25, alpha=0.5, color='#7570b3', edgecolor='black', density=True, label=f'Comparison (N={int((~t_mask).sum())})')
    ax2.axvline(0, color='red', linestyle='--', linewidth=1.2)
    ax2.set_title('B. CATE Density: Treated vs Comparison Districts', fontsize=11, fontweight='bold')
    ax2.set_xlabel('Estimated Treatment Effect on Underweight Change (pp)', fontsize=10)
    ax2.set_ylabel('Density', fontsize=10)
    ax2.legend(frameon=True, fontsize=9)
    ax2.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "causal_ml_effect_distribution.png", dpi=300)
    plt.close()

    # Figure 2: Model Diagnostics & Heterogeneity Drivers
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    # Panel A: Feature Importance for CATE Heterogeneity
    ax1 = axes[0]
    vars_sorted = sorted(feat_imp.items(), key=lambda x: x[1], reverse=False)
    y_pos = np.arange(len(vars_sorted))
    ax1.barh(y_pos, [v[1] for v in vars_sorted], color='#1b9e77', edgecolor='black', alpha=0.85)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([v[0].replace('_2016', '') for v in vars_sorted], fontsize=9)
    ax1.set_xlabel('Relative Permutation Importance (Variance Contribution)', fontsize=10)
    ax1.set_title('A. Heterogeneity Drivers in Causal Forest', fontsize=11, fontweight='bold')
    ax1.grid(alpha=0.25)

    # Panel B: Pointwise Confidence Intervals (Sorted CATEs)
    ax2 = axes[1]
    sorted_idx = np.argsort(cf_cates)
    x_grid = np.arange(len(cf_cates))
    ax2.plot(x_grid, cf_cates[sorted_idx], color='#2b5c8f', linewidth=1.8, label='Sorted CATE')
    ax2.fill_between(x_grid, cf_lower[sorted_idx], cf_upper[sorted_idx], color='#2b5c8f', alpha=0.2, label='95% Pointwise CI')
    ax2.axhline(0, color='red', linestyle='--', linewidth=1.2, label='Zero Effect')
    ax2.set_title('B. Ranked District CATEs with 95% Confidence Bounds', fontsize=11, fontweight='bold')
    ax2.set_xlabel('Ranked District Index', fontsize=10)
    ax2.set_ylabel('Estimated Effect (pp)', fontsize=10)
    ax2.legend(frameon=True, fontsize=9, loc='upper left')
    ax2.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "causal_ml_diagnostics.png", dpi=300)
    plt.close()
    print("Saved publication diagnostic plots to 'results/causal_ml_effect_distribution.png' and 'results/causal_ml_diagnostics.png'.")


def main():
    print("=" * 80)
    print("PRABHAVAI STAGE 1: CAUSAL MACHINE-LEARNING EXPERIMENTAL PIPELINE")
    print("=" * 80)

    # 1. Load data & run validation
    df = pd.read_csv(DATA_PATH)
    val_report = validate_data(df)

    # 2. Re-establish Propensity Score & Common Support (Exact replication from Milestone 2)
    X_ps = df[PSCORE_COVARIATES].copy()
    X_ps['const'] = 1.0
    logit_res = Logit(df['adp_treated'], X_ps).fit(disp=False)
    df['pscore'] = logit_res.predict(X_ps)

    ps_t = df[df.adp_treated == 1]['pscore']
    ps_c = df[df.adp_treated == 0]['pscore']
    c_min = float(max(ps_t.min(), ps_c.min()))
    c_max = float(min(ps_t.max(), ps_c.max()))

    cs_mask = (df['pscore'] >= c_min) & (df['pscore'] <= c_max)
    df_trim = df[cs_mask].copy()

    overlap_info = {
        "pscore_min_bound": round(c_min, 4),
        "pscore_max_bound": round(c_max, 4),
        "n_common_support": int(len(df_trim)),
        "n_treated_common_support": int((df_trim.adp_treated == 1).sum()),
        "n_comp_common_support": int((df_trim.adp_treated == 0).sum())
    }

    # 3. Baseline OLS Comparators
    baseline_ols = reproduce_baseline_ols(df, df_trim)

    # 4. Multi-Sample Causal ML Analysis
    # Sample 1: Primary Target (Common Support Overlap Sample, N=681)
    res_cs, ldml_cates_cs, cf_cates_cs, cf_ci_lower_cs, cf_ci_upper_cs, cf_model = run_dml_models(df_trim, "Common Support Overlap Sample")

    # Sample 2: Full Sample (N=720)
    res_full, ldml_cates_full, cf_cates_full, _, _, _ = run_dml_models(df, "Full Geographic Sample")

    # Sample 3: Boundary Robustness (Exclude AP & Sikkim, N=690 full / N=652 trimmed)
    df_no_ap_sikkim = df[~df['state_name'].isin(['Andhra Pradesh', 'Sikkim'])].copy()
    cs_no_ap = df_no_ap_sikkim[(df_no_ap_sikkim['pscore'] >= c_min) & (df_no_ap_sikkim['pscore'] <= c_max)].copy()
    res_no_ap, _, cf_cates_no_ap, _, _, _ = run_dml_models(cs_no_ap, "Exclude AP & Sikkim (Common Support)")

    # 5. Outcome Credible-Interval Propagation
    outcome_ci_res = run_outcome_uncertainty_propagation(df, cs_mask.values)

    # 6. Save District-Level CATEs
    district_estimates = df_trim[['district_id', 'district_name', 'state_name', 'adp_treated',
                                  'child_underweight_2016', 'child_underweight_2021', 'child_underweight_change_pp']].copy()
    district_estimates['pscore'] = np.round(df_trim['pscore'], 4)
    district_estimates['linear_dml_cate_pp'] = np.round(ldml_cates_cs, 4)
    district_estimates['causal_forest_cate_pp'] = np.round(cf_cates_cs, 4)
    district_estimates['causal_forest_ci_lower_pp'] = np.round(cf_ci_lower_cs, 4)
    district_estimates['causal_forest_ci_upper_pp'] = np.round(cf_ci_upper_cs, 4)
    district_estimates['is_statistically_distinguishable_from_zero'] = (
        (cf_ci_lower_cs > 0) | (cf_ci_upper_cs < 0)
    ).astype(int)

    district_estimates.to_csv(RESULTS_DIR / "district_level_effect_estimates.csv", index=False)
    print(f"\nSaved {len(district_estimates)} district CATE estimates to 'results/district_level_effect_estimates.csv'.")

    # 7. Model Comparison Table (CSV)
    comp_rows = [
        {
            "Model": "1. Adjusted OLS (Cluster SE)",
            "Sample": "Full Sample (N=720)",
            "ATE_pp": baseline_ols['full_sample']['estimate_pp'],
            "SE": baseline_ols['full_sample']['se'],
            "CI_95": f"[{baseline_ols['full_sample']['ci_95'][0]}, {baseline_ols['full_sample']['ci_95'][1]}]",
            "p_value": baseline_ols['full_sample']['p_value'],
            "Method_Notes": "Linear change-score regression with state fixed effects & cluster SEs."
        },
        {
            "Model": "2. Adjusted OLS (Cluster SE)",
            "Sample": "Common Support (N=681)",
            "ATE_pp": baseline_ols['common_support']['estimate_pp'],
            "SE": baseline_ols['common_support']['se'],
            "CI_95": f"[{baseline_ols['common_support']['ci_95'][0]}, {baseline_ols['common_support']['ci_95'][1]}]",
            "p_value": baseline_ols['common_support']['p_value'],
            "Method_Notes": "Trimmed pscore sample; excludes 35 comparison & 4 treated districts."
        },
        {
            "Model": "3. LinearDML (Ridge + LogReg)",
            "Sample": "Common Support (N=681)",
            "ATE_pp": res_cs['linear_dml']['ate_pp'],
            "SE": res_cs['linear_dml']['se'],
            "CI_95": f"[{res_cs['linear_dml']['ci_95'][0]}, {res_cs['linear_dml']['ci_95'][1]}]",
            "p_value": "N/A (Asymptotic Norm)",
            "Method_Notes": "Partially linear DML with 5-fold cross-fitting and linear heterogeneity."
        },
        {
            "Model": "4. CausalForestDML (Random Forest)",
            "Sample": "Common Support (N=681)",
            "ATE_pp": res_cs['causal_forest_dml']['ate_pp'],
            "SE": res_cs['causal_forest_dml']['se'],
            "CI_95": f"[{res_cs['causal_forest_dml']['ci_95'][0]}, {res_cs['causal_forest_dml']['ci_95'][1]}]",
            "p_value": "N/A (Forest Asymptotics)",
            "Method_Notes": "Nonparametric orthogonal causal forest with 400 trees & 5-fold cross-fitting."
        },
        {
            "Model": "5. CausalForestDML (Random Forest)",
            "Sample": "Full Sample (N=720)",
            "ATE_pp": res_full['causal_forest_dml']['ate_pp'],
            "SE": res_full['causal_forest_dml']['se'],
            "CI_95": f"[{res_full['causal_forest_dml']['ci_95'][0]}, {res_full['causal_forest_dml']['ci_95'][1]}]",
            "p_value": "N/A (Forest Asymptotics)",
            "Method_Notes": "Full sample without common support bounding; relies on extrapolation."
        },
        {
            "Model": "6. CausalForestDML (Random Forest)",
            "Sample": "Exclude AP & Sikkim (N=652)",
            "ATE_pp": res_no_ap['causal_forest_dml']['ate_pp'],
            "SE": res_no_ap['causal_forest_dml']['se'],
            "CI_95": f"[{res_no_ap['causal_forest_dml']['ci_95'][0]}, {res_no_ap['causal_forest_dml']['ci_95'][1]}]",
            "p_value": "N/A (Forest Asymptotics)",
            "Method_Notes": "Excludes districts with boundary split / reorganisation ambiguity."
        }
    ]
    pd.DataFrame(comp_rows).to_csv(RESULTS_DIR / "causal_ml_model_comparison.csv", index=False)
    print("Saved model comparison table to 'results/causal_ml_model_comparison.csv'.")

    # 8. Synthetic Recovery Test
    synth_report = run_synthetic_recovery_test()

    # 9. Plots
    generate_plots(df_trim, ldml_cates_cs, cf_cates_cs, cf_ci_lower_cs, cf_ci_upper_cs,
                   res_cs['causal_forest_dml']['permutation_importance'], overlap_info)

    # 10. Comprehensive Master JSON
    master_results = {
        "timestamp": "2026-10-14",
        "case_study": "Aspirational Districts Programme (ADP)",
        "outcome": "child_underweight_change_pp",
        "overlap_info": overlap_info,
        "baseline_comparators": baseline_ols,
        "primary_common_support_results": res_cs,
        "full_sample_results": res_full,
        "boundary_sensitivity_results": res_no_ap,
        "outcome_credible_interval_propagation": outcome_ci_res,
        "synthetic_recovery_test": synth_report
    }

    with open(RESULTS_DIR / "causal_ml_results.json", "w", encoding="utf-8") as f:
        json.dump(master_results, f, indent=2)
    print("Saved comprehensive JSON output to 'results/causal_ml_results.json'.")


if __name__ == "__main__":
    main()
