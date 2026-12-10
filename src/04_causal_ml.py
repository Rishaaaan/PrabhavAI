"""
PrabhavAI Stage 1 — Causal Machine-Learning Analysis
=====================================================

Research question
-----------------
Can causal machine-learning methods estimate whether the relationship
between ADP participation and changes in child underweight prevalence
differs across Indian districts, and can these estimates be explained
using observed baseline socioeconomic characteristics?

Methods
-------
1. **Double Machine-Learning (DML)** via `econml.dml.CausalForestDML`
   - Non-parametric nuisance models (Random Forest) for E[Y|X] and E[T|X]
   - Causal Forest for heterogeneous treatment-effect estimation
   - Provides: ATE, ATT, district-level CATEs, confidence intervals

2. **Diagnostics**
   - Out-of-bag nuisance-model performance (R² for outcome, AUC for treatment)
   - CATE distribution summary
   - Permutation-based feature importance for treatment-effect heterogeneity

3. **Sensitivity / robustness**
   - Common-support restricted sample
   - Exclude AP & Sikkim (boundary ambiguity)

Output
------
- results/causal_ml_results.json         — structured results
- results/causal_ml_report.txt           — human-readable report
- results/cate_distribution.png          — CATE histogram
- results/cate_feature_importance.png    — permutation feature importance
- results/district_cate_estimates.csv    — per-district CATE + CI
"""

import json
import os
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")          # non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
    GradientBoostingClassifier,
)
from sklearn.model_selection import cross_val_score
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# ── paths ────────────────────────────────────────────────────────────────
ROOT    = Path(__file__).resolve().parent.parent
DATA    = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

# ── configuration ────────────────────────────────────────────────────────
OUTCOME   = "child_underweight_change_pp"
TREATMENT = "adp_treated"

# Baseline covariates (pre-treatment 2016 values only)
COVARIATES = [
    "child_underweight_2016",
    "child_stunting_2016",
    "child_wasting_2016",
    "women_underweight_2016",
    "women_literacy_2016",
    "electricity_2016",
    "clean_cooking_fuel_2016",
    "improved_sanitation_2016",
    "improved_drinking_water_2016",
    "population_under15_2016",
    "health_insurance_2016",
    "antenatal_care_4plus_2016",
    "institutional_delivery_2016",
]

SEED = 42
N_ESTIMATORS = 500       # trees in nuisance forests & causal forest
MIN_LEAF     = 20        # minimum leaf size for causal forest


def load_data():
    """Load the analysis-ready dataset and impute the 2 missing values."""
    df = pd.read_csv(DATA / "ipi_nutrition_analysis_candidates.csv")
    # men_literacy_2016 has 2 missing → not used as covariate, but impute for safety
    df["men_literacy_2016"] = df["men_literacy_2016"].fillna(
        df["men_literacy_2016"].median()
    )
    return df


def prepare_matrices(df, covariates=None):
    """Extract Y, T, X matrices from a DataFrame."""
    covariates = covariates or COVARIATES
    Y = df[OUTCOME].values
    T = df[TREATMENT].values.astype(int)
    X = df[covariates].values
    return Y, T, X, covariates


def nuisance_diagnostics(Y, T, X, covariate_names):
    """Cross-validated diagnostics for nuisance models."""
    print("  Nuisance diagnostics (5-fold CV)...")

    # Outcome model: E[Y | X]
    rf_y = RandomForestRegressor(
        n_estimators=200, min_samples_leaf=10, random_state=SEED, n_jobs=-1
    )
    cv_r2 = cross_val_score(rf_y, X, Y, cv=5, scoring="r2")
    print(f"    Outcome model R²: {cv_r2.mean():.4f} ± {cv_r2.std():.4f}")

    # Treatment model: E[T | X]  (propensity)
    rf_t = RandomForestClassifier(
        n_estimators=200, min_samples_leaf=10, random_state=SEED, n_jobs=-1
    )
    cv_auc = cross_val_score(rf_t, X, T, cv=5, scoring="roc_auc")
    print(f"    Treatment model AUC: {cv_auc.mean():.4f} ± {cv_auc.std():.4f}")

    return {
        "outcome_r2_mean": round(float(cv_r2.mean()), 4),
        "outcome_r2_std":  round(float(cv_r2.std()), 4),
        "treatment_auc_mean": round(float(cv_auc.mean()), 4),
        "treatment_auc_std":  round(float(cv_auc.std()), 4),
    }


def fit_causal_forest(Y, T, X, covariate_names, label="primary"):
    """
    Fit EconML CausalForestDML and return results dict.
    """
    from econml.dml import CausalForestDML

    print(f"\n  Fitting CausalForestDML ({label})...")
    print(f"    N = {len(Y)}, Treated = {T.sum()}, Comparison = {(1-T).sum()}")

    cf = CausalForestDML(
        model_y=RandomForestRegressor(
            n_estimators=N_ESTIMATORS, min_samples_leaf=10,
            random_state=SEED, n_jobs=-1
        ),
        model_t=RandomForestClassifier(
            n_estimators=N_ESTIMATORS, min_samples_leaf=10,
            random_state=SEED, n_jobs=-1
        ),
        n_estimators=N_ESTIMATORS,
        min_samples_leaf=MIN_LEAF,
        random_state=SEED,
        cv=5,                       # cross-fitting folds
        inference=True,
    )

    cf.fit(Y, T, X=X, W=X)         # X = heterogeneity features, W = controls

    # ── Average Treatment Effect (ATE) ──
    ate_inf = cf.ate_inference(X=X)
    ate_est  = float(ate_inf.mean_point)
    ate_se   = float(ate_inf.stderr_mean)
    ate_ci   = [round(float(ate_inf.conf_int_mean()[0][0]), 4),
                round(float(ate_inf.conf_int_mean()[1][0]), 4)]

    print(f"    ATE: {ate_est:.4f} pp  (SE = {ate_se:.4f})")
    print(f"    95% CI: [{ate_ci[0]}, {ate_ci[1]}]")

    # ── ATT (Average Treatment Effect on the Treated) ──
    treated_mask = T == 1
    att_inf = cf.ate_inference(X=X[treated_mask])
    att_est = float(att_inf.mean_point)
    att_se  = float(att_inf.stderr_mean)
    att_ci  = [round(float(att_inf.conf_int_mean()[0][0]), 4),
               round(float(att_inf.conf_int_mean()[1][0]), 4)]

    print(f"    ATT: {att_est:.4f} pp  (SE = {att_se:.4f})")
    print(f"    95% CI: [{att_ci[0]}, {att_ci[1]}]")

    # ── District-level CATEs ──
    cates = cf.effect(X).flatten()
    cate_inf = cf.effect_inference(X)
    cate_lower = cate_inf.conf_int()[0].flatten()
    cate_upper = cate_inf.conf_int()[1].flatten()

    print(f"    CATE range: [{cates.min():.3f}, {cates.max():.3f}]")
    print(f"    CATE std:   {cates.std():.4f}")

    results = {
        "label": label,
        "n": int(len(Y)),
        "n_treated": int(T.sum()),
        "n_comparison": int((1 - T).sum()),
        "ate": {
            "estimate_pp": round(ate_est, 4),
            "se": round(ate_se, 4),
            "ci_95": ate_ci,
        },
        "att": {
            "estimate_pp": round(att_est, 4),
            "se": round(att_se, 4),
            "ci_95": att_ci,
        },
        "cate_summary": {
            "mean": round(float(cates.mean()), 4),
            "std": round(float(cates.std()), 4),
            "min": round(float(cates.min()), 4),
            "q25": round(float(np.percentile(cates, 25)), 4),
            "median": round(float(np.median(cates)), 4),
            "q75": round(float(np.percentile(cates, 75)), 4),
            "max": round(float(cates.max()), 4),
            "pct_negative": round(float((cates < 0).mean() * 100), 1),
            "pct_significant": round(
                float(((cate_lower > 0) | (cate_upper < 0)).mean() * 100), 1
            ),
        },
    }

    return cf, cates, cate_lower, cate_upper, results


def compute_permutation_importance(cf, X, covariate_names, label="primary"):
    """
    Compute permutation importance for CATE heterogeneity.
    Measures how much each covariate contributes to variation in predicted CATEs.
    """
    print(f"\n  Computing permutation importance ({label})...")

    baseline_cates = cf.effect(X).flatten()
    baseline_var = np.var(baseline_cates)

    importances = {}
    for j, name in enumerate(covariate_names):
        # Shuffle column j and measure change in CATE variance
        rng = np.random.RandomState(SEED + j)
        X_perm = X.copy()
        X_perm[:, j] = rng.permutation(X_perm[:, j])
        perm_cates = cf.effect(X_perm).flatten()
        # Importance = reduction in CATE variance when feature is shuffled
        importances[name] = max(0, baseline_var - np.var(perm_cates))

    # Normalise
    total = sum(importances.values())
    if total > 0:
        importances = {k: v / total for k, v in importances.items()}

    feat_imp = sorted(importances.items(), key=lambda x: x[1], reverse=True)

    print("    Top-5 permutation importance for CATE heterogeneity:")
    for name, imp in feat_imp[:5]:
        print(f"      {name}: {imp:.4f}")

    return feat_imp


def plot_cate_distribution(cates, cate_lower, cate_upper, treated_mask, label):
    """Histogram of district-level CATEs."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Panel A: Full CATE distribution
    ax = axes[0]
    ax.hist(cates, bins=40, color="#4A90D9", edgecolor="white", alpha=0.85)
    ax.axvline(0, color="red", linestyle="--", linewidth=1.5, label="Zero effect")
    ax.axvline(cates.mean(), color="#2ECC71", linestyle="-", linewidth=2,
               label=f"Mean CATE = {cates.mean():.2f} pp")
    ax.set_xlabel("CATE (percentage points)", fontsize=11)
    ax.set_ylabel("Number of districts", fontsize=11)
    ax.set_title("A. Distribution of District-Level CATEs", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)

    # Panel B: CATEs by treatment status
    ax = axes[1]
    ax.hist(cates[treated_mask], bins=25, color="#E74C3C", alpha=0.65,
            label=f"ADP treated (n={treated_mask.sum()})")
    ax.hist(cates[~treated_mask], bins=25, color="#3498DB", alpha=0.55,
            label=f"Comparison (n={(~treated_mask).sum()})")
    ax.axvline(0, color="red", linestyle="--", linewidth=1.2)
    ax.set_xlabel("CATE (percentage points)", fontsize=11)
    ax.set_ylabel("Number of districts", fontsize=11)
    ax.set_title("B. CATEs by Treatment Status", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)

    plt.suptitle(f"Causal Forest: Heterogeneous Treatment Effects ({label})",
                 fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fname = RESULTS / f"cate_distribution{'_' + label if label != 'primary' else ''}.png"
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {fname.name}")


def plot_feature_importance(feat_imp, label="primary"):
    """Bar plot of permutation feature importances for CATE heterogeneity."""
    names = [x[0] for x in feat_imp]
    vals  = [x[1] for x in feat_imp]

    fig, ax = plt.subplots(figsize=(10, 6))
    y_pos = np.arange(len(names))
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(names)))
    ax.barh(y_pos, vals, color=colors, edgecolor="white")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel("Normalised Permutation Importance", fontsize=11)
    ax.set_title(f"Feature Importance for CATE Heterogeneity ({label})",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    fname = RESULTS / f"cate_feature_importance{'_' + label if label != 'primary' else ''}.png"
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {fname.name}")


def run_specification(df, spec_name, mask=None, covariates=None):
    """Run a full causal-forest specification on a (possibly filtered) sample."""
    print(f"\n{'='*70}")
    print(f"  SPECIFICATION: {spec_name}")
    print(f"{'='*70}")

    sub = df if mask is None else df[mask].copy()
    Y, T, X, cov_names = prepare_matrices(sub, covariates)

    # Nuisance diagnostics
    diag = nuisance_diagnostics(Y, T, X, cov_names)

    # Causal forest
    cf, cates, cate_lo, cate_hi, results = fit_causal_forest(
        Y, T, X, cov_names, label=spec_name
    )
    results["nuisance_diagnostics"] = diag

    # Permutation importance
    feat_imp = compute_permutation_importance(cf, X, cov_names, label=spec_name)
    results["feature_importance_top5"] = [
        {"feature": n, "normalised_importance": round(float(v), 4)}
        for n, v in feat_imp[:5]
    ]

    # Plots
    treated_mask = T == 1
    plot_cate_distribution(cates, cate_lo, cate_hi, treated_mask, spec_name)
    plot_feature_importance(feat_imp, label=spec_name)

    return cf, cates, cate_lo, cate_hi, results, sub


def main():
    print("=" * 70)
    print("  PRABHAVAI STAGE 1 — CAUSAL MACHINE LEARNING")
    print("=" * 70)

    df = load_data()
    print(f"\n  Dataset: {len(df)} districts, {df[TREATMENT].sum()} ADP treated")
    print(f"  Outcome: {OUTCOME}")
    print(f"  Covariates: {len(COVARIATES)}")

    all_results = []

    # ── SPEC 1: Primary (full sample) ────────────────────────────────────
    cf_primary, cates_primary, lo_primary, hi_primary, res1, df_primary = \
        run_specification(df, "primary")
    all_results.append(res1)

    # ── Save district-level CATEs ────────────────────────────────────────
    cate_df = df_primary[["district_id", "district_name", "state_name", TREATMENT]].copy()
    cate_df["cate_pp"]    = np.round(cates_primary, 4)
    cate_df["cate_ci_lo"] = np.round(lo_primary, 4)
    cate_df["cate_ci_hi"] = np.round(hi_primary, 4)
    cate_df["significant_5pct"] = ((lo_primary > 0) | (hi_primary < 0)).astype(int)
    cate_df.to_csv(RESULTS / "district_cate_estimates.csv", index=False)
    print(f"\n  Saved: district_cate_estimates.csv ({len(cate_df)} rows)")

    # ── SPEC 2: Common support restricted ────────────────────────────────
    overlap_file = RESULTS / "overlap_propensity_scores.json"
    if overlap_file.exists():
        with open(overlap_file) as f:
            overlap = json.load(f)
        ps_lo = overlap.get("common_support_interval", [0.0073, 0.6322])[0]
        ps_hi = overlap.get("common_support_interval", [0.0073, 0.6322])[1]

        # Re-estimate propensity scores for filtering
        Y_full, T_full, X_full, _ = prepare_matrices(df)
        ps_model = GradientBoostingClassifier(
            n_estimators=200, max_depth=4, random_state=SEED
        )
        ps_model.fit(X_full, T_full)
        ps_scores = ps_model.predict_proba(X_full)[:, 1]
        cs_mask = (ps_scores >= ps_lo) & (ps_scores <= ps_hi)
        print(f"\n  Common support: {cs_mask.sum()} / {len(df)} districts retained")

        _, _, _, _, res2, _ = run_specification(
            df, "common_support", mask=cs_mask
        )
        all_results.append(res2)
    else:
        print("\n  [SKIP] No overlap_propensity_scores.json found for common-support spec")

    # ── SPEC 3: Exclude AP & Sikkim ──────────────────────────────────────
    excl_mask = ~df["state_name"].isin(["Andhra Pradesh", "Sikkim"])
    _, _, _, _, res3, _ = run_specification(
        df, "exclude_AP_Sikkim", mask=excl_mask
    )
    all_results.append(res3)

    # ── Write JSON results ───────────────────────────────────────────────
    with open(RESULTS / "causal_ml_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n  Saved: causal_ml_results.json")

    # ── Write human-readable report ──────────────────────────────────────
    write_report(all_results, cate_df)

    print("\n" + "=" * 70)
    print("  CAUSAL ML PIPELINE COMPLETE")
    print("=" * 70)


def write_report(all_results, cate_df):
    """Write a human-readable summary report."""
    lines = []
    lines.append("=" * 80)
    lines.append("PRABHAVAI STAGE 1 — CAUSAL MACHINE-LEARNING REPORT")
    lines.append("=" * 80)
    lines.append("")
    lines.append("Method: Double Machine Learning with Causal Forest (EconML CausalForestDML)")
    lines.append("Outcome: Change in child underweight prevalence (2021 minus 2016, pp)")
    lines.append("Treatment: ADP participation (binary)")
    lines.append(f"Covariates: {len(COVARIATES)} baseline (2016) socioeconomic indicators")
    lines.append("")

    for res in all_results:
        lines.append("-" * 80)
        lines.append(f"SPECIFICATION: {res['label']}")
        lines.append(f"  N = {res['n']}, Treated = {res['n_treated']}, "
                      f"Comparison = {res['n_comparison']}")
        lines.append("")

        # Nuisance diagnostics
        diag = res.get("nuisance_diagnostics", {})
        lines.append("  Nuisance Model Diagnostics:")
        lines.append(f"    Outcome model CV R²:    {diag.get('outcome_r2_mean', 'N/A')} "
                      f"± {diag.get('outcome_r2_std', 'N/A')}")
        lines.append(f"    Treatment model CV AUC: {diag.get('treatment_auc_mean', 'N/A')} "
                      f"± {diag.get('treatment_auc_std', 'N/A')}")
        lines.append("")

        # ATE
        ate = res["ate"]
        lines.append(f"  ATE:  {ate['estimate_pp']:+.4f} pp  "
                      f"(SE = {ate['se']:.4f}, 95% CI [{ate['ci_95'][0]}, {ate['ci_95'][1]}])")

        # ATT
        att = res["att"]
        lines.append(f"  ATT:  {att['estimate_pp']:+.4f} pp  "
                      f"(SE = {att['se']:.4f}, 95% CI [{att['ci_95'][0]}, {att['ci_95'][1]}])")
        lines.append("")

        # CATE heterogeneity
        cs = res["cate_summary"]
        lines.append("  CATE Heterogeneity:")
        lines.append(f"    Mean:   {cs['mean']:+.4f} pp")
        lines.append(f"    Std:    {cs['std']:.4f}")
        lines.append(f"    Range:  [{cs['min']:.4f}, {cs['max']:.4f}]")
        lines.append(f"    IQR:    [{cs['q25']:.4f}, {cs['q75']:.4f}]")
        lines.append(f"    % negative CATEs:     {cs['pct_negative']:.1f}%")
        lines.append(f"    % significant (5%):   {cs['pct_significant']:.1f}%")
        lines.append("")

        # Feature importance
        if "feature_importance_top5" in res:
            lines.append("  Top-5 drivers of CATE heterogeneity (permutation importance):")
            for item in res["feature_importance_top5"]:
                lines.append(f"    {item['feature']}: {item['normalised_importance']:.4f}")
        lines.append("")

    # Treated districts with largest effects
    lines.append("-" * 80)
    lines.append("DISTRICTS WITH LARGEST ESTIMATED EFFECTS (treated only)")
    lines.append("")
    treated_cates = cate_df[cate_df[TREATMENT] == 1].sort_values("cate_pp")
    lines.append("  5 Most Negative CATEs (largest improvement in underweight):")
    for _, row in treated_cates.head(5).iterrows():
        lines.append(f"    {row['district_name']} ({row['state_name']}): "
                      f"{row['cate_pp']:+.3f} pp  [{row['cate_ci_lo']:.3f}, {row['cate_ci_hi']:.3f}]")
    lines.append("")
    lines.append("  5 Most Positive CATEs (least improvement / deterioration):")
    for _, row in treated_cates.tail(5).iterrows():
        lines.append(f"    {row['district_name']} ({row['state_name']}): "
                      f"{row['cate_pp']:+.3f} pp  [{row['cate_ci_lo']:.3f}, {row['cate_ci_hi']:.3f}]")

    lines.append("")
    lines.append("=" * 80)
    lines.append("INTERPRETATION CAVEATS")
    lines.append("=" * 80)
    lines.append("""
1. This is a cross-sectional difference analysis (2016 vs 2021), not a panel
   difference-in-differences. Causal interpretation requires the assumption
   that, conditional on X, untreated potential outcomes are the same for ADP
   and non-ADP districts (conditional unconfoundedness / selection on observables).

2. The IPI outcome values are model-based small-area estimates, not direct
   survey measurements. Measurement error in outcomes could bias effect
   estimates toward zero.

3. ADP is a composite programme with many interventions. CATEs capture the
   net effect of the entire bundle, not individual components.

4. Severe baseline covariate imbalance (10 of 13 covariates have |SMD| > 0.25)
   means the causal forest relies heavily on extrapolation for districts far
   from common support. The common-support specification addresses this partially.

5. Only one pre- and one post-period are available, so parallel pre-trends
   cannot be tested.
""")

    report_path = RESULTS / "causal_ml_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"  Saved: {report_path.name}")


if __name__ == "__main__":
    main()
