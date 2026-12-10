"""Exploratory two-period DiD / first-difference baseline for PrabhavAI.

Run only after reviewing data/processed/adp_official_list_crosswalk.csv.
The IPI outcomes are model-based district prevalence estimates; this starter
analysis does not propagate their credible-interval uncertainty.
"""
import argparse
import json
from pathlib import Path

import pandas as pd
import statsmodels.formula.api as smf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', default='data/processed/ipi_nutrition_analysis_candidates.csv')
    parser.add_argument('--outdir', default='results')
    args = parser.parse_args()
    input_path = Path(args.input)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)
    required = ['adp_treated', 'child_underweight_change_pp', 'child_underweight_2016', 'state_name']
    absent = [col for col in required if col not in df.columns]
    if absent:
        raise ValueError(f'Missing required columns: {absent}')
    df = df.dropna(subset=required).copy()
    df['adp_treated'] = df['adp_treated'].astype(int)
    if df['adp_treated'].nunique() != 2:
        raise ValueError('Need both treated and comparison districts.')
    if df.groupby('adp_treated').size().min() < 20:
        raise ValueError('Suspiciously small treatment/control group; review mapping.')

    # Model 1: simple first-difference comparison, with HC3 standard errors.
    model1 = smf.ols('child_underweight_change_pp ~ adp_treated', data=df).fit(cov_type='HC3')

    # Model 2: adjust for the baseline outcome, available pre-period covariates,
    # and state fixed effects. Variables with missing baseline values are omitted
    # from this model rather than dropping the entire district.
    candidate_covariates = [
        'women_literacy_2016', 'electricity_2016', 'clean_cooking_fuel_2016',
        'improved_sanitation_2016', 'improved_drinking_water_2016',
        'population_under15_2016', 'health_insurance_2016'
    ]
    covariates = [col for col in candidate_covariates if col in df.columns and df[col].notna().all()]
    formula2 = 'child_underweight_change_pp ~ adp_treated + child_underweight_2016'
    if covariates:
        formula2 += ' + ' + ' + '.join(covariates)
    formula2 += ' + C(state_name)'
    model2 = smf.ols(formula2, data=df).fit(cov_type='cluster', cov_kwds={'groups': df['state_name']})

    def coef_summary(model):
        ci = model.conf_int().loc['adp_treated']
        return {
            'estimate_pp': float(model.params['adp_treated']),
            'standard_error': float(model.bse['adp_treated']),
            'ci95': [float(ci.iloc[0]), float(ci.iloc[1])],
            'p_value': float(model.pvalues['adp_treated'])
        }

    out = {
        'outcome': 'child_underweight_change_pp (2021 prevalence minus 2016 prevalence; percentage points)',
        'n_districts': int(len(df)),
        'n_treated': int((df.adp_treated == 1).sum()),
        'n_comparison': int((df.adp_treated == 0).sum()),
        'model_1': {
            'description': 'Unadjusted first-difference regression; HC3 robust standard errors',
            **coef_summary(model1)
        },
        'model_2': {
            'description': 'Adjusted first-difference regression with baseline covariates and state fixed effects; state-clustered standard errors',
            'covariates_used': covariates,
            **coef_summary(model2)
        },
        'interpretation_warning': (
            'Exploratory only. A causal interpretation requires a defensible treatment crosswalk, '
            'conditional parallel trends/no differential confounding, appropriate handling of geographic '
            'dependencies, and uncertainty in IPI model-based outcome estimates. With only one pre-period '
            'and one post-period, parallel pre-trends cannot be tested.'
        )
    }
    (outdir / 'baseline_results.json').write_text(json.dumps(out, indent=2), encoding='utf-8')
    lines = [
        'PRABHAVAI — EXPLORATORY BASELINE',
        '',
        f"N={out['n_districts']}, ADP treated={out['n_treated']}, comparison={out['n_comparison']}",
        '',
        'MODEL 1: ' + out['model_1']['description'],
        f"Estimate (pp): {out['model_1']['estimate_pp']:.4f}",
        f"SE: {out['model_1']['standard_error']:.4f}",
        f"95% CI: {out['model_1']['ci95']}",
        f"p-value: {out['model_1']['p_value']:.5f}",
        '',
        'MODEL 2: ' + out['model_2']['description'],
        f"Covariates used: {out['model_2']['covariates_used']}",
        f"Estimate (pp): {out['model_2']['estimate_pp']:.4f}",
        f"SE: {out['model_2']['standard_error']:.4f}",
        f"95% CI: {out['model_2']['ci95']}",
        f"p-value: {out['model_2']['p_value']:.5f}",
        '',
        'WARNING: exploratory analysis only; not a validated causal conclusion.'
    ]
    (outdir / 'baseline_results.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
