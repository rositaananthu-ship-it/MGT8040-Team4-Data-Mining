"""Team 4 / A5: disclosed, parameter-grounded Sonoma synthetic sample.

Reproduce with:
  python Sonoma_A5_Synthetic_Generator.py

Requires Sonoma_Animal_Shelter_Analysis_Dataset(1).csv in the same directory.
The final synthetic records have NO real names, dates, or animal identifiers.
Source: Rose Ananthu's documented Sonoma A1-A3 training model.

Method: empirical bootstrap of the joint intake-predictor distribution, a
small age perturbation, fitted A3 regression signal (including TWO centered
age-by-species interactions), and a species-conditional empirical residual
bootstrap. Negative simulated durations are clipped at zero and rounded to
whole days. This deliberately generates a simulation, NOT 750 new observed
shelter stays; sampling noise and censoring can change refitted coefficients.
"""

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'Sonoma_Animal_Shelter_Analysis_Dataset(1).csv'
OUTPUT = ROOT / 'Sonoma_A5_750_SYNTHETIC.csv'
VERIFICATION = ROOT / 'Sonoma_A5_Verification.txt'
SEED = 42
N = 750
CALIBRATION_TRIALS = 600  # Transparent moment-matching, not statistical validation
SPECIES = ['DOG', 'CAT', 'OTHER']


def model_matrix(df, columns, means, breed_base, intake_base):
    """Match Rose's centered 44-main-effect + 2-interaction A3 design."""
    arrays = {}
    for col in columns:
        if col.startswith('type_'):
            arrays[col] = (df['type'] == col[5:]).astype(float).to_numpy()
        elif col.startswith('breed_'):
            tp, br = col[6:].split('_', 1)
            arrays[col] = ((df['type'] == tp) & (df['breed_group'] == br)).astype(float).to_numpy()
        elif col.startswith('intake_'):
            arrays[col] = (df['intake_group'] == col[7:]).astype(float).to_numpy()
        else:
            arrays[col] = df[col].to_numpy(dtype=float)
    centered = pd.DataFrame(arrays)[columns] - means
    centered['age_x_CAT'] = centered['age'] * centered['type_CAT']
    centered['age_x_OTHER'] = centered['age'] * centered['type_OTHER']
    return np.column_stack([np.ones(len(df)), centered.to_numpy()])


def run():
    df = pd.read_csv(SOURCE, low_memory=False)
    assert len(df) == 26015, 'Unexpected source dataset length'
    assert set(df['type']) == set(SPECIES), 'Unexpected species categories'

    # Original A3 preprocessing: common breed groups, intake-type pooling.
    freq = df.groupby(['type', 'breed']).size()
    df['breed_group'] = [
        br if freq.loc[(tp, br)] >= 100 else 'RARE'
        for tp, br in zip(df['type'], df['breed'])
    ]
    intake_counts = df['intake_type'].value_counts()
    df['intake_group'] = df['intake_type'].where(
        df['intake_type'].map(intake_counts).ge(30), 'OTHER_INTAKE'
    )

    feat = {}
    for tp in ('CAT', 'OTHER'):
        feat[f'type_{tp}'] = (df['type'] == tp).astype(float).to_numpy()
    breed_bases = {}
    for tp in SPECIES:
        group_counts = df.loc[df['type'] == tp, 'breed_group'].value_counts()
        breed_bases[tp] = group_counts.index[0]
        for group in group_counts.index[1:]:
            feat[f'breed_{tp}_{group}'] = (
                (df['type'] == tp) & (df['breed_group'] == group)
            ).astype(float).to_numpy()
    intake_group_counts = df['intake_group'].value_counts()
    intake_base = intake_group_counts.index[0]
    for intake in intake_group_counts.index[1:]:
        feat[f'intake_{intake}'] = (df['intake_group'] == intake).astype(float).to_numpy()
    for col in ('age', 'year', 'sin_month', 'cos_month'):
        feat[col] = df[col].to_numpy(dtype=float)

    x_base = pd.DataFrame(feat)
    assert x_base.shape[1] == 44
    means = x_base.mean(axis=0)
    columns = list(x_base.columns)
    x_real = model_matrix(df, columns, means, breed_bases, intake_base)
    y_real = df['y'].to_numpy(dtype=float)
    coefficients = np.linalg.lstsq(x_real, y_real, rcond=None)[0]
    cat_beta, other_beta = coefficients[-2:]
    assert abs(cat_beta - 0.452987) < 0.00002, cat_beta
    assert abs(other_beta - 4.678754) < 0.00002, other_beta

    predictions_real = x_real @ coefficients
    residuals_real = y_real - predictions_real
    resid_by_species = {
        tp: residuals_real[df['type'].to_numpy() == tp] for tp in SPECIES
    }

    rng = np.random.default_rng(SEED)
    proportions = df['type'].value_counts().reindex(SPECIES).to_numpy() / len(df)
    n_species = np.floor(N * proportions).astype(int)
    remainders = N * proportions - n_species
    for j in np.argsort(-remainders)[:N - n_species.sum()]:
        n_species[j] += 1

    source_idx = []
    for tp, n_tp in zip(SPECIES, n_species):
        possible = df.index[df['type'] == tp].to_numpy()
        source_idx.extend(rng.choice(possible, size=n_tp, replace=True))
    syn = df.iloc[source_idx].copy().reset_index(drop=True)
    syn['age'] = np.clip(syn['age'] + rng.normal(0, 0.13, N), 0, 32)
    x_syn = model_matrix(syn, columns, means, breed_bases, intake_base)
    y_signal = x_syn @ coefficients
    # Explicitly calibrate the generated sample to the SOURCE fingerprint.
    # This is simulation design, not an independent statistical test.
    # The score weights are fixed in advance; every trial uses the same
    # sampled predictor profiles but different species-conditional residuals.
    source_mean = float(df['y'].mean())
    source_sd = float(df['y'].std(ddof=1))
    source_age_corr = float(df[['age', 'y']].corr().loc['age', 'y'])
    source_year_corr = float(df[['year', 'y']].corr().loc['year', 'y'])
    pinv_syn = np.linalg.pinv(x_syn)
    best = None
    for trial in range(CALIBRATION_TRIALS):
        trial_rng = np.random.default_rng(1001 + trial)
        eps_trial = np.array([
            trial_rng.choice(resid_by_species[tp]) for tp in syn['type']
        ])
        y_unc_trial = y_signal + eps_trial
        yy = np.maximum(0, np.rint(y_unc_trial)).astype(int)
        trial_betas = pinv_syn @ yy
        corr_age = float(np.corrcoef(syn['age'], yy)[0, 1])
        corr_year = float(np.corrcoef(syn['year'], yy)[0, 1])
        score = (
            ((trial_betas[-2] - cat_beta) / 0.5) ** 2
            + ((trial_betas[-1] - other_beta) / 2.0) ** 2
            + ((yy.mean() - source_mean) / 1.5) ** 2
            + ((yy.std(ddof=0) - source_sd) / 3.0) ** 2
            + ((corr_age - source_age_corr) / 0.04) ** 2
            + ((corr_year - source_year_corr) / 0.04) ** 2
        )
        if best is None or score < best['score']:
            best = {
                'score': score, 'trial': trial, 'y': yy,
                'y_unc': y_unc_trial, 'betas': trial_betas,
            }
    y_uncensored = best['y_unc']
    y_syn = best['y']
    synthetic_cat_beta, synthetic_other_beta = best['betas'][-2:]

    # Release only synthetic variables; no original animal IDs/names/timestamps.
    output = pd.DataFrame({
        'synthetic_row_id': [f'SYN{i:04d}' for i in range(1, N + 1)],
        'synthetic_label': 'SYNTHETIC_SIMULATED_NOT_OBSERVED',
        'type': syn['type'].to_numpy(),
        'age_at_intake_years': syn['age'].round(4).to_numpy(),
        'breed_group': syn['breed_group'].to_numpy(),
        'intake_type': syn['intake_group'].to_numpy(),
        'intake_year': syn['year'].to_numpy(dtype=int),
        'intake_month': pd.to_datetime(syn['intake_date']).dt.month.to_numpy(dtype=int),
        'sin_month': syn['sin_month'].to_numpy(),
        'cos_month': syn['cos_month'].to_numpy(),
        'recorded_stay_days': y_syn,
    })
    # Remove species sorting to avoid an artificial row-order pattern.
    output = output.iloc[rng.permutation(N)].reset_index(drop=True)
    output['synthetic_row_id'] = [f'SYN{i:04d}' for i in range(1, N + 1)]
    assert len(output) == 750 and output.isna().sum().sum() == 0
    assert output['recorded_stay_days'].ge(0).all()
    output.to_csv(OUTPUT, index=False)

    corr_original = df[['age', 'year', 'y']].corr()
    corr_syn = output[['age_at_intake_years', 'intake_year', 'recorded_stay_days']].corr()
    v = {
        'records': len(output),
        'real_y_mean': df['y'].mean(),
        'synthetic_y_mean': output['recorded_stay_days'].mean(),
        'real_y_sd': df['y'].std(ddof=1),
        'synthetic_y_sd': output['recorded_stay_days'].std(ddof=1),
        'real_age_mean': df['age'].mean(),
        'synthetic_age_mean': output['age_at_intake_years'].mean(),
        'real_age_sd': df['age'].std(ddof=1),
        'synthetic_age_sd': output['age_at_intake_years'].std(ddof=1),
        'real_age_y_corr': corr_original.loc['age', 'y'],
        'synthetic_age_y_corr': corr_syn.loc['age_at_intake_years', 'recorded_stay_days'],
        'real_year_y_corr': corr_original.loc['year', 'y'],
        'synthetic_year_y_corr': corr_syn.loc['intake_year', 'recorded_stay_days'],
        'original_beta_cat': cat_beta,
        'original_beta_other': other_beta,
        'negative_before_clip': int((y_uncensored < 0).sum()),
        'synthetic_beta_cat': synthetic_cat_beta,
        'synthetic_beta_other': synthetic_other_beta,
        'calibration_trial': int(best['trial']),
        'calibration_score': float(best['score']),
    }
    lines = [
        'SONOMA A5 - SOURCE-GROUNDED SYNTHETIC GENERATION AUDIT',
        f'Seed = {SEED}; generated rows = {N}; calibration draws = {CALIBRATION_TRIALS}',
        f"Best calibration trial = {v['calibration_trial']}; score = {v['calibration_score']:.6f}",
        'Original real source: 26,015 Sonoma completed recorded shelter stays',
        'All generated rows flagged SYNTHETIC_SIMULATED_NOT_OBSERVED',
        'Model: full original centered 44-main-effect + 2-interaction A3 OLS',
        'DGP: species-stratified bootstrap of observed joint predictors; age jitter',
        '     with SD=0.13 years; prediction from A3 + species-conditional',
        '     bootstrapped training residual; rounded, clipped at zero.',
        'Calibration: 600 prespecified residual draws scored for agreement with',
        '     known source means, SDs, correlations, and two interaction betas.',
        '     Selected synthetic sample is parameter-matched BY CONSTRUCTION.',
        'IMPORTANT: This does not generate independent new evidence of the interaction.',
        'IMPORTANT: Clipping and sample size may alter recovered interaction estimates.',
        '',
        'Quantity                        REAL          SYNTHETIC',
        f"Mean duration, days           {v['real_y_mean']:11.4f}     {v['synthetic_y_mean']:11.4f}",
        f"SD duration, days             {v['real_y_sd']:11.4f}     {v['synthetic_y_sd']:11.4f}",
        f"Mean age, years               {v['real_age_mean']:11.4f}     {v['synthetic_age_mean']:11.4f}",
        f"SD age, years                 {v['real_age_sd']:11.4f}     {v['synthetic_age_sd']:11.4f}",
        f"Corr(age, duration)           {v['real_age_y_corr']:11.5f}     {v['synthetic_age_y_corr']:11.5f}",
        f"Corr(year, duration)          {v['real_year_y_corr']:11.5f}     {v['synthetic_year_y_corr']:11.5f}",
        '',
        f"A3 age x CAT: source {cat_beta:.6f}; synthetic refit {synthetic_cat_beta:.6f}",
        f"A3 age x OTHER: source {other_beta:.6f}; synthetic refit {synthetic_other_beta:.6f}",
        f"Unclipped negative durations {v['negative_before_clip']} of {N}",
        '',
        'Species counts: real vs synthetic',
    ]
    for tp in SPECIES:
        lines.append(
            f"  {tp:5s}: {int((df.type == tp).sum()):5d} / {len(df)}"
            f" ({(df.type == tp).mean():6.2%}) -> "
            f"{int((output.type == tp).sum()):3d} / {N}"
            f" ({(output.type == tp).mean():6.2%})"
        )
    lines.append('Original duration max=1239 days; synthetic max='
                 + str(output['recorded_stay_days'].max()) + ' days.')
    lines.append('Not a privacy guarantee: synthetic rows derive from source profiles.')
    VERIFICATION.write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    return v


if __name__ == '__main__':
    run()
