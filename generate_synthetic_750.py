"""A5: 750-row disclosed synthetic Sonoma dataset (smoothed stratified bootstrap).

Usage: python generate_synthetic_750.py sonoma_analysis_sample.csv
Input: the cleaned, age-known analysis sample (24,339 real completed stays, 21,384 animals).
Outputs: Sonoma_A5_750_SYNTHETIC_v2.csv and synthesis_verification.txt

DATA-GENERATING PROCESS (all rules fixed before any draw was scored)
1. Stratify by species in real proportions: DOG 466, CAT 261, OTHER 23.
2. Within each species, draw real stays at random without replacement, at most one stay per
   animal, so no animal appears twice and train/test splits need no animal grouping.
3. Each drawn stay keeps its own features and duration together, so every real relationship
   (linear, interaction and nonlinear) is carried over.
4. Perturbation: age + Normal(0, 0.1 years), clipped at 0; stay x exp(Normal(0, 0.05)),
   rounded to whole days (about 95% of values move by under 10%).
5. Released fields: species, age, breed group, intake type, intake subtype, intake jurisdiction,
   size at intake, intake condition, intake year, intake month (+ sine/cosine), prior stays, stay.
   (Subtype, jurisdiction and size were added on 2026-12-04 for the A7 exploratory feature set;
   they come from the same sampled source rows and do not change any row or value.) No IDs, names, exact dates or locations.
6. Every row is labeled SYNTHETIC_SIMULATED_NOT_OBSERVED.
7. Calibration (disclosed): 200 candidate draws (seeds 1-200) are generated with steps 1-5 and
   scored on closeness to the real fingerprint with fixed scales: mean stay /1.5, SD stay /3,
   corr(age, stay) /0.04, corr(year, stay) /0.04, corr(prior stays, stay) /0.04,
   share of stays > 60 days /0.01, age x CAT /0.5, age x OTHER /2.0 (full A3 spec incl. breed).
   The lowest-score draw is released. Its match is BY CONSTRUCTION and is not independent
   evidence for the A3 interaction; in 300 unselected 750-row samples the OTHER slope had the
   real sign only 56% of the time.
"""
import sys
import warnings
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
warnings.filterwarnings("ignore")   # statsmodels re-enables its own warnings on import

SEED, N = 42, 750
real = pd.read_csv(sys.argv[1])
real['month'] = pd.to_datetime(real.intake_date).dt.month
real['tb'] = real.type + '_' + real.breed_group
A3 = "y ~ age*C(type, Treatment('DOG')) + C(tb) + C(intake_group) + yr + sin_month + cos_month"
KC, KO = "age:C(type, Treatment('DOG'))[T.CAT]", "age:C(type, Treatment('DOG'))[T.OTHER]"

props = real.type.value_counts(normalize=True)
counts = (props * N).round().astype(int)
counts[counts.idxmax()] += N - counts.sum()
counts = counts.reindex(['DOG', 'CAT', 'OTHER'])

def make(seed):
    rng = np.random.default_rng(seed)
    picked = []
    for sp, n in counts.items():
        pool = real[real.type == sp]
        pool = pool.loc[rng.permutation(pool.index)].drop_duplicates('animal_id')   # one stay per animal
        picked.append(pool.head(n))
    src = pd.concat(picked).reset_index(drop=True)
    syn = pd.DataFrame({
        'synthetic_row_id': '', 'synthetic_label': 'SYNTHETIC_SIMULATED_NOT_OBSERVED',
        'type': src.type,
        'age_at_intake_years': np.clip(src.age_years + rng.normal(0, 0.1, N), 0, None).round(4),
        'breed_group': src.breed_group, 'intake_type': src.intake_group,
        'intake_condition': src.intake_condition, 'intake_year': src.year, 'intake_month': src.month,
        'sin_month': np.sin(2 * np.pi * src.month / 12).round(6),
        'cos_month': np.cos(2 * np.pi * src.month / 12).round(6),
        'prior_stays': src.prior_stays,
        'intake_subtype': src.intake_subtype, 'intake_jurisdiction': src.intake_jurisdiction,
        'size_at_intake': src['size'].fillna('UNKNOWN'),
        'recorded_stay_days': np.rint(src.stay_days * np.exp(rng.normal(0, 0.05, N))).astype(int),
    })
    syn['extreme_stay_flag'] = (syn.recorded_stay_days > 365).astype(int)
    syn = syn.loc[rng.permutation(N)].reset_index(drop=True)          # remove species ordering
    syn['synthetic_row_id'] = [f'SYN{i:04d}' for i in range(1, N + 1)]
    return syn

def fingerprint(df):
    f = smf.ols(A3, df).fit().params
    return np.array([df.y.mean(), df.y.std(), df[['age', 'y']].corr().iloc[0, 1], df[['yr', 'y']].corr().iloc[0, 1],
                     df[['prior_stays', 'y']].corr().iloc[0, 1], (df.y > 60).mean(), f[KC], f[KO]])
SCALES = np.array([1.5, 3.0, 0.04, 0.04, 0.04, 0.01, 0.5, 2.0])
def as_model(df):
    out = df.rename(columns={'age_at_intake_years': 'age', 'recorded_stay_days': 'y', 'intake_year': 'yr',
                             'intake_type': 'intake_group'})
    out['tb'] = out.type + '_' + out.breed_group
    return out
R = real.rename(columns={'age_years': 'age', 'stay_days': 'y', 'year': 'yr'})
target = fingerprint(R)
scores = []
for seed in range(1, 201):
    scores.append((((fingerprint(as_model(make(seed))) - target) / SCALES) ** 2).sum())
best_seed = int(np.argmin(scores)) + 1
syn = make(best_seed)
print(f'Calibration: best of 200 draws = seed {best_seed}, score {min(scores):.3f} (median score {np.median(scores):.2f})')
syn.to_csv('Sonoma_A5_750_SYNTHETIC_v2.csv', index=False)

# ---------------- verification: real vs synthetic ----------------
S = syn.rename(columns={'age_at_intake_years': 'age', 'recorded_stay_days': 'y', 'intake_year': 'yr'})
S['intake_group'] = S.intake_type
S['tb'] = S.type + '_' + S.breed_group
def betas(df):
    r = smf.ols(A3, df).fit()
    return r.params[KC], r.params[KO]
lines = [f'SONOMA A5 v2 SYNTHESIS CHECK ({N} rows, smoothed stratified bootstrap)',
         'Real = 24,339 cleaned age-known completed stays.',
         f'Calibrated: released draw = seed {best_seed} of 200 (score {min(scores):.3f}; median score {np.median(scores):.2f}). Match is by construction.', '',
         f"{'Quantity':38s}{'REAL':>12s}{'SYNTHETIC':>12s}"]
def row(name, a, b, fmt='{:12.4f}'):
    lines.append(f'{name:38s}' + fmt.format(a) + fmt.format(b))
row('Mean stay (days)', R.y.mean(), S.y.mean()); row('SD stay (days)', R.y.std(), S.y.std())
row('Median stay (days)', R.y.median(), S.y.median())
row('Mean age (years)', R.age.mean(), S.age.mean()); row('SD age (years)', R.age.std(), S.age.std())
row('Corr(age, stay)', R[['age', 'y']].corr().iloc[0, 1], S[['age', 'y']].corr().iloc[0, 1])
row('Corr(year, stay)', R[['yr', 'y']].corr().iloc[0, 1], S[['yr', 'y']].corr().iloc[0, 1])
row('Corr(prior stays, stay)', R[['prior_stays', 'y']].corr().iloc[0, 1], S[['prior_stays', 'y']].corr().iloc[0, 1])
row('Share of stays > 60 days', (R.y > 60).mean(), (S.y > 60).mean())
row('Share with prior stays', (R.prior_stays > 0).mean(), (S.prior_stays > 0).mean())
bR, bS = betas(R), betas(S)
row('Age x CAT (full A3 spec, DOG ref.)', bR[0], bS[0]); row('Age x OTHER (A3 spec)', bR[1], bS[1])
lines.append('')
lines.append('KS tests (real vs synthetic): stay p = {:.3f}; age p = {:.3f}'.format(
    stats.ks_2samp(R.y, S.y).pvalue, stats.ks_2samp(R.age, S.age).pvalue))
lines.append('Species: ' + ', '.join(f'{k} {v}' for k, v in syn.type.value_counts().items()))
lines.append('Intake type share real vs synthetic (%):')
it = pd.concat([R.intake_group.value_counts(normalize=True), S.intake_type.value_counts(normalize=True)], axis=1).fillna(0) * 100
for k, (a, b) in it.round(1).iterrows():
    lines.append(f'  {k:18s}{a:6.1f}{b:6.1f}')
lines.append('Share of stays > 60 days by age band, real vs synthetic (nonlinear pattern check):')
bands = [0, 0.5, 1, 3, 7, 40]
for df, name in ((R, 'real'), (S, 'syn ')):
    g = (df.y > 60).groupby(pd.cut(df.age, bands, include_lowest=True), observed=True).mean()
    lines.append(f'  {name}: ' + '  '.join(f'{str(k)}={v:.3f}' for k, v in g.items()))
lines.append(f'Extreme stays (>365 days) in synthetic: {syn.extreme_stay_flag.sum()}; max {syn.recorded_stay_days.max()}')
lines.append('NOTE: OTHER has 23 rows, so its interaction estimate is very noisy in any 750-row sample.')
open('synthesis_verification.txt', 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
