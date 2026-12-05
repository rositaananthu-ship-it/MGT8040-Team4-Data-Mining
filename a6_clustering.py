"""A6: Unsupervised persona discovery on Sonoma_A5_750_SYNTHETIC_v2.csv (Team 4).

Usage: python a6_clustering.py Sonoma_A5_750_SYNTHETIC_v2.csv
Outputs (folder a6_out/): labeled CSV, persona tables, figures, a6_results.txt

PRE-REGISTERED DESIGN (written before any clustering was run)
Baseline: OLS of stay days on the A3 specification WITHOUT the age x type interaction:
  age, species-by-breed group (which also carries species), intake type, intake year,
  sine/cosine of month. Species is entered once, through the breed groups, so the design is
  full rank and residuals average exactly zero.
  Prior stays and intake condition were not in A3, so they stay out of the baseline.
Residual: Baseline_Residual = Y - Yhat.
Context (following Dr. Lee's A6 feedback): species is the context, injected by clustering
  WITHIN each species, so the residual alone drives segmentation.
Clustering input: Baseline_Residual capped at the species' 1st and 99th percentiles, then
  standardized within species. K-Means, K = 2..8, random_state = 42, n_init = 50.
  DOG (466) and CAT (261) are clustered; OTHER (23) is too small and is assigned afterwards.
Shared K rule:
  1. Size rule: every persona must hold at least 5% of rows (actionable personas).
     DISCLOSED DEVIATION: the rule was first written as "5% of each species". It failed at every
     K because about 13 extreme-residual dogs (under 3% of dogs) always form their own cluster.
     Before choosing K it was amended to apply the same 5% to the pooled personas actually used
     (at least 38 of 750 rows). Nothing else in the rule changed.
  2. Elbow: the knee of the combined WCSS curve (DOG + CAT, each scaled to its K = 2 value),
     found as the K farthest below the straight line from K = 2 to K = 8.
  3. Final K = the elbow K if it passes the size rule, otherwise the largest K below it that does.
     The silhouette-best K is reported, and any disagreement is explained.
Personas: clusters are ranked by residual centroid within each species; equal ranks across
  species form one pooled persona (rank 0 = most overpredicted).
OTHER: each animal is assigned to the pooled persona whose mean raw residual (DOG + CAT) is
  nearest; flagged low-confidence.
Recovery check: refit the baseline WITH the interaction, recompute residuals, recluster with
  the same rules and K, and compare assignments (ARI).
Sensitivity only (never used to choose): pooled clustering with one standardized species feature
  (A3 slope contrast: DOG 0, CAT 0.4396, OTHER 3.3401, clean real data) at weight 1.
"""
import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')

OUT = Path('a6_out'); OUT.mkdir(exist_ok=True)
d = pd.read_csv(sys.argv[1])
d['tb'] = d.type + '_' + d.breed_group
d['is_cat'] = (d.type == 'CAT').astype(float); d['is_other'] = (d.type == 'OTHER').astype(float)
BASE = ("recorded_stay_days ~ age_at_intake_years + C(tb) + C(intake_type)"
        " + intake_year + sin_month + cos_month")
INTER = BASE + " + age_at_intake_years:is_cat + age_at_intake_years:is_other"
KS = range(2, 9)
log = []
def say(s=''):
    log.append(s); print(s)

def residuals(formula):
    fit = smf.ols(formula, d).fit()
    return d.recorded_stay_days - fit.fittedvalues, fit

def cluster_input(res, species):
    r = res[d.type == species]
    lo, hi = np.percentile(r, [1, 99])
    c = np.clip(r, lo, hi)
    return ((c - c.mean()) / c.std(ddof=0)).to_numpy().reshape(-1, 1), int(((r < lo) | (r > hi)).sum())

def sweep(res):
    table = {}
    for sp in ('DOG', 'CAT'):
        X, _ = cluster_input(res, sp)
        for k in KS:
            km = KMeans(k, random_state=42, n_init=50).fit(X)
            sizes = np.bincount(km.labels_)
            table[(sp, k)] = dict(wcss=km.inertia_, sil=silhouette_score(X, km.labels_),
                                  min_share=sizes.min() / len(X), sizes=sorted(sizes, reverse=True))
    return table

def choose_k(table):
    w = {k: sum(table[(sp, k)]['wcss'] / table[(sp, 2)]['wcss'] for sp in ('DOG', 'CAT')) for k in KS}
    ks = np.array(list(KS)); wv = np.array([w[k] for k in ks])
    line = wv[0] + (wv[-1] - wv[0]) * (ks - ks[0]) / (ks[-1] - ks[0])
    elbow = int(ks[np.argmax(line - wv)])
    ok = [k for k in KS if np.bincount(assign(res, k)).min() >= 0.05 * len(d)]
    final = elbow if elbow in ok else max([k for k in ok if k < elbow], default=min(ok))
    nw = {sp: (d.type == sp).sum() for sp in ('DOG', 'CAT')}
    wsil = {k: sum(table[(sp, k)]['sil'] * nw[sp] for sp in nw) / sum(nw.values()) for k in KS}
    return elbow, final, ok, wsil, w

def assign(res, K):
    lab = pd.Series(-1, index=d.index)
    for sp in ('DOG', 'CAT'):
        X, _ = cluster_input(res, sp)
        km = KMeans(K, random_state=42, n_init=50).fit(X)
        rank = {old: new for new, old in enumerate(np.argsort(km.cluster_centers_[:, 0]))}
        lab[d.type == sp] = [rank[l] for l in km.labels_]
    cent = res[d.type != 'OTHER'].groupby(lab[d.type != 'OTHER']).mean()
    oth = d.type == 'OTHER'
    lab[oth] = [int((cent - v).abs().idxmin()) for v in res[oth]]
    return lab.astype(int)

# ---------------- Section 1: baseline, sweep, K ----------------
res, base_fit = residuals(BASE)
d['Baseline_Prediction'] = base_fit.fittedvalues.round(4)
d['Baseline_Residual'] = res.round(4)
say('A6 RESULTS: Sonoma_A5_750_SYNTHETIC_v2 (750 rows)')
say(f'Baseline (no interaction): R^2 = {base_fit.rsquared:.4f}; residual mean {res.mean():.2e}, SD {res.std():.2f} days')
for sp in ('DOG', 'CAT'):
    _, n_cap = cluster_input(res, sp)
    say(f'  {sp}: {n_cap} residuals capped at the 1st/99th percentile (clustering input only)')
table = sweep(res)
elbow, K, ok, wsil, wcomb = choose_k(table)
say('\nK sweep (within species):')
say(f"{'K':>2} | {'DOG WCSS':>9} {'DOG sil':>8} {'DOG min%':>8} | {'CAT WCSS':>9} {'CAT sil':>8} {'CAT min%':>8} | {'wtd sil':>7}")
for k in KS:
    a, b = table[('DOG', k)], table[('CAT', k)]
    say(f"{k:>2} | {a['wcss']:9.3f} {a['sil']:8.4f} {a['min_share']*100:7.1f}% | {b['wcss']:9.3f} {b['sil']:8.4f} {b['min_share']*100:7.1f}% | {wsil[k]:7.4f}")
sil_best = max(wsil, key=wsil.get)
say(f'\nElbow K = {elbow}; K passing the 5% pooled size rule = {ok}; silhouette-best K = {sil_best}')
for k in KS: say(f'  K = {k}: pooled persona sizes {np.bincount(assign(res, k)).tolist()}')
say(f'FINAL K = {K}')

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for sp, c in (('DOG', '#1F4D2E'), ('CAT', '#B8892A')):
    ax[0].plot(list(KS), [table[(sp, k)]['wcss'] for k in KS], 'o-', color=c, label=sp)
    ax[1].plot(list(KS), [table[(sp, k)]['sil'] for k in KS], 'o-', color=c, label=sp)
for a_, t in zip(ax, ('Within-cluster sum of squares (elbow)', 'Average silhouette')):
    a_.axvline(K, color='grey', ls='--', lw=1); a_.set_xlabel('K'); a_.set_title(t, fontsize=11); a_.legend(frameon=False)
plt.tight_layout(); plt.savefig(OUT / 'fig1_elbow_silhouette.png', dpi=200); plt.close()

# ---------------- Section 2: personas ----------------
lab = assign(res, K)
d['Cluster_ID'] = lab
d['OTHER_low_confidence'] = (d.type == 'OTHER').astype(int)
prof = d.groupby('Cluster_ID').agg(rows=('recorded_stay_days', 'size'), mean_stay=('recorded_stay_days', 'mean'),
                                   mean_pred=('Baseline_Prediction', 'mean'), mean_res=('Baseline_Residual', 'mean'),
                                   median_res=('Baseline_Residual', 'median'), mean_age=('age_at_intake_years', 'mean'),
                                   prior_stays=('prior_stays', 'mean'), year=('intake_year', 'mean'))
prof['share_%'] = prof.rows / len(d) * 100
prof['direction'] = np.where(prof.mean_res > 0, 'underpredicted', 'overpredicted')
names = {}
order = list(prof.index)
for i in order:
    if i == order[-1]: names[i] = 'Extended-Stay Review'
    elif i == order[0]: names[i] = 'Quick-Exit Stays'
    elif K == 3: names[i] = 'On-Track Stays'
    else: names[i] = f'Mid-Range Stays {i}'
prof['persona'] = prof.index.map(names)
d['Persona'] = d.Cluster_ID.map(names)
say('\nPersona taxonomy:')
say(prof.round(2).to_string())
mix = pd.crosstab(d.Cluster_ID, d.type)
say('\nSpecies counts per persona:\n' + mix.to_string())
say('\nIntake type share per persona (%):\n' + (pd.crosstab(d.Cluster_ID, d.intake_type, normalize='index') * 100).round(1).to_string())
say('\nIntake condition share per persona (%):\n' + (pd.crosstab(d.Cluster_ID, d.intake_condition, normalize='index') * 100).round(1).to_string())
say('\nResidual range per persona (days): ' + '; '.join(
    f"{names[i]} {d.Baseline_Residual[d.Cluster_ID == i].min():.1f} to {d.Baseline_Residual[d.Cluster_ID == i].max():.1f}" for i in order))
for sp in ('DOG', 'CAT'):
    X, _ = cluster_input(res, sp)
    say(f"  {sp} silhouette at final K: {silhouette_score(X, d.Cluster_ID[d.type == sp]):.4f}")

# stability: 100 bootstrap refits per species, ARI with the final labels
rng = np.random.default_rng(42)
for sp in ('DOG', 'CAT'):
    X, _ = cluster_input(res, sp); base_lab = d.Cluster_ID[d.type == sp].to_numpy(); aris = []
    for _ in range(100):
        idx = rng.choice(len(X), len(X), replace=True)
        km = KMeans(K, random_state=42, n_init=10).fit(X[idx])
        aris.append(adjusted_rand_score(base_lab, km.predict(X)))
    say(f'  {sp} bootstrap stability: mean ARI {np.mean(aris):.3f} (100 refits)')

# ---------------- Section 3: boundary + recovery ----------------
cols = {0: '#C9B48A', 1: '#2E6B42', 2: '#E3B23C', 3: '#8A6414', 4: '#1F4D2E', 5: '#5E6B5F', 6: '#B8892A', 7: '#000000'}
fig, ax = plt.subplots(figsize=(8, 5))
for i in order:
    s = d[d.Cluster_ID == i]
    ax.scatter(s.age_at_intake_years, s.recorded_stay_days, s=14, color=cols[i], label=f'{i}: {names[i]} (n={len(s)})', alpha=.8)
ax.set_yscale('symlog', linthresh=10); ax.set_xlabel('Age at intake (years)'); ax.set_ylabel('Recorded stay (days, symlog scale)')
ax.set_title('Behavioral boundary: age vs stay, coloured by persona', fontsize=11); ax.legend(frameon=False, fontsize=8)
plt.tight_layout(); plt.savefig(OUT / 'fig3_boundary_age_vs_stay.png', dpi=200); plt.close()

fig, axs = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
for a_, sp in zip(axs, ('DOG', 'CAT', 'OTHER')):
    s = d[d.type == sp]
    for i in order:
        t = s[s.Cluster_ID == i]; a_.scatter(t.age_at_intake_years, t.Baseline_Residual, s=12, color=cols[i], alpha=.8)
    m, b = np.polyfit(s.age_at_intake_years, s.Baseline_Residual, 1)
    xs = np.linspace(0, s.age_at_intake_years.max(), 10); a_.plot(xs, m * xs + b, color='k', lw=1)
    a_.set_title(f'{sp}: residual trend {m:+.2f} days/yr', fontsize=10); a_.set_xlabel('Age (years)'); a_.axhline(0, color='grey', lw=.5)
axs[0].set_ylabel('Baseline residual (days)')
plt.tight_layout(); plt.savefig(OUT / 'fig4_residual_vs_age_by_species.png', dpi=200); plt.close()
say('\nResidual-vs-age slope by species (the omitted interaction shows up here):')
for sp in ('DOG', 'CAT', 'OTHER'):
    s = d[d.type == sp]; say(f'  {sp}: {np.polyfit(s.age_at_intake_years, s.Baseline_Residual, 1)[0]:+.3f} days per year')
ext = d.Cluster_ID == order[-1]
say('Share in Extended-Stay Review by age band and species (%):')
say((pd.crosstab([d.type], pd.cut(d.age_at_intake_years, [0, 1, 3, 7, 40], include_lowest=True), values=ext, aggfunc='mean') * 100).round(1).to_string())

res_i, int_fit = residuals(INTER)
lab_i = assign(res_i, K)
ssr_red = (base_fit.ssr - int_fit.ssr) / base_fit.ssr * 100
say(f'\nRecovery check: interaction model SSR reduction {ssr_red:.3f}%; age x CAT {int_fit.params["age_at_intake_years:is_cat"]:+.3f}, '
    f'age x OTHER {int_fit.params["age_at_intake_years:is_other"]:+.3f}')
say(f'  ARI between personas with and without the interaction in the baseline: {adjusted_rand_score(lab, lab_i):.4f}; '
    f'assignments changed: {(lab != lab_i).sum()}')

# sensitivity: pooled, single standardized species feature, weight 1 (not used to choose)
ctx = d.type.map({'DOG': 0, 'CAT': 0.4396, 'OTHER': 3.3401})
lo, hi = np.percentile(res, [1, 99]); rc = np.clip(res, lo, hi)
Xp = np.column_stack([(rc - rc.mean()) / rc.std(ddof=0), (ctx - ctx.mean()) / ctx.std(ddof=0)])
kmp = KMeans(K, random_state=42, n_init=50).fit(Xp)
say(f'\nSensitivity (pooled, one standardized species feature, weight 1, K = {K}): sizes {sorted(np.bincount(kmp.labels_), reverse=True)}, '
    f'silhouette {silhouette_score(Xp, kmp.labels_):.4f}; OTHER z-score {((3.3401 - ctx.mean()) / ctx.std(ddof=0)):.2f}')
say('  Cluster x species:\n' + pd.crosstab(kmp.labels_, d.type).to_string())

out = d.drop(columns=['tb', 'is_cat', 'is_other'])
out.to_csv(OUT / 'A6_Sonoma_750_Labeled_v2.csv', index=False)
prof.round(4).to_csv(OUT / 'A6_persona_profiles.csv')
(OUT / 'a6_results.txt').write_text('\n'.join(log) + '\n')
