"""A7: Supervised persona prediction (Team 4, Sonoma synthetic v2, A6 K = 3 labels).

Usage: python a7_classification.py a6_out/A6_Sonoma_750_Labeled_v2.csv
Outputs (folder a7_out/): a7_results.txt, ROC and lift figures, test-set predictions.

PRE-REGISTERED BEFORE ANY MODEL WAS FIT
Target: Y = 1 if Persona == 'Extended-Stay Review' (A6 Cluster 2; 46 of 750), else 0.
Leading predictors (known at intake): age_at_intake_years, intake_type (one-hot), intake_year,
  sin_month, cos_month, prior_stays.
Excluded and why:
  Baseline_Residual, Baseline_Prediction, recorded_stay_days, extreme_stay_flag  -> build or reveal the target
  type, OTHER_low_confidence                -> species is the A6 context (clusters were formed within species)
  breed_group                               -> reveals species
  intake_condition                          -> timing unverified: 'UNKNOWN' falls from 48% of same-day stays to
                                               29% of 30+ day stays in the real records, so it may be filled in
                                               during the stay. Tested only as a labeled sensitivity check.
  Cluster_ID, Persona, synthetic_row_id, synthetic_label -> target or identifiers
Split: 80/20 stratified on Y, random_state = 42. All preprocessing is fit on training rows only.
  The synthetic file has one stay per animal, so no animal appears in both sets.
Models: Logistic Regression (standardized, class_weight='balanced', max_iter=1000) = baseline;
  Random Forest (500 trees, class_weight='balanced', min_samples_leaf=5, random_state=42) = ML model.
Confusion matrices at the default 0.5 probability cutoff. Top-decile lift: top 10% of test rows by
  predicted risk (15 of 150). All headline metrics are test-set only.
Robustness (reported, never used to choose): 5-fold stratified CV AUC; the same pipeline over 100
  different split seeds; the leakage contrast (adds Baseline_Residual); intake_condition sensitivity.
Known limitation: A6 labels were made by clustering all 750 rows, including test rows.
"""
import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, confusion_matrix, precision_score, recall_score, f1_score, roc_curve
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')

OUT = Path('a7_out'); OUT.mkdir(exist_ok=True)
d = pd.read_csv(sys.argv[1])
y = (d.Persona == 'Extended-Stay Review').astype(int)
NUM = ['age_at_intake_years', 'intake_year', 'sin_month', 'cos_month', 'prior_stays']
CAT = ['intake_type']
log = []
def say(s=''):
    log.append(s); print(s)

def model(kind, num=NUM, cat=CAT):
    prep = ColumnTransformer([('n', StandardScaler(), num), ('c', OneHotEncoder(handle_unknown='ignore'), cat)])
    clf = (LogisticRegression(class_weight='balanced', max_iter=1000) if kind == 'LR' else
           RandomForestClassifier(n_estimators=500, class_weight='balanced', min_samples_leaf=5, random_state=42, n_jobs=-1))
    return Pipeline([('prep', prep), ('m', clf)])

def topdecile(yt, p):
    k = int(round(0.10 * len(yt)))
    top = np.argsort(-p, kind='stable')[:k]
    hits = int(yt.iloc[top].sum())
    return hits, k, (hits / k) / yt.mean()

X = d[NUM + CAT]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
say('A7 RESULTS (test set unless stated)')
say(f'Target: Extended-Stay Review = {y.sum()} of {len(y)} ({y.mean():.1%}); train {ytr.sum()}/{len(ytr)}, test {yte.sum()}/{len(yte)}')
say('Predictors: ' + ', '.join(NUM + CAT))

res, probs = {}, {}
for kind in ('LR', 'RF'):
    m = model(kind).fit(Xtr, ytr)
    p = m.predict_proba(Xte)[:, 1]; pred = (p >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(yte, pred).ravel()
    hits, k, lift = topdecile(yte, p)
    cv = cross_val_score(model(kind), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=42), scoring='roc_auc')
    res[kind] = dict(TP=tp, FN=fn, FP=fp, TN=tn, precision=precision_score(yte, pred, zero_division=0),
                     recall=recall_score(yte, pred), f1=f1_score(yte, pred), auc=roc_auc_score(yte, p),
                     top_hits=hits, top_k=k, lift=lift, cv=(cv.mean(), cv.std()), flagged=tp + fp)
    probs[kind] = p
say('\n' + f"{'Metric':34s}{'Logistic Reg.':>16s}{'Random Forest':>16s}")
rows = [('Confusion TP / FN / FP / TN', lambda r: f"{r['TP']} / {r['FN']} / {r['FP']} / {r['TN']}"),
        ('Flagged at 0.5 cutoff', lambda r: f"{r['flagged']}"),
        ('Precision', lambda r: f"{r['precision']:.3f}"), ('Recall', lambda r: f"{r['recall']:.3f}"),
        ('F1', lambda r: f"{r['f1']:.3f}"), ('ROC-AUC (test)', lambda r: f"{r['auc']:.3f}"),
        ('Top decile: positives found', lambda r: f"{r['top_hits']} of {r['top_k']}"),
        ('Top-decile lift', lambda r: f"{r['lift']:.2f}x"),
        ('5-fold CV AUC (all 750, mean +- sd)', lambda r: f"{r['cv'][0]:.3f} +- {r['cv'][1]:.3f}")]
for name, f in rows:
    say(f'{name:34s}{f(res["LR"]):>16s}{f(res["RF"]):>16s}')

# robustness over 100 split seeds
aucs = {'LR': [], 'RF': []}; fns = {'LR': [], 'RF': []}; lifts = {'LR': [], 'RF': []}
for s in range(100):
    a, b, c_, e = train_test_split(X, y, test_size=0.2, stratify=y, random_state=s)
    for kind in ('LR', 'RF'):
        p = model(kind).fit(a, c_).predict_proba(b)[:, 1]
        aucs[kind].append(roc_auc_score(e, p)); fns[kind].append(int(((p < 0.5) & (e == 1)).sum()))
        lifts[kind].append(topdecile(e, p)[2])
say('\nAcross 100 split seeds (median and 90% range):')
for kind in ('LR', 'RF'):
    say(f"  {kind}: AUC {np.median(aucs[kind]):.3f} [{np.percentile(aucs[kind], 5):.3f}, {np.percentile(aucs[kind], 95):.3f}]; "
        f"FN {np.median(fns[kind]):.0f} [{np.percentile(fns[kind], 5):.0f}, {np.percentile(fns[kind], 95):.0f}]; "
        f"lift {np.median(lifts[kind]):.2f}x [{np.percentile(lifts[kind], 5):.2f}, {np.percentile(lifts[kind], 95):.2f}]")
say(f"  RF AUC above LR in {np.mean(np.array(aucs['RF']) > np.array(aucs['LR'])):.0%} of splits")

# what drives the RF
rf = model('RF').fit(Xtr, ytr)
names = NUM + list(rf.named_steps['prep'].named_transformers_['c'].get_feature_names_out(CAT))
imp = pd.Series(rf.named_steps['m'].feature_importances_, index=names).sort_values(ascending=False)
say('\nRandom Forest feature importance (training fit): ' + ', '.join(f'{k} {v:.3f}' for k, v in imp.head(6).items()))
say('Extended-Stay share by age band (all 750): ' + ', '.join(
    f'{k}: {v:.1%}' for k, v in y.groupby(pd.cut(d.age_at_intake_years, [0, 0.5, 1, 3, 7, 40], include_lowest=True), observed=True).mean().items()))
say('Extended-Stay share by prior stays (all 750): ' + ', '.join(f'{k}: {v:.1%}' for k, v in y.groupby(d.prior_stays.clip(upper=2)).mean().items()))

# leakage contrast and intake_condition sensitivity
for label, num, cat in (('Leakage contrast: + Baseline_Residual', NUM + ['Baseline_Residual'], CAT),
                        ('Sensitivity: + intake_condition (timing unverified)', NUM, CAT + ['intake_condition'])):
    Xs = d[num + cat]; a, b, c_, e = train_test_split(Xs, y, test_size=0.2, stratify=y, random_state=42)
    out = []
    for kind in ('LR', 'RF'):
        p = model(kind, num, cat).fit(a, c_).predict_proba(b)[:, 1]; out.append(f'{kind} AUC {roc_auc_score(e, p):.3f}')
    say(f'{label}: ' + '; '.join(out))

# figures
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for kind, col, nm in (('LR', '#B8892A', 'Logistic Regression'), ('RF', '#1F4D2E', 'Random Forest')):
    fpr, tpr, _ = roc_curve(yte, probs[kind]); ax[0].plot(fpr, tpr, color=col, lw=2, label=f"{nm} (AUC {res[kind]['auc']:.2f})")
    order = np.argsort(-probs[kind], kind='stable'); cum = np.cumsum(yte.iloc[order].to_numpy())
    share = np.arange(1, len(yte) + 1) / len(yte)
    ax[1].plot(share * 100, (cum / np.arange(1, len(yte) + 1)) / yte.mean(), color=col, lw=2, label=nm)
ax[0].plot([0, 1], [0, 1], '--', color='grey', lw=1); ax[0].set_xlabel('False positive rate'); ax[0].set_ylabel('True positive rate (recall)')
ax[0].set_title('ROC curve (test set)', fontsize=11); ax[0].legend(frameon=False, fontsize=9)
ax[1].axhline(1, ls='--', color='grey', lw=1); ax[1].axvline(10, ls=':', color='grey', lw=1)
ax[1].set_xlabel('% of test animals flagged (highest risk first)'); ax[1].set_ylabel('Cumulative lift vs random')
ax[1].set_title('Cumulative lift (test set)', fontsize=11); ax[1].legend(frameon=False, fontsize=9)
plt.tight_layout(); plt.savefig(OUT / 'fig_roc_lift.png', dpi=200); plt.close()

pd.DataFrame({'synthetic_row_id': d.loc[Xte.index, 'synthetic_row_id'], 'y_true': yte, 'p_LR': probs['LR'].round(4),
              'p_RF': probs['RF'].round(4)}).to_csv(OUT / 'a7_test_predictions.csv', index=False)
(OUT / 'a7_results.txt').write_text('\n'.join(log) + '\n')
