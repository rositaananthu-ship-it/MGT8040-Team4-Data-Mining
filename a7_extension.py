"""A7 EXPLORATORY EXTENSION (not pre-registered in A6; not used for the header).

Usage: python a7_extension.py a6_out/A6_Sonoma_750_Labeled_v2.csv
Fixed before running, after the pre-registered A7 analysis:
  Feature set = pre-registered set (age, intake type, year, sine/cosine month, prior stays)
                + intake_subtype + intake_jurisdiction (both recorded at the moment of intake).
  size_at_intake was considered and EXCLUDED: its PUPPY/KITTN categories reveal species, the A6
  context (same reason breed group is excluded). intake_subtype's 'COMM CAT' category partly
  reveals cats; disclosed, kept.
  Categories with fewer than 10 training rows are pooled (fit on training data only).
  Same split, models, class weighting, 0.5 cutoff, top-decile lift and 100-seed check as the
  pre-registered analysis.
"""
import sys, warnings
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, confusion_matrix, precision_score, recall_score, f1_score
warnings.filterwarnings('ignore')

d = pd.read_csv(sys.argv[1]); y = (d.Persona == 'Extended-Stay Review').astype(int)
NUM = ['age_at_intake_years', 'intake_year', 'sin_month', 'cos_month', 'prior_stays']
SETS = {'Pre-registered': ['intake_type'], 'Extension': ['intake_type', 'intake_subtype', 'intake_jurisdiction']}
def model(kind, cat):
    prep = ColumnTransformer([('n', StandardScaler(), NUM),
                              ('c', OneHotEncoder(min_frequency=10, handle_unknown='infrequent_if_exist'), cat)])
    clf = (LogisticRegression(class_weight='balanced', max_iter=1000) if kind == 'LR' else
           RandomForestClassifier(n_estimators=500, class_weight='balanced', min_samples_leaf=5, random_state=42, n_jobs=-1))
    return Pipeline([('p', prep), ('m', clf)])
def lift(e, p):
    k = int(round(.1 * len(e))); return (e.iloc[np.argsort(-p, kind='stable')[:k]].mean()) / e.mean()
lines = ['A7 EXPLORATORY EXTENSION vs PRE-REGISTERED SET (test set, seed 42; then 100 split seeds)']
for name, cat in SETS.items():
    X = d[NUM + cat]; a, b, c, e = train_test_split(X, y, test_size=.2, stratify=y, random_state=42)
    for kind in ('LR', 'RF'):
        p = model(kind, cat).fit(a, c).predict_proba(b)[:, 1]; pr = (p >= .5).astype(int)
        tn, fp, fn, tp = confusion_matrix(e, pr).ravel()
        aucs, lifts = [], []
        for s in range(100):
            a2, b2, c2, e2 = train_test_split(X, y, test_size=.2, stratify=y, random_state=s)
            p2 = model(kind, cat).fit(a2, c2).predict_proba(b2)[:, 1]; aucs.append(roc_auc_score(e2, p2)); lifts.append(lift(e2, p2))
        lines.append(f"{name:15s} {kind}: TP/FN/FP/TN {tp}/{fn}/{fp}/{tn}  P {precision_score(e, pr, zero_division=0):.3f} "
                     f"R {recall_score(e, pr):.3f} F1 {f1_score(e, pr):.3f}  AUC {roc_auc_score(e, p):.3f}  lift {lift(e, p):.2f}x | "
                     f"100 splits: AUC {np.median(aucs):.3f} [{np.percentile(aucs, 5):.3f}, {np.percentile(aucs, 95):.3f}], lift {np.median(lifts):.2f}x")
X = d[NUM + SETS['Extension']]
a, b, c, e = train_test_split(X, y, test_size=.2, stratify=y, random_state=42)
rf = model('RF', SETS['Extension']).fit(a, c)
names = NUM + list(rf.named_steps['p'].named_transformers_['c'].get_feature_names_out(SETS['Extension']))
imp = pd.Series(rf.named_steps['m'].feature_importances_, index=names).sort_values(ascending=False)
lines.append('Extension RF importance: ' + ', '.join(f'{k} {v:.3f}' for k, v in imp.head(8).items()))
lines.append('Extended-Stay share by intake subtype (n >= 15): ' + ', '.join(
    f'{k} {v:.1%} (n={n})' for k, (v, n) in y.groupby(d.intake_subtype).agg(['mean', 'size']).query('size >= 15').sort_values('mean', ascending=False).iterrows()))
open('a7_out/a7_extension_results.txt', 'w').write('\n'.join(lines) + '\n'); print('\n'.join(lines))
