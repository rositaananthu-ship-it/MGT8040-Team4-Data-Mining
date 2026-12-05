"""Build the A5 analysis sample from sonoma_clean_stays.csv.

Usage: python build_analysis_sample.py sonoma_clean_stays.csv
Keeps stays with a valid age (decision: age-known stays only; disclosed bias: stays without a
birth date are shorter, and 72% of OTHER animals lack one). Extreme stays are kept.
Breed groups: breeds with at least 100 age-known stays within their species, else RARE.
Intake types with fewer than 30 stays are pooled as OTHER_INTAKE. Month is encoded as sine/cosine.
Output: sonoma_analysis_sample.csv
"""
import sys
import numpy as np
import pandas as pd

c = pd.read_csv(sys.argv[1], parse_dates=['intake_date'])
a = c[c.has_age == 1].copy()
f = a.groupby(['type', 'breed']).size()
a['breed_group'] = [b if f.loc[(t, b)] >= 100 else 'RARE' for t, b in zip(a.type, a.breed)]
ic = a.intake_type.value_counts()
a['intake_group'] = a.intake_type.where(a.intake_type.map(ic).ge(30), 'OTHER_INTAKE')
a['year'] = a.intake_date.dt.year
m = a.intake_date.dt.month
a['sin_month'] = np.sin(2 * np.pi * m / 12)
a['cos_month'] = np.cos(2 * np.pi * m / 12)
a.to_csv('sonoma_analysis_sample.csv', index=False)
print(f'Analysis sample: {len(a):,} stays, {a.animal_id.nunique():,} animals;', a.type.value_counts().to_dict())
