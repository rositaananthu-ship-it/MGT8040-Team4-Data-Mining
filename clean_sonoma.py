"""Clean the raw Sonoma County Animal Shelter Intake and Outcome export (downloaded 2026-12-04).

Usage: python clean_sonoma.py Animal_Shelter_Intake_and_Outcome_20261204.csv
Outputs: sonoma_clean_stays.csv (one row per stay) and cleaning_log.txt

Each row of the raw file is one impound (one stay). Rules, in order:
 1. Read every column as text so nothing is silently converted.
 2. Dates are MM/DD/YYYY (verified: first part never exceeds 12, second part reaches 31).
 3. "Days in Shelter" contains thousands separators ("3,704"); commas are removed.
    It equals Outcome Date - Intake Date for every row with an outcome date.
 4. Open stays (no outcome date) show "Days in Shelter" = 0, which is false: they are still in
    the shelter. They are removed, and the cohort is limited to intakes at least one year
    before the export date so that recent intakes are not biased toward short stays.
 5. Same-animal, same-day records with consecutive impound numbers and otherwise identical
    fields are double entries; one copy is kept.
 6. DISPOSAL outcomes (mostly dead on arrival) are not shelter stays and are removed.
 7. Rows with an outcome date but no outcome type are removed (outcome unknown).
 8. Birth dates after the intake date (incl. 4 in the future) are invalid; age is set to missing.
 9. Repeat animals are KEPT and tagged: stay_number, prior_stays (known at intake) and
    overlapping-stay flags. Later train/test splits must keep each Animal ID together.
10. Age at intake = (Intake Date - Date Of Birth) / 365.25. Stays without a valid age are
    kept in the clean file and flagged; the analysis sample needs age for the A3 interaction.
"""
import sys
import numpy as np
import pandas as pd

EXPORT_DATE = pd.Timestamp('2026-12-04')
COHORT_END = EXPORT_DATE - pd.DateOffset(years=1)
log = []
def note(msg, n=None):
    line = msg if n is None else (f'{msg}: {n:,}' if isinstance(n, int) else f'{msg}: {n}')
    log.append(line); print(line)

raw = pd.read_csv(sys.argv[1], dtype=str, keep_default_na=False)
d = raw.copy()
note('Raw rows (impounds)', len(d))
assert d['Impound Number'].is_unique

for col, new in [('Intake Date', 'intake_date'), ('Outcome Date', 'outcome_date'), ('Date Of Birth', 'dob')]:
    nonblank = d[col] != ''
    assert d.loc[nonblank, col].str.fullmatch(r'\d{2}/\d{2}/\d{4}').all(), col
    d[new] = pd.to_datetime(d[col], format='%m/%d/%Y', errors='raise').where(nonblank)
d['days_in_shelter'] = pd.to_numeric(d['Days in Shelter'].str.replace(',', '', regex=False))
note('Days in Shelter values written with a comma', int(d['Days in Shelter'].str.contains(',').sum()))
has_out = d.outcome_date.notna()
assert ((d.outcome_date - d.intake_date).dt.days[has_out] == d.days_in_shelter[has_out]).all()
note('Days in Shelter matches Outcome - Intake for every closed stay', 'yes')

# Repeat-animal tags, computed on the full history before any rows are removed
d = d.sort_values(['Animal ID', 'intake_date', 'Impound Number']).reset_index(drop=True)
d['stay_number'] = d.groupby('Animal ID').cumcount() + 1
d['prior_stays'] = d.stay_number - 1
prev_out = d.groupby('Animal ID').outcome_date.shift()
d['overlaps_previous_stay'] = (d.intake_date < prev_out).astype(int)
note('Distinct animals', d['Animal ID'].nunique())
note('Animals with more than one stay', int((d.groupby('Animal ID').size() > 1).sum()))
note('Stays that start before the same animal\'s previous stay ended (flagged)', int(d.overlaps_previous_stay.sum()))

# 5. double entries
key = [c for c in raw.columns if c not in ('Impound Number', 'Kennel Number')]
dup = d.duplicated(subset=key, keep='first')
note('Double-entered stays removed', int(dup.sum())); d = d[~dup]

# 4. open stays and cohort window
note('Open stays (no outcome date) removed', int(d.outcome_date.isna().sum())); d = d[d.outcome_date.notna()]
late = d.intake_date > COHORT_END
note(f'Intakes after {COHORT_END.date()} removed (less than 1 year of follow-up)', int(late.sum())); d = d[~late]

# 6-7. outcomes that are not completed live stays
note('DISPOSAL outcomes removed', int((d['Outcome Type'] == 'DISPOSAL').sum())); d = d[d['Outcome Type'] != 'DISPOSAL']
note('Outcome type missing removed', int((d['Outcome Type'] == '').sum())); d = d[d['Outcome Type'] != '']

# 8 + 10. age
bad_dob = d.dob > d.intake_date
note('Birth dates after intake set to missing', int(bad_dob.sum()))
d.loc[bad_dob, 'dob'] = pd.NaT
d['age_years'] = (d.intake_date - d.dob).dt.days / 365.25
d['has_age'] = d.age_years.notna().astype(int)

out = pd.DataFrame({
    'animal_id': d['Animal ID'], 'impound_number': d['Impound Number'],
    'type': d.Type, 'breed': d.Breed, 'color': d.Color, 'sex_recorded': d.Sex, 'size': d.Size,
    'intake_date': d.intake_date.dt.date, 'outcome_date': d.outcome_date.dt.date,
    'stay_days': d.days_in_shelter.astype(int), 'age_years': d.age_years.round(4), 'has_age': d.has_age,
    'intake_type': d['Intake Type'], 'intake_subtype': d['Intake Subtype'],
    'intake_condition': d['Intake Condition'], 'intake_jurisdiction': d['Intake Jurisdiction'],
    'outcome_type': d['Outcome Type'], 'outcome_subtype': d['Outcome Subtype'],
    'outcome_condition': d['Outcome Condition'],
    'stay_number': d.stay_number, 'prior_stays': d.prior_stays,
    'overlaps_previous_stay': d.overlaps_previous_stay, 'count_field': d.Count,
}).sort_values(['intake_date', 'impound_number'])
note('Clean stays', len(out)); note('  of which have a valid age', int(out.has_age.sum()))
note('  distinct animals in clean stays', out.animal_id.nunique())
out.to_csv('sonoma_clean_stays.csv', index=False)
open('cleaning_log.txt', 'w').write('\n'.join(log) + '\n')
