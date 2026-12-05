# Team 4 Sonoma Shelter Pipeline, v2 (A5 to A7 rebuild)

This folder rebuilds the team's Sonoma County animal shelter analysis from the raw county export.
Every number in the v2 A5, A6 and A7 write-ups can be reproduced by running the scripts below in order.
It replaces the earlier files in this repository (see "Superseded files").

## Run order

From inside this folder (Python 3.11+, `pip install -r requirements.txt`):

```bash
python clean_sonoma.py data_raw/Animal_Shelter_Intake_and_Outcome_20261204.csv   # -> sonoma_clean_stays.csv, cleaning_log.txt
python build_analysis_sample.py sonoma_clean_stays.csv                           # -> sonoma_analysis_sample.csv
python generate_synthetic_750.py sonoma_analysis_sample.csv                      # -> Sonoma_A5_750_SYNTHETIC_v2.csv, synthesis_verification.txt
python a6_clustering.py Sonoma_A5_750_SYNTHETIC_v2.csv                           # -> a6_out/
python a7_classification.py a6_out/A6_Sonoma_750_Labeled_v2.csv                  # -> a7_out/ (pre-registered A7, used for the header)
python a7_extension.py a6_out/A6_Sonoma_750_Labeled_v2.csv                       # -> a7_out/a7_extension_results.txt (exploratory only)
```

The full chain was rerun from scratch in an empty folder and reproduced every output exactly.
Each script's header lists its rules, which were written before that step was run.

## Files

| File | What it is |
|---|---|
| `data_raw/Animal_Shelter_Intake_and_Outcome_20261204.csv` | Raw Sonoma County open-data export, downloaded 2026-12-04 (34,875 impounds) |
| `sonoma_clean_stays.csv`, `cleaning_log.txt` | 31,806 cleaned completed stays (28,545 animals) and every cleaning rule with row counts |
| `sonoma_analysis_sample.csv` | 24,339 stays with a valid age at intake (21,384 animals) |
| `Sonoma_A5_750_SYNTHETIC_v2.csv` | 750 synthetic stays, each labeled `SYNTHETIC_SIMULATED_NOT_OBSERVED` |
| `synthesis_verification.txt` | Real vs synthetic comparison (means, SDs, correlations, A3 interaction, distributions) |
| `a6_out/` | A6 labeled dataset (K = 3 personas), persona profiles, results log, elbow/silhouette, boundary and residual figures |
| `a7_out/` | A7 results, ROC and lift figure, test-set predictions, exploratory extension results |

## Key decisions (details in each script header)

- **Cleaning:** dates parsed strictly as MM/DD/YYYY; commas removed from "Days in Shelter"; open stays and intakes within one year of the export removed (they showed false 0-day stays); 5 double entries and 314 DISPOSAL records removed; impossible birth dates set to missing; repeat animals kept and tagged with `prior_stays`.
- **"Sex" is recorded at outcome** (96% of adopted animals are listed spayed or neutered), so it is never used as a predictor.
- **Analysis sample:** stays with a known age only (needed for the age x species interaction). Disclosed bias: stays without a birth date are shorter, and 72% of OTHER animals lack one.
- **Synthesis (A5):** smoothed stratified bootstrap (real stays sampled by species, one stay per animal, features and duration kept together, small noise on age and stay). Released draw is the best of 200 by rules fixed in advance; the match to the real interaction is by construction and disclosed.
- **Clustering (A6):** following Dr. Lee's A6 feedback, K-Means is run within each species on the capped baseline residual, so residuals drive the personas. K = 3 (elbow K = 4 fails the 5% minimum persona size; silhouette-best K = 2 only isolates about 14 extreme dogs). Disclosed deviation: the size rule was first written per species, failed at every K, and was applied to the pooled personas instead before K was chosen.
- **Classification (A7):** target = Extended-Stay Review (46 of 750). Pre-registered leading predictors: age, intake type, intake year, sine/cosine month, prior stays. Species, breed, residual, prediction, stay length and intake condition are excluded (intake condition because its recording time is unverified). Both models use `class_weight='balanced'`; without it, neither model flags any case at the 0.5 cutoff.
- **A7 extension (exploratory, not used for the header):** adds intake subtype and jurisdiction; size at intake excluded because PUPPY/KITTN reveal species.

## Superseded files (do not use for v2)

`Sonoma_Animal_Shelter_Analysis_Dataset(1).csv`, `Sonoma_A5_750_SYNTHETIC.csv`, `Sonoma_A5_Synthetic_Generator.py`, `Sonoma_A5_Verification.txt`, `A6_A5_750_Labeled.csv` (K = 6 labels) and `A6_Persona_Feature_Means.csv` belong to the earlier pipeline. The old generator assigned each animal a random error, which erased real patterns and made A7 unpredictable by construction.

## Disclosure

Synthetic rows are derived from real Sonoma records and must not be presented as new observations. The raw export is public county open data; names, kennel numbers and locations are not carried into the synthetic file.
