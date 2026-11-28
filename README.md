[README.md](https://github.com/user-attachments/files/35558432/README.md)
# MGT 8040 — Team 4 Data Mining (A5–A7)

**Team:** Ananthu, Bismarck, Zaid  
**Selected asset:** Sonoma County animal shelter intake-to-outcome records (Rose Ananthu's A1–A3 project)  
**Continuous target Y:** Recorded length of shelter stay, in days  
**A3 interaction:** Age at intake × animal species (`DOG`, `CAT`, `OTHER`; DOG reference group)  
**Synthetic sample:** 750 records, **entirely synthetic**

## Why Sonoma was selected

The original analysis uses **26,015 real completed shelter stays**. Its age-by-species A3 interaction reduced training SSR by **0.5146%**, with adjusted R² gain **+0.00484** and five-fold cross-validated R² gain **+0.00374**. The cluster-robust omnibus interaction p-value was approximately **0.00000195**. These effects are modest and do **not** establish a major operational prediction improvement or causation. The choice was based on the merit matrix, real observed sample, and operational relevance—not on Jaccard or Gower distance.

## Data disclosure and source

- `Sonoma_Animal_Shelter_Analysis_Dataset(1).csv`: **real-source modeling-only extract** with 26,015 rows. It retains the predictors/target needed to reproduce this simulation and excludes animal names, IDs, zip codes, and other original fields. `intake_date` has been normalized to the first day of its original month **only to preserve the month used by the generator**; these dates must not be interpreted as exact real intake dates. This is a derived source extract, **not synthetic**.
- `Sonoma_A5_750_SYNTHETIC.csv`: 750 **simulated, not observed** rows, each labeled `SYNTHETIC_SIMULATED_NOT_OBSERVED`.
- `Sonoma_A5_Synthetic_Generator.py`: reproducible Python simulation with random seed 42, built from the original A3 regression.
- `Sonoma_A5_Verification.txt`: source-versus-synthetic statistical audit.
- `requirements.txt`: Python dependencies.

**Do not combine synthetic records with real records as if they were new field observations.** Synthetic profiles are derived from the source dataset and are not guaranteed to be anonymous against auxiliary sources. Keep the repository private unless data sharing is explicitly authorized.

## Statistical grounding

| Quantity | Original 26,015 real stays | 750 synthetic stays |
|---|---:|---:|
| Mean recorded duration (days) | 23.4200 | 23.5493 |
| Sample SD of duration (days) | 41.5689 | 43.3715 |
| Mean intake age (years) | 3.3258 | 3.2602 |
| Sample SD of age (years) | 3.9312 | 3.7781 |
| Corr(age, duration) | −0.07936 | −0.07831 |
| Corr(intake year, duration) | +0.06870 | +0.09062 |
| A3 age × CAT coefficient | +0.452987 | +0.500937 |
| A3 age × OTHER coefficient | +4.678754 | +3.673479 |

Because species has three categories, the A3 interaction is represented by **two coefficients**, with DOG as the reference. The OTHER group has only 23 synthetic records, so its interaction estimate is especially uncertain.

## Reproduce the synthetic dataset

Keep the Python script and the modeling-only source CSV in the **same folder**, with the filenames shown above. From that folder, run:

```bash
python -m pip install -r requirements.txt
python Sonoma_A5_Synthetic_Generator.py
```

The generator overwrites `Sonoma_A5_750_SYNTHETIC.csv` and `Sonoma_A5_Verification.txt`. Minor floating-point text-rounding differences may appear when the minimized source CSV is reread; the reproduced 750 rows, durations, fitted interaction estimates, and verification statistics were checked against the original output. It reconstructs the original A3 model, bootstraps observed predictor combinations within species, applies a small age perturbation, computes the A3 regression signal, and resamples residuals by species. It selects one of 600 seeded residual draws based on prespecified closeness to the real summary statistics. This **matching by design is not independent verification of the A3 hypothesis**. Simulated durations are rounded and clipped at zero.

## A6 and A7

Use the disclosed synthetic data to explore age/species-related shelter-stay profiles for A6 clustering and to define and test a clearly disclosed classification target for A7. Establish the A7 label definition before fitting classification models; avoid treating synthetic validation as independent field evidence.

## Team collaboration

Team 4 should give authorized collaborators access to this **private** repository. The A5 team PDF and live AI-conversation verification link are submitted separately according to Dr. Lee's instructions.
