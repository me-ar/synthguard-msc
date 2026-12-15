# SynthGuard: synthetic financial data with privacy testing

![CI](https://github.com/me-ar/synthguard-msc/actions/workflows/ci.yml/badge.svg)

MSc project, University of Liverpool. SynthGuard generates synthetic tabular data with CTGAN, GaussianCopula and
differentially private MWEM, then asks two questions: does the data look real, and can an attacker tell which
records were used to make it? A Streamlit app lets non-technical users try it.

## Results

Card-fraud data (492 frauds plus 5,000 sampled legitimate transactions), eight columns, mean of three seeds.

| Generator | Quality | Attack AUC (range over seeds) |
|---|---|---|
| Control: exact copy of members (raw) | 100.0% | 1.000 (1.000-1.000) |
| Control: exact copy of members (binned) | 100.0% | 0.965 (0.964-0.965) |
| Control: unseen real records | 96.5% | 0.501 (0.498-0.503) |
| GaussianCopula | 78.3% | 0.504 (0.499-0.513) |
| CTGAN | 66.7% | 0.500 (0.490-0.505) |
| MWEM (epsilon=0.1) | 36.6% | 0.513 (0.505-0.526) |
| MWEM (epsilon=0.5) | 69.6% | 0.502 (0.497-0.507) |
| MWEM (epsilon=1.0) | 84.0% | 0.496 (0.491-0.498) |
| MWEM (epsilon=2.0) | 91.2% | 0.517 (0.515-0.518) |
| MWEM (epsilon=5.0) | 95.8% | 0.508 (0.500-0.517) |

- **Quality** is the average similarity of each column on its own, with every generator binned the same way.
- **Attack AUC** is how well a distance-based attacker separates training records from unseen ones: 0.5 is guessing,
  1.0 is total leakage.

**What this shows**

1. The attack works when there is something to find: copied records score 0.97 to 1.00.
2. No generator showed clear leakage. All of them scored between 0.49 and 0.53.
3. So this test does **not** show that differential privacy reduced leakage here, because the generators without it
   did not leak detectably either. What MWEM adds is a formal guarantee against attacks nobody has tried.
4. For MWEM, a larger privacy budget gave better quality: 37% at epsilon 0.1, 96% at epsilon 5.

## Correction to earlier results

The first version reported membership "success rates" of 5.01% for CTGAN and 0% for MWEM. That attack set its threshold
at the 5th percentile of the distances it was testing, so it flagged about 5% of records whatever the data looked like.
It also compared raw columns for CTGAN with binned columns for MWEM. `10_holdout_mia.py` replaces it. The old files are in
[`Dissertation/results/original`](Dissertation/results/original).

## How the test works

1. Remove duplicates and split the records into three equal parts: reference, members and non-members.
2. Set bin edges and scaling from the reference part only.
3. Train each generator on the members only.
4. Score every member and non-member by its distance to the nearest synthetic row, and compute the AUC.

## Run it

```bash
pip install -r requirements.txt        # Python 3.11
streamlit run app.py                   # dashboard
```

To repeat the experiment, put `creditcard.csv` from
[Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) in `Dissertation/data/`, then:

```bash
python 10_holdout_mia.py               # about 20 minutes on two CPU cores
pip install -r requirements-dev.txt && pytest -q
```

MWEM draws its noise without a fixed seed, so its numbers change slightly between runs.

## Limits

- One simple attack on one dataset. Stronger attacks, such as shadow models, may find leakage this one misses.
- Quality does not check relationships between columns.
- MWEM outputs binned values, not original units.
- The epsilon guarantee covers the members. Bin edges come from the reference part, which it does not cover.

## Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit dashboard |
| `privacy_eval.py` | Splits, binning, membership attack and quality score |
| `10_holdout_mia.py` | The experiment above |
| `01` to `09` | Original research scripts. Their attack is superseded and marked as such |
