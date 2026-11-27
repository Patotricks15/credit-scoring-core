# credit-scoring-core

Shared, tested code for the credit score portfolio. Each project in the portfolio depends on this package instead of copying the logic.

## Contents

- `binning.py`: numeric and categorical binning, WOE and IV. Fitted on train data only.
- `scorecard.py`: logistic scorecard on WOE, points table, score, reason codes.
- `metrics.py`: Gini, KS, ECE, Brier, PSI, decile table.
- `economics.py`: expected loss and cutoff profit.
- `models.py`: encoder factory, C tuning by CV, monotone LightGBM.
- `datasets.py`: loaders for German Credit and LendingClub.
- `plots.py`: plot helpers used by the notebooks.

## Key charts

Produced by `notebooks/01_core_charts.ipynb` on German Credit (700 train / 300 test rows, stratified). Test-set metrics: AUC 0.668, Gini 0.335, KS 0.310, ECE 0.043, Brier 0.196.

**ROC curve (test set).** ![ROC curve](reports/figures/roc_curve.png)

The scorecard ranks applicants better than chance (AUC 0.668), but the separation is modest on 1,000 rows.

**Good rate by score decile (test set).** ![Good rate by score decile](reports/figures/decile_good_rate.png)

The observed good rate rises from 0.50 in the lowest decile to 0.90 in the highest, so the score orders risk. The middle deciles are noisy, since each holds 30 applicants.

**Reliability diagram (test set, 5 bins).** ![Reliability diagram](reports/figures/reliability_diagram.png)

Predicted and observed good rates sit close to the diagonal (ECE 0.043), so the probabilities are reasonably calibrated.

**Information value by feature (training data).** ![Information value by feature](reports/figures/information_value.png)

Duration, Saving accounts and Credit amount carry most of the signal. Checking account (IV 0.63) is dropped by the IV maximum of 0.5, so the upper bound is a design choice to review.

## Convention

Target `y = 1` means **good** (repaid). WOE is `ln(%good / %bad)`, so positive WOE means lower risk. Points are `offset + factor * ln(good/bad)`, with `factor = PDO / ln 2`.

## Data

The loaders read local copies from `CREDIT_DATA_DIR` (default `~/.local/share/credit-data`). The data is not in this repository. See `datasets.py` for the expected file names.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

To regenerate the charts (needs `nbconvert`, `nbclient` and `ipykernel` installed):

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/01_core_charts.ipynb
```
