# Do standard ML metrics pick the model that loses the least money?

FIN 611 research project, NJIT MBA.

Fraud detection models are usually ranked by F1 or AUPRC. A bank, though, cares
about dollars: it pays to review flagged transactions and absorbs the loss on
frauds it misses. This project checks whether the model that wins on the metric
also wins on cost.

**Short answer: no.** Across five review-fee levels, the F1-best model
(`xgb__smote`) was never the cheapest. The cheapest at four of five fees was
`rf__undersample`, which ranks 6th of 12 on F1 and 8th of 12 on AUPRC.

## Approach

- **Data:** Sparkov credit card transactions
  ([Kaggle](https://www.kaggle.com/datasets/kartik2112/fraud-detection)),
  a stratified 400,000-row sample (0.52% fraud).
- **Models:** 3 models (logistic regression, XGBoost, random forest) × 4
  imbalance strategies (none, class weights, SMOTE, undersampling) = 12
  conditions.
- **Validation:** nested cross-validation, with preprocessing, resampling,
  thresholds and model selection all kept out of the folds they are scored on.
- **Cost model:** each flagged transaction costs a review fee ($0.50–$25); each
  missed fraud costs its full amount. Each model uses the threshold that
  minimises cost rather than a fixed 0.5.

## Key findings

- Metric rank and cost rank are moderately correlated (Spearman ρ ≈ 0.6), but
  F1 and cost picked the same model in only 12% of held-out folds.
- **H1:** Choosing by F1 costs more than choosing by cost. This is statistically
  significant only at review fees of $5 and above.
- **H2:** Agreement between metrics and cost does not peak at mid-range fees. It
  rises steadily with the fee.
- **H3:** The more unequal fraud amounts are, the larger the gap. Under
  highly skewed losses, the cheapest model is the one ranked last on F1 and
  AUPRC.

## Repository

```
src/        numbered scripts, 00–10, run in order
results/
  tables/       results as JSON
  predictions/  saved per-fold predicted probabilities
  figures/      figures for the paper
```

## Running it

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
# download fraudTrain.csv and fraudTest.csv into data/raw/
.venv/bin/python src/01_prepare.py
# ...then run the remaining scripts in numeric order
```

`04_grid.py` trains every model and takes about 3.6 hours. All later scripts
reuse the saved predictions and finish in minutes.

## Limitations

The data is synthetic, the 15 cross-validation folds overlap (which overstates
significance), and the cost model ignores customer friction from false
declines. Treat the results as evidence about the method, not about any real
bank.
