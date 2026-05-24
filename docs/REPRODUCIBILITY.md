# Reproducibility

## Evaluation protocol

The final result uses clean out-of-fold evaluation:

1. Stratified 5-fold split.
2. For each fold, the training portion is split into:
   - model-training subset
   - threshold-calibration subset
3. The threshold is calibrated on the calibration subset only.
4. The held-out fold is evaluated once using the fold-specific threshold.
5. The final metrics are aggregated over all held-out folds.

## Why fold-specific calibration?

Optimizing a single threshold on all OOF predictions can introduce threshold leakage. Therefore, the primary result uses only thresholds selected inside each training fold.

## Primary metric

The target use case is screening/triage, where missed RPW-risk cases are more costly than false positives. Therefore, the decision rule is recall-oriented and uses F2-score subject to high recall.
