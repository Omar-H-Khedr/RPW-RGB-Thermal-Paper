# RPW SOTA Binary Triage Analysis

## Primary clean OOF result
Decision rule: fold-specific thresholds calibrated on calibration subsets from training folds only.

| Metric | Value |
|---|---:|
| Accuracy | 0.7690 |
| Balanced accuracy | 0.7310 |
| Macro-F1 | 0.7368 |
| RPW-risk precision | 0.7298 |
| RPW-risk recall | 0.9592 |
| RPW-risk F1 | 0.8289 |
| RPW-risk F2 | 0.9025 |
| ROC-AUC | 0.8664 |
| Average Precision | 0.8960 |

## Confusion matrix

| | Pred Healthy | Pred RPW-risk |
|---|---:|---:|
| True Healthy | 88 | 87 |
| True RPW-risk | 10 | 235 |

## Interpretation
The model caught 235 of 245 RPW-risk cases and missed 10. This is a strong high-recall screening result.
The trade-off is false alarms: 87 healthy cases were flagged as RPW-risk.

## Recommendation
Use this as the primary result for a high-recall triage/screening paper. Keep the claims conservative:
"high-recall RPW-risk triage under clean out-of-fold evaluation" rather than "fully reliable safety-critical diagnosis."
