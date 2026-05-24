# RPW RGB–Thermal High-Recall Triage

Reproducible code and paper assets for:

**High-Recall RGB–Thermal Triage for Red Palm Weevil Risk Screening Using EfficientNetV2 and Fold-Specific F2 Calibration**

This repository accompanies a manuscript on RGB–thermal decision support for **Red Palm Weevil (RPW)** risk screening. The primary goal is not definitive diagnosis, but **high-recall triage**: prioritizing potentially at-risk palms for field inspection while minimizing missed RPW-risk cases.

---

## Summary of the final clean OOF result

Primary endpoint:

- **Negative class:** Non-infected / healthy palms
- **Positive class:** RPW-risk = Infected + Badly damaged + Dead

The final high-recall model uses:

- Dual-stream **EfficientNetV2-S**
- RGB + thermal paired inputs
- 384 × 384 image resolution
- Asymmetric loss
- Mixup augmentation
- EMA model stabilization
- Test-time augmentation
- Fold-specific threshold calibration using training-fold calibration subsets only
- Clean 5-fold out-of-fold evaluation

### Final operating point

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
| Average precision | 0.8960 |

Confusion matrix:

|  | Pred Healthy | Pred RPW-risk |
|---|---:|---:|
| True Healthy | 88 | 87 |
| True RPW-risk | 10 | 235 |

Interpretation: the model caught **235 of 245 RPW-risk cases**, missing only **10**. The trade-off is increased false alarms, which is acceptable for a screening/triage workflow where the cost of missing infestation is higher than the cost of manual follow-up inspection.

---

## Repository structure

```text
.
├── src/
│   └── train_sota_binary_triage.py
├── notebooks/
│   └── RPW_EfficientNetV2S_SOTA_FIXED.ipynb
├── results/
│   ├── RPW_SOTA_Binary_Triage_Results.zip
│   └── sota_binary_triage/
│       ├── SOTA_analysis_report.md
│       ├── sota_analysis_summary.json
│       ├── threshold_sensitivity_analysis.csv
│       ├── Fig_SOTA_confusion_matrix.png
│       ├── Fig_SOTA_ROC.png
│       ├── Fig_SOTA_PR.png
│       └── Fig_SOTA_threshold_sensitivity.png
├── paper/
│   └── RPW_Plant_Methods_Revised_HighRecall_Triage.docx
├── docs/
│   ├── DATASET.md
│   ├── REPRODUCIBILITY.md
│   └── CODEX_TASKS.md
├── requirements.txt
├── environment.yml
└── .gitignore
```

---

## Dataset layout

The training script expects the Kaggle dataset to be mounted with the following structure:

```text
/kaggle/input/early-detection-of-red-palm-weevil-infestation/rpw-rgb-thermal/
├── rgb/
│   ├── Badly_damaged/
│   ├── Dead/
│   ├── Infected/
│   └── Non_infected/
└── thermal/
    ├── Badly_damaged/
    ├── Dead/
    ├── Infected/
    └── Non_infected/
```

The code automatically pairs thermal images with RGB images using the dataset filename convention, especially the `-B` thermal / `-A` RGB pattern.

---

## Quick start on Kaggle

1. Upload or open the notebook in `notebooks/`.
2. Attach the RPW RGB–thermal Kaggle dataset.
3. Run all cells.
4. Download the produced result package:

```text
/kaggle/working/RPW_SOTA_Binary_Triage_Results.zip
```

For script execution:

```bash
python src/train_sota_binary_triage.py
```

If Kaggle runs out of GPU memory, edit the configuration in the script:

```python
IMG_SIZE = 320
BATCH_SIZE = 2
```

---

## Reproducibility notes

The primary evaluation is designed to avoid threshold leakage:

1. Each outer fold contains a held-out validation fold.
2. The training portion is split into:
   - model-training subset
   - threshold-calibration subset
3. Thresholds are selected using the calibration subset only.
4. Out-of-fold predictions are generated on held-out data.
5. The final reported classification metrics use fold-specific thresholds, not a global threshold optimized on all OOF predictions.

The global threshold table in the results folder is provided only for sensitivity analysis and should not be reported as the primary unbiased result.

---

## Manuscript positioning

Recommended claim:

> A high-recall RGB–thermal triage framework for RPW-risk screening under clean out-of-fold evaluation.

Avoid claiming:

- standalone definitive diagnosis
- deployment-ready safety-critical diagnosis
- low false-alarm field operation without external validation

---

## Citation

A formal citation will be added after journal submission or preprint release.

Suggested temporary citation:

```bibtex
@misc{khedr2026rpw_rgb_thermal_triage,
  title  = {High-Recall RGB--Thermal Triage for Red Palm Weevil Risk Screening},
  author = {Khedr, Omar Hesham and Al-Oufy, Affaf Khamis},
  year   = {2026},
  note   = {Manuscript under preparation}
}
```

---

## License

License not yet finalized by the authors. Until a license is added, all rights are reserved by the authors.
