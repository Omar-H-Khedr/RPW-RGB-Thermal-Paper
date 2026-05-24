# Codex task plan

Use this file as the implementation checklist inside Codex.

## Task 1 — Verify repository structure

Check that the repo contains:

- `src/train_sota_binary_triage.py`
- `notebooks/RPW_EfficientNetV2S_SOTA_FIXED.ipynb`
- `results/sota_binary_triage/`
- `paper/RPW_Plant_Methods_Revised_HighRecall_Triage.docx`
- `README.md`
- `requirements.txt`
- `environment.yml`

## Task 2 — Run static checks

```bash
python -m py_compile src/train_sota_binary_triage.py
```

## Task 3 — Optional smoke test

Do not run full training unless GPU dataset is attached.

Suggested smoke test modification:

- Reduce `EPOCHS` to 1
- Reduce `N_FOLDS` to 2
- Use a small subset of paired samples

## Task 4 — Prepare release

Suggested release title:

```text
v0.1.0-high-recall-triage
```

Suggested release notes:

```text
Initial reproducible release for the RPW RGB–thermal high-recall triage framework.
Includes EfficientNetV2-S training code, clean OOF evaluation outputs, manuscript draft, and reproducibility documentation.
```

## Task 5 — Add GitHub topics

Suggested topics:

- red-palm-weevil
- rgb-thermal
- precision-agriculture
- plant-disease-detection
- efficientnetv2
- pytorch
- triage
- remote-sensing
