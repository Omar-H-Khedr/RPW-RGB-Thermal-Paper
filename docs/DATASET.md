# Dataset

This repository does not redistribute the RPW RGB–thermal image dataset.

Expected Kaggle input path:

```text
/kaggle/input/early-detection-of-red-palm-weevil-infestation/rpw-rgb-thermal/
```

Expected subfolders:

```text
rgb/
thermal/
```

Each modality should contain class folders:

```text
Badly_damaged/
Dead/
Infected/
Non_infected/
```

The script pairs RGB and thermal images automatically. In the original dataset convention, thermal files often use `-B` and RGB files use `-A`; the pairing logic checks both this mapping and identical relative paths.
