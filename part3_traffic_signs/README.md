# Part 3: Traffic Sign Recognition

This folder contains the Student 4 setup for ARI711S Project 1 Part 3.

## Folder Layout

- `traffic_signs.py`: end-to-end data loading, preprocessing, training, evaluation, and optional model save.
- `gtsrb/Train`: local dataset directory (either contains class folders `0` to `42` directly).
- `artifacts/`: output assets (model file, charts, confusion matrix image, sample predictions, metrics).

## Dataset Setup

1. Download and unzip the GTSRB dataset.
2. Place dataset folders inside `part3_traffic_signs/gtsrb/Train`.
3. Confirm one of these structures:

   - `part3_traffic_signs/gtsrb/Train/0`
   - `part3_traffic_signs/gtsrb/Train/1`
   - ...
   - `part3_traffic_signs/gtsrb/Train/42`

## Run

From the repository root:

```bash
python part3_traffic_signs/traffic_signs.py part3_traffic_signs/gtsrb/Train
```

You may also pass the parent folder (`gtsrb`) and the script will auto-detect `Train`:

```bash
python part3_traffic_signs/traffic_signs.py part3_traffic_signs/gtsrb
```

Optional model save:

```bash
python part3_traffic_signs/traffic_signs.py part3_traffic_signs/gtsrb/Train part3_traffic_signs/artifacts/model.h5
```

Optional faster smoke run:

```bash
python part3_traffic_signs/traffic_signs.py part3_traffic_signs/gtsrb/Train --epochs 1 --sample-count 3
```

Custom artifacts folder:

```bash
python part3_traffic_signs/traffic_signs.py part3_traffic_signs/gtsrb/Train --artifacts-dir part3_traffic_signs/artifacts
```

## Output Files (Generated)

After a run, this folder is populated:

- `artifacts/model.h5` (if output filename is provided)
- `artifacts/training_history.png`
- `artifacts/confusion_matrix.png`
- `artifacts/sample_predictions.png`
- `artifacts/metrics.txt`

## Experimental Results (Current Baseline)

From the verified local run (1 epoch):

- Dataset loaded: `39,209` images across `43` classes.
- Test accuracy: approximately `0.8755`.
- Confusion matrix produced and saved.
- Random visual samples produced and saved.

## Architecture and Hyperparameters

### Model architecture

- Input: `(30, 30, 3)`
- Conv2D(32, 3x3, ReLU) + MaxPool(2x2)
- Conv2D(64, 3x3, ReLU) + MaxPool(2x2)
- Flatten
- Dense(128, ReLU)
- Dropout(0.4)
- Dense(43, Softmax)

### Training settings

- Loss: `categorical_crossentropy`
- Optimizer: `adam`
- Metric: `accuracy`
- Test split: `0.4` (stratified)
- Validation split (inside training): `0.1`
- Default epochs: `10`
- Random seed: `42`

## What Worked and What Did Not

### Worked

- Resizing and normalization produced stable training input tensors.
- Stratified split preserved class balance between train/test.
- CNN baseline reaches strong accuracy quickly.
- Saved plots/artifacts make reporting easier.

### Limitations / next improvements

- Per-class performance still varies (visible in confusion matrix).
- Additional epochs and augmentation likely improve robustness.
- Try deeper CNN blocks or learning-rate scheduling for better peak accuracy.

## Visual Inspection Requirement

Use `artifacts/sample_predictions.png` for visual analysis in your notebook/report:

- Check examples marked `OK` and `WRONG`.
- Discuss classes that are visually similar.
- Link observations to confusion matrix hotspots.

## Notes on TensorFlow Warnings

Some startup logs (CPU features / GPU availability messages) are informational on Windows and do not indicate failure.
The script sets:

- `TF_CPP_MIN_LOG_LEVEL=2`
- `TF_ENABLE_ONEDNN_OPTS=0`

to reduce non-critical startup noise and oneDNN numerical-variation notices.

