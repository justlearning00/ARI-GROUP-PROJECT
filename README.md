# ARI-GROUP-PROJECT

## Part 3 Traffic Signs Setup (Windows PowerShell)

These are the exact terminal commands used and confirmed working in this project.

### 1) Check available Python versions

```powershell
py -0p
```

### 2) Attempted Python 3.12 virtual environment (failed because 3.12 was not installed)

```powershell
py -3.12 -m venv .venv
```

### 3) Working environment setup using Python 3.13

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run Traffic Sign Script

Use `traffic_signs.py` and pass your dataset path. In your setup, images are inside `part3_traffic_signs/gtsrb/Train/0..42`.

```powershell
python part3_traffic_signs/traffic_signs.py part3_traffic_signs/gtsrb
```

Recommended (matches your current folder structure):

```powershell
python part3_traffic_signs/traffic_signs.py part3_traffic_signs/gtsrb/Train
```

Optional model save:

```powershell
python part3_traffic_signs/traffic_signs.py part3_traffic_signs/gtsrb/Train part3_traffic_signs/artifacts/model.h5
```

Quick smoke run:

```powershell
python part3_traffic_signs/traffic_signs.py part3_traffic_signs/gtsrb/Train --epochs 1 --sample-count 3
```