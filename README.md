# ARI711S — Artificial Intelligence Group Project 1

## Group Name: Cool Cats

## Group Members

| Student Number | Name |
|----------------|------|
| 224081772 | Alicia Sasamba |
| 224063596 | PJ-Amor Harakuta |
| 224009443 | Ravi Ngongo |
| 224063561 | Jian Cloete |
| 224064827 | Opomanga Kavela |

## Course Information

| | |
|---|---|
| **Qualification** | Bachelor of Computer Science (Software Development) |
| **Course** | Artificial Intelligence — ARI711S |
| **Institution** | Namibia University of Science and Technology |
| **NQF Level** | 7 |
| **Due Date** | 30 April 2026 @ 23:59 |

## Project Overview

This project implements three core Artificial Intelligence techniques across three parts:

| Part | Topic | Algorithm/Method |
|------|-------|-----------------|
| Part 1 | Flight Connections Between Cities | Breadth-First Search (BFS) |
| Part 2 | Hospital Shift Scheduler | CSP with AC-3, MRV, Backtracking, Forward Checking |
| Part 3 | Traffic Sign Recognition | Convolutional Neural Network (CNN) |

## Repository Structure

```
ARI-GROUP-PROJECT/
├── README.md
├── ARI711S Group Project 2026.ipynb   # Main notebook with all solutions
│
├── Question 1/
│   ├── flights.py                     # Part 1: BFS flight search
│   ├── cities.csv                     # Part 1: City data
│   ├── flights.csv                    # Part 1: Flight routes
│   └── airlines.csv                   # Part 1: Airline data
│
├── Shift_solver.py                    # Part 2: CSP shift scheduler
├── staff_small.txt                    # Part 2: Small staff dataset
├── staff_medium.txt                   # Part 2: Medium staff dataset
├── staff_complex.txt                  # Part 2: Complex staff dataset
│
└── part3_traffic_signs/
    ├── traffic_signs.py               # Part 3: CNN training pipeline
    └── artifacts/
        ├── training_history.png       # Part 3: Loss & accuracy curves
        ├── confusion_matrix.png       # Part 3: Confusion matrix
        ├── sample_predictions.png     # Part 3: Visual inspection samples
        └── metrics.txt                # Part 3: Final accuracy & metrics
```

## How to Run

### 1. Install Dependencies

```bash
pip install tensorflow opencv-python scikit-learn numpy matplotlib
```

### 2. Run the Main Notebook

Open `ARI711S_Group_Project_2026.ipynb` in Jupyter Notebook or VSCode and run all cells:

```bash
jupyter notebook ARI711S_Group_Project_2026.ipynb
```

### 3. Run Individual Files

**Part 1 — Flight Connections:**
```bash
cd "Question 1"
python flights.py
```

**Part 2 — Shift Scheduler:**
```bash
python Shift_solver.py staff_small.txt
python Shift_solver.py staff_medium.txt
python Shift_solver.py staff_complex.txt
```

**Part 3 — Traffic Sign Recognition:**
```bash
python part3_traffic_signs/traffic_signs.py part3_traffic_signs/gtsrb/Train part3_traffic_signs/artifacts/model.h5 --epochs 10
```

## Results Summary

### Part 1 — Flight Connections (BFS)

| Source | Target | Connections |
|--------|--------|-------------|
| Windhoek | Cairo | 4 (via Johannesburg → Nairobi → Addis Ababa) |
| Windhoek | Johannesburg | 1 (direct flight) |
| Windhoek | Windhoek | 0 (same city) |

BFS guarantees the shortest path in an unweighted graph by exploring cities level by level.

### Part 2 — Hospital Shift Scheduler (CSP)

| Staff File | Nurses | Result |
|------------|--------|--------|
| staff_small.txt | 12 | All 21 shifts assigned |
| staff_medium.txt | 18 | All 21 shifts assigned |
| staff_complex.txt | 12 |  All 21 shifts assigned |

AC-3 prunes impossible assignments before search. MRV + forward checking minimise backtracking.

### Part 3 — Traffic Sign Recognition (CNN)

| Metric | Value |
|--------|-------|
| Dataset | GTSRB — German Traffic Sign Recognition Benchmark |
| Images processed | 39,209 |
| Categories | 43 |
| Epochs | 10 |
| **Final test accuracy** | **99.26%** |

The CNN uses two Conv2D blocks followed by a Dense layer with Dropout, trained with the Adam optimiser and categorical cross-entropy loss.

## Dependencies

- Python 3.10+
- tensorflow
- opencv-python
- scikit-learn
- numpy
- matplotlib

## Copyright

© 2026 Cool Cats. All rights reserved.

## Contributors

- Alicia Sasamba — 224081772
- PJ-Amor Harakuta — 224063596
- Ravi Ngongo — 224009443
- Jian Cloete — 224063561
- Opomanga Kavela — 224064827

## License

This project is submitted for academic assessment as part of ARI711S Artificial Intelligence at the Namibia University of Science and Technology (NUST).