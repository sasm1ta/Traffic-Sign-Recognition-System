# Testing a Traffic Sign Recognition Model under Blurry / Poor-Light Images

**Mini Project — Robustness Evaluation of Classical Machine Learning Classifiers**

Student: N. Venkatesan (Reg. No. 2104251040604) | Section: CSE-A | Dept. AI & Data Science, Chennai Institute of Technology

## What this project does

Trains **five classical ML algorithms** — Logistic Regression, SVM (RBF), Random Forest,
KNN, and Decision Tree — to classify traffic signs from handcrafted **HOG + colour-histogram**
features, then stress-tests every model on the same test images degraded with:

- **Gaussian blur** at 3 severities (mild / moderate / severe)
- **Low-light** (brightness reduction + sensor noise) at 3 severities (mild / moderate / severe)

The output is a full accuracy comparison — tables, line graphs, a combined heatmap, and a
robustness ranking — showing exactly which algorithm holds up best as image quality drops.

### Dataset note
The dataset is procedurally generated (12 sign classes: Stop, Speed Limits, Yield, No Entry,
Pedestrian Crossing, etc.) rather than downloaded, because it gives exact, repeatable control
over the degradation applied to each test image — the right property for a controlled
robustness study. See `src/dataset_generator.py` to swap in real photographed signs later;
every other module is unaffected.

## Folder structure

```
TSR_ML_MiniProject/
├── README.md                 <- this file
├── requirements.txt          <- pip dependencies
├── main.py                   <- one-command pipeline: run everything, save all outputs
├── src/
│   ├── dataset_generator.py  <- synthetic traffic-sign image generator (12 classes)
│   ├── degradation.py        <- blur & low-light degradation functions
│   ├── feature_extraction.py <- HOG + colour-histogram feature extraction
│   ├── train_models.py       <- defines & trains the 5 ML algorithms
│   └── evaluate.py           <- robustness evaluation across degradation levels
├── notebooks/
│   └── TSR_ML_Algorithms_Robustness.ipynb   <- live, presentable, cell-by-cell walkthrough
└── outputs/                  <- populated after running (plots/, tables/, models/)
```

## How to run

### Option A — Live demo notebook (recommended for your review)
```bash
pip install -r requirements.txt
jupyter notebook notebooks/TSR_ML_Algorithms_Robustness.ipynb
```
Run all cells top to bottom (Kernel → Restart & Run All). Takes about 30 seconds and shows
the dataset, feature visualisation, live training, and every comparison chart/table inline.

### Option B — One-command script (reproducible outputs, no notebook)
```bash
pip install -r requirements.txt
python main.py
```
This regenerates the dataset, trains all 5 models, evaluates every degradation condition, and
writes everything to `outputs/`:
- `outputs/plots/` — 9 PNG charts (class gallery, degradation preview, baseline accuracy,
  confusion matrix, accuracy-vs-blur, accuracy-vs-low-light, heatmap, robustness ranking,
  sample predictions)
- `outputs/tables/` — 7 CSV tables (class distribution, baseline comparison, classification
  report, blur/low-light robustness, combined comparison, robustness ranking)
- `outputs/models/` — the best-performing trained model + the feature scaler (`.joblib`)
- `outputs/summary.txt` — the auto-generated findings summary

## Headline result (seeded, reproducible)

| Metric | Result |
|---|---|
| Best clean-data model | Random Forest (100.00%) |
| Most robust overall | Random Forest (avg. accuracy drop 20.4 pts across all degraded conditions) |
| Least robust overall | SVM (RBF Kernel) (avg. drop 46.0 pts) |
| Harder degradation type | Low-light (avg. drop 60.7 pts) vs. Blur (avg. drop 12.2 pts) |

Random Forest and Decision Tree (tree-based, threshold-split models) tolerate blur comparatively
well because HOG orientation histograms shift only mildly under moderate blur. Distance/kernel-based
models (KNN, SVM) are hurt more by the low-light transform because it directly perturbs pixel values —
and therefore the colour-histogram features — that those models depend on.

## Requirements
Python 3.9+ and the packages in `requirements.txt`. No GPU needed — the whole pipeline (dataset
generation + feature extraction + training all 5 models + evaluating 7 conditions) runs on CPU
in well under a minute.
