"""Part A: Tuning or ensembling 1-NN DTW across warping windows."""

import csv
import time
import numpy as np
from aeon.distances import pairwise_distance
from sklearn.metrics import accuracy_score, balanced_accuracy_score

from coursework3_setup import DTW_WINDOWS, GRIDS, load_resample

TOP_M = 3  
dataset = "GunPoint"
resample = 0
output_csv = "part_a_results.csv"

CSV_COLUMNS = [
    "dataset",
    "resample",
    "strategy",
    "accuracy",
    "balanced_accuracy",
    "train_time",
    "predict_time",
    "n_classifiers",
    "selected",
]

X_train, y_train, X_test, y_test = load_resample(dataset, resample)
classes = np.unique(y_train)
class_to_idx = {c: i for i, c in enumerate(classes.tolist())}
windows = DTW_WINDOWS
full_window = windows[-1]
rows = []

# Strategy 1: Full Window DTW
t0 = time.perf_counter()
train_time_1 = time.perf_counter() - t0

t0 = time.perf_counter()
full_distances = pairwise_distance(X_test, X_train, method="dtw", window=full_window)
pred_1 = y_train[np.argmin(full_distances, axis=1)]
predict_time_1 = time.perf_counter() - t0

rows.append({
    "dataset": dataset,
    "resample": resample,
    "strategy": "A_full",
    "accuracy": f"{accuracy_score(y_test, pred_1):.4f}",
    "balanced_accuracy": f"{balanced_accuracy_score(y_test, pred_1):.4f}",
    "train_time": f"{train_time_1:.6f}",
    "predict_time": f"{predict_time_1:.6f}",
    "n_classifiers": 1,
    "selected": f"{full_window:g}",
})

# Strategy 2: Tuned DTW
t0 = time.perf_counter()
loocv_scores = []
for params in GRIDS["dtw"]:
    d_train = pairwise_distance(X_train, X_train, method="dtw", **params)
    np.fill_diagonal(d_train, np.inf)
    preds_loo = y_train[np.argmin(d_train, axis=1)]
    loocv_scores.append(float(accuracy_score(y_train, preds_loo)))
loocv_scores = np.array(loocv_scores)
best_index = int(np.argmax(loocv_scores))
best_window = windows[best_index]
train_time_2 = time.perf_counter() - t0

t0 = time.perf_counter()
d_test_best = pairwise_distance(X_test, X_train, method="dtw", window=best_window)
pred_2 = y_train[np.argmin(d_test_best, axis=1)]
predict_time_2 = time.perf_counter() - t0

rows.append({
    "dataset": dataset,
    "resample": resample,
    "strategy": "A_tuned",
    "accuracy": f"{accuracy_score(y_test, pred_2):.4f}",
    "balanced_accuracy": f"{balanced_accuracy_score(y_test, pred_2):.4f}",
    "train_time": f"{train_time_2:.6f}",
    "predict_time": f"{predict_time_2:.6f}",
    "n_classifiers": 1,
    "selected": f"{best_window:g}",
})

# Strategy 3: Grid Ensemble (all windows in G, equal-weight vote)
t0 = time.perf_counter()
for params in GRIDS["dtw"]:
    d_train = pairwise_distance(X_train, X_train, method="dtw", **params)
    np.fill_diagonal(d_train, np.inf)
    _ = y_train[np.argmin(d_train, axis=1)]
train_time_3 = time.perf_counter() - t0

t0 = time.perf_counter()
grid_preds = []
for w in windows:
    d_test = pairwise_distance(X_test, X_train, method="dtw", window=w)
    grid_preds.append(y_train[np.argmin(d_test, axis=1)])
votes_3 = np.zeros((len(y_test), len(classes)), dtype=int)
for preds in grid_preds:
    for i, label in enumerate(preds):
        votes_3[i, class_to_idx[label]] += 1
pred_3 = classes[np.argmax(votes_3, axis=1)]
predict_time_3 = time.perf_counter() - t0

rows.append({
    "dataset": dataset,
    "resample": resample,
    "strategy": "A_grid",
    "accuracy": f"{accuracy_score(y_test, pred_3):.4f}",
    "balanced_accuracy": f"{balanced_accuracy_score(y_test, pred_3):.4f}",
    "train_time": f"{train_time_3:.6f}",
    "predict_time": f"{predict_time_3:.6f}",
    "n_classifiers": len(windows),
    "selected": "+".join(f"{w:g}" for w in windows),
})

# Strategy 4: Top-m Ensemble (top m windows by LOOCV, ties broken by grid order)
t0 = time.perf_counter()
loocv_scores_4 = []
for params in GRIDS["dtw"]:
    d_train = pairwise_distance(X_train, X_train, method="dtw", **params)
    np.fill_diagonal(d_train, np.inf)
    preds_loo = y_train[np.argmin(d_train, axis=1)]
    loocv_scores_4.append(float(accuracy_score(y_train, preds_loo)))
ranked_indices = sorted(range(len(windows)), key=lambda i: (-loocv_scores_4[i], i))
top_indices = ranked_indices[:TOP_M]
top_windows = [windows[i] for i in top_indices]
train_time_4 = time.perf_counter() - t0

t0 = time.perf_counter()
top_preds = []
for w in top_windows:
    d_test = pairwise_distance(X_test, X_train, method="dtw", window=w)
    top_preds.append(y_train[np.argmin(d_test, axis=1)])
votes_4 = np.zeros((len(y_test), len(classes)), dtype=int)
for preds in top_preds:
    for i, label in enumerate(preds):
        votes_4[i, class_to_idx[label]] += 1
pred_4 = classes[np.argmax(votes_4, axis=1)]
predict_time_4 = time.perf_counter() - t0

rows.append({
    "dataset": dataset,
    "resample": resample,
    "strategy": "A_top_m",
    "accuracy": f"{accuracy_score(y_test, pred_4):.4f}",
    "balanced_accuracy": f"{balanced_accuracy_score(y_test, pred_4):.4f}",
    "train_time": f"{train_time_4:.6f}",
    "predict_time": f"{predict_time_4:.6f}",
    "n_classifiers": TOP_M,
    "selected": "+".join(f"{w:g}" for w in top_windows),
})

# Strategy 5: Bagged DTW (k full-window 1-NN classifiers on bootstrap resamples)
k_bags = len(windows)
rng = np.random.default_rng(resample)
n_train = len(y_train)

t0 = time.perf_counter()
boot_samples = []
for _ in range(k_bags):
    idx = rng.integers(0, n_train, size=n_train)
    boot_samples.append((X_train[idx], y_train[idx]))
train_time_5 = time.perf_counter() - t0

t0 = time.perf_counter()
bag_preds = []
for X_b, y_b in boot_samples:
    d_test_b = pairwise_distance(X_test, X_b, method="dtw", window=full_window)
    bag_preds.append(y_b[np.argmin(d_test_b, axis=1)])
votes_5 = np.zeros((len(y_test), len(classes)), dtype=int)
for preds in bag_preds:
    for i, label in enumerate(preds):
        votes_5[i, class_to_idx[label]] += 1
pred_5 = classes[np.argmax(votes_5, axis=1)]
predict_time_5 = time.perf_counter() - t0

rows.append({
    "dataset": dataset,
    "resample": resample,
    "strategy": "A_bagged",
    "accuracy": f"{accuracy_score(y_test, pred_5):.4f}",
    "balanced_accuracy": f"{balanced_accuracy_score(y_test, pred_5):.4f}",
    "train_time": f"{train_time_5:.6f}",
    "predict_time": f"{predict_time_5:.6f}",
    "n_classifiers": k_bags,
    "selected": "+".join(f"{full_window:g}" for _ in range(k_bags)),
})

with open(output_csv, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
    writer.writeheader()
    writer.writerows(rows)

print(f"Saved Part A results to {output_csv}")