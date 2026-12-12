"""Part B: Choosing, combining, or selecting tuned elastic distance classifiers."""

import csv
import time
import numpy as np
from aeon.distances import pairwise_distance
from sklearn.metrics import accuracy_score, balanced_accuracy_score

from coursework3_greedy import greedy_select
from coursework3_setup import DISTANCES, GRIDS, load_resample

dataset = "GunPoint"
resample = 0
output_csv = "part_b_results.csv"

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
rows = []

# Tune each distance by LOOCV over its parameter grid to form the candidate pool
tuned_params = []
tuned_loocv_scores = []
tuned_loocv_preds = []
tuning_times = []

for dist_name in DISTANCES:
    t_dist = time.perf_counter()
    grid = GRIDS[dist_name]
    grid_scores = []
    grid_preds = []
    for params in grid:
        d_train = pairwise_distance(X_train, X_train, method=dist_name, **params)
        np.fill_diagonal(d_train, np.inf)
        preds_loo = y_train[np.argmin(d_train, axis=1)]
        grid_scores.append(float(accuracy_score(y_train, preds_loo)))
        grid_preds.append(preds_loo)
    best_idx = int(np.argmax(grid_scores))  # first on ties
    tuned_params.append(grid[best_idx])
    tuned_loocv_scores.append(grid_scores[best_idx])
    tuned_loocv_preds.append(grid_preds[best_idx])
    tuning_times.append(time.perf_counter() - t_dist)

pool_train_time = sum(tuning_times)
tuned_loocv_scores = np.array(tuned_loocv_scores)
tuned_loocv_preds = np.vstack(tuned_loocv_preds)

# Compute test predictions once per tuned candidate in the pool
tuned_test_preds = []
candidate_pred_times = []
for dist_name, params in zip(DISTANCES, tuned_params):
    t_p = time.perf_counter()
    d_test = pairwise_distance(X_test, X_train, method=dist_name, **params)
    pred = y_train[np.argmin(d_test, axis=1)]
    candidate_pred_times.append(time.perf_counter() - t_p)
    tuned_test_preds.append(pred)

# Strategy 1: Best single distance (ties broken by DISTANCES order)
best_dist_idx = int(np.argmax(tuned_loocv_scores))
pred_b1 = tuned_test_preds[best_dist_idx]
rows.append({
    "dataset": dataset,
    "resample": resample,
    "strategy": "B_best",
    "accuracy": f"{accuracy_score(y_test, pred_b1):.4f}",
    "balanced_accuracy": f"{balanced_accuracy_score(y_test, pred_b1):.4f}",
    "train_time": f"{pool_train_time:.6f}",
    "predict_time": f"{candidate_pred_times[best_dist_idx]:.6f}",
    "n_classifiers": 1,
    "selected": DISTANCES[best_dist_idx],
})

# Strategy 2: Full pool, equal weights
t0 = time.perf_counter()
votes_b2 = np.zeros((len(y_test), len(classes)), dtype=float)
for pred in tuned_test_preds:
    for i, label in enumerate(pred):
        votes_b2[i, class_to_idx[label]] += 1.0
pred_b2 = classes[np.argmax(votes_b2, axis=1)]
vote_time_b2 = time.perf_counter() - t0

rows.append({
    "dataset": dataset,
    "resample": resample,
    "strategy": "B_full",
    "accuracy": f"{accuracy_score(y_test, pred_b2):.4f}",
    "balanced_accuracy": f"{balanced_accuracy_score(y_test, pred_b2):.4f}",
    "train_time": f"{pool_train_time:.6f}",
    "predict_time": f"{sum(candidate_pred_times) + vote_time_b2:.6f}",
    "n_classifiers": len(DISTANCES),
    "selected": "+".join(DISTANCES),
})

# Strategy 3: Full pool, weighted by LOOCV accuracy
t0 = time.perf_counter()
votes_b3 = np.zeros((len(y_test), len(classes)), dtype=float)
for pred, weight in zip(tuned_test_preds, tuned_loocv_scores):
    for i, label in enumerate(pred):
        votes_b3[i, class_to_idx[label]] += float(weight)
pred_b3 = classes[np.argmax(votes_b3, axis=1)]
vote_time_b3 = time.perf_counter() - t0

rows.append({
    "dataset": dataset,
    "resample": resample,
    "strategy": "B_weighted",
    "accuracy": f"{accuracy_score(y_test, pred_b3):.4f}",
    "balanced_accuracy": f"{balanced_accuracy_score(y_test, pred_b3):.4f}",
    "train_time": f"{pool_train_time:.6f}",
    "predict_time": f"{sum(candidate_pred_times) + vote_time_b3:.6f}",
    "n_classifiers": len(DISTANCES),
    "selected": "+".join(DISTANCES),
})

# Strategy 4: Greedy selection on LOOCV predictions (equal-weight vote)
t0 = time.perf_counter()
selected_indices, _ = greedy_select(tuned_loocv_preds, y_train, classes)
select_time_b4 = time.perf_counter() - t0

t0 = time.perf_counter()
votes_b4 = np.zeros((len(y_test), len(classes)), dtype=float)
for idx in selected_indices:
    for i, label in enumerate(tuned_test_preds[idx]):
        votes_b4[i, class_to_idx[label]] += 1.0
pred_b4 = classes[np.argmax(votes_b4, axis=1)]
vote_time_b4 = time.perf_counter() - t0

rows.append({
    "dataset": dataset,
    "resample": resample,
    "strategy": "B_greedy",
    "accuracy": f"{accuracy_score(y_test, pred_b4):.4f}",
    "balanced_accuracy": f"{balanced_accuracy_score(y_test, pred_b4):.4f}",
    "train_time": f"{pool_train_time + select_time_b4:.6f}",
    "predict_time": f"{sum(candidate_pred_times[i] for i in selected_indices) + vote_time_b4:.6f}",
    "n_classifiers": len(selected_indices),
    "selected": "+".join(DISTANCES[i] for i in selected_indices),
})

with open(output_csv, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
    writer.writeheader()
    writer.writerows(rows)

print(f"Saved Part B results to {output_csv}")