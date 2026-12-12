"""Run Part A and Part B experiments across all datasets and resamples."""

import csv
import time
import numpy as np
from aeon.distances import pairwise_distance
from sklearn.metrics import accuracy_score, balanced_accuracy_score

from coursework3_greedy import greedy_select
from coursework3_setup import DATASETS, DISTANCES, DTW_WINDOWS, GRIDS, N_RESAMPLES, load_resample

TOP_M = 3
N_JOBS = -1
OUTPUT_CSV = "results.csv"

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


def majority_vote(pred_list, classes, weights=None):
    """Equal or weighted vote across predictions; ties go to first class in classes."""
    class_to_idx = {c: i for i, c in enumerate(classes.tolist())}
    n_cases = len(pred_list[0])
    votes = np.zeros((n_cases, len(classes)), dtype=float)
    if weights is None:
        weights = [1.0] * len(pred_list)
    for preds, w in zip(pred_list, weights):
        for i, label in enumerate(preds):
            votes[i, class_to_idx[label]] += float(w)
    return classes[np.argmax(votes, axis=1)]


def make_row(dataset, resample, strategy, y_true, y_pred, train_time, predict_time, n_classifiers, selected):
    """Build a dictionary matching the required results.csv columns."""
    return {
        "dataset": dataset,
        "resample": resample,
        "strategy": strategy,
        "accuracy": f"{accuracy_score(y_true, y_pred):.4f}",
        "balanced_accuracy": f"{balanced_accuracy_score(y_true, y_pred):.4f}",
        "train_time": f"{train_time:.6f}",
        "predict_time": f"{predict_time:.6f}",
        "n_classifiers": int(n_classifiers),
        "selected": selected,
    }


def run_dataset_resample(dataset, resample, top_m=TOP_M, n_jobs=N_JOBS):
    """Compute distance matrices once per candidate and evaluate Part A and Part B."""
    X_train, y_train, X_test, y_test = load_resample(dataset, resample)
    classes = np.unique(y_train)
    n_train = len(y_train)
    rows = []

    # Precompute train/test matrices, LOOCV predictions, and test predictions for every grid setting
    loocv_scores_by_dist = {}
    loocv_preds_by_dist = {}
    test_preds_by_dist = {}
    train_times_by_dist = {}
    pred_times_by_dist = {}
    dtw_full_test_matrix = None

    for dist_name in DISTANCES:
        grid = GRIDS[dist_name]
        d_scores = []
        d_loocv_preds = []
        d_test_preds = []
        d_train_times = []
        d_pred_times = []

        for params in grid:
            t0 = time.perf_counter()
            d_train = pairwise_distance(X_train, X_train, method=dist_name, n_jobs=n_jobs, **params)
            np.fill_diagonal(d_train, np.inf)
            preds_loo = y_train[np.argmin(d_train, axis=1)]
            score_loo = float(accuracy_score(y_train, preds_loo))
            t_tr = time.perf_counter() - t0

            t0 = time.perf_counter()
            d_test = pairwise_distance(X_test, X_train, method=dist_name, n_jobs=n_jobs, **params)
            preds_te = y_train[np.argmin(d_test, axis=1)]
            t_pr = time.perf_counter() - t0

            if dist_name == "dtw" and params.get("window") == DTW_WINDOWS[-1]:
                dtw_full_test_matrix = d_test

            d_scores.append(score_loo)
            d_loocv_preds.append(preds_loo)
            d_test_preds.append(preds_te)
            d_train_times.append(t_tr)
            d_pred_times.append(t_pr)

        loocv_scores_by_dist[dist_name] = np.array(d_scores)
        loocv_preds_by_dist[dist_name] = d_loocv_preds
        test_preds_by_dist[dist_name] = d_test_preds
        train_times_by_dist[dist_name] = d_train_times
        pred_times_by_dist[dist_name] = d_pred_times

    # --- PART A ---
    windows = DTW_WINDOWS
    full_idx = len(windows) - 1
    full_window = windows[full_idx]
    dtw_scores = loocv_scores_by_dist["dtw"]
    dtw_test_preds = test_preds_by_dist["dtw"]
    dtw_train_times = train_times_by_dist["dtw"]
    dtw_pred_times = pred_times_by_dist["dtw"]

    # A_full
    rows.append(
        make_row(
            dataset, resample, "A_full", y_test, dtw_test_preds[full_idx],
            0.0, dtw_pred_times[full_idx], 1, f"{full_window:g}"
        )
    )

    # A_tuned
    best_w_idx = int(np.argmax(dtw_scores))
    rows.append(
        make_row(
            dataset, resample, "A_tuned", y_test, dtw_test_preds[best_w_idx],
            sum(dtw_train_times), dtw_pred_times[best_w_idx], 1, f"{windows[best_w_idx]:g}"
        )
    )

    # A_grid
    t0 = time.perf_counter()
    pred_grid = majority_vote(dtw_test_preds, classes)
    vote_t = time.perf_counter() - t0
    rows.append(
        make_row(
            dataset, resample, "A_grid", y_test, pred_grid,
            sum(dtw_train_times), sum(dtw_pred_times) + vote_t,
            len(windows), "+".join(f"{w:g}" for w in windows)
        )
    )

    # A_top_m
    ranked_w_idx = sorted(range(len(windows)), key=lambda i: (-dtw_scores[i], i))[:top_m]
    t0 = time.perf_counter()
    pred_top_m = majority_vote([dtw_test_preds[i] for i in ranked_w_idx], classes)
    vote_t = time.perf_counter() - t0
    rows.append(
        make_row(
            dataset, resample, "A_top_m", y_test, pred_top_m,
            sum(dtw_train_times), sum(dtw_pred_times[i] for i in ranked_w_idx) + vote_t,
            top_m, "+".join(f"{windows[i]:g}" for i in ranked_w_idx)
        )
    )

    # A_bagged (uses cached full-window test-train distance matrix)
    k_bags = len(windows)
    rng = np.random.default_rng(resample)
    t0 = time.perf_counter()
    boot_indices = [rng.integers(0, n_train, size=n_train) for _ in range(k_bags)]
    bag_train_t = time.perf_counter() - t0

    t0 = time.perf_counter()
    bag_preds = [
        y_train[idx][np.argmin(dtw_full_test_matrix[:, idx], axis=1)]
        for idx in boot_indices
    ]
    pred_bagged = majority_vote(bag_preds, classes)
    bag_pred_t = dtw_pred_times[full_idx] + (time.perf_counter() - t0)
    rows.append(
        make_row(
            dataset, resample, "A_bagged", y_test, pred_bagged,
            bag_train_t, bag_pred_t,
            k_bags, "+".join(f"{full_window:g}" for _ in range(k_bags))
        )
    )

    # --- PART B ---
    pool_loocv_scores = []
    pool_loocv_preds = []
    pool_test_preds = []
    pool_train_times = []
    pool_pred_times = []

    for dist_name in DISTANCES:
        b_idx = int(np.argmax(loocv_scores_by_dist[dist_name]))
        pool_loocv_scores.append(loocv_scores_by_dist[dist_name][b_idx])
        pool_loocv_preds.append(loocv_preds_by_dist[dist_name][b_idx])
        pool_test_preds.append(test_preds_by_dist[dist_name][b_idx])
        pool_train_times.append(sum(train_times_by_dist[dist_name]))
        pool_pred_times.append(pred_times_by_dist[dist_name][b_idx])

    total_pool_train_t = sum(pool_train_times)

    # B_best
    best_d_idx = int(np.argmax(pool_loocv_scores))
    rows.append(
        make_row(
            dataset, resample, "B_best", y_test, pool_test_preds[best_d_idx],
            total_pool_train_t, pool_pred_times[best_d_idx],
            1, DISTANCES[best_d_idx]
        )
    )

    # B_full
    t0 = time.perf_counter()
    pred_b_full = majority_vote(pool_test_preds, classes)
    vote_t = time.perf_counter() - t0
    rows.append(
        make_row(
            dataset, resample, "B_full", y_test, pred_b_full,
            total_pool_train_t, sum(pool_pred_times) + vote_t,
            len(DISTANCES), "+".join(DISTANCES)
        )
    )

    # B_weighted
    t0 = time.perf_counter()
    pred_b_weighted = majority_vote(pool_test_preds, classes, weights=pool_loocv_scores)
    vote_t = time.perf_counter() - t0
    rows.append(
        make_row(
            dataset, resample, "B_weighted", y_test, pred_b_weighted,
            total_pool_train_t, sum(pool_pred_times) + vote_t,
            len(DISTANCES), "+".join(DISTANCES)
        )
    )

    # B_greedy
    t0 = time.perf_counter()
    selected_idx, _ = greedy_select(np.vstack(pool_loocv_preds), y_train, classes)
    greedy_t = time.perf_counter() - t0

    t0 = time.perf_counter()
    pred_b_greedy = majority_vote([pool_test_preds[i] for i in selected_idx], classes)
    vote_t = time.perf_counter() - t0
    rows.append(
        make_row(
            dataset, resample, "B_greedy", y_test, pred_b_greedy,
            total_pool_train_t + greedy_t,
            sum(pool_pred_times[i] for i in selected_idx) + vote_t,
            len(selected_idx), "+".join(DISTANCES[i] for i in selected_idx)
        )
    )

    return rows


def main():
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for dataset in DATASETS:
            for resample in range(N_RESAMPLES):
                print(f"Running {dataset} (resample {resample})...")
                rows = run_dataset_resample(dataset, resample)
                writer.writerows(rows)
                f.flush()
    print(f"Saved results to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()