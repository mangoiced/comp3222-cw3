# comp3222-cw3

Tune or combine? Elastic distance classifiers for time series
How to run
``` bash
Put coursework3_setup.py and coursework3_greedy.py from the course repository in code/, then run from the top-level folder:
```
bash
pip install aeon==[VERSION] numpy==[VERSION] scikit-learn==[VERSION]
python code/run_all.py

This runs Part A and Part B on every dataset and resample, and writes results.csv. An existing results.csv is overwritten.

To check a single case (GunPoint, resample 0):

bash
python code/part_a.py   # writes part_a_results.csv
python code/part_b.py   # writes part_b_results.csv
Environment and run time
Python [VERSION], aeon [VERSION], numpy [VERSION], scikit-learn [VERSION]
Hardware: [CPU, CORES, RAM, OS]
Approximate run time: [TOTAL TIME]
Experimental procedure
Datasets, resamples, distances and parameter grids are imported from coursework3_setup.py.
All classifiers are 1-NN. For each parameter setting, a train-train and a test-train distance matrix are computed.
Tuning, weighting and selection use leave-one-out cross-validation (LOOCV) on the training data only. The diagonal of the training matrix is excluded.
Test data is used only to measure performance.
Accuracy and balanced accuracy are recorded. Balanced accuracy gives each class equal weight, so it shows whether performance depends on the larger classes.
Part A: DTW warping windows
Strategy	Method
A_full	Full-window DTW
A_tuned	Window with the highest LOOCV accuracy
A_grid	Equal vote over all windows
A_top_m	Equal vote over the 3 best windows by LOOCV accuracy
A_bagged	Equal vote over k full-window classifiers on bootstrap samples, where k is the number of windows
Part B: elastic distances

Each distance is first tuned by LOOCV over its grid.

Strategy	Method
B_best	Distance with the highest LOOCV accuracy
B_full	Equal vote over all tuned distances
B_weighted	Vote weighted by LOOCV accuracy
B_greedy	Forward selection without repeats on LOOCV predictions, then equal vote
Why m = 3
Three is the smallest ensemble in which two members can outvote the third.
DTW classifiers with similar windows are likely to make similar errors, so adding more may bring little diversity.
It keeps prediction cost low: three test matrices instead of one per window.
An odd number avoids tied votes on two-class problems.

The same value is used for every dataset.

Ties
Equal LOOCV accuracy: the first setting in the grid, or the first distance in the list.
Equally close neighbours: the lower training index.
Equal votes: the first class in np.unique.
Reproducibility and timing
Bootstrap sampling is seeded with the resample number.
[The series were / were not] z-normalised.
Times are wall-clock seconds using all cores (n_jobs=-1). Each matrix is timed once, and its cost is charged to every strategy that needs it.
Failed runs and changes

[List failed runs, excluded results or changes to the plan, or write "None".]

Use of generative AI
Claude (Anthropic): drafted this README and gave guidance on report structure.
[Any other tools and what they were used for.]
