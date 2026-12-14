# comp3222-cw3

Tune or combine? An experimental assessment of elastic distance classifiers for time series

## Contents
The zip file contains:
- paper.pdf : the report
- results.csv : the results computed on all 20 datasets and 10 resamples
- code/run_all.py : produces results.csv for all datasets with all resamples for both part A and part B
- code/part_a.py : performs on case study GunPoint dataset resample 0 and writes to part_a_results.csv
- code/part_b.py : performs on case study GunPoint dataset resample 0 and writes to part_b_results.csv
- code/case_study.py : performs output graphs for GunPoint case study specific to question.
- code/coursework3_greedy.py : Greedy selection implementation (from the course repository)
- code/coursework3_setup.py : DATASETS, DISTANCES, DTW_WINDOWS, GRIDS, N_RESAMPLES, load_resample(from the course repository)
- README.md
- coursework_analysis.ipynb : Jupyter notebook showing figures and tables used in my analysis for paper.pdf

## How to run
``` bash
run python .\code\run_all.py
```
The run_all.py contains code to run part a and part b code on all datasets and writes results.csv.
coursework3_setup.py and coursework3_greedy.py is from the course repository

``` bash 
python code/part_a.py   # writes part_a_results.csv
python code/part_b.py   # writes part_b_results.csv
python code/case_study.py # write files that contain figures and tables for analysis
```

## Software Environment 

Need to pip install matplotlib for case_study.py the rest of the libraries are libraries from the coursework repo:
- Numpy: Array operations, distance matrix handling
- aeon: For aeon.distances.pairwise_distance`, `aeon.datasets`, `aeon.benchmarking.resampling'
- scikit-learn: For the accuracy and balanced accuracy metrics
- csv: Files for results
- time: For measuring runtime

coursework3_setup provides the distance parameter grids, DTW warping windows, available distance measures and datasets.

coursework3_greedy provides the greedy ensemble selection that is used for part_b

## Methods
`coursework3_setup.load_resample(name, resample)` supplies every split:

* resample 0 is the default train/test split from the UCR archive;
* resample `i > 0` combines the default train and test data and re-splits it with
  `stratified_resample_data(..., random_state=i)`, preserving the split sizes and
  class distributions.

I did not implement z-normalisation.

results.csv is written incrementally with a flush() after each resample, so an interrupted run still leaves a
partial result and a re-run simply overwrites the file.

N_JOBS = -1 is used to use all cores.


m = 3 for the top-*m* DTW ensemble (TOP_M in run_all.py). The DTW grid has k = 10 windows, so m = 3 is : large enough to give the ensemble some diversity, small enough that weak windows (which score poorly in LOOCV) cannot dominate the vote and keeps prediction cost low (three test matrices instead of one per window).

The same value is used for every dataset and was picked before running any tests.

Tuning, weighting and selection use LOOCV on the training data only. The test data are used once per strategy, to measure accuracy. Nothing in the code reads y_test before predictions are made.

requirements and rules from the instructions are adhered to.

## Output of results.csv
strategy ∈ {A_full, A_tuned, A_grid, A_top_m, A_bagged, B_best, B_full, B_weighted, B_greedy}.

accuracy and balanced_accuracy are given to 4 decimal places.

train_time and predict_time are in seconds.

n_classifiers is the number of classifiers used for prediction.

selected lists the chosen windows / parameters / distances separated by +.

DTW windows are shown as proportions of series length (0, 0.01, …, 1).


## Generative AI
I used copilot to read to coursework instructions to understand what is expected for each part, I also used claude to help me code writing my results into a csv file and asked to explain how to code for each strategy. I used chatgpt to aid me in coding my figures and tables in the jupyter notebook and the figures produced by case_study.py. The AIs helped/aided me by debugging the code I wrote.

