# comp3222-cw3

Tune or combine? An experimental assessment of elastic distance classifiers for time series

How to run
``` bash
run python .\code\run_all.py
```
The run_all.py contains code to run part a and part b code on all datasets and writes results.csv.
coursework3_setup.py and coursework3_greedy.py is from the course repository

``` bash 
python code/part_a.py   # writes part_a_results.csv
python code/part_b.py   # writes part_b_results.csv
```

Why m = 3?
Three is the smallest ensemble in which two members can outvote the third.
DTW classifiers with similar windows are likely to make similar errors, so adding more may bring little diversity.
It keeps prediction cost low: three test matrices instead of one per window.
An odd number avoids tied votes on two-class problems.

The same value is used for every dataset.

