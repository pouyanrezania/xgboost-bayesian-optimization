# XGBoost Model Tuning | Random Search vs. Optuna TPE

**[Interview walkthrough + line-by-line explanation of the main Python script](INTERVIEW_CODE_WALKTHROUGH.md)**

If I let two search methods try 20 settings each, does either improve on default XGBoost? I used a small classification dataset from scikit-learn to make the comparison easy to repeat.

![The four scores were close on this small test](results.svg)

| Method | Test ROC-AUC |
|---|---:|
| Logistic regression | 0.9954 |
| Default XGBoost | 0.9927 |
| XGBoost with random search | 0.9927 |
| XGBoost with TPE | 0.9901 |

Logistic regression had the highest score on these 114 test rows. With such small gaps and only one split, I wouldn't claim a general winner. The result gives me a reason to try a simple model first.

## How I kept the comparison fair

1. I used the built-in Wisconsin breast cancer dataset for a classification exercise. I set aside 20% of its 569 rows before tuning. This example is for learning model selection only.
2. In [main.py](main.py), the objective function tests a choice of tree depth, tree count and learning rate on five training folds. Both searches use the same folds and parameter ranges.
3. Random search samples settings independently. TPE starts with five random trials and uses earlier results to choose where to try next. I gave both methods 20 trials.
4. I fitted the chosen settings on all training rows, then compared the predictions on the held-out rows. I report that test score rather than the best score from tuning.

## Reproduce

~~~bash
python3 -m pip install -r requirements.txt
python3 main.py
~~~

[Saved results](benchmark.csv). No data download is required. My run used Python 3.12, scikit-learn 1.8.0, XGBoost 3.5.0 (CPU) and Optuna 5.1.0. Different releases can change the selected settings.

[My earlier report](Report.pdf) covers a wider comparison. This script focuses on one dataset and does not reproduce every experiment in that report.

[More projects by Pouyan Rezania](https://github.com/pouyanrezania)
