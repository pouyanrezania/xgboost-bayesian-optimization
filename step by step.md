# Model Selection | Is XGBoost Tuning Worth the Time?

## How I would explain it in an interview

I gave myself a limit of 20 tries per search method. I wanted to see whether spending that time on tuning would change which model I picked.

First I separated 114 cases and left them out of the search. I used the same five folds on the remaining 455 cases. In [main.py](main.py), each trial changes the number of trees, their depth and the learning rate. Random search picks settings independently. Optuna's TPE uses earlier scores after its first five trials.

Before looking at the test results, I also fitted a default tree model and a logistic regression. I put scaling inside the logistic regression pipeline so the held-out data couldn't influence it.

The simplest model scored 0.9954 on ROC AUC, just ahead of default XGBoost at 0.9927. Random search tied the default. I wouldn't spend more time tuning based on that one split. My next check would be to repeat the whole comparison on several splits and report how often the ranking changed. This is a model selection exercise on a small public dataset.

## A closer look at the code

- `train_test_split(`: The stratified split preserves the class proportions and keeps test rows outside tuning.
- `StratifiedKFold(`: The same five folds are reused for both tuning methods so the comparison is not driven by different validation splits.
- `cross_val_score(`: The objective averages training-fold ROC-AUC rather than optimizing against the held-out test set.
- `n_trials=20`: Both search strategies receive the same 20-trial budget.
- `n_startup_trials=5`: TPE starts with five exploratory trials before adapting to earlier results.
- `make_pipeline(StandardScaler()`: Logistic regression receives scaled features through a pipeline that fits scaling on training data.

[Full line-by-line reference for the earlier version](https://github.com/pouyanrezania/xgboost-bayesian-optimization/blob/3695f2ea42f58eac22739c14fd2482e20fb8cca4/step%20by%20step.md) · [Back to the project](README.md)
