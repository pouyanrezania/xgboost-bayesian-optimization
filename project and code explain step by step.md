# Project and Code Explain Step by Step

This document describes the project workflow and explains the code in the repository. Line numbers refer to the linked source files. For multiline statements, the explanation should be read together with the surrounding lines.

## Project overview

I compared logistic regression, default XGBoost, random search and Optuna TPE using the same training folds and 20 tuning trials for each search.

## Main technical decision

I kept the test set outside tuning and learned that a simpler model can outperform a tuned tree on a small dataset.

## Project workflow

1. Load the 569-row Wisconsin breast cancer dataset as a small classification exercise.
2. Reserve a stratified 20% test set before selecting hyperparameters.
3. Create five stratified training folds with a fixed random seed.
4. Give random search and Optuna TPE 20 trials each over the same depth, tree count and learning-rate ranges.
5. Refit logistic regression, default XGBoost and both tuned models on the full training partition.
6. Compare held-out ROC-AUC and record that a more complex tuning procedure did not win this test.

## Key code decisions

- `train_test_split(`: The stratified split preserves the class proportions and keeps test rows outside tuning.
- `StratifiedKFold(`: The same five folds are reused for both tuning methods so the comparison is not driven by different validation splits.
- `cross_val_score(`: The objective averages training-fold ROC-AUC rather than optimizing against the held-out test set.
- `n_trials=20`: Both search strategies receive the same 20-trial budget.
- `n_startup_trials=5`: TPE starts with five exploratory trials before adapting to earlier results.
- `make_pipeline(StandardScaler()`: Logistic regression receives scaled features through a pipeline that fits scaling on training data.

## Main source file: `main.py`

The table follows the source file in order and keeps the original line numbers. Empty lines and closing punctuation are omitted; read multiline expressions together.

| Line | Code | What it does and why I used it |
|---:|---|---|
| 1 | `"""Compare two tuning methods with the same search budget."""` | States the purpose of this script or function for readers of the source. |
| 3 | `from pathlib import Path` | Makes Path available from pathlib for the operations in this script. |
| 4 | `import optuna` | Makes optuna available from the installed Python package for the operations in this script. |
| 5 | `import pandas as pd` | Makes pandas as pd available from the installed Python package for the operations in this script. |
| 6 | `from sklearn.datasets import load_breast_cancer` | Uses the built-in 569-row dataset so this experiment can run without an external download. |
| 7 | `from sklearn.linear_model import LogisticRegression` | Makes LogisticRegression available from sklearn.linear_model for the operations in this script. |
| 8 | `from sklearn.preprocessing import StandardScaler` | Makes StandardScaler available from sklearn.preprocessing for the operations in this script. |
| 9 | `from sklearn.pipeline import make_pipeline` | Makes make_pipeline available from sklearn.pipeline for the operations in this script. |
| 10 | `from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score` | Keeps class proportions balanced across the five validation folds. |
| 11 | `from sklearn.metrics import roc_auc_score` | Measures ranking on the untouched test partition, not on the folds used for tuning. |
| 12 | `from xgboost import XGBClassifier` | Makes XGBClassifier available from xgboost for the operations in this script. |
| 14 | `optuna.logging.set_verbosity(optuna.logging.WARNING)` | Executes or configures optuna.logging.set_verbosity(optuna.logging.WARNING) within the current processing step. |
| 15 | `x, y = load_breast_cancer(return_X_y=True)` | Uses the built-in 569-row dataset so this experiment can run without an external download. |
| 16 | `x_train, x_test, y_train, y_test = train_test_split(` | Executes or configures x_train, x_test, y_train, y_test = train_test_split( within the current processing step. |
| 17 | `    x, y, test_size=0.2, random_state=42, stratify=y` | Keeps the positive/negative class ratio similar across the training and test partitions. |
| 19 | `folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` | Keeps class proportions balanced across the five validation folds. |
| 22 | `def make_tree(**settings):` | Defines make_tree as a reusable unit, keeping its inputs and output separate from the rest of the pipeline. |
| 23 | `    return XGBClassifier(random_state=42, n_jobs=1, **settings)` | Returns XGBClassifier(random_state=42, n_jobs=1, **settings) to the caller rather than storing it in a global variable. |
| 26 | `def objective(trial):` | Defines objective as a reusable unit, keeping its inputs and output separate from the rest of the pipeline. |
| 27 | `    model = make_tree(` | Stores make_tree( in model; this value is used by the following analysis step. |
| 28 | `        max_depth=trial.suggest_int("max_depth", 2, 6),` | Chooses a discrete tree depth or estimator count from the shared tuning range. |
| 29 | `        n_estimators=trial.suggest_int("n_estimators", 40, 160),` | Chooses a discrete tree depth or estimator count from the shared tuning range. |
| 30 | `        learning_rate=trial.suggest_float("learning_rate", 0.02, 0.3, log=True),` | Chooses the learning rate on a logarithmic scale to explore both small and larger values. |
| 32 | `    return cross_val_score(model, x_train, y_train, cv=folds, scoring="roc_auc").mean()` | Averages ROC-AUC across training folds; test data is not used in this objective. |
| 35 | `# Both searches see the same folds and the same parameter ranges.` | Both searches see the same folds and the same parameter ranges. This documents the choice immediately below. |
| 36 | `models = {` | Stores { in models; this value is used by the following analysis step. |
| 37 | `    "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),` | Specifies "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)) as an input field, configuration value, or output label for the surrounding statement. |
| 38 | `    "default": make_tree(),` | Specifies "default": make_tree() as an input field, configuration value, or output label for the surrounding statement. |
| 40 | `for name, sampler in [` | Executes or configures for name, sampler in [ within the current processing step. |
| 41 | `    ("random", optuna.samplers.RandomSampler(seed=42)),` | Samples independent hyperparameter combinations as a comparison with adaptive TPE. |
| 42 | `    ("tpe", optuna.samplers.TPESampler(seed=42, n_startup_trials=5)),` | Uses previous trials to propose new parameter settings after the initial exploration. |
| 43 | `]:` | Executes or configures ]: within the current processing step. |
| 44 | `    study = optuna.create_study(direction="maximize", sampler=sampler)` | Stores optuna.create_study(direction="maximize", sampler=sampler) in study; this value is used by the following analysis step. |
| 45 | `    study.optimize(objective, n_trials=20)` | Executes or configures study.optimize(objective, n_trials=20) within the current processing step. |
| 46 | `    models[name] = make_tree(**study.best_params)` | Refits XGBoost using the best parameters found within the training-fold search. |
| 48 | `# Use the held-out rows only after the searches have finished.` | Use the held-out rows only after the searches have finished. This documents the choice immediately below. |
| 49 | `results = []` | Stores [] in results; this value is used by the following analysis step. |
| 50 | `for name, model in models.items():` | Repeats the following operation for each name, model taken from models.items(). |
| 51 | `    model.fit(x_train, y_train)` | Fits the model using the explicitly supplied training features and targets. |
| 52 | `    scores = model.predict_proba(x_test)[:, 1]` | Computes positive-class scores for ranking and probability evaluation. |
| 53 | `    results.append([name, roc_auc_score(y_test, scores)])` | Measures ranking on the untouched test partition, not on the folds used for tuning. |
| 54 | `report = pd.DataFrame(results, columns=["method", "test_roc_auc"])` | Constructs a table of intermediate features or reported results. |
| 55 | `print(len(y_test), report)` | Executes or configures print(len(y_test), report) within the current processing step. |
| 56 | `report.to_csv(` | Exports the resulting table as CSV so the calculation can be checked independently. |
| 57 | `    Path(__file__).with_name("benchmark.csv"), index=False, float_format="%.6f"` | Executes or configures Path(__file__).with_name("benchmark.csv"), index=False, float_format="%.6f" within the current processing step. |


## Notes on interpretation

The code explanations describe the implementation, not proof of model generalization or business impact. Results should be interpreted using the documented data sources, validation approach, and limitations in [README](README.md).
