# Interview walkthrough and line-by-line code guide

This guide explains the **current code in [main.py](main.py)**. It is written in first person so I can practice explaining my decisions in a job interview. The code comments and line references describe the repository version reviewed for this guide; they are not a claim that every experiment was done in this exact order.

## How I would explain the project in an interview

**Question: What problem were you trying to solve?**

I compared logistic regression, default XGBoost, random search and Optuna TPE using the same training folds and 20 tuning trials for each search.

**Question: What was the most important design decision?**

I kept the test set outside tuning and learned that a simpler model can outperform a tuned tree on a small dataset.

**Question: How did you work through it, step by step?**

1. I identified the business question and checked which dataset fields could answer it.
2. I read and prepared the records, paying attention to missing values, dates, joins and possible leakage.
3. I created features or SQL summaries using the code linked below.
4. I chose a simple comparison or baseline before interpreting the more complex method.
5. I evaluated results with the metric that matches the business question.
6. I checked limitations and saved results so another person could review them.

**Question: What would you improve next?**

I would test the approach on newer and more varied data, add checks for unusual inputs, and compare the practical cost of mistakes before recommending operational use.

## Code walkthrough: `main.py`

The table follows the actual file **line by line**, including imports, comments and lines that continue a longer expression. For multiline Python statements, read adjacent rows together. Explanations describe what the code does and why that operation belongs in the analysis.

| Line | Code | What it does and why I used it |
|---:|---|---|
| 1 | `"""Compare two tuning methods with the same search budget."""` | Module or function description, included to explain the purpose of this code. |
| 2 | ` ` | Blank line separating logical steps for readability. |
| 3 | `from pathlib import Path` | Imports Path from pathlib so this script can use those functions or models. |
| 4 | `import optuna` | Imports optuna for the data-processing or program operations used below. |
| 5 | `import pandas as pd` | Imports pandas as pd for the data-processing or program operations used below. |
| 6 | `from sklearn.datasets import load_breast_cancer` | Imports load_breast_cancer from sklearn.datasets so this script can use those functions or models. |
| 7 | `from sklearn.linear_model import LogisticRegression` | Imports LogisticRegression from sklearn.linear_model so this script can use those functions or models. |
| 8 | `from sklearn.preprocessing import StandardScaler` | Imports StandardScaler from sklearn.preprocessing so this script can use those functions or models. |
| 9 | `from sklearn.pipeline import make_pipeline` | Imports make_pipeline from sklearn.pipeline so this script can use those functions or models. |
| 10 | `from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score` | Imports train_test_split, StratifiedKFold, cross_val_score from sklearn.model_selection so this script can use those functions or models. |
| 11 | `from sklearn.metrics import roc_auc_score` | Imports roc_auc_score from sklearn.metrics so this script can use those functions or models. |
| 12 | `from xgboost import XGBClassifier` | Imports XGBClassifier from xgboost so this script can use those functions or models. |
| 13 | ` ` | Blank line separating logical steps for readability. |
| 14 | `optuna.logging.set_verbosity(optuna.logging.WARNING)` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 15 | `x, y = load_breast_cancer(return_X_y=True)` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 16 | `x_train, x_test, y_train, y_test = train_test_split(` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 17 | `    x, y, test_size=0.2, random_state=42, stratify=y` | This line contributes x, y, test_size=0.2, random_state=42, stratify=y to the surrounding operation; I would explain it together with the preceding and following lines. |
| 18 | `)` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 19 | `folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` | Assigns the expression StratifiedKFold(n_splits=5, shuffle=True, random_state=42) to folds; this prepares a value used by the next analysis step. |
| 20 | ` ` | Blank line separating logical steps for readability. |
| 21 | ` ` | Blank line separating logical steps for readability. |
| 22 | `def make_tree(**settings):` | Starts the make_tree helper function; its following indented lines implement this step. |
| 23 | `    return XGBClassifier(random_state=42, n_jobs=1, **settings)` | Returns XGBClassifier(random_state=42, n_jobs=1, **settings) to the caller as the result of this helper. |
| 24 | ` ` | Blank line separating logical steps for readability. |
| 25 | ` ` | Blank line separating logical steps for readability. |
| 26 | `def objective(trial):` | Starts the objective helper function; its following indented lines implement this step. |
| 27 | `    model = make_tree(` | Assigns the expression make_tree( to model; this prepares a value used by the next analysis step. |
| 28 | `        max_depth=trial.suggest_int("max_depth", 2, 6),` | Assigns the expression trial.suggest_int("max_depth", 2, 6), to max_depth; this prepares a value used by the next analysis step. |
| 29 | `        n_estimators=trial.suggest_int("n_estimators", 40, 160),` | Assigns the expression trial.suggest_int("n_estimators", 40, 160), to n_estimators; this prepares a value used by the next analysis step. |
| 30 | `        learning_rate=trial.suggest_float("learning_rate", 0.02, 0.3, log=True),` | Assigns the expression trial.suggest_float("learning_rate", 0.02, 0.3, log=True), to learning_rate; this prepares a value used by the next analysis step. |
| 31 | `    )` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 32 | `    return cross_val_score(model, x_train, y_train, cv=folds, scoring="roc_auc").mean()` | Returns cross_val_score(model, x_train, y_train, cv=folds, scoring="roc_auc").mean() to the caller as the result of this helper. |
| 33 | ` ` | Blank line separating logical steps for readability. |
| 34 | ` ` | Blank line separating logical steps for readability. |
| 35 | `# Both searches see the same folds and the same parameter ranges.` | Documents the reason for the next operation:  |
| 36 | `models = {` | Assigns the expression { to models; this prepares a value used by the next analysis step. |
| 37 | `    "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 38 | `    "default": make_tree(),` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 39 | `}` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 40 | `for name, sampler in [` | Begins a multiline expression; the following lines supply its arguments or values. |
| 41 | `    ("random", optuna.samplers.RandomSampler(seed=42)),` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 42 | `    ("tpe", optuna.samplers.TPESampler(seed=42, n_startup_trials=5)),` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 43 | `]:` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 44 | `    study = optuna.create_study(direction="maximize", sampler=sampler)` | Assigns the expression optuna.create_study(direction="maximize", sampler=sampler) to study; this prepares a value used by the next analysis step. |
| 45 | `    study.optimize(objective, n_trials=20)` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 46 | `    models[name] = make_tree(**study.best_params)` | Creates or updates column name in models using make_tree(**study.best_params). |
| 47 | ` ` | Blank line separating logical steps for readability. |
| 48 | `# Use the held-out rows only after the searches have finished.` | Documents the reason for the next operation:  |
| 49 | `results = []` | Assigns the expression [] to results; this prepares a value used by the next analysis step. |
| 50 | `for name, model in models.items():` | Loops over models.items(), assigning each item to name, model so the same operation runs for every item. |
| 51 | `    model.fit(x_train, y_train)` | Fits model on the specified training inputs and labels; this is the learning step. |
| 52 | `    scores = model.predict_proba(x_test)[:, 1]` | Computes predicted class probabilities and stores them in scores for ranking or evaluation. |
| 53 | `    results.append([name, roc_auc_score(y_test, scores)])` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 54 | `report = pd.DataFrame(results, columns=["method", "test_roc_auc"])` | Creates a structured pandas table called report to organize features or results. |
| 55 | `print(len(y_test), report)` | Prints a check or result so I can inspect what the run produced. |
| 56 | `report.to_csv(` | Exports the report results to CSV so they can be reviewed independently of the code. |
| 57 | `    Path(__file__).with_name("benchmark.csv"), index=False, float_format="%.6f"` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 58 | `)` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 59 | ` ` | Blank line separating logical steps for readability. |

## Files to open during an interview

- [Main script](main.py) — point to the exact operation while explaining it.
- [README](README.md) — discuss the measured outcomes and limitations.

**Important:** This guide documents the current main Python script. Other scripts, SQL, notebooks and dashboards in this repository may have additional implementation details; they are not covered line by line here.
