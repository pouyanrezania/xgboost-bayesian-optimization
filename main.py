"""Compare two tuning methods with the same search budget."""

from pathlib import Path
import optuna
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

optuna.logging.set_verbosity(optuna.logging.WARNING)
x, y = load_breast_cancer(return_X_y=True)
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42, stratify=y
)
# Reuse the same five splits in both searches.
folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


def make_tree(**settings):
    return XGBClassifier(random_state=42, n_jobs=1, **settings)


def objective(trial):
    model = make_tree(
        max_depth=trial.suggest_int("max_depth", 2, 6),
        n_estimators=trial.suggest_int("n_estimators", 40, 160),
        learning_rate=trial.suggest_float("learning_rate", 0.02, 0.3, log=True),
    )
    scores = cross_val_score(model, x_train, y_train, cv=folds, scoring="roc_auc")
    return scores.mean()


# Both searches see the same folds and the same parameter ranges.
models = {
    "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    "default": make_tree(),
}
for name, sampler in [
    ("random", optuna.samplers.RandomSampler(seed=42)),
    ("tpe", optuna.samplers.TPESampler(seed=42, n_startup_trials=5)),
]:
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=20)
    models[name] = make_tree(**study.best_params)

# Use the held-out rows only after the searches have finished.
results = []
for name, model in models.items():
    model.fit(x_train, y_train)
    scores = model.predict_proba(x_test)[:, 1]
    results.append([name, roc_auc_score(y_test, scores)])
report = pd.DataFrame(results, columns=["method", "test_roc_auc"])
print(len(y_test), report)
report.to_csv(
    Path(__file__).with_name("benchmark.csv"), index=False, float_format="%.6f"
)
