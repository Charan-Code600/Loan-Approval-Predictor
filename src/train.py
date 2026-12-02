

from collections import Counter

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import (
    GridSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.config import (
    COST_FALSE_APPROVE,
    COST_FALSE_REJECT,
    CV_FOLDS,
    CV_REPEATS,
    FINAL_DROP_FEATURES,
    INNER_FOLDS,
    MODEL_FILE,
    MODELS_DIR,
    OUTER_REPEATS,
    RANDOM_STATE,
    RANGE_COLUMNS,
    SMOOTH_WINDOW,
    THRESHOLDS,
)
from src.eda import save_chart
from src.preprocess import build_preprocessor


def get_models():
    return {
        "Dummy": DummyClassifier(strategy="most_frequent"),
        "LogisticRegression": LogisticRegression(max_iter=1000),
        "KNN": KNeighborsClassifier(),
        "SVC": SVC(random_state=RANDOM_STATE),
        "RandomForest": RandomForestClassifier(random_state=RANDOM_STATE),
        "GradientBoosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
    }


def make_pipeline(model, drop_features=()):
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor(drop_features)),
            ("model", model),
        ]
    )


def compare_models(X_train, y_train):
    cv = RepeatedStratifiedKFold(
        n_splits=CV_FOLDS,
        n_repeats=CV_REPEATS,
        random_state=RANDOM_STATE,
    )
    scoring = {
        "roc_auc": "roc_auc",
        "accuracy": "accuracy",
        "recall_N": make_scorer(recall_score, pos_label=0, zero_division=0),
        "precision_Y": make_scorer(precision_score, pos_label=1, zero_division=0),
    }

    rows = []
    for name, model in get_models().items():
        scores = cross_validate(make_pipeline(model), X_train, y_train, cv=cv, scoring=scoring)
        row = {"model": name}
        for metric in scoring:
            values = scores["test_" + metric]
            row[metric + "_mean"] = round(values.mean(), 4)
            row[metric + "_std"] = round(values.std(), 4)
        rows.append(row)

    results = pd.DataFrame(rows).set_index("model")
    return results.sort_values("roc_auc_mean", ascending=False)


def evaluate_credit_rule(X_train, y_train):
    # Rule: approve everyone except applicants whose Credit_History is exactly 0
    predictions = (X_train["Credit_History"] != 0).astype(int)
    print("Credit_History rule on train:")
    print("  Accuracy:", round((predictions == y_train).mean(), 4))
    print("  Recall of N:", round(recall_score(y_train, predictions, pos_label=0), 4))
    print("  Precision of Y:", round(precision_score(y_train, predictions, pos_label=1), 4))


def get_search_spaces():
    return {
        "LogisticRegression": (
            LogisticRegression(max_iter=1000),
            {
                "model__C": [0.01, 0.1, 1, 10],
                "model__class_weight": [None, "balanced"],
            },
        ),
        "SVC": (
            SVC(random_state=RANDOM_STATE),
            {
                "model__C": [0.1, 1, 10],
                "model__gamma": ["scale", 0.01],
                "model__class_weight": [None, "balanced"],
            },
        ),
        "RandomForest": (
            RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
            {
                "model__max_depth": [3, 5, 8],
                "model__min_samples_leaf": [5, 10],
                "model__class_weight": [None, "balanced"],
            },
        ),
        "GradientBoosting": (
            GradientBoostingClassifier(random_state=RANDOM_STATE),
            {
                "model__learning_rate": [0.05, 0.1],
                "model__max_depth": [2, 3],
                "model__n_estimators": [50, 100],
            },
        ),
    }


def run_nested_cv(X_train, y_train):
    outer_cv = RepeatedStratifiedKFold(
        n_splits=CV_FOLDS,
        n_repeats=OUTER_REPEATS,
        random_state=RANDOM_STATE,
    )
    inner_cv = StratifiedKFold(
        n_splits=INNER_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    scoring = {
        "roc_auc": "roc_auc",
        "accuracy": "accuracy",
        "recall_N": make_scorer(recall_score, pos_label=0, zero_division=0),
        "precision_Y": make_scorer(precision_score, pos_label=1, zero_division=0),
    }

    rows = []
    best_params = {}
    for name, (model, grid) in get_search_spaces().items():
        search = GridSearchCV(
            make_pipeline(model),
            param_grid=grid,
            cv=inner_cv,
            scoring="roc_auc",
        )
        scores = cross_validate(
            search,
            X_train,
            y_train,
            cv=outer_cv,
            scoring=scoring,
            return_estimator=True,
            n_jobs=-1,
        )
        row = {"model": name}
        for metric in scoring:
            values = scores["test_" + metric]
            row[metric + "_mean"] = round(values.mean(), 4)
            row[metric + "_std"] = round(values.std(), 4)
        rows.append(row)

        chosen = [str(sorted(est.best_params_.items())) for est in scores["estimator"]]
        best_params[name] = Counter(chosen).most_common(3)

    results = pd.DataFrame(rows).set_index("model")
    return results.sort_values("roc_auc_mean", ascending=False), best_params


def fit_final_model(X_train, y_train, drop_features=()):
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    search = GridSearchCV(
        make_pipeline(LogisticRegression(max_iter=1000), drop_features),
        param_grid={
            "model__C": [0.01, 0.1, 1, 10],
            "model__class_weight": [None, "balanced"],
        },
        cv=cv,
        scoring="roc_auc",
    )
    search.fit(X_train, y_train)
    print("Best settings:", search.best_params_)
    print("Best CV ROC-AUC on train:", round(search.best_score_, 4))
    return search.best_estimator_


def get_oof_probabilities(model, X_train, y_train):
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    probabilities = cross_val_predict(
        model, X_train, y_train, cv=cv, method="predict_proba"
    )
    return probabilities[:, 1]


def threshold_table(y_true, probabilities, thresholds, cost_false_approve, cost_false_reject):
    y_true = np.asarray(y_true)
    rows = []
    for threshold in thresholds:
        approved = probabilities >= threshold
        false_approve = int(((y_true == 0) & approved).sum())
        false_reject = int(((y_true == 1) & ~approved).sum())
        total_bad = int((y_true == 0).sum())
        rows.append(
            {
                "threshold": threshold,
                "approved_share": round(approved.mean(), 4),
                "recall_N": round(1 - false_approve / total_bad, 4),
                "false_approve": false_approve,
                "false_reject": false_reject,
                "cost": cost_false_approve * false_approve + cost_false_reject * false_reject,
            }
        )
    return pd.DataFrame(rows)


def smooth_cost(table):
    return table["cost"].rolling(SMOOTH_WINDOW, center=True, min_periods=SMOOTH_WINDOW).mean()


def choose_threshold(table):
    best_position = smooth_cost(table).idxmin()
    return float(table.loc[best_position, "threshold"])


def plot_threshold_cost(table, chosen_threshold):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(table["threshold"], table["cost"], alpha=0.4, label="Raw cost")
    ax.plot(table["threshold"], smooth_cost(table), label="Smoothed cost")
    ax.axvline(chosen_threshold, linestyle="--", color="gray")
    ax.set_xlabel("Approval threshold")
    ax.set_ylabel("Total cost on train (out-of-fold)")
    ax.set_title(f"Cost by threshold (chosen: {chosen_threshold})")
    ax.legend()
    save_chart(fig, "05_threshold_cost.png")


def run_threshold_selection(model, X_train, y_train):
    probabilities = get_oof_probabilities(model, X_train, y_train)
    print("Out-of-fold ROC-AUC:", round(roc_auc_score(y_train, probabilities), 4))

    table = threshold_table(
        y_train, probabilities, THRESHOLDS, COST_FALSE_APPROVE, COST_FALSE_REJECT
    )
    chosen = choose_threshold(table)

    print()
    print(f"Cost rule: false approve = {COST_FALSE_APPROVE}, false reject = {COST_FALSE_REJECT}")
    show = table[table["threshold"].isin([0.5, chosen])]
    print(show.to_string(index=False))
    print("Chosen threshold:", chosen)

    print()
    print("Sensitivity: chosen threshold for other cost ratios")
    for ratio in [1, 2, 3, 5]:
        other = threshold_table(y_train, probabilities, THRESHOLDS, ratio, 1)
        print("  false approve costs", ratio, "x ->", choose_threshold(other))

    plot_threshold_cost(table, chosen)
    return chosen


def save_model(model, threshold, X_train):
    MODELS_DIR.mkdir(exist_ok=True)
    ranges = {
        column: (float(X_train[column].min()), float(X_train[column].max()))
        for column in RANGE_COLUMNS
    }
    bundle = {
        "model": model,
        "threshold": float(threshold),
        "feature_columns": list(X_train.columns),
        "dropped_features": list(FINAL_DROP_FEATURES),
        "training_ranges": ranges,
        "sklearn_version": sklearn.__version__,
    }
    joblib.dump(bundle, MODEL_FILE)
    print("Saved model:", MODEL_FILE)


def load_model():
    if not MODEL_FILE.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_FILE}. Train and save it first.")
    bundle = joblib.load(MODEL_FILE)
    if bundle["sklearn_version"] != sklearn.__version__:
        print(
            "Warning: model was saved with scikit-learn",
            bundle["sklearn_version"],
            "but this is",
            sklearn.__version__,
        )
    return bundle


def verify_saved_model(model, X_check):
    bundle = load_model()
    original = model.predict_proba(X_check)[:, 1]
    reloaded = bundle["model"].predict_proba(X_check)[:, 1]
    print("Rows checked:", len(X_check))
    print("Saved model gives identical probabilities:", bool(np.allclose(original, reloaded)))
    print("Threshold in file:", bundle["threshold"])
    print("Feature columns in file:", bundle["feature_columns"])
    print("Training ranges in file:", bundle.get("training_ranges"))
    print("scikit-learn version in file:", bundle["sklearn_version"])

