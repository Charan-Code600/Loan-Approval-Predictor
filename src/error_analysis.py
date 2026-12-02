

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.config import (
    COST_FALSE_APPROVE,
    COST_FALSE_REJECT,
    CV_FOLDS,
    ID_COLUMN,
    RANDOM_STATE,
    THRESHOLDS,
)
from src.train import choose_threshold, get_oof_probabilities, make_pipeline, threshold_table


BIN_EDGES = [0.0, 0.3, 0.5, 0.7, 1.0]


def show_confidence_bands(y_train, probabilities):
    frame = pd.DataFrame(
        {"actual": np.asarray(y_train), "probability": probabilities}
    )
    frame["band"] = pd.cut(frame["probability"], bins=BIN_EDGES, include_lowest=True)

    table = frame.groupby("band", observed=False).agg(
        rows=("actual", "size"),
        actual_approved=("actual", "mean"),
        mean_probability=("probability", "mean"),
    )
    print("Confidence bands (train out-of-fold):")
    print(table.round(3).to_string())


def show_errors_by_credit_history(X_train, y_train, probabilities, threshold):
    actual = np.asarray(y_train)
    predicted = (probabilities >= threshold).astype(int)

    kind = np.where(
        actual == predicted,
        "correct",
        np.where(actual == 0, "false approve", "false reject"),
    )
    credit = X_train["Credit_History"].fillna(-1).to_numpy()

    table = pd.crosstab(credit, kind, margins=True)
    table.index.name = "Credit_History (-1 = missing)"
    table.columns.name = None
    print(f"Errors by Credit_History (threshold {threshold}):")
    print(table.to_string())


def run_confidence_check(model, X_train, y_train, threshold):
    probabilities = get_oof_probabilities(model, X_train, y_train)
    show_confidence_bands(y_train, probabilities)
    print()
    show_errors_by_credit_history(X_train, y_train, probabilities, threshold)


def show_test_errors(df, model, X_test, y_test, threshold):
    scores = model.predict_proba(X_test)[:, 1]
    predicted = (scores >= threshold).astype(int)
    actual = y_test.to_numpy().astype(int)

    table = pd.DataFrame(
        {
            "Loan_ID": df.loc[X_test.index, ID_COLUMN].to_numpy(),
            "actual": np.where(actual == 1, "Y", "N"),
            "predicted": np.where(predicted == 1, "Y", "N"),
            "score": scores.round(3),
            "Credit_History": X_test["Credit_History"].to_numpy(),
            "ApplicantIncome": X_test["ApplicantIncome"].to_numpy(),
            "LoanAmount": X_test["LoanAmount"].to_numpy(),
        }
    )
    wrong = table[actual != predicted]
    false_approve = wrong[wrong["actual"] == "N"]
    false_reject = wrong[wrong["actual"] == "Y"]

    print(f"Test set mistakes at threshold {threshold}: {len(wrong)} of {len(table)}")
    print(f"False approves (bad loan approved): {len(false_approve)}")
    print(false_approve.sort_values("score", ascending=False).to_string(index=False))
    print()
    print(f"False rejects (good applicant rejected): {len(false_reject)}")
    print(false_reject.to_string(index=False))
    print()
    print("Credit_History among false approves:")
    print(false_approve["Credit_History"].value_counts(dropna=False).to_string())


AUDIT_COLUMNS = ["Gender", "Married", "Property_Area", "Education"]


def build_audit_frame(df, X_train, y_train, probabilities, threshold):
    frame = pd.DataFrame(
        {
            "actual": y_train.to_numpy(),
            "predicted": (probabilities >= threshold).astype(int),
        },
        index=X_train.index,
    )
    for column in AUDIT_COLUMNS:
        frame[column] = df.loc[X_train.index, column].str.strip().fillna("Missing")
    return frame


def group_report(frame, column):
    rows = []
    for group, part in frame.groupby(column):
        actual_n = int((part["actual"] == 0).sum())
        actual_y = int((part["actual"] == 1).sum())
        caught_n = int(((part["predicted"] == 0) & (part["actual"] == 0)).sum())
        wrongly_rejected = int(((part["predicted"] == 0) & (part["actual"] == 1)).sum())
        rows.append(
            {
                column: group,
                "rows": len(part),
                "actual_approved": round(part["actual"].mean(), 3),
                "predicted_approved": round(part["predicted"].mean(), 3),
                "recall_N": round(caught_n / actual_n, 3) if actual_n else None,
                "good_rejected_share": round(wrongly_rejected / actual_y, 3) if actual_y else None,
                "actual_N": actual_n,
                "actual_Y": actual_y,
            }
        )
    return pd.DataFrame(rows).to_string(index=False)


def run_group_audit(df, X_train, y_train, model, threshold):
    probabilities = get_oof_probabilities(model, X_train, y_train)
    frame = build_audit_frame(df, X_train, y_train, probabilities, threshold)

    print(f"Group audit on train out-of-fold predictions (threshold {threshold})")
    print("Gender and Married are NOT used by the model; they are used here only to check results.")
    print("good_rejected_share = share of truly good applicants (Y) that the model rejected.")
    for column in AUDIT_COLUMNS:
        print()
        print(group_report(frame, column))


MIN_GROUP_GOOD = 30


POLICIES = {
    "A: all features, cost threshold": {"drop": (), "threshold": None},
    "B: no Property_Area, cost threshold": {"drop": ("Property_Area",), "threshold": None},
    "C: all features, threshold 0.5": {"drop": (), "threshold": 0.5},
}


def get_policy_probabilities(drop_features, X_train, y_train):
    model = make_pipeline(LogisticRegression(C=1, max_iter=1000), drop_features)
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    probabilities = cross_val_predict(model, X_train, y_train, cv=cv, method="predict_proba")
    return probabilities[:, 1]


def good_rejected_gap(frame, column):
    shares = []
    for _, part in frame.groupby(column):
        actual_y = int((part["actual"] == 1).sum())
        if actual_y >= MIN_GROUP_GOOD:
            rejected = int(((part["predicted"] == 0) & (part["actual"] == 1)).sum())
            shares.append(rejected / actual_y)
    if len(shares) < 2:
        return None
    return round(max(shares) - min(shares), 3)


def compare_policies(df, X_train, y_train):
    rows = []
    for name, policy in POLICIES.items():
        probabilities = get_policy_probabilities(policy["drop"], X_train, y_train)

        threshold = policy["threshold"]
        if threshold is None:
            table = threshold_table(
                y_train, probabilities, THRESHOLDS, COST_FALSE_APPROVE, COST_FALSE_REJECT
            )
            threshold = choose_threshold(table)

        result = threshold_table(
            y_train, probabilities, [threshold], COST_FALSE_APPROVE, COST_FALSE_REJECT
        ).iloc[0]
        frame = build_audit_frame(df, X_train, y_train, probabilities, threshold)

        row = {
            "policy": name,
            "threshold": threshold,
            "auc": round(roc_auc_score(y_train, probabilities), 4),
            "approved_share": result["approved_share"],
            "recall_N": result["recall_N"],
            "cost": int(result["cost"]),
        }
        for column in AUDIT_COLUMNS:
            row["gap_" + column] = good_rejected_gap(frame, column)
        rows.append(row)

    print("Policy comparison on train out-of-fold predictions")
    print("gap_* = largest difference between groups in the share of good applicants rejected")
    print(f"(groups with fewer than {MIN_GROUP_GOOD} good applicants are skipped)")
    print(pd.DataFrame(rows).to_string(index=False))

