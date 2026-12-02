

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix, roc_auc_score

from src.config import COST_FALSE_APPROVE, COST_FALSE_REJECT
from src.eda import save_chart


def wilson_interval(successes, total):
    result = binomtest(int(successes), int(total)).proportion_ci(
        confidence_level=0.95, method="wilson"
    )
    return round(float(result.low), 3), round(float(result.high), 3)


def summarize(name, y_true, predictions):
    y_true = np.asarray(y_true).astype(int)
    predictions = np.asarray(predictions).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    total = len(y_true)

    print(name)
    matrix = pd.DataFrame(
        [[tn, fp], [fn, tp]],
        index=["actual N", "actual Y"],
        columns=["predicted N", "predicted Y"],
    )
    print(matrix.to_string())
    print(f"  Accuracy:       {(tn + tp) / total:.4f}  95% CI {wilson_interval(tn + tp, total)}")
    print(f"  Recall of N:    {tn / (tn + fp):.4f}  95% CI {wilson_interval(tn, tn + fp)}")
    if tp + fp > 0:
        print(f"  Precision of Y: {tp / (tp + fp):.4f}  95% CI {wilson_interval(tp, tp + fp)}")
    print("  Cost:", COST_FALSE_APPROVE * fp + COST_FALSE_REJECT * fn)
    print()


def plot_cv_comparison(results):
    table = results.sort_values("roc_auc_mean")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(table.index, table["roc_auc_mean"], xerr=table["roc_auc_std"])
    ax.axvline(0.5, color="gray", linestyle="--", linewidth=1)
    ax.set_xlabel("ROC-AUC (mean, bars = standard deviation over folds)")
    ax.set_title("Model comparison, repeated stratified CV on train")
    save_chart(fig, "07_cv_comparison.png")


def plot_confusion_matrix(y_true, predictions, threshold):
    matrix = confusion_matrix(y_true, predictions, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(matrix, cmap="Blues")
    ax.set_xticks([0, 1], labels=["predicted N", "predicted Y"])
    ax.set_yticks([0, 1], labels=["actual N", "actual Y"])
    for row in range(2):
        for column in range(2):
            color = "white" if matrix[row, column] > matrix.max() / 2 else "black"
            ax.text(column, row, int(matrix[row, column]), ha="center", va="center", color=color)
    ax.set_title(f"Test confusion matrix (threshold {threshold})")
    save_chart(fig, "08_confusion_matrix.png")


def evaluate_on_test(model, X_test, y_test, threshold):
    probabilities = model.predict_proba(X_test)[:, 1]

    print("TEST SET RESULTS (the test set has been seen more than once; see README)")
    print("Test rows:", len(y_test), "| actual N:", int((y_test == 0).sum()))
    print("Test ROC-AUC:", round(roc_auc_score(y_test, probabilities), 4))
    print("Dummy accuracy:", round(max(y_test.mean(), 1 - y_test.mean()), 4))
    print()

    summarize(f"Model at chosen threshold {threshold}", y_test, probabilities >= threshold)
    summarize("Model at default threshold 0.5 (comparison only)", y_test, probabilities >= 0.5)
    summarize("Credit_History rule", y_test, X_test["Credit_History"] != 0)

    plot_confusion_matrix(y_test, probabilities >= threshold, threshold)

