

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from src.config import RANDOM_STATE
from src.eda import save_chart


def show_coefficients(model):
    names = model.named_steps["preprocess"].get_feature_names_out()
    coefficients = model.named_steps["model"].coef_[0]

    table = pd.DataFrame(
        {
            "feature": names,
            "coefficient": coefficients.round(3),
            "odds_ratio": np.exp(coefficients).round(3),
        }
    )
    order = table["coefficient"].abs().sort_values(ascending=False).index
    print("Logistic Regression coefficients (sorted by size):")
    print(table.loc[order].to_string(index=False))


def show_permutation_importance(model, X, y):
    result = permutation_importance(
        model,
        X,
        y,
        scoring="roc_auc",
        n_repeats=30,
        random_state=RANDOM_STATE,
    )
    table = pd.DataFrame(
        {
            "feature": X.columns,
            "auc_drop_mean": result.importances_mean.round(4),
            "auc_drop_std": result.importances_std.round(4),
        }
    ).sort_values("auc_drop_mean", ascending=False)

    print("Permutation importance (drop in ROC-AUC when a column is shuffled):")
    print(table.to_string(index=False))
    plot_permutation_importance(table)


def plot_permutation_importance(table):
    table = table.sort_values("auc_drop_mean")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(table["feature"], table["auc_drop_mean"], xerr=table["auc_drop_std"])
    ax.axvline(0, color="gray", linewidth=1)
    ax.set_xlabel("Drop in ROC-AUC when the column is shuffled")
    ax.set_title("Permutation importance")
    save_chart(fig, "06_permutation_importance.png")

