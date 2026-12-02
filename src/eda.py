

import matplotlib

matplotlib.use("Agg")  

import matplotlib.pyplot as plt 
import pandas as pd  

from src.config import ID_COLUMN, REPORTS_DIR, TARGET_COLUMN


def audit_data(df):
    print("Rows and columns:", df.shape)
    print()

    print("Column types:")
    print(df.dtypes)
    print()

    missing_count = df.isna().sum()
    missing_percent = (missing_count / len(df) * 100).round(2)
    missing_table = pd.DataFrame(
        {"missing": missing_count, "percent": missing_percent}
    )
    missing_table = missing_table[missing_table["missing"] > 0]
    print("Missing values per column:")
    print(missing_table.sort_values("missing", ascending=False))
    print()

    print("Duplicate rows:", df.duplicated().sum())
    print("Duplicate IDs:", df[ID_COLUMN].duplicated().sum())
    print()

    print("Target counts:")
    print(df[TARGET_COLUMN].value_counts())
    print("Target share:")
    print(df[TARGET_COLUMN].value_counts(normalize=True).round(4))


def show_dummy_baseline(df):
    majority_share = df[TARGET_COLUMN].value_counts(normalize=True).max()
    print("Dummy baseline (always predict the most common class):")
    print("Accuracy:", round(majority_share, 4))
    print()


def approval_rate_by(df, column):
    approved = df[TARGET_COLUMN] == "Y"
    table = approved.groupby(df[column], dropna=False).agg(["size", "sum"])
    table.columns = ["total", "approved"]
    table["approved_share"] = (table["approved"] / table["total"]).round(4)
    print(f"Approval rate by {column}:")
    print(table)
    print()


def show_approval_rates(df):
    columns = [
        "Credit_History",
        "Property_Area",
        "Education",
        "Self_Employed",
        "Dependents",
        "Gender",
        "Married",
    ]
    for column in columns:
        approval_rate_by(df, column)


def show_numeric_summary(df):
    columns = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term"]
    print("Numeric summary:")
    print(df[columns].describe().round(2))
    print()

    zero_coapplicant = (df["CoapplicantIncome"] == 0).sum()
    print("Rows with CoapplicantIncome = 0:", zero_coapplicant)
    print()

    print("Loan_Amount_Term values:")
    print(df["Loan_Amount_Term"].value_counts(dropna=False).sort_index())
    print()


def save_chart(fig, file_name):
    REPORTS_DIR.mkdir(exist_ok=True)
    path = REPORTS_DIR / file_name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved chart:", path)


def plot_target_balance(df):
    order = ["Y", "N"]
    counts = df[TARGET_COLUMN].value_counts().reindex(order)
    total = counts.sum()

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(order, counts.values, color=["#4C78A8", "#F58518"])
    for position, value in enumerate(counts.values):
        ax.text(
            position,
            value + total * 0.01,
            f"{value} ({value / total:.1%})",
            ha="center",
        )
    ax.set_ylim(0, counts.max() * 1.15)
    ax.set_ylabel("Applications")
    ax.set_title("Loan_Status balance (Y = approved, N = rejected)")
    save_chart(fig, "01_target_balance.png")


def plot_approval_by_credit_history(df):
    approved = df[TARGET_COLUMN] == "Y"
    table = approved.groupby(df["Credit_History"], dropna=False).agg(["size", "sum"])
    table.columns = ["total", "approved"]
    share = table["approved"] / table["total"] * 100
    labels = ["Missing" if pd.isna(value) else str(int(value)) for value in table.index]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(labels, share.values, color="#4C78A8")
    for position, (value, count) in enumerate(zip(share.values, table["total"].values)):
        ax.text(position, value + 1.5, f"{value:.1f}% (n={count})", ha="center")
    overall = approved.mean() * 100
    ax.axhline(overall, linestyle="--", color="gray")
    ax.text(-0.4, overall + 1.5, f"overall {overall:.1f}%", ha="left", color="gray")
    ax.set_ylim(0, 100)
    ax.set_xlabel("Credit_History")
    ax.set_ylabel("Approved (%)")
    ax.set_title("Approval rate by Credit_History")
    save_chart(fig, "02_approval_by_credit_history.png")


def plot_missing_values(df):
    missing = df.isna().sum()
    missing = missing[missing > 0].sort_values()
    percent = missing / len(df) * 100

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh(missing.index, percent.values, color="#4C78A8")
    for position, (value, count) in enumerate(zip(percent.values, missing.values)):
        ax.text(value + 0.1, position, f"{value:.1f}% ({count})", va="center")
    ax.set_xlim(0, percent.max() * 1.3)
    ax.set_xlabel(f"Missing (% of {len(df)} rows)")
    ax.set_title("Missing values per column")
    save_chart(fig, "03_missing_values.png")


def plot_numeric_distributions(df):
    columns = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount"]

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for ax, column in zip(axes, columns):
        ax.hist(df[column].dropna(), bins=30, color="#4C78A8")
        ax.set_title(column)
        ax.set_xlabel("Value")
    axes[0].set_ylabel("Applications")
    fig.suptitle("Distributions of the numeric columns", y=1.05)
    save_chart(fig, "04_numeric_distributions.png")

