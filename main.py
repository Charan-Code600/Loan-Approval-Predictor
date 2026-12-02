

import pandas as pd

from src.config import FINAL_DROP_FEATURES
from src.data_loader import check_columns, load_data
from src.eda import (
    audit_data,
    plot_approval_by_credit_history,
    plot_missing_values,
    plot_numeric_distributions,
    plot_target_balance,
    show_approval_rates,
    show_dummy_baseline,
    show_numeric_summary,
)
from src.error_analysis import (
    compare_policies,
    run_confidence_check,
    run_group_audit,
    show_test_errors,
)
from src.evaluate import evaluate_on_test, plot_cv_comparison
from src.explain import show_coefficients, show_permutation_importance
from src.predict import run_demo, run_prediction_dialog, show_model_info
from src.preprocess import (
    build_preprocessor,
    clean_data,
    describe_split,
    show_preprocessed,
    split_data,
)
from src.train import (
    compare_models,
    evaluate_credit_rule,
    fit_final_model,
    load_model,
    run_nested_cv,
    run_threshold_selection,
    save_model,
    verify_saved_model,
)

MENU = """
Loan Approval Predictor
1. Train final model, evaluate on test set, save model
2. Predict a new applicant
3. Show model information
4. Model comparison and nested CV (slow)
5. Data audit, EDA charts and preprocessing summary
6. Fairness: policy comparison and group audit
7. Confidence check and error analysis
8. Coefficients and permutation importance
9. Demo applicants
0. Exit
"""


def load_split():
    df = load_data()
    check_columns(df)
    X_train, X_test, y_train, y_test = split_data(clean_data(df))
    return df, X_train, X_test, y_train, y_test


def get_saved_model():
    try:
        return load_model()
    except FileNotFoundError as error:
        print(error)
        return None


def run_eda(df):
    audit_data(df)
    show_dummy_baseline(df)
    show_approval_rates(df)
    show_numeric_summary(df)
    plot_target_balance(df)
    plot_approval_by_credit_history(df)
    plot_missing_values(df)
    plot_numeric_distributions(df)


def run_preprocessing(df):
    cleaned = clean_data(df)
    X_train, X_test, y_train, y_test = split_data(cleaned)
    describe_split(X_train, X_test, y_train, y_test)

    print()
    preprocessor = build_preprocessor()
    show_preprocessed(preprocessor, X_train, X_test)


def run_model_comparison(X_train, y_train):
    evaluate_credit_rule(X_train, y_train)
    print()
    results = compare_models(X_train, y_train)
    print("Repeated stratified CV on train (5 folds x 3 repeats):")
    print(results)
    plot_cv_comparison(results)


def run_tuning(X_train, y_train):
    results, best_params = run_nested_cv(X_train, y_train)
    print("Nested CV on train (outer 5 folds x 2 repeats, inner 3 folds):")
    print(results)
    print()
    print("Most chosen settings across outer folds:")
    for name, counts in best_params.items():
        print(name)
        for setting, count in counts:
            print("  ", count, "times:", setting)


def train_and_save():
    df, X_train, X_test, y_train, y_test = load_split()
    model = fit_final_model(X_train, y_train, FINAL_DROP_FEATURES)
    print()
    threshold = run_threshold_selection(model, X_train, y_train)
    print()
    evaluate_on_test(model, X_test, y_test, threshold)
    print()
    save_model(model, threshold, X_train)
    verify_saved_model(model, X_train)


def run_fairness():
    df, X_train, X_test, y_train, y_test = load_split()
    compare_policies(df, X_train, y_train)
    bundle = get_saved_model()
    if bundle is not None:
        print()
        run_group_audit(df, X_train, y_train, bundle["model"], bundle["threshold"])


def run_confidence():
    df, X_train, X_test, y_train, y_test = load_split()
    bundle = get_saved_model()
    if bundle is not None:
        run_confidence_check(bundle["model"], X_train, y_train, bundle["threshold"])
        print()
        show_test_errors(df, bundle["model"], X_test, y_test, bundle["threshold"])


def run_explanation():
    df, X_train, X_test, y_train, y_test = load_split()
    bundle = get_saved_model()
    if bundle is not None:
        show_coefficients(bundle["model"])
        print()
        show_permutation_importance(bundle["model"], X_test, y_test)


def main():
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)

    try:
        while True:
            print(MENU)
            choice = input("Choose 0-9: ").strip()
            if choice == "1":
                train_and_save()
            elif choice == "2":
                bundle = get_saved_model()
                if bundle is not None:
                    run_prediction_dialog(bundle)
            elif choice == "3":
                bundle = get_saved_model()
                if bundle is not None:
                    show_model_info(bundle)
            elif choice == "4":
                df, X_train, X_test, y_train, y_test = load_split()
                run_model_comparison(X_train, y_train)
                print()
                run_tuning(X_train, y_train)
            elif choice == "5":
                df, X_train, X_test, y_train, y_test = load_split()
                run_eda(df)
                print()
                run_preprocessing(df)
            elif choice == "6":
                run_fairness()
            elif choice == "7":
                run_confidence()
            elif choice == "8":
                run_explanation()
            elif choice == "9":
                if get_saved_model() is not None:
                    run_demo()
            elif choice == "0":
                print("Goodbye.")
                return
            else:
                print("Please choose a number from 0 to 9.")
    except (KeyboardInterrupt, EOFError):
        print("\nGoodbye.")


if __name__ == "__main__":
    main()

