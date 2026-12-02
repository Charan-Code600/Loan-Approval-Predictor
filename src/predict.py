

import pandas as pd

from src.train import load_model

ALLOWED_VALUES = {
    "Dependents": ["0", "1", "2", "3+"],
    "Education": ["Graduate", "Not Graduate"],
    "Self_Employed": ["Yes", "No"],
    "Credit_History": [0, 1],
    "Property_Area": ["Rural", "Semiurban", "Urban"],
}
TEXT_FIELDS = ["Dependents", "Education", "Self_Employed", "Property_Area"]
NUMERIC_FIELDS = [
    "ApplicantIncome",
    "CoapplicantIncome",
    "LoanAmount",
    "Loan_Amount_Term",
    "Credit_History",
]

DEMO_APPLICANTS = {
    "Strong profile": {
        "Dependents": "0",
        "Education": "Graduate",
        "Self_Employed": "No",
        "ApplicantIncome": 5000,
        "CoapplicantIncome": 1500,
        "LoanAmount": 120,
        "Loan_Amount_Term": 360,
        "Credit_History": 1,
    },
    "Bad credit history": {
        "Dependents": "0",
        "Education": "Graduate",
        "Self_Employed": "No",
        "ApplicantIncome": 5000,
        "CoapplicantIncome": 1500,
        "LoanAmount": 120,
        "Loan_Amount_Term": 360,
        "Credit_History": 0,
    },
    "Credit history missing": {
        "Dependents": "1",
        "Education": "Not Graduate",
        "Self_Employed": None,
        "ApplicantIncome": 3000,
        "CoapplicantIncome": 0,
        "LoanAmount": None,
        "Loan_Amount_Term": 360,
        "Credit_History": None,
    },
    "Invalid input (Education typo)": {
        "Dependents": "0",
        "Education": "Phd",
        "Self_Employed": "No",
        "ApplicantIncome": 5000,
        "CoapplicantIncome": 0,
        "LoanAmount": 100,
        "Loan_Amount_Term": 360,
        "Credit_History": 1,
    },
    "Out of training range": {
        "Dependents": "0",
        "Education": "Graduate",
        "Self_Employed": "No",
        "ApplicantIncome": 500000,
        "CoapplicantIncome": 0,
        "LoanAmount": 5000,
        "Loan_Amount_Term": 360,
        "Credit_History": 1,
    },
}


def get_required_columns(bundle):
    return [c for c in bundle["feature_columns"] if c not in bundle["dropped_features"]]


def validate_applicant(applicant, bundle):
    required = get_required_columns(bundle)

    missing_keys = [c for c in required if c not in applicant]
    unexpected_keys = [c for c in applicant if c not in bundle["feature_columns"]]
    if missing_keys or unexpected_keys:
        raise ValueError(
            f"Applicant fields do not match. Missing: {missing_keys}. Unexpected: {unexpected_keys}"
        )

    for column in required:
        value = applicant[column]
        if column in ALLOWED_VALUES and value is not None and value not in ALLOWED_VALUES[column]:
            raise ValueError(
                f"{column} must be one of {ALLOWED_VALUES[column]} or None, got {value!r}"
            )
        if column in NUMERIC_FIELDS and value is not None and value < 0:
            raise ValueError(f"{column} cannot be negative, got {value!r}")

    if applicant["ApplicantIncome"] is None:
        raise ValueError("ApplicantIncome is required")


def make_frame(applicant, bundle):
    required = get_required_columns(bundle)
    frame = pd.DataFrame([applicant], columns=required)
    for column in required:
        if column in TEXT_FIELDS:
            frame[column] = frame[column].astype("str")
        else:
            frame[column] = frame[column].astype(float)
    return frame


def make_decision(applicant, score, threshold):
    if applicant["Credit_History"] is None:
        decision = "MANUAL REVIEW"
        reason = "Credit_History is missing; the model made the most mistakes for such applicants."
    elif score >= threshold:
        decision = "APPROVE"
        reason = (
            "Score is at or above the threshold. The model cannot tell good and bad loans apart "
            "among applicants with a good credit history, so a normal credit review is still needed."
        )
    else:
        decision = "REJECT"
        reason = "Score is below the threshold."
    return {"decision": decision, "score": round(score, 3), "threshold": threshold, "reason": reason}


def get_range_warnings(applicant, bundle):
    warnings = []
    for column, (low, high) in bundle.get("training_ranges", {}).items():
        value = applicant.get(column)
        if value is not None and (value < low or value > high):
            warnings.append(
                f"{column} = {value:g} is outside the training range {low:g} to {high:g}; "
                "the score may be unreliable."
            )
    return warnings


def predict_applicant(applicant, bundle=None):
    if bundle is None:
        bundle = load_model()
    validate_applicant(applicant, bundle)
    frame = make_frame(applicant, bundle)
    score = float(bundle["model"].predict_proba(frame)[0, 1])
    result = make_decision(applicant, score, bundle["threshold"])
    result["warnings"] = get_range_warnings(applicant, bundle)
    return result


def print_result(result):
    print("  Decision:", result["decision"])
    print("  Model score (not a true probability):", result["score"], "| threshold:", result["threshold"])
    print("  Reason:", result["reason"])
    for warning in result.get("warnings", []):
        print("  Warning:", warning)


def ask_choice(label, options):
    shown = " / ".join(options)
    while True:
        text = input(f"{label} ({shown}, blank = unknown): ").strip()
        if text == "":
            return None
        for option in options:
            if text.lower() == option.lower():
                return option
        print("  Please type one of:", shown)


def ask_number(label, required=False, blank_value=None, blank_hint="blank = unknown"):
    suffix = "" if required else f" ({blank_hint})"
    while True:
        text = input(f"{label}{suffix}: ").strip()
        if text == "":
            if required:
                print("  This field is required.")
                continue
            return blank_value
        try:
            value = float(text)
        except ValueError:
            print("  Please type a number.")
            continue
        if value < 0:
            print("  The number cannot be negative.")
            continue
        return value


def ask_applicant():
    dependents = ask_choice("Dependents", ["0", "1", "2", "3+"])
    education = ask_choice("Education", ["Graduate", "Not Graduate"])
    self_employed = ask_choice("Self employed", ["Yes", "No"])
    applicant_income = ask_number("Applicant income per month", required=True)
    coapplicant_income = ask_number(
        "Coapplicant income per month", blank_value=0.0, blank_hint="blank = 0, no coapplicant"
    )
    loan_amount = ask_number("Loan amount in thousands")
    loan_term = ask_number("Loan term in months")
    credit = ask_choice("Credit history (1 = good, 0 = bad)", ["0", "1"])

    return {
        "Dependents": dependents,
        "Education": education,
        "Self_Employed": self_employed,
        "ApplicantIncome": applicant_income,
        "CoapplicantIncome": coapplicant_income,
        "LoanAmount": loan_amount,
        "Loan_Amount_Term": loan_term,
        "Credit_History": None if credit is None else int(credit),
    }


def run_prediction_dialog(bundle):
    applicant = ask_applicant()
    try:
        result = predict_applicant(applicant, bundle)
    except ValueError as error:
        print("Input rejected:", error)
    else:
        print()
        print_result(result)


def show_model_info(bundle):
    print("Threshold:", bundle["threshold"])
    print(
        "Features used by the model:",
        [c for c in bundle["feature_columns"] if c not in bundle["dropped_features"]],
    )
    print("Features removed on purpose:", bundle["dropped_features"])
    print("scikit-learn version:", bundle["sklearn_version"])


def run_demo():
    bundle = load_model()
    for name, applicant in DEMO_APPLICANTS.items():
        print(name)
        try:
            result = predict_applicant(applicant, bundle)
        except ValueError as error:
            print("  Input rejected:", error)
        else:
            print_result(result)
        print()

