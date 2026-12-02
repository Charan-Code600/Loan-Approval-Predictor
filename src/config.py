

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

MODEL_FILE = MODELS_DIR / "loan_model.joblib"
DATA_FILE = DATA_DIR / "train_u6lujuX_CVtuZ9i.csv"

ID_COLUMN = "Loan_ID"
TARGET_COLUMN = "Loan_Status"
EXCLUDED_FROM_MODEL = ["Gender", "Married"]

FINAL_DROP_FEATURES = ("Property_Area",)

LOG_NUMERIC_FEATURES = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount"]
PLAIN_NUMERIC_FEATURES = ["Loan_Amount_Term"]
CREDIT_FEATURE = ["Credit_History"]
CATEGORICAL_FEATURES = ["Dependents", "Education", "Self_Employed", "Property_Area"]

RANGE_COLUMNS = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term"]

RANDOM_STATE = 42
TEST_SIZE = 0.2

CV_FOLDS = 5
CV_REPEATS = 3

OUTER_REPEATS = 2
INNER_FOLDS = 3

COST_FALSE_APPROVE = 3
COST_FALSE_REJECT = 1
SMOOTH_WINDOW = 5
THRESHOLDS = [round(0.30 + 0.01 * i, 2) for i in range(61)]

EXPECTED_COLUMNS = [
    "Loan_ID",
    "Gender",
    "Married",
    "Dependents",
    "Education",
    "Self_Employed",
    "ApplicantIncome",
    "CoapplicantIncome",
    "LoanAmount",
    "Loan_Amount_Term",
    "Credit_History",
    "Property_Area",
    "Loan_Status",
]

