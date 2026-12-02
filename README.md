


# Loan Approval Predictor

![Python](https://img.shields.io/badge/Python-3.13-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.1-orange)
![License](https://img.shields.io/badge/License-MIT-green)

A machine learning project that predicts whether a loan application is approved, built the way a client project would be: audit the data first, split before fitting anything, compare models fairly, choose the decision threshold from a stated cost rule, check the model for unfair patterns, and report the results honestly, including the parts that did not work.

**Main finding:** on this dataset the model adds almost nothing to a one-line rule ("reject applicants whose Credit_History is 0"). On the held-out test set the model and the rule make exactly the same decision for every applicant. The value of the project is in showing this carefully, not in a high score.

## Table of Contents

- [Problem](#problem)
- [Dataset](#dataset)
- [Method](#method)
- [Charts](#charts)
- [Results](#results)
- [Fairness Check](#fairness-check)
- [Limitations](#limitations)
- [Installation](#installation)
- [Usage](#usage)
- [Where Each Number Comes From](#where-each-number-comes-from)
- [Project Structure](#project-structure)
- [Future Improvements](#future-improvements)
- [Author](#author)
- [License](#license)

## Problem

A lender receives loan applications and has to decide quickly which to approve. Approving a bad loan costs more than rejecting a good applicant. The lender needs a small tool that takes the details of an applicant and returns a decision and a score, says when it cannot decide, warns about unusual inputs, and can be explained to a non-technical reader. This project builds that tool: a trained model, a prediction function with input checks and warnings, and a menu to run everything.

## Dataset

- Source: the file `train_u6lujuX_CVtuZ9i.csv` from the Kaggle dataset [Loan Prediction Problem Dataset](https://www.kaggle.com/datasets/altruistdelhite04/loan-prediction-problem-dataset). The Kaggle page lists the license as **Unknown** and gives no description, so this is treated as a **practice dataset, not real bank data**.
- 614 rows and 13 columns. The target is `Loan_Status` (Y = approved, N = rejected).
- The data file is not stored in this repository. See [Installation](#installation).

Data audit (menu option 5):

- 422 applications approved (68.7%) and 192 rejected (31.3%). A model that always says "approved" is already right 68.7% of the time, so accuracy alone is not enough.
- Missing values: Credit_History 50 (8.1%), Self_Employed 32, LoanAmount 22, Dependents 15, Loan_Amount_Term 14, Gender 13, Married 3.
- No duplicate rows and no duplicate Loan_IDs.
- CoapplicantIncome is 0 for 273 rows. This means "no coapplicant", not a missing value.
- Loan_Amount_Term is 360 months for 512 of the 600 filled rows, so it carries little information.
- Dependents has the value `3+`, which is kept as its own category.
- `Loan_ID` is only an identifier and is dropped.
- **Gender and Married are never used by the model.** They are used only to audit the results.

## Method

1. Make a stratified 80/20 split with `random_state=42`: 491 training rows and 123 test rows. The approved share is 0.6864 in train and 0.6911 in test.
2. Everything is one scikit-learn `Pipeline` with a `ColumnTransformer`, fitted on training data only, so nothing leaks from the test set:
   - ApplicantIncome, CoapplicantIncome, LoanAmount: log transform, median imputation, missing-value indicator, scaling.
   - Loan_Amount_Term: median imputation, missing-value indicator, scaling.
   - Credit_History: most-frequent imputation with a missing-value indicator.
   - Dependents, Education, Self_Employed: most-frequent imputation and one-hot encoding.
   - After preprocessing there are 19 columns and 0 missing values.
3. Two baselines every model has to beat: a Dummy classifier (always the most common class) and the Credit_History rule (approve unless Credit_History is 0).
4. Six models are compared with repeated stratified 5-fold cross-validation (3 repeats) on the training data only, using ROC-AUC as the main metric, plus the recall of rejected applicants and the precision of approved applicants.
5. Four models are tuned with a grid search inside a nested cross-validation (outer 5 folds x 2 repeats, inner 3 folds), to measure honestly whether tuning helps.
6. The decision threshold is chosen on out-of-fold training scores with a cost rule: a false approval costs 3 and a false rejection costs 1. This 3:1 ratio is an assumption, not a bank figure.
7. Three fairness policies are compared and a group audit is run (see [Fairness Check](#fairness-check)).
8. The final model is evaluated on the test set with Wilson 95% confidence intervals, next to the Credit_History rule.

## Charts

All eight charts are saved in the `reports` folder. The first four (data exploration) are shown below. The other four are shown in [Results](#results), next to the numbers they belong to.

| File | What it shows |
| --- | --- |
| `reports/01_target_balance.png` | Approved and rejected applications |
| `reports/02_approval_by_credit_history.png` | Approval rate for each Credit_History value |
| `reports/03_missing_values.png` | Missing values per column |
| `reports/04_numeric_distributions.png` | Distributions of the three numeric columns |
| `reports/05_threshold_cost.png` | Cost of each approval threshold |
| `reports/06_permutation_importance.png` | How much each column matters to the model |
| `reports/07_cv_comparison.png` | ROC-AUC of every model in cross-validation |
| `reports/08_confusion_matrix.png` | Final model on the test set |

#### 1. Approved and rejected applications

![Target balance](reports/01_target_balance.png)

422 applications (68.7%) were approved and 192 (31.3%) rejected. The classes are not balanced, so a Dummy model that always says "approved" scores 0.6873 accuracy. That is the number any real model has to beat.

#### 2. Approval rate by Credit_History

![Approval rate by Credit_History](reports/02_approval_by_credit_history.png)

This is the most important chart of the project. Applicants with Credit_History 0 were approved only 7.9% of the time (89 applicants), against 79.6% for Credit_History 1 (475 applicants). Applicants whose Credit_History is missing were approved 74.0% of the time (50 applicants), close to the good-history group. The dashed line is the overall rate of 68.7%.

#### 3. Missing values

![Missing values per column](reports/03_missing_values.png)

Credit_History is missing most often (8.1%, 50 rows), then Self_Employed (5.2%) and LoanAmount (3.6%). Because the most important column is also the most incomplete one, a missing-value indicator is added for it, and the final tool sends such applicants to manual review.

#### 4. Distributions of the numeric columns

![Distributions of the numeric columns](reports/04_numeric_distributions.png)

ApplicantIncome (up to 81000), CoapplicantIncome (up to 41667) and LoanAmount (up to 700) are strongly right-skewed: most values are small and a few are very large. A log transform is therefore applied before scaling. The tall bar at 0 in CoapplicantIncome is the 273 applications without a coapplicant.

## Results

### Model comparison (training data only)

| Model | ROC-AUC, repeated CV (5 folds x 3) | ROC-AUC, nested CV (5 folds x 2) |
| --- | --- | --- |
| RandomForest | 0.7564 | 0.7632 |
| SVC | 0.7393 | 0.7386 |
| GradientBoosting | 0.7198 | 0.7367 |
| LogisticRegression | 0.7221 | 0.7284 |
| KNN | 0.6378 | not tuned |
| Dummy | 0.5000 | not tuned |

![Model comparison](reports/07_cv_comparison.png)

All real models beat the Dummy, and KNN is clearly the weakest. The four best models differ by about 0.03 in ROC-AUC while the fold-to-fold standard deviation is 0.05 to 0.07 (the black bars), so the ranking is not reliable and no model can be called the best. In the nested cross-validation the tuned settings also changed from fold to fold.

On the training set the Credit_History rule scores accuracy 0.7984, recall of rejected applicants 0.3961 and precision of approved applicants 0.7807.

### Final model

Because nothing separates the models, **Logistic Regression** was chosen because it can be explained (coefficients and odds ratios), not because it scored highest. The final settings are C=10 with `class_weight="balanced"`. Property_Area was removed from the model (see [Fairness Check](#fairness-check)). The best cross-validated ROC-AUC on the training data is 0.7069 and the out-of-fold ROC-AUC is 0.6999.

### Choosing the threshold

![Cost by threshold](reports/05_threshold_cost.png)

For every threshold the chart shows the total cost on the training data (out-of-fold scores): the light line is the raw cost and the orange line is the same cost smoothed over 5 neighbouring thresholds. The raw curve is noisy, which is why the smoothed one is used. The cost is lowest near **0.41** (the dashed line): cost 279 at 0.41 against 296 at 0.5. Above about 0.65 the cost climbs steeply because many good applicants are rejected.

The choice depends on the 3:1 assumption. If a false approval costs 1, 2, 3 or 5 times a false rejection, the chosen threshold is 0.33, 0.41, 0.41 and 0.81.

### Test set (123 applicants, 38 truly rejected)

| | Model at 0.41 | Credit_History rule |
| --- | --- | --- |
| Confusion matrix [[TN, FP], [FN, TP]] | [[21, 17], [1, 84]] | [[21, 17], [1, 84]] |
| Accuracy (95% CI) | 0.8537 (0.781 to 0.905) | 0.8537 (0.781 to 0.905) |
| Recall of rejected (95% CI) | 0.5526 (0.397 to 0.699) | 0.5526 (0.397 to 0.699) |
| Precision of approved (95% CI) | 0.8317 (0.747 to 0.892) | 0.8317 (0.747 to 0.892) |
| Cost (3 x false approvals + false rejections) | 52 | 52 |

The test ROC-AUC of the model is 0.8161 and the Dummy accuracy is 0.6911. At the default threshold 0.5 the cost is 51, one applicant different from 0.41, which is within noise.

![Test confusion matrix](reports/08_confusion_matrix.png)

The darker a cell, the more applicants. 84 good applicants were approved and 21 bad ones were rejected. The weak spot is the top-right cell: 17 bad loans were approved. **The model and the rule give the same answer for every applicant in the test set.**

### Test-set mistakes (menu option 7)

There are 18 mistakes in 123 test applicants: 17 bad loans approved and 1 good applicant rejected.

- All 17 bad loans that were approved have Credit_History = 1, with scores between 0.491 and 0.750. Among applicants with a good credit history, the model cannot tell good loans from bad ones.
- The single good applicant who was rejected (LP002068) has Credit_History = 0 and a score of 0.033.

### Which columns matter

![Permutation importance](reports/06_permutation_importance.png)

Shuffling a column and measuring the drop in ROC-AUC shows how much the model relies on it. Credit_History dominates (drop 0.2100), far ahead of LoanAmount (0.0341), ApplicantIncome (0.0112) and CoapplicantIncome (0.0102). Property_Area has no bar because it was removed from the model. Self_Employed is slightly below zero, meaning it does not help. The Credit_History coefficient corresponds to an odds ratio of about 42.

### Confidence and missing Credit_History

Out-of-fold scores on the training data, by score band:

| Score band | Applicants | Actually approved |
| --- | --- | --- |
| up to 0.3 | 68 | 10.3% |
| 0.3 to 0.5 | 54 | 79.6% |
| 0.5 to 0.7 | 277 | 78.3% |
| 0.7 to 1.0 | 92 | 76.1% |

No band above 0.5 is more reliable than the others, so a "high confidence, approve automatically" cutoff was **not** adopted. The scores are not true probabilities, because `class_weight="balanced"` changes their scale.

On the training data the model was wrong for 16 of 43 applicants with a missing Credit_History (37%). The tool therefore returns **MANUAL REVIEW** for them instead of a decision.

## Fairness Check

Policy comparison on training out-of-fold predictions (a fixed C=1 model is used for all three policies, so their thresholds differ from the final model). The gap columns show the largest difference between groups in the share of good applicants who were rejected.

| Policy | Threshold | ROC-AUC | Cost | Gap Property_Area | Gap Education |
| --- | --- | --- | --- | --- | --- |
| A: all features | 0.72 | 0.7240 | 277 | 0.423 | 0.233 |
| B: Property_Area removed | 0.59 | 0.6969 | 277 | 0.023 | 0.018 |
| C: all features, threshold 0.5 | 0.50 | 0.7240 | 286 | 0.026 | 0.008 |

Policy A looks best on score, but it rejects far more good applicants in some areas, so Property_Area works as a proxy for unfair treatment. It was removed (Policy B), which keeps the same cost with small gaps.

For the final model, the share of good applicants who were rejected is between 0.034 and 0.082 across the groups of Gender, Married, Property_Area and Education (groups with only a handful of good applicants are ignored). Female applicants show 0.082 against 0.037 for male applicants, but that is based on only 61 good female applicants, so the difference is uncertain.

## Limitations

- **The model adds almost nothing over a one-line rule** on this data. A client should not pay for machine learning here without more informative features.
- **The test set was seen more than once** while building the project (policy comparison and threshold checks). The test numbers are slightly optimistic and are not a clean one-shot estimate.
- **The 3:1 cost ratio is an assumption.** The best threshold moves from 0.33 to 0.81 as the ratio changes.
- **Small data:** 614 rows, 123 in the test set and only 38 rejected applicants in it. The confidence intervals are wide.
- **Practice dataset** with unknown origin and license. It is not real bank data. Do not use this model to make real lending decisions.
- **Fairness checks are limited.** They cover four columns on training out-of-fold predictions with small groups. Removing Property_Area removes one proxy, not every possible one.
- **Scores are not probabilities.**
- Inputs outside the training range (for example an income of 500000) get a warning, but rare combinations of ordinary values are not detected.

## Installation

Tested on Windows with Python 3.13.1 and PowerShell.

```powershell
git clone https://github.com/Charan-Code600/Loan-Approval-Predictor.git
cd Loan-Approval-Predictor
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
mkdir data
```

Download `train_u6lujuX_CVtuZ9i.csv` from [Kaggle](https://www.kaggle.com/datasets/altruistdelhite04/loan-prediction-problem-dataset) and place it in the `data` folder, so the path is `data\train_u6lujuX_CVtuZ9i.csv`.

## Usage

```powershell
python main.py
```

```text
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
```

Run option 1 first: it trains the final model, saves it to `models/loan_model.joblib` and prints the test result. Options 2, 3, 6, 7, 8 and 9 need that saved model.

Example (option 2: Dependents 0, Education Graduate, Self employed No, applicant income 5000, coapplicant income 1500, loan amount 120, loan term 360, credit history 1):

```text
  Decision: APPROVE
  Model score (not a true probability): 0.695 | threshold: 0.41
  Reason: Score is at or above the threshold. The model cannot tell good and bad loans apart among applicants with a good credit history, so a normal credit review is still needed.
```

An applicant with a missing Credit_History gets `MANUAL REVIEW`. Inputs are validated: a wrong value such as `Phd` for Education is

