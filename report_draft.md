# Short Report Draft: CreditGuard

## 1. Introduction

Credit default prediction is an important machine learning problem in financial decision-making. The goal of CreditGuard is to build a binary classification model and decision-support web app that predicts whether a loan applicant is likely to default. A good model can help lenders identify high-risk applicants before granting a loan.

## 2. Dataset

The dataset used is `LC_loans_granting_model_dataset.csv`. The target variable is `Default`, where:

- `0` means the loan was fully paid or non-default.
- `1` means the loan defaulted or was charged off.

The dataset contains applicant and loan information such as income, debt-to-income ratio, loan amount, FICO score, employment length, loan purpose, home ownership, and state.

## 3. Data Preprocessing

Only features available at loan application time were used. The model excluded identifiers and text-heavy fields such as `id`, `title`, and `desc`. The issue date was converted into `issue_year` and `issue_month`.

Missing numeric values were handled using median imputation. Missing categorical values were handled using most-frequent imputation. Categorical variables were converted to numeric form using one-hot encoding. Numeric variables were scaled for the Logistic Regression model.

## 4. Class Imbalance

The target variable is imbalanced because non-default loans are more common than default loans. To handle this, class weights were used for Logistic Regression and Random Forest. Balanced sample weights were used for Gradient Boosting. The probability threshold was also tuned to improve the F1-score for the default class.

## 5. Models Trained

Three machine learning models were trained and compared:

- Logistic Regression
- Random Forest
- Gradient Boosting

The models were evaluated using accuracy, precision, recall, F1-score, ROC-AUC, confusion matrix, and classification report.

## 6. Evaluation

Accuracy shows the overall percentage of correct predictions. Precision measures how many predicted defaults were actually defaults. Recall measures how many real defaults were detected by the model. F1-score balances precision and recall, which is useful for imbalanced classification. ROC-AUC measures how well the model separates default and non-default loans across thresholds.

The best model was selected based on the tuned F1-score because detecting defaults is more important than simply maximizing overall accuracy.

Using a 200,000-row sample for faster training, the best model was Gradient Boosting. It achieved an accuracy of 0.635, precision of 0.296, recall of 0.611, F1-score of 0.399, and ROC-AUC of 0.673 on the validation set. Although the precision is modest, the model identifies a meaningful share of default cases, which is useful for a risk-screening tool.

## 7. Feature Importance

Feature importance was used to understand which variables influenced the predictions most. Important features may include FICO score, debt-to-income ratio, loan amount, income, loan purpose, and employment length. This helps make the model easier to explain during presentation.

The strongest features in the trained model were loan amount, FICO score, debt-to-income ratio, revenue, and issue year.

## 8. Streamlit Demo

A professional Streamlit application was created. The user enters applicant information and the application returns:

- Low Risk or High Risk
- Probability of default
- A recommendation

The upgraded app also includes Medium Risk cases, simple explainability, batch CSV scoring, a PDF report button, and a model information page. This makes the model easier to demonstrate as a practical decision-support product without unnecessary extra pages.

## 9. Conclusion

This project shows how machine learning can support credit risk assessment. The workflow includes exploratory data analysis, preprocessing, model training, evaluation, imbalance handling, feature importance, model saving, and deployment through a Streamlit application. The model should be used as a decision-support tool and not as the only basis for approving or rejecting a loan.
