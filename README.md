# CreditGuard

CreditGuard is a Streamlit credit risk decision-support demo. It predicts whether a loan applicant is likely to default and presents the result in a clean, business-friendly web app.

Target variable:

- `0` = fully paid / non-default
- `1` = default / charged off

The trained model uses only fields that are available at loan application time. Columns such as `id`, `title`, `desc`, and the target itself are excluded from modeling to keep the workflow simple and reduce leakage risk.

## Project Structure

```text
data/
  LC_loans_granting_model_dataset.csv
examples/
  creditguard_batch_example.csv
notebooks/
  Credit_Default_Prediction.ipynb
src/
  train_model.py
artifacts/
  best_credit_default_model.joblib
  metrics.json
  feature_importance.csv
streamlit_app.py
README.md
report_draft.md
requirements.txt
```

## Streamlit App Features

The CreditGuard app includes:

- Applicant input form
- Default probability
- Low, Medium, and High risk levels
- Human-readable recommendation
- Simple explainability using feature importance and applicant risk notes
- Batch CSV scoring with downloadable results
- PDF credit risk report for one applicant
- Model information page with metrics, feature importance, leakage warning, fairness note, and human-review disclaimer

Important note: the app collects interest rate, full credit history length, and revolving utilization for reporting and review, but the current trained model does not directly use those fields because they were not present as model inputs in the training dataset. Retrain the model with those columns before treating them as predictive model features.

## Try the Demo

Single applicant example:

- Loan amount: `10000`
- Annual income: `65000`
- DTI ratio: `15`
- FICO score: `690`
- Interest rate: `12.5`
- Employment length: `10+ years`
- Home ownership: `MORTGAGE`
- Loan purpose: `debt_consolidation`
- Credit history length: `6`
- Revolving utilization: `35`
- State: `CA`

Batch scoring example:

- Upload [examples/creditguard_batch_example.csv](</C:/Users/JY/OneDrive/Documents/ML Mini Project/examples/creditguard_batch_example.csv>) in the `Batch Scoring` page.
- The app returns `applicant_id`, `default_probability`, `risk_level`, and `recommendation`.
- The same page includes a `Download Template` button if you want to create your own CSV.

Expected sample behavior from the current trained model:

| applicant_id | Approx. default probability | Risk level |
| --- | ---: | --- |
| APP-001 | 34.9% | Low Risk |
| APP-002 | 81.8% | High Risk |
| APP-003 | 15.4% | Low Risk |

## Features Used

Numeric features:

- `revenue`
- `dti_n`
- `loan_amnt`
- `fico_n`
- `experience_c`
- `issue_year`
- `issue_month`

Categorical features:

- `emp_length`
- `purpose`
- `home_ownership_n`
- `addr_state`

## Models Compared

- Logistic Regression with balanced class weights
- Random Forest with balanced class weights
- Gradient Boosting with balanced sample weights

The final saved model is selected using the best tuned F1-score on the validation set.

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Train the models and save the best model:

```bash
python src/train_model.py
```

By default, training uses a 200,000-row sample so the project runs quickly during class demos. To train on the full dataset, run:

```bash
set TRAIN_SAMPLE_SIZE=0
python src/train_model.py
```

Launch the Streamlit demo:

```bash
streamlit run streamlit_app.py
```

Then open:

```text
http://localhost:8501
```

## Deployment Notes

For Streamlit Community Cloud or another simple host, deploy these required files:

- `streamlit_app.py`
- `requirements.txt`
- `.streamlit/config.toml`
- `artifacts/best_credit_default_model.joblib`
- `artifacts/metrics.json`
- `artifacts/feature_importance.csv`
- `src/train_model.py` if you also want training code in the repo

The large raw CSV is ignored by `.gitignore` because the deployed app only needs the saved model artifacts.

## Outputs

The training script creates:

- `artifacts/best_credit_default_model.joblib`
- `artifacts/metrics.json`
- `artifacts/feature_importance.csv`

## Current Training Result

Using the default 200,000-row training sample, the best model was **Gradient Boosting**.

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.585 | 0.274 | 0.664 | 0.388 | 0.660 |
| Random Forest | 0.588 | 0.276 | 0.660 | 0.389 | 0.660 |
| Gradient Boosting | 0.635 | 0.296 | 0.611 | 0.399 | 0.673 |

The most important features in the saved model were `loan_amnt`, `fico_n`, `dti_n`, `revenue`, and `issue_year`.

## Notes on Class Imbalance

The default class is smaller than the non-default class, so the project handles imbalance using:

- `class_weight="balanced"` for Logistic Regression
- `class_weight="balanced_subsample"` for Random Forest
- balanced sample weights for Gradient Boosting
- threshold tuning to improve F1-score and recall for the default class

## Leakage Avoidance

The model does not use variables that would only be known after the loan outcome. It also avoids high-risk text fields such as `desc` and `title` in the baseline model, because free-text fields can be sparse, noisy, and harder to explain in a short class presentation.

## Governance Disclaimer

CreditGuard is a decision-support demo. It should not automatically approve or reject applicants. Final lending decisions should include human review, policy checks, documentation review, and compliance controls.
