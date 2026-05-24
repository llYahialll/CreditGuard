from pathlib import Path
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight


PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_DIR / "data" / "LC_loans_granting_model_dataset.csv"
ARTIFACT_DIR = PROJECT_DIR / "artifacts"
RANDOM_STATE = 42

NUMERIC_FEATURES = [
    "revenue",
    "dti_n",
    "loan_amnt",
    "fico_n",
    "experience_c",
    "issue_year",
    "issue_month",
]
CATEGORICAL_FEATURES = [
    "emp_length",
    "purpose",
    "home_ownership_n",
    "addr_state",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "Default"


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the loan data and create simple application-time date features."""
    df = pd.read_csv(path, low_memory=False)
    issue_date = pd.to_datetime(df["issue_d"], format="%b-%Y", errors="coerce")
    df["issue_year"] = issue_date.dt.year
    df["issue_month"] = issue_date.dt.month
    return df


def make_preprocessor() -> ColumnTransformer:
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_FEATURES),
            ("cat", categorical_pipe, CATEGORICAL_FEATURES),
        ]
    )


def get_models() -> dict:
    return {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced",
            max_iter=500,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=80,
            max_depth=12,
            min_samples_leaf=50,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "Gradient Boosting": HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.08,
            max_leaf_nodes=31,
            l2_regularization=0.1,
            random_state=RANDOM_STATE,
        ),
    }


def best_threshold_for_f1(y_true: pd.Series, probabilities: np.ndarray) -> tuple[float, float]:
    thresholds = np.arange(0.10, 0.81, 0.01)
    scores = [f1_score(y_true, probabilities >= t, zero_division=0) for t in thresholds]
    best_idx = int(np.argmax(scores))
    return float(thresholds[best_idx]), float(scores[best_idx])


def evaluate_model(y_true: pd.Series, probabilities: np.ndarray, threshold: float) -> dict:
    predictions = (probabilities >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "confusion_matrix": confusion_matrix(y_true, predictions).tolist(),
        "classification_report": classification_report(
            y_true,
            predictions,
            target_names=["Non-default", "Default"],
            zero_division=0,
        ),
    }


def get_feature_names(model: Pipeline) -> list[str]:
    preprocessor = model.named_steps["preprocess"]
    names = list(NUMERIC_FEATURES)
    encoder = preprocessor.named_transformers_["cat"].named_steps["onehot"]
    names.extend(encoder.get_feature_names_out(CATEGORICAL_FEATURES).tolist())
    return names


def save_feature_importance(best_name: str, best_model: Pipeline, X_valid: pd.DataFrame, y_valid: pd.Series) -> None:
    feature_names = get_feature_names(best_model)
    estimator = best_model.named_steps["model"]

    if hasattr(estimator, "feature_importances_"):
        values = estimator.feature_importances_
    elif hasattr(estimator, "coef_"):
        values = np.abs(estimator.coef_[0])
    else:
        # Permutation importance works for models without native importances.
        sample_size = min(5000, len(X_valid))
        sample = X_valid.sample(sample_size, random_state=RANDOM_STATE)
        sample_y = y_valid.loc[sample.index]
        result = permutation_importance(
            best_model,
            sample,
            sample_y,
            scoring="f1",
            n_repeats=3,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        feature_names = FEATURES
        values = result.importances_mean

    importance = (
        pd.DataFrame({"feature": feature_names, "importance": values})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    importance.to_csv(ARTIFACT_DIR / "feature_importance.csv", index=False)
    print(f"\nTop features for {best_name}:")
    print(importance.head(15).to_string(index=False))


def main() -> None:
    ARTIFACT_DIR.mkdir(exist_ok=True)

    df = load_data()
    df = df[FEATURES + [TARGET]].copy()

    # A sample keeps classroom demos quick. Set TRAIN_SAMPLE_SIZE=0 to use all rows.
    sample_size = int(os.getenv("TRAIN_SAMPLE_SIZE", "200000"))
    if sample_size > 0 and len(df) > sample_size:
        df = df.sample(sample_size, random_state=RANDOM_STATE).reset_index(drop=True)

    X = df[FEATURES]
    y = df[TARGET].astype(int)

    X_train, X_valid, y_train, y_valid = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    print(f"Training rows: {len(X_train):,}")
    print(f"Validation rows: {len(X_valid):,}")
    print(f"Default rate: {y.mean():.2%}")

    results = {}
    fitted_models = {}

    for name, estimator in get_models().items():
        print(f"\nTraining {name}...")
        model = Pipeline(
            steps=[
                ("preprocess", make_preprocessor()),
                ("model", estimator),
            ]
        )

        fit_kwargs = {}
        if name == "Gradient Boosting":
            fit_kwargs["model__sample_weight"] = compute_sample_weight("balanced", y_train)

        model.fit(X_train, y_train, **fit_kwargs)
        probabilities = model.predict_proba(X_valid)[:, 1]
        tuned_threshold, _ = best_threshold_for_f1(y_valid, probabilities)
        metrics = evaluate_model(y_valid, probabilities, tuned_threshold)
        metrics["default_threshold_metrics"] = evaluate_model(y_valid, probabilities, 0.50)

        results[name] = metrics
        fitted_models[name] = model
        print(
            f"{name}: F1={metrics['f1']:.3f}, Recall={metrics['recall']:.3f}, "
            f"ROC-AUC={metrics['roc_auc']:.3f}, threshold={metrics['threshold']:.2f}"
        )

    best_name = max(results, key=lambda model_name: results[model_name]["f1"])
    best_model = fitted_models[best_name]
    best_threshold = results[best_name]["threshold"]

    categorical_choices = {
        col: sorted([str(v) for v in X[col].dropna().unique().tolist()])
        for col in CATEGORICAL_FEATURES
    }

    artifact = {
        "model": best_model,
        "threshold": best_threshold,
        "model_name": best_name,
        "features": FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "categorical_choices": categorical_choices,
        "metrics": results,
    }

    joblib.dump(artifact, ARTIFACT_DIR / "best_credit_default_model.joblib")
    with open(ARTIFACT_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    save_feature_importance(best_name, best_model, X_valid, y_valid)

    print(f"\nBest model: {best_name}")
    print(f"Saved model: {ARTIFACT_DIR / 'best_credit_default_model.joblib'}")
    print(f"Saved metrics: {ARTIFACT_DIR / 'metrics.json'}")


if __name__ == "__main__":
    main()
