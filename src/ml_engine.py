"""Machine Learning predictive modeling engine for Gen Z Purchase Intention."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_loader import FEATURE_LABELS

NUMERIC_FEATURES = [
    "Brand_Content_Interaction",
    "Regularly_Engage_With_Product_Content",
    "Social_Media_Product_Discovery",
    "User_Reviews_Influence",
    "Influencer_Influence",
    "Trends_Influence",
    "Product_Information_Usefulness",
    "Recommendation_Credibility_Trust",
    "External_Information_Comparison",
    "Overall_Social_Media_Influence",
    "Daily_Time_Numeric",
]

CATEGORICAL_FEATURES = [
    "Most_Used_Platform",
    "Age_Group",
    "Gender",
]


def _build_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )


def train_and_evaluate_models(df: pd.DataFrame, random_state: int = 42) -> dict[str, Any]:
    """Train regression & classification models to predict Gen Z purchase intention."""
    num_cols = [
        c for c in NUMERIC_FEATURES
        if c in df.columns and pd.api.types.is_numeric_dtype(df[c])
    ]
    cat_cols = [c for c in CATEGORICAL_FEATURES if c in df.columns]
    all_cols = num_cols + cat_cols

    clean = df[all_cols + ["Purchase_Intention_Score", "High_Purchase_Intention"]].dropna()
    if len(clean) < 40:
        return {"error": "Insufficient rows (need at least 40) to train ML models."}

    X = clean[all_cols]
    y_reg = clean["Purchase_Intention_Score"].astype(float)
    y_clf = clean["High_Purchase_Intention"].astype(int)

    X_train, X_test, y_reg_train, y_reg_test, y_clf_train, y_clf_test = train_test_split(
        X, y_reg, y_clf, test_size=0.2, random_state=random_state, stratify=y_clf
    )

    # --- Regression Models ---
    reg_models = {
        "Ridge Regression": Ridge(alpha=1.0),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=150, max_depth=8, random_state=random_state
        ),
        "Gradient Boosting Regressor": GradientBoostingRegressor(
            n_estimators=120, max_depth=4, learning_rate=0.06, random_state=random_state
        ),
    }

    reg_results = []
    reg_pipelines: dict[str, Pipeline] = {}
    kf = KFold(n_splits=5, shuffle=True, random_state=random_state)

    for name, est in reg_models.items():
        pipe = Pipeline([("prep", _build_preprocessor(num_cols, cat_cols)), ("model", est)])
        cv_r2 = cross_val_score(pipe, X_train, y_reg_train, cv=kf, scoring="r2").mean()
        pipe.fit(X_train, y_reg_train)
        preds = pipe.predict(X_test)
        reg_pipelines[name] = pipe
        reg_results.append(
            {
                "Model": name,
                "Test R²": round(float(r2_score(y_reg_test, preds)), 4),
                "5-Fold CV R²": round(float(cv_r2), 4),
                "RMSE": round(float(np.sqrt(mean_squared_error(y_reg_test, preds))), 4),
                "MAE": round(float(mean_absolute_error(y_reg_test, preds)), 4),
            }
        )

    reg_df = pd.DataFrame(reg_results).sort_values("Test R²", ascending=False).reset_index(drop=True)
    best_reg_name = reg_df.iloc[0]["Model"]
    best_reg_pipe = reg_pipelines[best_reg_name]

    # Permutation importance on original input features for interpretability
    perm = permutation_importance(
        best_reg_pipe, X_test, y_reg_test, n_repeats=10, random_state=random_state, scoring="r2"
    )
    importance_df = pd.DataFrame(
        {
            "Feature": [FEATURE_LABELS.get(c, c.replace("_", " ")) for c in all_cols],
            "Raw_Column": all_cols,
            "Importance": np.maximum(perm.importances_mean, 0.0),
            "Std": perm.importances_std,
        }
    ).sort_values("Importance", ascending=False).reset_index(drop=True)

    # --- Classification Models (High Purchase Intention: Score >= 4) ---
    clf_models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=random_state),
        "Random Forest Classifier": RandomForestClassifier(
            n_estimators=150, max_depth=8, random_state=random_state
        ),
        "Gradient Boosting Classifier": GradientBoostingClassifier(
            n_estimators=120, max_depth=4, learning_rate=0.06, random_state=random_state
        ),
    }

    clf_results = []
    clf_pipelines: dict[str, Pipeline] = {}
    roc_curves: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)

    for name, est in clf_models.items():
        pipe = Pipeline([("prep", _build_preprocessor(num_cols, cat_cols)), ("model", est)])
        cv_auc = cross_val_score(pipe, X_train, y_clf_train, cv=skf, scoring="roc_auc").mean()
        pipe.fit(X_train, y_clf_train)
        preds = pipe.predict(X_test)
        probs = pipe.predict_proba(X_test)[:, 1]
        auc = float(roc_auc_score(y_clf_test, probs))
        fpr, tpr, _ = roc_curve(y_clf_test, probs)
        roc_curves[name] = (fpr, tpr, auc)
        clf_pipelines[name] = pipe
        clf_results.append(
            {
                "Model": name,
                "Test Accuracy": round(float(accuracy_score(y_clf_test, preds)), 4),
                "F1-Score": round(float(f1_score(y_clf_test, preds)), 4),
                "ROC-AUC": round(auc, 4),
                "5-Fold CV AUC": round(float(cv_auc), 4),
            }
        )

    clf_df = pd.DataFrame(clf_results).sort_values("ROC-AUC", ascending=False).reset_index(drop=True)
    best_clf_name = clf_df.iloc[0]["Model"]
    best_clf_pipe = clf_pipelines[best_clf_name]
    cm = confusion_matrix(y_clf_test, best_clf_pipe.predict(X_test))

    return {
        "n_train": len(X_train),
        "n_test": len(X_test),
        "reg_results": reg_df,
        "best_reg_name": best_reg_name,
        "best_reg_pipe": best_reg_pipe,
        "y_reg_test": y_reg_test.to_numpy(),
        "y_reg_pred": best_reg_pipe.predict(X_test),
        "importance_df": importance_df,
        "clf_results": clf_df,
        "best_clf_name": best_clf_name,
        "best_clf_pipe": best_clf_pipe,
        "roc_curves": roc_curves,
        "confusion_matrix": cm,
        "feature_cols": all_cols,
    }


def predict_single_consumer(
    reg_pipe: Pipeline,
    clf_pipe: Pipeline,
    input_dict: dict[str, Any],
) -> dict[str, float]:
    """Predict purchase intention score and high-intent probability for a single profile."""
    row = pd.DataFrame([input_dict])
    pred_score = float(np.clip(reg_pipe.predict(row)[0], 1.0, 5.0))
    high_intent_prob = float(clf_pipe.predict_proba(row)[0, 1])
    return {
        "predicted_score": round(pred_score, 2),
        "high_intent_probability": round(high_intent_prob * 100.0, 1),
    }


def explain_single_prediction(
    reg_pipe: Pipeline,
    df: pd.DataFrame,
    input_dict: dict[str, Any],
) -> pd.DataFrame:
    """Compute local sensitivity (one-at-a-time delta vs. dataset baseline) for explainability."""
    baseline: dict[str, Any] = {}
    for col in NUMERIC_FEATURES:
        if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
            baseline[col] = float(df[col].median())
    for col in CATEGORICAL_FEATURES:
        if col in df.columns:
            baseline[col] = str(df[col].mode().iloc[0])

    base_row = pd.DataFrame([baseline])
    base_pred = float(np.clip(reg_pipe.predict(base_row)[0], 1.0, 5.0))

    rows = []
    for col in NUMERIC_FEATURES:
        if col not in input_dict or col not in baseline:
            continue
        perturbed = baseline.copy()
        perturbed[col] = input_dict[col]
        new_pred = float(np.clip(reg_pipe.predict(pd.DataFrame([perturbed]))[0], 1.0, 5.0))
        delta = new_pred - base_pred
        rows.append(
            {
                "Driver": FEATURE_LABELS.get(col, col.replace("_", " ")),
                "Your Input": input_dict[col],
                "Cohort Median": round(float(baseline[col]), 1),
                "Impact on Score": round(delta, 3),
            }
        )

    out = pd.DataFrame(rows)
    out["AbsImpact"] = out["Impact on Score"].abs()
    out = out.sort_values("AbsImpact", ascending=False).drop(columns=["AbsImpact"]).reset_index(drop=True)
    return out
