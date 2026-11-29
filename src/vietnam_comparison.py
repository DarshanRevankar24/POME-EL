"""Cross-country comparative analysis: Primary Gen Z Survey vs. Vietnam S-Commerce Survey."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

VIETNAM_DATA_PATH = (
    Path(__file__).resolve().parent.parent
    / "Social Commerce Adoption Factors among Gen Z Unive"
    / "Social Commerce Adoption Factors among Gen Z Unive"
    / "S-COMMERCE_GenZ_UniversityStudent_757_DIB.csv"
)

GENDER_MAP = {1: "Male", 2: "Female", 3: "Other"}
AREA_MAP = {1: "Urban", 2: "Suburban", 3: "Rural"}
FREQ_MAP = {1: "Daily", 2: "Weekly", 3: "Monthly", 4: "Rarely"}
INCOME_MAP = {
    1: "< $100",
    2: "$100–$199",
    3: "$200–$299",
    4: "$300–$399",
    5: "$400+",
}


def load_vietnam_data(filepath: str | Path = VIETNAM_DATA_PATH) -> pd.DataFrame:
    """Load the Vietnam Gen Z S-Commerce dataset (n=757) and compute construct composites."""
    df = pd.read_csv(filepath)
    out = df.copy()

    out["Gender_Label"] = out["Gender"].map(GENDER_MAP).fillna("Other")
    out["Area_Label"] = out["Area"].map(AREA_MAP).fillna("Urban")
    out["Frequency_Label"] = out["Frequently"].map(FREQ_MAP).fillna("Daily")
    out["Income_Label"] = out["Income"].map(INCOME_MAP).fillna("< $100")

    # Composite constructs (1-5 Likert means)
    out["PU_Usefulness"] = out[["PU1", "PU2", "PU3", "PU4"]].mean(axis=1)
    out["PEU_EaseOfUse"] = out[["PEU1", "PEU2", "PEU3", "PEU4"]].mean(axis=1)
    out["FSC_Familiarity"] = out[["FSC1", "FSC2", "FSC3"]].mean(axis=1)
    out["SP_SocialPresence"] = out[["SP1", "SP2", "SP3", "SP4"]].mean(axis=1)
    out["TP_Trust"] = out[["TP1", "TP2", "TP3"]].mean(axis=1)
    out["IB_PurchaseIntention"] = out[["IB1", "IB2", "IB3", "IB4"]].mean(axis=1)
    out["AUB_ActualUsage"] = out[["AUB1", "AUB2", "AUB3", "AUB4"]].mean(axis=1)
    out["High_Intent_VN"] = (out["IB_PurchaseIntention"] >= 4.0).astype(int)

    return out


def compare_country_constructs(
    primary_df: pd.DataFrame, vn_df: pd.DataFrame
) -> pd.DataFrame:
    """Compare harmonized 1-5 constructs between Primary Cohort and Vietnam Cohort."""
    mappings = [
        (
            "Information / Platform Usefulness",
            "Product_Information_Usefulness",
            "PU_Usefulness",
        ),
        (
            "Social Engagement / Presence",
            "Engagement_Index",
            "SP_SocialPresence",
        ),
        (
            "Platform & Recommendation Trust",
            "Recommendation_Credibility_Trust",
            "TP_Trust",
        ),
        (
            "Purchase Intention",
            "Purchase_Intention_Score",
            "IB_PurchaseIntention",
        ),
    ]

    rows: list[dict[str, Any]] = []
    for label, p_col, v_col in mappings:
        if p_col not in primary_df.columns or v_col not in vn_df.columns:
            continue
        p_vals = primary_df[p_col].dropna().to_numpy(dtype=float)
        v_vals = vn_df[v_col].dropna().to_numpy(dtype=float)
        if len(p_vals) < 3 or len(v_vals) < 3:
            continue

        u_stat, p_val = stats.mannwhitneyu(p_vals, v_vals, alternative="two-sided")
        rows.append(
            {
                "Harmonized Construct": label,
                "Primary Cohort Mean": round(float(np.mean(p_vals)), 3),
                "Vietnam Cohort Mean": round(float(np.mean(v_vals)), 3),
                "Difference (VN - Primary)": round(float(np.mean(v_vals) - np.mean(p_vals)), 3),
                "Mann-Whitney p-value": float(p_val),
                "Statistically Different (α=0.05)": "Yes" if p_val < 0.05 else "No",
            }
        )
    return pd.DataFrame(rows)


def analyze_vietnam_drivers(vn_df: pd.DataFrame) -> dict[str, Any]:
    """Compute Spearman correlations and OLS regression predicting Purchase Intention (IB) in Vietnam."""
    predictors = [
        "TP_Trust",
        "PU_Usefulness",
        "PEU_EaseOfUse",
        "FSC_Familiarity",
        "SP_SocialPresence",
    ]
    pretty = {
        "TP_Trust": "Trust in Platform (TP)",
        "PU_Usefulness": "Perceived Usefulness (PU)",
        "PEU_EaseOfUse": "Ease of Use (PEU)",
        "FSC_Familiarity": "Social Commerce Familiarity (FSC)",
        "SP_SocialPresence": "Social Presence & Interaction (SP)",
    }

    corr_rows = []
    for col in predictors:
        r, p = stats.spearmanr(vn_df[col], vn_df["IB_PurchaseIntention"])
        corr_rows.append(
            {
                "Construct": pretty[col],
                "Mean (1-5)": round(float(vn_df[col].mean()), 3),
                "Spearman ρ w/ Purchase Intention": round(float(r), 4),
                "p-value": float(p),
            }
        )
    corr_df = pd.DataFrame(corr_rows).sort_values(
        "Spearman ρ w/ Purchase Intention", ascending=False
    ).reset_index(drop=True)

    # OLS Regression
    X_raw = vn_df[predictors].to_numpy(dtype=float)
    y = vn_df["IB_PurchaseIntention"].to_numpy(dtype=float)
    n, k = len(y), len(predictors)
    X = np.column_stack([np.ones(n), X_raw])
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    y_pred = X @ beta
    ss_res = float(np.sum((y - y_pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    mse = ss_res / (n - k - 1)
    se = np.sqrt(np.maximum(np.diag(mse * np.linalg.pinv(X.T @ X)), 1e-12))
    t_stats = beta / se
    p_vals = 2.0 * (1.0 - stats.t.cdf(np.abs(t_stats), df=n - k - 1))

    ols_df = pd.DataFrame(
        {
            "Predictor": ["Intercept"] + [pretty[p] for p in predictors],
            "Coefficient (β)": np.round(beta, 4),
            "t-Statistic": np.round(t_stats, 3),
            "p-value": np.round(p_vals, 5),
            "Significant": ["Yes" if p < 0.05 else "No" for p in p_vals],
        }
    )

    return {
        "n": n,
        "r2": round(r2, 4),
        "corr_df": corr_df,
        "ols_df": ols_df,
    }
