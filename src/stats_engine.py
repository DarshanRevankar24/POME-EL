"""Statistical analysis engine for engagement, trust, and purchase intention."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from src.data_loader import FEATURE_LABELS, LIKERT_COLUMNS


def compute_correlation_matrix(
    df: pd.DataFrame, method: str = "spearman"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute correlation matrix and corresponding p-value matrix for Likert metrics."""
    cols = [c for c in LIKERT_COLUMNS if c in df.columns]
    n = len(cols)
    corr_mat = pd.DataFrame(np.eye(n), index=cols, columns=cols)
    pval_mat = pd.DataFrame(np.zeros((n, n)), index=cols, columns=cols)

    if len(df) < 3:
        return corr_mat, pval_mat

    for i in range(n):
        for j in range(i + 1, n):
            x = df[cols[i]].to_numpy(dtype=float)
            y = df[cols[j]].to_numpy(dtype=float)
            if method == "pearson":
                r, p = stats.pearsonr(x, y)
            else:
                r, p = stats.spearmanr(x, y)
            corr_mat.iloc[i, j] = corr_mat.iloc[j, i] = float(r)
            pval_mat.iloc[i, j] = pval_mat.iloc[j, i] = float(p)

    return corr_mat, pval_mat


def run_group_comparison_tests(
    df: pd.DataFrame, target: str = "Purchase_Intention_Score"
) -> pd.DataFrame:
    """Run Kruskal-Wallis / Mann-Whitney U and One-way ANOVA across demographic & usage groups."""
    group_cols = [
        ("Most_Used_Platform", "Platform"),
        ("Age_Group", "Age Group"),
        ("Daily_Social_Media_Time", "Daily Usage Time"),
        ("Gender", "Gender"),
    ]
    rows: list[dict[str, Any]] = []

    for col, label in group_cols:
        if col not in df.columns:
            continue
        groups = [
            grp[target].dropna().to_numpy(dtype=float)
            for _, grp in df.groupby(col, observed=True)
            if len(grp) >= 2
        ]
        if len(groups) < 2:
            continue

        if len(groups) == 2:
            stat_np, p_np = stats.mannwhitneyu(groups[0], groups[1], alternative="two-sided")
            test_name = "Mann-Whitney U"
        else:
            stat_np, p_np = stats.kruskal(*groups)
            test_name = "Kruskal-Wallis H"

        f_stat, p_anova = stats.f_oneway(*groups)

        rows.append(
            {
                "Grouping Factor": label,
                "Non-Parametric Test": test_name,
                "Test Statistic": round(float(stat_np), 3),
                "p-value (Non-Param)": float(p_np),
                "ANOVA F-Stat": round(float(f_stat), 3),
                "p-value (ANOVA)": float(p_anova),
                "Significant (α=0.05)": "Yes" if p_np < 0.05 else "No",
            }
        )

    return pd.DataFrame(rows)


def run_chi_square_tests(df: pd.DataFrame) -> pd.DataFrame:
    """Run Chi-Square tests of independence between categorical usage and purchase outcomes."""
    pairs = [
        ("Most_Used_Platform", "Purchased_Due_To_Social_Media", "Platform vs. Social Media Purchase Freq."),
        ("Daily_Social_Media_Time", "Purchased_Due_To_Social_Media", "Daily Time vs. Social Media Purchase Freq."),
        ("Age_Group", "Most_Used_Platform", "Age Group vs. Most Used Platform"),
        ("Trust_Tier", "High_Purchase_Intention", "Trust Tier vs. High Purchase Intention"),
        ("Engagement_Tier", "High_Purchase_Intention", "Engagement Tier vs. High Purchase Intention"),
    ]
    rows: list[dict[str, Any]] = []
    for col_a, col_b, desc in pairs:
        if col_a not in df.columns or col_b not in df.columns:
            continue
        ct = pd.crosstab(df[col_a], df[col_b])
        if ct.shape[0] < 2 or ct.shape[1] < 2:
            continue
        chi2, p, dof, _ = stats.chi2_contingency(ct)
        n = ct.to_numpy().sum()
        min_dim = min(ct.shape) - 1
        cramers_v = float(np.sqrt(chi2 / (n * min_dim))) if n > 0 and min_dim > 0 else 0.0
        rows.append(
            {
                "Hypothesis Pair": desc,
                "Chi-Square (χ²)": round(float(chi2), 3),
                "df": int(dof),
                "p-value": float(p),
                "Cramér's V": round(cramers_v, 3),
                "Significant (α=0.05)": "Yes" if p < 0.05 else "No",
            }
        )
    return pd.DataFrame(rows)


def run_ols_regression(
    df: pd.DataFrame,
    target: str = "Purchase_Intention_Score",
    predictors: list[str] | None = None,
) -> dict[str, Any]:
    """Fit an OLS multiple linear regression using NumPy/SciPy and return coefficients & fit stats."""
    if predictors is None:
        predictors = [
            "Regularly_Engage_With_Product_Content",
            "Social_Media_Product_Discovery",
            "User_Reviews_Influence",
            "Influencer_Influence",
            "Trends_Influence",
            "Product_Information_Usefulness",
            "Recommendation_Credibility_Trust",
            "External_Information_Comparison",
            "Overall_Social_Media_Influence",
        ]

    available = [p for p in predictors if p in df.columns]
    clean = df[available + [target]].dropna()
    n, k = len(clean), len(available)

    if n <= k + 2:
        return {"error": "Not enough observations for OLS regression.", "summary_df": pd.DataFrame()}

    X_raw = clean[available].to_numpy(dtype=float)
    y = clean[target].to_numpy(dtype=float)
    X = np.column_stack([np.ones(n), X_raw])

    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    y_pred = X @ beta
    residuals = y - y_pred

    ss_res = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / (n - k - 1)
    rmse = float(np.sqrt(ss_res / n))

    mse = ss_res / (n - k - 1)
    cov_beta = mse * np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.maximum(np.diag(cov_beta), 1e-12))
    t_stats = beta / se
    p_vals = 2.0 * (1.0 - stats.t.cdf(np.abs(t_stats), df=n - k - 1))

    # Standardized beta weights (excluding intercept)
    y_std = np.std(y, ddof=1)
    x_stds = np.std(X_raw, axis=0, ddof=1)
    std_betas = [np.nan] + [
        float(beta[i + 1] * (x_stds[i] / y_std)) if y_std > 0 else 0.0
        for i in range(k)
    ]

    names = ["Intercept"] + [FEATURE_LABELS.get(c, c) for c in available]
    summary_df = pd.DataFrame(
        {
            "Predictor": names,
            "Coefficient (β)": np.round(beta, 4),
            "Std. Error": np.round(se, 4),
            "Std. Beta": [round(b, 4) if not np.isnan(b) else None for b in std_betas],
            "t-Statistic": np.round(t_stats, 3),
            "p-value": np.round(p_vals, 5),
            "Significant": ["Yes" if p < 0.05 else "No" for p in p_vals],
        }
    )

    return {
        "n": n,
        "r2": round(r2, 4),
        "adj_r2": round(adj_r2, 4),
        "rmse": round(rmse, 4),
        "summary_df": summary_df,
    }
