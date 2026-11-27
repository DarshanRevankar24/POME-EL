"""Interactive Business Intelligence & Predictive Modeling Dashboard
Title: A Data-Driven Analysis and Predictive Modeling of Social Media Engagement
and Purchase Intention Among Gen Z Consumers.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data_loader import (
    AGE_GROUP_ORDER,
    DAILY_TIME_ORDER,
    FEATURE_LABELS,
    PURCHASE_FREQ_ORDER,
    filter_survey_data,
    load_survey_data,
)
from src.ml_engine import predict_single_consumer, train_and_evaluate_models
from src.recommender import BUSINESS_CATEGORIES, MARKETING_GOALS, generate_recommendations
from src.stats_engine import (
    compute_correlation_matrix,
    run_chi_square_tests,
    run_group_comparison_tests,
    run_ols_regression,
)

# ---------------------------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Gen Z Social Media & Purchase Intention Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .main-header {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 60%, #1e1b4b 100%);
        padding: 1.5rem 2rem;
        border-radius: 14px;
        color: #f8fafc;
        margin-bottom: 1.25rem;
        border: 1px solid rgba(148, 163, 184, 0.2);
    }
    .main-header h1 {
        font-size: 1.65rem;
        font-weight: 700;
        margin: 0 0 0.35rem 0;
        color: #ffffff;
    }
    .main-header p {
        font-size: 0.95rem;
        margin: 0;
        color: #cbd5e1;
    }
    .kpi-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
    }
    .kpi-label {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #64748b;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.65rem;
        font-weight: 700;
        color: #0f172a;
        line-height: 1.2;
    }
    .kpi-sub {
        font-size: 0.8rem;
        color: #475569;
        margin-top: 0.25rem;
    }
    .insight-box {
        background: #f8fafc;
        border-left: 4px solid #4f46e5;
        padding: 0.9rem 1.1rem;
        border-radius: 0 10px 10px 0;
        margin: 0.75rem 0;
        color: #1e293b;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

PLATFORM_COLORS = {
    "Instagram": "#E1306C",
    "YouTube": "#FF0000",
    "Facebook": "#1877F2",
    "X": "#1DA1F2",
    "Other": "#64748B",
}


@st.cache_data
def get_data():
    return load_survey_data()


@st.cache_data
def get_ml_results(df_hash_key: int, filtered_df: pd.DataFrame):
    return train_and_evaluate_models(filtered_df)


def render_kpi_card(label: str, value: str, sub: str) -> None:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Load Data & Sidebar Filters
# ---------------------------------------------------------------------------
raw_df, notice_df = get_data()

with st.sidebar:
    st.title("🎛️ Audience Filters")
    st.caption("Slice the Gen Z survey cohort dynamically across all charts and statistical tests.")

    sel_ages = st.multiselect(
        "Age Group",
        options=AGE_GROUP_ORDER,
        default=AGE_GROUP_ORDER,
    )
    sel_genders = st.multiselect(
        "Gender",
        options=sorted(raw_df["Gender"].unique().tolist()),
        default=sorted(raw_df["Gender"].unique().tolist()),
    )
    sel_platforms = st.multiselect(
        "Most Used Platform",
        options=raw_df["Most_Used_Platform"].value_counts().index.tolist(),
        default=raw_df["Most_Used_Platform"].value_counts().index.tolist(),
    )
    sel_times = st.multiselect(
        "Daily Social Media Time",
        options=DAILY_TIME_ORDER,
        default=DAILY_TIME_ORDER,
    )

    st.divider()
    st.markdown("**Dataset Provenance**")
    st.info(
        f"Loaded **{len(raw_df):,}** records from `consumer_social_media_survey.xlsx` "
        "(Synthetic Academic Simulation)."
    )

df = filter_survey_data(raw_df, sel_ages, sel_genders, sel_platforms, sel_times)

# ---------------------------------------------------------------------------
# Header & Top KPIs
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="main-header">
        <h1>📊 Social Media Engagement & Purchase Intention Among Gen Z Consumers</h1>
        <p>Data-Driven Analysis, Statistical Modeling, Machine Learning & Business Recommendation Framework</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if df.empty:
    st.warning("No respondents match your current sidebar filters. Please broaden your selection.")
    st.stop()

k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    render_kpi_card("Respondents", f"{len(df):,}", f"{len(df)/len(raw_df)*100:.1f}% of full cohort")
with k2:
    render_kpi_card(
        "Avg Purchase Intention",
        f"{df['Purchase_Intention_Score'].mean():.2f} / 5",
        f"{df['High_Purchase_Intention'].mean()*100:.1f}% High Intent (≥4)",
    )
with k3:
    render_kpi_card(
        "Avg Trust & Credibility",
        f"{df['Recommendation_Credibility_Trust'].mean():.2f} / 5",
        "Primary conversion driver",
    )
with k4:
    render_kpi_card(
        "Avg Engagement Index",
        f"{df['Engagement_Index'].mean():.2f} / 5",
        "Content engagement & discovery",
    )
with k5:
    top_plat = df["Most_Used_Platform"].value_counts().idxmax()
    top_plat_pct = df["Most_Used_Platform"].value_counts(normalize=True).max() * 100
    render_kpi_card("Top Platform", top_plat, f"{top_plat_pct:.1f}% primary share")

st.write("")

# ---------------------------------------------------------------------------
# Main Navigation Tabs (Aligned to the 6 Project Objectives)
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    [
        "1️⃣ Engagement & Platforms",
        "2️⃣ Content & Promotions",
        "3️⃣ Statistical & Trust Analysis",
        "4️⃣ ML Predictive Modeling",
        "5️⃣ Business Recommender",
        "6️⃣ Data & Methodology",
    ]
)

# ===========================================================================
# TAB 1: Engagement Patterns & Platform Discovery (Objective 1)
# ===========================================================================
with tab1:
    st.subheader("Objective 1: Social Media Engagement Patterns & Platform Discovery")
    st.caption(
        "Identify the platforms through which Gen Z consumers interact with and discover business products or services."
    )

    c1, c2 = st.columns(2)
    with c1:
        plat_counts = (
            df["Most_Used_Platform"]
            .value_counts()
            .rename_axis("Platform")
            .reset_index(name="Respondents")
        )
        fig_plat = px.bar(
            plat_counts,
            x="Platform",
            y="Respondents",
            color="Platform",
            color_discrete_map=PLATFORM_COLORS,
            text="Respondents",
            title="Primary Platform Distribution Among Gen Z",
        )
        fig_plat.update_layout(showlegend=False, height=380)
        st.plotly_chart(fig_plat, use_container_width=True)

    with c2:
        plat_perf = (
            df.groupby("Most_Used_Platform", as_index=False)
            .agg(
                Discovery=("Social_Media_Product_Discovery", "mean"),
                Regular_Engagement=("Regularly_Engage_With_Product_Content", "mean"),
                Purchase_Intention=("Purchase_Intention_Score", "mean"),
            )
            .melt(id_vars="Most_Used_Platform", var_name="Metric", value_name="Mean Score (1-5)")
        )
        fig_perf = px.bar(
            plat_perf,
            x="Most_Used_Platform",
            y="Mean Score (1-5)",
            color="Metric",
            barmode="group",
            title="Product Discovery, Engagement & Purchase Intention by Platform",
            color_discrete_sequence=["#6366f1", "#0ea5e9", "#10b981"],
        )
        fig_perf.update_layout(height=380, yaxis_range=[0, 5])
        st.plotly_chart(fig_perf, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        age_plat = pd.crosstab(df["Age_Group"], df["Most_Used_Platform"], normalize="index") * 100
        fig_heat = px.imshow(
            age_plat.round(1),
            text_auto=True,
            aspect="auto",
            color_continuous_scale="Blues",
            title="Platform Share (%) Across Gen Z Age Cohorts",
            labels={"x": "Platform", "y": "Age Group", "color": "Share (%)"},
        )
        fig_heat.update_layout(height=360)
        st.plotly_chart(fig_heat, use_container_width=True)

    with c4:
        time_intent = (
            df.groupby("Daily_Social_Media_Time", observed=True, as_index=False)
            .agg(
                Avg_Intention=("Purchase_Intention_Score", "mean"),
                Avg_Discovery=("Social_Media_Product_Discovery", "mean"),
                Count=("Full_Name", "count"),
            )
        )
        fig_time = px.line(
            time_intent,
            x="Daily_Social_Media_Time",
            y=["Avg_Intention", "Avg_Discovery"],
            markers=True,
            title="Daily Usage Duration vs. Discovery & Purchase Intention",
            labels={"value": "Mean Score (1-5)", "Daily_Social_Media_Time": "Daily Time"},
        )
        fig_time.update_layout(height=360, yaxis_range=[1, 5])
        st.plotly_chart(fig_time, use_container_width=True)

    # Social purchase conversion breakdown
    st.markdown("#### Past Purchase Conversion Due to Social Media")
    conv_df = (
        df.groupby(["Most_Used_Platform", "Purchased_Due_To_Social_Media"])
        .size()
        .reset_index(name="Count")
    )
    fig_conv = px.bar(
        conv_df,
        x="Most_Used_Platform",
        y="Count",
        color="Purchased_Due_To_Social_Media",
        barmode="stack",
        category_orders={"Purchased_Due_To_Social_Media": PURCHASE_FREQ_ORDER},
        title="Self-Reported Social Media Purchase Frequency by Platform",
    )
    fig_conv.update_layout(height=360)
    st.plotly_chart(fig_conv, use_container_width=True)

# ===========================================================================
# TAB 2: Content Formats & Promotional Strategies (Objective 2)
# ===========================================================================
with tab2:
    st.subheader("Objective 2: Content Formats & Promotional Strategies")
    st.caption(
        "Evaluate how customer reviews, influencer promotions, viral trends, and informative product content associate with engagement and purchase intention."
    )

    promo_cols = [
        "User_Reviews_Influence",
        "Product_Information_Usefulness",
        "Trends_Influence",
        "Influencer_Influence",
        "External_Information_Comparison",
    ]

    col_a, col_b = st.columns(2)
    with col_a:
        means = (
            df[promo_cols]
            .mean()
            .rename(index=FEATURE_LABELS)
            .sort_values(ascending=True)
            .reset_index()
        )
        means.columns = ["Strategy / Content Signal", "Mean Score (1-5)"]
        fig_means = px.bar(
            means,
            x="Mean Score (1-5)",
            y="Strategy / Content Signal",
            orientation="h",
            text=means["Mean Score (1-5)"].round(2),
            color="Mean Score (1-5)",
            color_continuous_scale="Viridis",
            title="Average Influence Score of Content & Promotional Strategies",
        )
        fig_means.update_layout(height=380, xaxis_range=[0, 5], showlegend=False)
        st.plotly_chart(fig_means, use_container_width=True)

    with col_b:
        # Compare mean strategy scores for High vs Low/Moderate Purchase Intention
        seg_df = df.copy()
        seg_df["Intent Segment"] = np.where(
            seg_df["High_Purchase_Intention"] == 1,
            "High Intent (4-5)",
            "Low/Moderate Intent (1-3)",
        )
        seg_means = (
            seg_df.groupby("Intent Segment")[promo_cols]
            .mean()
            .T.rename(index=FEATURE_LABELS)
            .reset_index()
            .melt(id_vars="index", var_name="Intent Segment", value_name="Mean Score")
        )
        fig_seg = px.bar(
            seg_means,
            x="Mean Score",
            y="index",
            color="Intent Segment",
            barmode="group",
            orientation="h",
            title="Strategy Scores: High-Intent vs. Low/Moderate-Intent Consumers",
            labels={"index": "Content / Promotional Factor"},
            color_discrete_map={
                "High Intent (4-5)": "#10b981",
                "Low/Moderate Intent (1-3)": "#94a3b8",
            },
        )
        fig_seg.update_layout(height=380, xaxis_range=[0, 5])
        st.plotly_chart(fig_seg, use_container_width=True)

    # Radar chart across platforms
    st.markdown("#### Content & Promotional Strategy Profile by Platform")
    radar_df = df.groupby("Most_Used_Platform")[promo_cols].mean().reset_index()
    fig_radar = go.Figure()
    theta_labels = [FEATURE_LABELS[c] for c in promo_cols]
    for _, row in radar_df.iterrows():
        plat = row["Most_Used_Platform"]
        fig_radar.add_trace(
            go.Scatterpolar(
                r=[row[c] for c in promo_cols],
                theta=theta_labels,
                fill="toself",
                name=plat,
                line_color=PLATFORM_COLORS.get(plat, "#64748B"),
                opacity=0.7,
            )
        )
    fig_radar.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[1, 5])),
        height=440,
        title="Platform-by-Platform Content & Promotional Strength",
    )
    st.plotly_chart(fig_radar, use_container_width=True)

# ===========================================================================
# TAB 3: Statistical & Trust Analysis (Objective 3)
# ===========================================================================
with tab3:
    st.subheader("Objective 3: Statistical Relationships Between Engagement, Trust & Purchase Intention")
    st.caption(
        "Examine correlations, group differences, categorical associations, and multivariate OLS regression."
    )

    corr_method = st.radio(
        "Correlation Method",
        options=["spearman", "pearson"],
        format_func=lambda x: "Spearman Rank Correlation (ρ) — Recommended for Ordinal Likert Data"
        if x == "spearman"
        else "Pearson Linear Correlation (r)",
        horizontal=True,
    )

    corr_mat, pval_mat = compute_correlation_matrix(df, method=corr_method)
    pretty_labels = [FEATURE_LABELS.get(c, c) for c in corr_mat.columns]
    corr_pretty = corr_mat.copy()
    corr_pretty.index = pretty_labels
    corr_pretty.columns = pretty_labels

    fig_corr = px.imshow(
        corr_pretty.round(2),
        text_auto=True,
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        aspect="auto",
        title=f"{corr_method.title()} Correlation Matrix Across Behavioral & Trust Variables",
    )
    fig_corr.update_layout(height=540)
    st.plotly_chart(fig_corr, use_container_width=True)

    # Trust x Engagement Interaction Matrix
    st.markdown("#### Interaction Effect: Trust Tier × Engagement Tier on Purchase Intention")
    pivot_te = (
        df.groupby(["Trust_Tier", "Engagement_Tier"], observed=True)["Purchase_Intention_Score"]
        .mean()
        .unstack()
        .round(2)
    )
    fig_te = px.imshow(
        pivot_te,
        text_auto=True,
        color_continuous_scale="YlGnBu",
        zmin=1,
        zmax=5,
        title="Mean Purchase Intention Score by Trust Tier & Engagement Tier",
        labels={"x": "Engagement Tier", "y": "Trust Tier", "color": "Mean Intention"},
    )
    fig_te.update_layout(height=340)
    st.plotly_chart(fig_te, use_container_width=True)

    st.markdown(
        """
        <div class="insight-box">
        <b>Key Statistical Insight:</b> High engagement alone yields moderate purchase intention unless paired with
        high <b>Recommendation Credibility & Trust</b>. Trust acts as the primary multiplier converting social media
        engagement into stated purchase intention.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Hypothesis Testing Tables
    col_t1, col_t2 = st.columns(2)
    with col_t1:
        st.markdown("#### Group Comparison Tests (Purchase Intention)")
        grp_tests = run_group_comparison_tests(df)
        st.dataframe(grp_tests, use_container_width=True, hide_index=True)

    with col_t2:
        st.markdown("#### Chi-Square Tests of Independence")
        chi_tests = run_chi_square_tests(df)
        st.dataframe(chi_tests, use_container_width=True, hide_index=True)

    # OLS Multiple Regression
    st.markdown("#### Multiple Linear Regression (OLS) Predicting Purchase Intention Score")
    ols = run_ols_regression(df)
    if "error" in ols:
        st.warning(ols["error"])
    else:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Sample Size (n)", f"{ols['n']:,}")
        m2.metric("R²", f"{ols['r2']:.4f}")
        m3.metric("Adjusted R²", f"{ols['adj_r2']:.4f}")
        m4.metric("RMSE", f"{ols['rmse']:.4f}")
        st.dataframe(ols["summary_df"], use_container_width=True, hide_index=True)

# ===========================================================================
# TAB 4: Machine Learning Predictive Modeling (Objective 4)
# ===========================================================================
with tab4:
    st.subheader("Objective 4: Machine Learning Predictive Modeling & What-If Simulator")
    st.caption(
        "Compare regression and classification models to identify top predictors of Gen Z purchase intention."
    )

    ml_res = get_ml_results(len(df), df)
    if "error" in ml_res:
        st.warning(ml_res["error"])
    else:
        mc1, mc2 = st.columns(2)
        with mc1:
            st.markdown(f"#### Regression Models (Target: `Purchase_Intention_Score` 1–5)")
            st.dataframe(ml_res["reg_results"], use_container_width=True, hide_index=True)
            st.success(f"Best Regression Model: **{ml_res['best_reg_name']}**")

        with mc2:
            st.markdown("#### Classification Models (Target: High Intent ≥ 4)")
            st.dataframe(ml_res["clf_results"], use_container_width=True, hide_index=True)
            st.success(f"Best Classification Model: **{ml_res['best_clf_name']}**")

        # Feature Importance & ROC Curves
        vc1, vc2 = st.columns(2)
        with vc1:
            imp_df = ml_res["importance_df"].head(10).sort_values("Importance", ascending=True)
            fig_imp = px.bar(
                imp_df,
                x="Importance",
                y="Feature",
                orientation="h",
                title=f"Permutation Feature Importance ({ml_res['best_reg_name']})",
                color="Importance",
                color_continuous_scale="Indigo",
            )
            fig_imp.update_layout(height=400, showlegend=False)
            st.plotly_chart(fig_imp, use_container_width=True)

        with vc2:
            fig_roc = go.Figure()
            for model_name, (fpr, tpr, auc_val) in ml_res["roc_curves"].items():
                fig_roc.add_trace(
                    go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{model_name} (AUC={auc_val:.3f})")
                )
            fig_roc.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[0, 1],
                    mode="lines",
                    name="Random Baseline",
                    line=dict(dash="dash", color="gray"),
                )
            )
            fig_roc.update_layout(
                title="ROC Curves — Predicting High Purchase Intention",
                xaxis_title="False Positive Rate",
                yaxis_title="True Positive Rate",
                height=400,
            )
            st.plotly_chart(fig_roc, use_container_width=True)

        # Interactive What-If Purchase Intention Simulator
        st.divider()
        st.markdown("#### 🔮 Interactive Consumer Purchase Intention Simulator")
        st.caption(
            "Adjust a consumer profile's social media behavior and trust signals to predict their Purchase Intention Score and High-Intent Probability."
        )

        sc1, sc2, sc3 = st.columns(3)
        with sc1:
            in_plat = st.selectbox("Primary Platform", ["Instagram", "YouTube", "Facebook", "X", "Other"])
            in_age = st.selectbox("Age Group", AGE_GROUP_ORDER)
            in_gender = st.selectbox("Gender", ["Female", "Male"])
            in_time = st.selectbox("Daily Social Media Time", DAILY_TIME_ORDER, index=2)
        with sc2:
            in_trust = st.slider("Recommendation Credibility & Trust", 1, 5, 4)
            in_info = st.slider("Product Information Usefulness", 1, 5, 4)
            in_overall = st.slider("Overall Social Media Influence", 1, 5, 4)
            in_reviews = st.slider("User Reviews Influence", 1, 5, 4)
        with sc3:
            in_engage = st.slider("Regular Product Content Engagement", 1, 5, 3)
            in_disc = st.slider("Social Media Product Discovery", 1, 5, 4)
            in_infl = st.slider("Influencer Influence", 1, 5, 3)
            in_trends = st.slider("Trends & Challenges Influence", 1, 5, 3)
            in_ext = st.slider("External Information Comparison", 1, 5, 3)

        time_num = float(DAILY_TIME_ORDER.index(in_time) + 1)
        sim_input = {
            "Regularly_Engage_With_Product_Content": in_engage,
            "Social_Media_Product_Discovery": in_disc,
            "User_Reviews_Influence": in_reviews,
            "Influencer_Influence": in_infl,
            "Trends_Influence": in_trends,
            "Product_Information_Usefulness": in_info,
            "Recommendation_Credibility_Trust": in_trust,
            "External_Information_Comparison": in_ext,
            "Overall_Social_Media_Influence": in_overall,
            "Daily_Time_Numeric": time_num,
            "Most_Used_Platform": in_plat,
            "Age_Group": in_age,
            "Gender": in_gender,
        }
        pred = predict_single_consumer(ml_res["best_reg_pipe"], ml_res["best_clf_pipe"], sim_input)

        p1, p2, p3 = st.columns(3)
        p1.metric("Predicted Purchase Intention", f"{pred['predicted_score']} / 5.00")
        p2.metric("High-Intent Probability (Score ≥ 4)", f"{pred['high_intent_probability']}%")
        tier_label = (
            "🟢 Strong Conversion Likelihood"
            if pred["high_intent_probability"] >= 65
            else ("🟡 Moderate / Persuasion Needed" if pred["high_intent_probability"] >= 40 else "🔴 Low Conversion Likelihood")
        )
        p3.metric("Segment Classification", tier_label)

# ===========================================================================
# TAB 5: Data-Driven Business Recommendation Framework (Objective 5)
# ===========================================================================
with tab5:
    st.subheader("Objective 5: Data-Driven Business Recommendation Framework")
    st.caption(
        "Select your business category, target Gen Z age cohort, and primary marketing objective to generate an empirically backed social media strategy."
    )

    rc1, rc2, rc3 = st.columns(3)
    with rc1:
        biz_cat = st.selectbox("Business Category", list(BUSINESS_CATEGORIES.keys()))
    with rc2:
        target_age = st.selectbox("Target Gen Z Age Segment", ["All Gen Z"] + AGE_GROUP_ORDER)
    with rc3:
        mkt_goal = st.selectbox("Primary Marketing Goal", list(MARKETING_GOALS.keys()))

    rec = generate_recommendations(raw_df, biz_cat, target_age, mkt_goal)
    plat_df = rec["platform_df"]
    lever_df = rec["lever_df"]

    top_row = plat_df.iloc[0]
    runner_up = plat_df.iloc[1] if len(plat_df) > 1 else top_row

    st.markdown(
        f"""
        <div class="insight-box">
        <b>Recommended Primary Channel for {biz_cat} ({target_age}):</b>
        <b>{top_row['Platform']}</b> (Fit Score: <b>{top_row['Fit Score (0-100)']}/100</b>,
        High-Intent Rate: <b>{top_row['High-Intent Rate (%)']}%</b>, Audience Share: <b>{top_row['Audience Share (%)']}%</b>).
        Secondary channel: <b>{runner_up['Platform']}</b> (Fit Score: <b>{runner_up['Fit Score (0-100)']}/100</b>).
        Highest-converting daily usage segment: <b>{rec['best_usage_segment']}</b> (Avg Intent: {rec['best_usage_intent']}/5).
        </div>
        """,
        unsafe_allow_html=True,
    )

    bc1, bc2 = st.columns([1.2, 1])
    with bc1:
        st.markdown("#### Empirical Platform Ranking")
        st.dataframe(plat_df, use_container_width=True, hide_index=True)

        fig_rec_plat = px.bar(
            plat_df,
            x="Platform",
            y="Fit Score (0-100)",
            color="Platform",
            color_discrete_map=PLATFORM_COLORS,
            text="Fit Score (0-100)",
            title="Platform Fit Score for Selected Business & Goal",
        )
        fig_rec_plat.update_layout(height=320, showlegend=False, yaxis_range=[0, 100])
        st.plotly_chart(fig_rec_plat, use_container_width=True)

    with bc2:
        st.markdown("#### Top Content & Promotional Levers (Empirical)")
        st.dataframe(lever_df, use_container_width=True, hide_index=True)

        st.markdown("#### Recommended Content Formats")
        for idx, fmt in enumerate(rec["top_formats"], start=1):
            st.markdown(f"{idx}. {fmt}")

        st.markdown("#### Core Trust & Conversion Lever")
        st.info(rec["trust_lever"])

    # Exportable Playbook Summary
    playbook_md = f"""# Gen Z Social Media Strategy Playbook
- **Business Category:** {rec['business_category']}
- **Target Age Cohort:** {rec['target_age']} (n = {rec['cohort_size']})
- **Primary Goal:** {rec['marketing_goal']}
- **#1 Recommended Platform:** {top_row['Platform']} (Fit Score: {top_row['Fit Score (0-100)']}/100, High-Intent Rate: {top_row['High-Intent Rate (%)']}%)
- **#2 Secondary Platform:** {runner_up['Platform']} (Fit Score: {runner_up['Fit Score (0-100)']}/100)
- **Peak Usage Segment:** {rec['best_usage_segment']} (Avg Purchase Intention: {rec['best_usage_intent']}/5)

## Recommended Content Formats
""" + "\n".join(f"- {f}" for f in rec["top_formats"]) + f"""

## Trust & Conversion Strategy
{rec['trust_lever']}
"""
    st.download_button(
        label="📥 Download Marketing Strategy Playbook (.md)",
        data=playbook_md,
        file_name=f"genz_strategy_{biz_cat.lower().replace(' ', '_')}.md",
        mime="text/markdown",
    )

# ===========================================================================
# TAB 6: Data Explorer & Methodology (Objective 6 Support)
# ===========================================================================
with tab6:
    st.subheader("Data Explorer, Quality Notes & Research Methodology")

    with st.expander("⚠️ Dataset Provenance & Synthetic Data Notice", expanded=True):
        if not notice_df.empty:
            st.dataframe(notice_df, use_container_width=True, hide_index=True)
        st.caption(
            "Note: The column `Brand_Content_Interaction` is marked `PENDING_VERIFICATION` for all 1,000 rows in the source workbook and is excluded from predictive modeling to preserve analytical integrity."
        )

    st.markdown("#### Filtered Survey Dataset Preview")
    st.dataframe(df.head(100), use_container_width=True)
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="📥 Export Filtered Dataset (.csv)",
        data=csv_bytes,
        file_name="filtered_genz_social_media_survey.csv",
        mime="text/csv",
    )
