"""Data-driven business recommendation framework for Gen Z social media marketing."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


BUSINESS_CATEGORIES: dict[str, dict[str, Any]] = {
    "Fashion & Apparel": {
        "driver_weights": {
            "Trends_Influence": 0.30,
            "Influencer_Influence": 0.25,
            "Social_Media_Product_Discovery": 0.25,
            "User_Reviews_Influence": 0.20,
        },
        "top_formats": [
            "Short-form Video (Reels / Shorts) — Styling & Try-On Hauls",
            "Micro-Influencer Lookbooks & Creator Collaborations",
            "User-Generated Content (UGC) & Customer Fit Reviews",
            "Limited-Time Flash Drops & Story Polls",
        ],
        "trust_lever": "Showcase real customer sizing photos/videos and transparent return policies to bridge visual discovery to checkout.",
    },
    "Beauty & Personal Care": {
        "driver_weights": {
            "User_Reviews_Influence": 0.35,
            "Recommendation_Credibility_Trust": 0.30,
            "Influencer_Influence": 0.20,
            "Product_Information_Usefulness": 0.15,
        },
        "top_formats": [
            "Before-and-After Short-form Video Demos & Tutorials",
            "Verified Customer Reviews & Ingredient Breakdowns",
            "Dermatologist / Niche Creator Credible Endorsements",
            "Interactive Q&A & Sample/Bundle Offers",
        ],
        "trust_lever": "Prioritize authentic, unedited creator reviews and ingredient transparency—credibility is the #1 predictor of purchase intention.",
    },
    "Electronics & Gadgets": {
        "driver_weights": {
            "Product_Information_Usefulness": 0.35,
            "User_Reviews_Influence": 0.30,
            "Recommendation_Credibility_Trust": 0.20,
            "External_Information_Comparison": 0.15,
        },
        "top_formats": [
            "Deep-Dive YouTube Reviews & Side-by-Side Spec Comparisons",
            "Short-form Feature Spotlights & Unboxing Videos",
            "Verified Buyer Ratings & Long-Term Durability Feedback",
            "Student Discounts & Launch Bundle Promotions",
        ],
        "trust_lever": "Provide detailed technical specifications and sponsor independent, honest tech reviewers to reduce comparison friction.",
    },
    "Food & Beverage / QSR": {
        "driver_weights": {
            "Trends_Influence": 0.35,
            "Social_Media_Product_Discovery": 0.25,
            "User_Reviews_Influence": 0.25,
            "Regularly_Engage_With_Product_Content": 0.15,
        },
        "top_formats": [
            "Trending Audio / Taste-Test Short-form Videos",
            "Local Food-Blogger Reviews & Hidden Menu Hacks",
            "Geo-Targeted Limited-Time Offers & Promo Codes",
            "Community Memes & Interactive Brand Replies",
        ],
        "trust_lever": "Leverage peer taste-tests and local creator reactions to trigger impulse discovery and repeat engagement.",
    },
    "Fitness, Health & Wellness": {
        "driver_weights": {
            "Recommendation_Credibility_Trust": 0.35,
            "Product_Information_Usefulness": 0.25,
            "Influencer_Influence": 0.20,
            "Regularly_Engage_With_Product_Content": 0.20,
        },
        "top_formats": [
            "Educational How-To Reels & Routine Breakdowns",
            "Evidence-Backed Explanations & Coach Testimonials",
            "Community Transformation Stories & Challenges",
            "Subscription Trial Offers & Referral Rewards",
        ],
        "trust_lever": "Avoid exaggerated claims; pair certified expert explanations with real community progress stories.",
    },
    "EdTech & Digital Services": {
        "driver_weights": {
            "Product_Information_Usefulness": 0.35,
            "Recommendation_Credibility_Trust": 0.30,
            "User_Reviews_Influence": 0.20,
            "External_Information_Comparison": 0.15,
        },
        "top_formats": [
            "Explainer Shorts & Free Mini-Lesson Previews",
            "Alumni / User Outcome Case Studies & Reviews",
            "YouTube Career/Skill Walkthroughs & Webinars",
            "Early-Bird & Student Cohort Discounts",
        ],
        "trust_lever": "Demonstrate tangible skill outcomes and peer testimonials before pitching paid tiers.",
    },
}

MARKETING_GOALS = {
    "Trust & High Conversion": "Recommendation_Credibility_Trust",
    "Product Discovery & Reach": "Social_Media_Product_Discovery",
    "Sustained Brand Engagement": "Regularly_Engage_With_Product_Content",
    "Viral Trend Momentum": "Trends_Influence",
}


def generate_recommendations(
    df: pd.DataFrame,
    business_category: str,
    target_age: str = "All Gen Z",
    marketing_goal: str = "Trust & High Conversion",
) -> dict[str, Any]:
    """Generate empirically grounded platform, content, and strategy recommendations."""
    sub = df.copy()
    if target_age != "All Gen Z" and "Age_Group" in sub.columns:
        age_filtered = sub[sub["Age_Group"] == target_age]
        if len(age_filtered) >= 20:
            sub = age_filtered

    cat_cfg = BUSINESS_CATEGORIES[business_category]
    goal_col = MARKETING_GOALS[marketing_goal]
    weights = cat_cfg["driver_weights"]

    # Score each platform empirically on the filtered cohort
    platform_rows = []
    for plat, grp in sub.groupby("Most_Used_Platform"):
        if len(grp) < 10:
            continue
        audience_share = len(grp) / len(sub)
        avg_intent = float(grp["Purchase_Intention_Score"].mean())
        avg_trust = float(grp["Recommendation_Credibility_Trust"].mean())
        avg_engage = float(grp["Engagement_Index"].mean())
        high_intent_rate = float(grp["High_Purchase_Intention"].mean() * 100.0)

        # Category-weighted fit score (1-5 scale)
        cat_fit = sum(float(grp[col].mean()) * w for col, w in weights.items())
        goal_score = float(grp[goal_col].mean())

        # Composite Recommendation Score (0-100)
        composite = (
            0.35 * (cat_fit / 5.0)
            + 0.25 * (avg_intent / 5.0)
            + 0.20 * (goal_score / 5.0)
            + 0.20 * min(audience_share * 2.0, 1.0)
        ) * 100.0

        platform_rows.append(
            {
                "Platform": plat,
                "Audience Share (%)": round(audience_share * 100.0, 1),
                "Fit Score (0-100)": round(composite, 1),
                "Avg Purchase Intention": round(avg_intent, 2),
                "High-Intent Rate (%)": round(high_intent_rate, 1),
                "Avg Trust Score": round(avg_trust, 2),
                "Avg Engagement": round(avg_engage, 2),
            }
        )

    platform_df = (
        pd.DataFrame(platform_rows)
        .sort_values("Fit Score (0-100)", ascending=False)
        .reset_index(drop=True)
    )

    # Rank empirical promotional/content levers on the target cohort
    lever_cols = {
        "Customer Reviews & Social Proof": "User_Reviews_Influence",
        "Informative Product Content": "Product_Information_Usefulness",
        "Recommendation Credibility & Trust": "Recommendation_Credibility_Trust",
        "Viral Trends & Challenges": "Trends_Influence",
        "Influencer Promotions": "Influencer_Influence",
    }
    lever_rows = []
    for label, col in lever_cols.items():
        corr = float(sub[col].corr(sub["Purchase_Intention_Score"], method="spearman"))
        mean_val = float(sub[col].mean())
        lever_rows.append(
            {
                "Strategy / Content Lever": label,
                "Mean Score (1-5)": round(mean_val, 2),
                "Correlation w/ Purchase Intention (ρ)": round(corr, 3),
                "Priority": "High" if corr >= 0.40 else ("Medium" if corr >= 0.25 else "Supporting"),
            }
        )
    lever_df = (
        pd.DataFrame(lever_rows)
        .sort_values("Correlation w/ Purchase Intention (ρ)", ascending=False)
        .reset_index(drop=True)
    )

    # Optimal daily usage segment insight
    time_perf = (
        sub.groupby("Daily_Social_Media_Time", observed=True)["Purchase_Intention_Score"]
        .agg(["count", "mean"])
        .reset_index()
    )
    best_time_row = time_perf.sort_values("mean", ascending=False).iloc[0]

    return {
        "cohort_size": len(sub),
        "target_age": target_age,
        "business_category": business_category,
        "marketing_goal": marketing_goal,
        "platform_df": platform_df,
        "lever_df": lever_df,
        "top_formats": cat_cfg["top_formats"],
        "trust_lever": cat_cfg["trust_lever"],
        "best_usage_segment": str(best_time_row["Daily_Social_Media_Time"]),
        "best_usage_intent": round(float(best_time_row["mean"]), 2),
    }
