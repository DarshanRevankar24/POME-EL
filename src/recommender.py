"""Data-driven business recommendation & 90-day social media expansion planner."""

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
            "Limited-Time Flash Drops & Interactive Story Polls",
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
    "Home, Lifestyle & D2C": {
        "driver_weights": {
            "Social_Media_Product_Discovery": 0.30,
            "Product_Information_Usefulness": 0.25,
            "User_Reviews_Influence": 0.25,
            "Recommendation_Credibility_Trust": 0.20,
        },
        "top_formats": [
            "Room Makeover / Day-in-the-Life Short-form Videos",
            "Practical Problem-Solution Product Demos",
            "Verified Buyer Photo Reviews & Setup Guides",
            "Starter Kit Bundles & Seasonal Offers",
        ],
        "trust_lever": "Show the product in real everyday spaces with clear pricing and durability proof.",
    },
    "Local Artisan / Social Enterprise (Zero-Ad Organic)": {
        "driver_weights": {
            "Recommendation_Credibility_Trust": 0.35,
            "User_Reviews_Influence": 0.30,
            "Social_Media_Product_Discovery": 0.20,
            "Product_Information_Usefulness": 0.15,
        },
        "top_formats": [
            "Behind-the-Scenes Craft & Maker Story Reels/Shorts ($0 cost)",
            "Community & Customer Appreciation Video Testimonials",
            "Transparent Impact & Sourcing Breakdowns",
            "WhatsApp / DM Order Links & Local Community Collaborations",
        ],
        "trust_lever": "Lead with authentic human storytelling, transparent pricing, and community word-of-mouth—Gen Z rewards authenticity over polished ads.",
    },
}

MARKETING_GOALS = {
    "Trust & High Conversion": "Recommendation_Credibility_Trust",
    "Product Discovery & Reach": "Social_Media_Product_Discovery",
    "Sustained Brand Engagement": "Regularly_Engage_With_Product_Content",
    "Viral Trend Momentum": "Trends_Influence",
}

TEAM_CAPACITIES = {
    "Lean / Solo Founder (2-3 posts/week)": {
        "cadence": "2 Reels/Shorts + 1 Review/Carousel post per week",
        "focus": "Focus 80% of effort on your #1 ranked platform before expanding.",
    },
    "Growing Brand (4-5 posts/week)": {
        "cadence": "3-4 Short-form Videos + 1-2 Creator/UGC collabs per week",
        "focus": "Run a 70/30 split between your #1 and #2 ranked platforms.",
    },
    "Dedicated Media Team (Daily+)": {
        "cadence": "Daily Short-form Video + Weekly Long-form/YouTube + Always-on UGC",
        "focus": "Omnichannel presence across top 3 platforms with retargeting.",
    },
}


def generate_recommendations(
    df: pd.DataFrame,
    business_category: str,
    target_age: str = "All Gen Z",
    marketing_goal: str = "Trust & High Conversion",
    team_capacity: str = "Growing Brand (4-5 posts/week)",
    monthly_budget: float = 1000.0,
) -> dict[str, Any]:
    """Generate empirically grounded platform, budget, and 90-day expansion recommendations."""
    sub = df.copy()
    if target_age != "All Gen Z" and "Age_Group" in sub.columns:
        age_filtered = sub[sub["Age_Group"] == target_age]
        if len(age_filtered) >= 20:
            sub = age_filtered

    cat_cfg = BUSINESS_CATEGORIES[business_category]
    goal_col = MARKETING_GOALS[marketing_goal]
    weights = cat_cfg["driver_weights"]

    platform_rows = []
    for plat, grp in sub.groupby("Most_Used_Platform"):
        if len(grp) < 10:
            continue
        audience_share = len(grp) / len(sub)
        avg_intent = float(grp["Purchase_Intention_Score"].mean())
        se_intent = float(grp["Purchase_Intention_Score"].std(ddof=1) / np.sqrt(len(grp)))
        avg_trust = float(grp["Recommendation_Credibility_Trust"].mean())
        avg_engage = float(grp["Engagement_Index"].mean())
        high_intent_rate = float(grp["High_Purchase_Intention"].mean() * 100.0)

        cat_fit = sum(float(grp[col].mean()) * w for col, w in weights.items())
        goal_score = float(grp[goal_col].mean())

        composite = (
            0.35 * (cat_fit / 5.0)
            + 0.25 * (avg_intent / 5.0)
            + 0.20 * (goal_score / 5.0)
            + 0.20 * min(audience_share * 2.0, 1.0)
        ) * 100.0

        platform_rows.append(
            {
                "Platform": plat,
                "Sample Size (n)": int(len(grp)),
                "Audience Share (%)": round(audience_share * 100.0, 1),
                "Fit Score (0-100)": round(composite, 1),
                "Avg Purchase Intention": round(avg_intent, 2),
                "95% CI (±)": round(1.96 * se_intent, 2),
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

    # Empirical Budget Allocation across top 3 platforms
    top3 = platform_df.head(3).copy()
    scores = np.maximum(top3["Fit Score (0-100)"].to_numpy() - 40.0, 5.0)
    alloc_pct = np.round((scores / scores.sum()) * 100.0, 1)
    # Adjust rounding drift to sum to 100.0
    alloc_pct[0] = round(alloc_pct[0] + (100.0 - alloc_pct.sum()), 1)
    top3["Recommended Budget (%)"] = alloc_pct
    top3["Monthly Allocation"] = np.round((alloc_pct / 100.0) * monthly_budget, 0)
    budget_df = top3[["Platform", "Fit Score (0-100)", "Recommended Budget (%)", "Monthly Allocation"]]

    # Rank empirical promotional/content levers on the target cohort
    lever_cols = {
        "Recommendation Credibility & Trust": "Recommendation_Credibility_Trust",
        "Informative Product Content": "Product_Information_Usefulness",
        "Customer Reviews & Social Proof": "User_Reviews_Influence",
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
                "Impact on Purchase Intent (ρ)": round(corr, 3),
                "Priority": "High" if corr >= 0.40 else ("Medium" if corr >= 0.25 else "Supporting"),
            }
        )
    lever_df = (
        pd.DataFrame(lever_rows)
        .sort_values("Impact on Purchase Intent (ρ)", ascending=False)
        .reset_index(drop=True)
    )

    time_perf = (
        sub.groupby("Daily_Social_Media_Time", observed=True)["Purchase_Intention_Score"]
        .agg(["count", "mean"])
        .reset_index()
    )
    best_time_row = time_perf.sort_values("mean", ascending=False).iloc[0]

    primary_plat = platform_df.iloc[0]["Platform"]
    secondary_plat = platform_df.iloc[1]["Platform"] if len(platform_df) > 1 else primary_plat
    cap_cfg = TEAM_CAPACITIES.get(team_capacity, TEAM_CAPACITIES["Growing Brand (4-5 posts/week)"])

    roadmap = [
        {
            "Phase": "Days 1–30: Trust & Proof Foundation",
            "Objective": "Build credibility before scaling ad spend",
            "Key Actions": (
                f"Optimize {primary_plat} profile & pinned product explainers; collect 15+ verified customer "
                f"reviews/UGC clips; establish cadence ({cap_cfg['cadence']})."
            ),
            "Target KPI": "Trust & Info Usefulness ≥ 4.0/5 on audience feedback",
        },
        {
            "Phase": "Days 31–60: Discovery & Creator Scaling",
            "Objective": "Expand reach to high-intent Gen Z cohorts",
            "Key Actions": (
                f"Launch {cat_cfg['top_formats'][0]} on {primary_plat}; seed products with 3–5 micro-creators; "
                f"repurpose top-performing clips onto {secondary_plat}."
            ),
            "Target KPI": f"Reach High-Intent Rate benchmark ({platform_df.iloc[0]['High-Intent Rate (%)']}%)",
        },
        {
            "Phase": "Days 61–90: Conversion & Retention Loop",
            "Objective": "Turn engaged followers into repeat buyers",
            "Key Actions": (
                f"Retarget engaged viewers with social proof & limited-time offers; publish comparison/FAQ "
                f"content to reduce external search drop-off; double down on top ROI channel."
            ),
            "Target KPI": "Sustained conversion lift & repeat purchase rate ≥ 2-3x",
        },
    ]

    return {
        "cohort_size": len(sub),
        "target_age": target_age,
        "business_category": business_category,
        "marketing_goal": marketing_goal,
        "team_capacity": team_capacity,
        "capacity_focus": cap_cfg["focus"],
        "capacity_cadence": cap_cfg["cadence"],
        "platform_df": platform_df,
        "budget_df": budget_df,
        "lever_df": lever_df,
        "top_formats": cat_cfg["top_formats"],
        "trust_lever": cat_cfg["trust_lever"],
        "roadmap": roadmap,
        "best_usage_segment": str(best_time_row["Daily_Social_Media_Time"]),
        "best_usage_intent": round(float(best_time_row["mean"]), 2),
    }


def estimate_roi_breakeven(
    monthly_budget: float,
    avg_order_value: float,
    gross_margin_pct: float,
) -> dict[str, float]:
    """Calculate monthly break-even orders and maximum target CPA."""
    profit_per_order = max(avg_order_value * (gross_margin_pct / 100.0), 0.01)
    breakeven_orders = float(np.ceil(monthly_budget / profit_per_order)) if monthly_budget > 0 else 0.0
    return {
        "profit_per_order": round(profit_per_order, 2),
        "breakeven_orders": int(breakeven_orders),
        "target_max_cpa": round(profit_per_order, 2),
    }


ETHICAL_TRUST_PRACTICES = [
    ("Transparent Pricing & No Hidden Fees", "Eliminates external comparison drop-off"),
    ("Verified Customer Reviews (Unfiltered)", "Directly boosts User Reviews Influence"),
    ("Clear #Sponsored / #Ad Creator Disclosures", "Protects Recommendation Credibility & Trust"),
    ("Honest Product Specs & Return Policy", "Maximizes Product Information Usefulness"),
    ("Zero Fake Scarcity / Countdown Timers", "Prevents Gen Z skepticism and brand churn"),
]
