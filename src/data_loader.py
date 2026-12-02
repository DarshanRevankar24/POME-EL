"""Data loading, validation, and feature engineering for the Gen Z Social Media Survey."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
AUGMENTED_CSV_PATH = ROOT_DIR / "data_augmented.csv"
DEFAULT_DATA_PATH = ROOT_DIR / "consumer_social_media_survey.xlsx"

LIKERT_COLUMNS = [
    "Brand_Content_Interaction",
    "Regularly_Engage_With_Product_Content",
    "Social_Media_Product_Discovery",
    "User_Reviews_Influence",
    "Influencer_Influence",
    "Trends_Influence",
    "Product_Information_Usefulness",
    "Recommendation_Credibility_Trust",
    "Purchase_Intention_Score",
    "External_Information_Comparison",
    "Overall_Social_Media_Influence",
]

FEATURE_LABELS = {
    "Brand_Content_Interaction": "Brand Content Interaction Frequency",
    "Regularly_Engage_With_Product_Content": "Regular Product Content Engagement",
    "Social_Media_Product_Discovery": "Product Discovery on Social Media",
    "User_Reviews_Influence": "User Reviews & Ratings Influence",
    "Influencer_Influence": "Influencer Promotions Influence",
    "Trends_Influence": "Viral Trends & Challenges Influence",
    "Product_Information_Usefulness": "Product Information Usefulness",
    "Recommendation_Credibility_Trust": "Recommendation Credibility & Trust",
    "External_Information_Comparison": "External Information Comparison",
    "Overall_Social_Media_Influence": "Overall Social Media Influence",
    "Purchase_Intention_Score": "Purchase Intention Score",
}

DAILY_TIME_ORDER = [
    "Less than 1 hour",
    "1-2 hours",
    "3-5 hours",
    "More than 5 hours",
]

PURCHASE_FREQ_ORDER = [
    "Never",
    "Once",
    "2-3 times",
    "4-5 times",
    "More than 5 times",
]

AGE_GROUP_ORDER = ["18-21", "22-25", "26-29"]

LIKERT_TEXT_MAP = {
    "strongly disagree": 1,
    "disagree": 2,
    "neutral": 3,
    "agree": 4,
    "strongly agree": 5,
}

GOOGLE_FORMS_COL_MAP = {
    "Full Name": "Full_Name",
    "Age Group": "Age_Group",
    "Gender": "Gender",
    "Which social media platform do you use most frequently?": "Most_Used_Platform",
    "Approximately how much time do you spend on social media per day?": "Daily_Social_Media_Time",
    "How frequently do you interact with brand/product-related content on social media?": "Brand_Content_Interaction",
    "I am likely to purchase a product after seeing positive information about it on social media": "Purchase_Intention_Score",
    "I have purchased a product because I discovered or learned about it through social media.": "Purchased_Due_To_Social_Media",
    "Before purchasing a product promoted on social media, I usually compare information from other sources.": "External_Information_Comparison",
    "Overall, how strongly does social media influence your purchasing decisions?": "Overall_Social_Media_Influence",
}

GOOGLE_FORMS_SUBSTRING_MAP = {
    "regularly like, comment on, share, save": "Regularly_Engage_With_Product_Content",
    "discover new products or brands": "Social_Media_Product_Discovery",
    "Reviews and comments from other users": "User_Reviews_Influence",
    "Influencers or content creators": "Influencer_Influence",
    "Social-media trends and the opinions": "Trends_Influence",
    "consider product information on social media useful": "Product_Information_Usefulness",
    "trust product recommendations when the information": "Recommendation_Credibility_Trust",
    "In the past 3 months, how many times": "Purchases_Last_3_Months",
}


def normalize_google_forms_df(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize Google Forms export columns & text Likert values to the internal schema."""
    out = df.copy()
    rename_dict: dict[str, str] = {}
    for col in out.columns:
        c_clean = str(col).strip()
        if c_clean in GOOGLE_FORMS_COL_MAP:
            rename_dict[col] = GOOGLE_FORMS_COL_MAP[c_clean]
            continue
        for substr, target in GOOGLE_FORMS_SUBSTRING_MAP.items():
            if substr.lower() in c_clean.lower():
                rename_dict[col] = target
                break

    if rename_dict:
        out = out.rename(columns=rename_dict)

    if "Most_Used_Platform" in out.columns:
        out["Most_Used_Platform"] = (
            out["Most_Used_Platform"]
            .astype(str)
            .str.strip()
            .replace({"Youtube": "YouTube", "youtube": "YouTube"})
        )

    if "Daily_Social_Media_Time" in out.columns:
        out["Daily_Social_Media_Time"] = (
            out["Daily_Social_Media_Time"]
            .astype(str)
            .str.strip()
            .replace({"3- 5 hours": "3-5 hours"})
        )

    # Convert text Likert columns to 1-5 numeric
    for col in LIKERT_COLUMNS:
        if col in out.columns and not pd.api.types.is_numeric_dtype(out[col]):
            mapped = out[col].astype(str).str.strip().str.lower().map(LIKERT_TEXT_MAP)
            if mapped.notna().sum() >= len(out) * 0.5:
                out[col] = mapped.fillna(3).astype(int)

    return out


def load_survey_data(
    filepath: str | Path | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load survey data (preferring data_augmented.csv if present) and provenance metadata."""
    if filepath is None:
        if AUGMENTED_CSV_PATH.exists():
            path = AUGMENTED_CSV_PATH
        else:
            path = DEFAULT_DATA_PATH
    else:
        path = Path(filepath)

    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
        df = normalize_google_forms_df(df)
        notice_df = pd.DataFrame(
            [
                {"Field": "Active Dataset", "Value": path.name},
                {"Field": "Dataset Status", "Value": "HYBRID — 17 Real Pilot Responses + 330 Simulated Academic Responses"},
                {"Field": "Total Respondents", "Value": str(len(df))},
                {"Field": "Real Pilot Responses", "Value": "17 (preserved in data.csv)"},
                {"Field": "Simulated Augmentation", "Value": "330 (generated with latent behavioral structure)"},
            ]
        )
    else:
        df = pd.read_excel(path, sheet_name="Survey_Data_SYNTHETIC")
        df = normalize_google_forms_df(df)
        try:
            notice_df = pd.read_excel(path, sheet_name="SYNTHETIC_NOTICE")
            if "Value" in notice_df.columns:
                notice_df["Value"] = notice_df["Value"].astype(str)
        except Exception:
            notice_df = pd.DataFrame(columns=["Field", "Value"])

    df = enrich_features(df)
    return df, notice_df


REQUIRED_SURVEY_COLUMNS = [
    "Age_Group",
    "Gender",
    "Most_Used_Platform",
    "Daily_Social_Media_Time",
    "Regularly_Engage_With_Product_Content",
    "Social_Media_Product_Discovery",
    "User_Reviews_Influence",
    "Influencer_Influence",
    "Trends_Influence",
    "Product_Information_Usefulness",
    "Recommendation_Credibility_Trust",
    "Purchase_Intention_Score",
    "Purchased_Due_To_Social_Media",
    "External_Information_Comparison",
    "Overall_Social_Media_Influence",
]


def load_uploaded_survey(uploaded_file) -> tuple[pd.DataFrame | None, str | None]:
    """Load and validate a user-uploaded CSV or Excel survey file (internal or Google Forms schema)."""
    try:
        name = getattr(uploaded_file, "name", "").lower()
        if name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        else:
            xl = pd.ExcelFile(uploaded_file)
            sheet = "Survey_Data_SYNTHETIC" if "Survey_Data_SYNTHETIC" in xl.sheet_names else xl.sheet_names[0]
            df = xl.parse(sheet)
    except Exception as exc:
        return None, f"Could not read file: {exc}"

    df = normalize_google_forms_df(df)
    missing = [col for col in REQUIRED_SURVEY_COLUMNS if col not in df.columns]
    if missing:
        return None, f"Missing required columns: {', '.join(missing)}"

    if len(df) < 20:
        return None, "Uploaded dataset must contain at least 20 rows for analysis."

    if "Full_Name" not in df.columns:
        df["Full_Name"] = [f"Respondent_{i+1}" for i in range(len(df))]

    return enrich_features(df), None


def enrich_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add ordered categories and composite behavioral indices."""
    out = df.copy()

    if "Daily_Social_Media_Time" in out.columns:
        out["Daily_Social_Media_Time"] = pd.Categorical(
            out["Daily_Social_Media_Time"], categories=DAILY_TIME_ORDER, ordered=True
        )
        time_map = {k: i + 1 for i, k in enumerate(DAILY_TIME_ORDER)}
        out["Daily_Time_Numeric"] = out["Daily_Social_Media_Time"].map(time_map).astype(float)

    if "Age_Group" in out.columns:
        out["Age_Group"] = pd.Categorical(
            out["Age_Group"], categories=AGE_GROUP_ORDER, ordered=True
        )

    if "Purchased_Due_To_Social_Media" in out.columns:
        freq_map = {k: i for i, k in enumerate(PURCHASE_FREQ_ORDER)}
        out["Social_Purchase_Freq_Numeric"] = (
            out["Purchased_Due_To_Social_Media"].map(freq_map).fillna(0).astype(float)
        )

    out["Engagement_Index"] = out[
        ["Regularly_Engage_With_Product_Content", "Social_Media_Product_Discovery"]
    ].mean(axis=1)

    out["Promo_Influence_Index"] = out[
        ["User_Reviews_Influence", "Influencer_Influence", "Trends_Influence"]
    ].mean(axis=1)

    out["Trust_Value_Index"] = out[
        ["Recommendation_Credibility_Trust", "Product_Information_Usefulness"]
    ].mean(axis=1)

    out["High_Purchase_Intention"] = (out["Purchase_Intention_Score"] >= 4).astype(int)

    out["Trust_Tier"] = pd.cut(
        out["Recommendation_Credibility_Trust"],
        bins=[0, 2, 3, 5],
        labels=["Low Trust (1-2)", "Moderate Trust (3)", "High Trust (4-5)"],
    )

    out["Engagement_Tier"] = pd.cut(
        out["Engagement_Index"],
        bins=[0, 2.5, 3.5, 5.0],
        labels=["Low Engagement", "Moderate Engagement", "High Engagement"],
    )

    return out


def filter_survey_data(
    df: pd.DataFrame,
    age_groups: list[str] | None = None,
    genders: list[str] | None = None,
    platforms: list[str] | None = None,
    daily_times: list[str] | None = None,
) -> pd.DataFrame:
    """Filter the survey dataframe by sidebar selections."""
    filtered = df.copy()
    if age_groups:
        filtered = filtered[filtered["Age_Group"].isin(age_groups)]
    if genders:
        filtered = filtered[filtered["Gender"].isin(genders)]
    if platforms:
        filtered = filtered[filtered["Most_Used_Platform"].isin(platforms)]
    if daily_times:
        filtered = filtered[filtered["Daily_Social_Media_Time"].isin(daily_times)]
    return filtered
