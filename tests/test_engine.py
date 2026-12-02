"""Unit tests for data loading, statistics, ML modeling, and recommender modules."""

from __future__ import annotations

import unittest

from src.data_loader import filter_survey_data, load_survey_data, load_uploaded_survey
from src.ml_engine import (
    explain_single_prediction,
    predict_single_consumer,
    train_and_evaluate_models,
)
from src.recommender import estimate_roi_breakeven, generate_recommendations
from src.vietnam_comparison import (
    analyze_vietnam_drivers,
    compare_country_constructs,
    load_vietnam_data,
)
from src.stats_engine import (
    compute_correlation_matrix,
    run_chi_square_tests,
    run_group_comparison_tests,
    run_ols_regression,
)


class TestGenZAnalytics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df, cls.notice_df = load_survey_data()

    def test_data_loaded_and_enriched(self):
        self.assertEqual(len(self.df), 347)
        self.assertIn("Engagement_Index", self.df.columns)
        self.assertIn("High_Purchase_Intention", self.df.columns)
        self.assertFalse(self.notice_df.empty)

    def test_filtering(self):
        sub = filter_survey_data(self.df, age_groups=["18-21"], platforms=["Instagram"])
        self.assertTrue((sub["Age_Group"] == "18-21").all())
        self.assertTrue((sub["Most_Used_Platform"] == "Instagram").all())
        self.assertGreater(len(sub), 0)

    def test_statistics_engine(self):
        corr, pval = compute_correlation_matrix(self.df, method="spearman")
        self.assertEqual(corr.shape, pval.shape)
        self.assertGreater(corr.loc["Recommendation_Credibility_Trust", "Purchase_Intention_Score"], 0.5)

        grp = run_group_comparison_tests(self.df)
        self.assertGreaterEqual(len(grp), 4)

        chi = run_chi_square_tests(self.df)
        self.assertGreaterEqual(len(chi), 4)

        ols = run_ols_regression(self.df)
        self.assertIn("r2", ols)
        self.assertGreater(ols["r2"], 0.4)

    def test_ml_engine_and_predictor(self):
        ml_res = train_and_evaluate_models(self.df)
        self.assertNotIn("error", ml_res)
        self.assertEqual(len(ml_res["reg_results"]), 3)
        self.assertEqual(len(ml_res["clf_results"]), 3)
        self.assertGreater(ml_res["reg_results"].iloc[0]["Test R²"], 0.45)

        sample = {
            "Brand_Content_Interaction": 4,
            "Regularly_Engage_With_Product_Content": 4,
            "Social_Media_Product_Discovery": 4,
            "User_Reviews_Influence": 5,
            "Influencer_Influence": 3,
            "Trends_Influence": 3,
            "Product_Information_Usefulness": 5,
            "Recommendation_Credibility_Trust": 5,
            "External_Information_Comparison": 4,
            "Overall_Social_Media_Influence": 4,
            "Daily_Time_Numeric": 3.0,
            "Most_Used_Platform": "Instagram",
            "Age_Group": "18-21",
            "Gender": "Female",
        }
        pred = predict_single_consumer(ml_res["best_reg_pipe"], ml_res["best_clf_pipe"], sample)
        self.assertGreaterEqual(pred["predicted_score"], 1.0)
        self.assertLessEqual(pred["predicted_score"], 5.0)
        self.assertGreater(pred["high_intent_probability"], 50.0)

    def test_recommender(self):
        rec = generate_recommendations(
            self.df,
            business_category="Beauty & Personal Care",
            target_age="18-21",
            marketing_goal="Trust & High Conversion",
        )
        self.assertFalse(rec["platform_df"].empty)
        self.assertFalse(rec["lever_df"].empty)
        self.assertEqual(len(rec["top_formats"]), 4)
        self.assertEqual(len(rec["roadmap"]), 3)

        roi = estimate_roi_breakeven(monthly_budget=1000.0, avg_order_value=50.0, gross_margin_pct=50.0)
        self.assertEqual(roi["profit_per_order"], 25.0)
        self.assertEqual(roi["breakeven_orders"], 40)

    def test_explainability_and_upload_validation(self):
        ml_res = train_and_evaluate_models(self.df)
        sample = {
            "Brand_Content_Interaction": 4,
            "Regularly_Engage_With_Product_Content": 4,
            "Social_Media_Product_Discovery": 4,
            "User_Reviews_Influence": 5,
            "Influencer_Influence": 3,
            "Trends_Influence": 3,
            "Product_Information_Usefulness": 5,
            "Recommendation_Credibility_Trust": 5,
            "External_Information_Comparison": 4,
            "Overall_Social_Media_Influence": 4,
            "Daily_Time_Numeric": 3.0,
            "Most_Used_Platform": "Instagram",
            "Age_Group": "18-21",
            "Gender": "Female",
        }
        exp = explain_single_prediction(ml_res["best_reg_pipe"], self.df, sample)
        self.assertIn("Driver", exp.columns)
        self.assertIn("Impact on Score", exp.columns)
        self.assertGreater(len(exp), 5)

        import io
        csv_buf = io.BytesIO(self.df.head(30).to_csv(index=False).encode("utf-8"))
        csv_buf.name = "real_survey.csv"
        up_df, err = load_uploaded_survey(csv_buf)
        self.assertIsNone(err)
        self.assertEqual(len(up_df), 30)

    def test_vietnam_cross_country(self):
        vn_df = load_vietnam_data()
        self.assertEqual(len(vn_df), 757)
        self.assertIn("IB_PurchaseIntention", vn_df.columns)
        comp = compare_country_constructs(self.df, vn_df)
        self.assertEqual(len(comp), 4)
        drv = analyze_vietnam_drivers(vn_df)
        self.assertGreater(drv["r2"], 0.3)


if __name__ == "__main__":
    unittest.main()
