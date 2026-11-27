# A Data-Driven Analysis and Predictive Modeling of Social Media Engagement and Purchase Intention Among Gen Z Consumers

An interactive business intelligence, statistical analysis, machine learning, and marketing strategy application built with **Streamlit**, **Plotly**, **SciPy**, and **Scikit-Learn**.

## Project Objectives Covered
1. **Engagement Patterns & Platform Discovery** — Analyzes primary platforms (`Instagram`, `YouTube`, `Facebook`, `X`, `Other`), daily usage duration, age-cohort preferences, and social-media-driven purchase conversion.
2. **Content Formats & Promotional Strategies** — Evaluates customer reviews, influencer promotions, viral trends, and product information usefulness across platforms and high-intent vs. low-intent segments.
3. **Statistical & Trust Analysis** — Computes Spearman/Pearson correlation matrices, Kruskal-Wallis / Mann-Whitney U / ANOVA group tests, Chi-Square independence tests, Trust × Engagement interaction matrices, and Multiple OLS Regression.
4. **Machine Learning Predictive Modeling** — Compares Ridge/Logistic Regression, Random Forest, and Gradient Boosting models (with 5-fold CV, permutation feature importance, and ROC curves) and provides an interactive **What-If Purchase Intention Simulator**.
5. **Data-Driven Business Recommendation Framework** — Generates category-specific platform rankings, content format playbooks, and downloadable `.md` strategy briefs.
6. **Interactive Dashboard** — Unified multi-tab workspace with dynamic demographic/usage filters and CSV export.

## Project Structure
```
├── app.py                              # Streamlit interactive dashboard
├── consumer_social_media_survey.xlsx   # Source survey dataset (1,000 synthetic records)
├── requirements.txt                    # Python dependencies
├── src/
│   ├── data_loader.py                  # Excel loading, validation & composite indices
│   ├── stats_engine.py                 # Correlations, OLS, Kruskal-Wallis, Chi-Square
│   ├── ml_engine.py                    # Regression & classification pipelines + simulator
│   └── recommender.py                  # Business category & goal recommendation engine
└── tests/
    └── test_engine.py                  # Automated unit tests for all analytics modules
```

## Quick Start
```powershell
pip install -r requirements.txt
streamlit run app.py
```
