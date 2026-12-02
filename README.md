# A Data-Driven Analysis and Predictive Modeling of Social Media Engagement and Purchase Intention Among Gen Z Consumers

An end-to-end **Business Intelligence, Statistical Analysis, Machine Learning, and Cross-Country Strategy** application built with **Streamlit**, **Plotly**, **SciPy**, **Scikit-Learn**, **Pandas**, and **NumPy**.

This README serves as both **technical documentation** and a **complete study & viva guide** explaining every module, chart, statistical metric, and machine learning concept used in the project.

---

## 1. Project Objectives & How Each Tab Maps to Them

| Tab in Dashboard | Project Objective Covered | What You Can Do |
|---|---|---|
| **1️⃣ Engagement & Platforms** | **Objective 1:** Analyze social media engagement patterns & discovery platforms | View primary platform shares (`Instagram`, `YouTube`, `Facebook`, `X`, `Other`), age-cohort heatmaps, daily usage vs. discovery/intent, purchase conversion, and digital well-being insights |
| **2️⃣ Content & Promotions** | **Objective 2:** Identify content formats & promotional strategies linked to higher engagement & purchase intention | Compare `User_Reviews_Influence`, `Product_Information_Usefulness`, `Trends_Influence`, `Influencer_Influence`, and `External_Information_Comparison` across high-intent vs. low-intent segments and platform radar charts |
| **3️⃣ Statistical & Trust Analysis** | **Objective 3:** Examine relationships between engagement, trust factors & purchase intention | Inspect Spearman/Pearson correlation matrices, Trust Tier × Engagement Tier heatmaps, Kruskal-Wallis / Mann-Whitney U / ANOVA tests, Chi-Square tests, and Multiple OLS Regression |
| **4️⃣ ML Predictive Modeling** | **Objective 4:** Apply machine learning to identify top predictors of purchase intention | Compare 3 regression models & 3 classification models, inspect Permutation Feature Importance & ROC curves, and run the interactive **What-If Consumer Simulator** with Explainable AI driver lift |
| **5️⃣ Business Expansion Planner** | **Objective 5:** Build a data-driven recommendation framework for businesses | Enter business category, target age, goal, team capacity, budget, AOV & margin to get platform rankings (with 95% CI), monthly budget split, break-even orders, a 90-day roadmap, ethical trust checklist, and downloadable `.md` plan |
| **6️⃣ Cross-Country Study (Vietnam)** | **Comparative Extension:** Compare primary Gen Z cohort vs. Vietnam Gen Z university students ($n = 757$) | Compare harmonized constructs (`Usefulness`, `Engagement`, `Trust`, `Purchase Intention`) using Mann-Whitney U tests, Vietnam OLS drivers, and Urban/Suburban/Rural breakdowns |
| **7️⃣ Data & Methodology** | **Objective 6 Support:** Transparency, data provenance & export | Inspect dataset provenance notices, preview filtered records, and export `.csv` |

---

## 2. Project File Structure

```text
├── app.py                              # Main Streamlit dashboard UI & interactive charts
├── data.csv                            # Original 17 real Google Forms survey responses
├── data_real_17_backup.csv             # Backup of the original 17 real responses
├── data_augmented.csv                  # Active 347-row hybrid dataset (17 real + 330 simulated)
├── consumer_social_media_survey.xlsx   # Reference 1,000-row synthetic workbook
├── Social Commerce Adoption Factors among Gen Z Unive/
│   └── ... /S-COMMERCE_GenZ_UniversityStudent_757_DIB.csv  # Vietnam Gen Z dataset (n = 757)
├── requirements.txt                    # Python dependencies
├── src/
│   ├── data_loader.py                  # Loading, Google Forms normalization & feature engineering
│   ├── stats_engine.py                 # Correlations, group tests, Chi-Square & OLS regression
│   ├── ml_engine.py                    # Regression/Classification ML pipelines & explainability
│   ├── recommender.py                  # Platform scoring, budget split, ROI & 90-day roadmap
│   └── vietnam_comparison.py           # Cross-country loader, construct mapping & tests
└── tests/
    └── test_engine.py                  # 7 automated unit tests verifying all modules
```

---

## 3. Data Pipeline & Feature Engineering (`src/data_loader.py`)

### 3.1 Dataset Loading & Google Forms Normalization
- By default, `load_survey_data()` loads [data_augmented.csv](file:///d:/projects/POME%20EL/data_augmented.csv) (**347 rows**: 17 real Google Forms responses + 330 simulated responses) and falls back to [consumer_social_media_survey.xlsx](file:///d:/projects/POME%20EL/consumer_social_media_survey.xlsx) if `data_augmented.csv` is absent.
- `normalize_google_forms_df()` automatically:
  - Renames long Google Forms question headers into clean column names (e.g., `Recommendation_Credibility_Trust`, `Purchase_Intention_Score`).
  - Converts text Likert ratings (`"Strongly Disagree"` → `1`, `"Disagree"` → `2`, `"Neutral"` → `3`, `"Agree"` → `4`, `"Strongly agree"` → `5`).
  - Standardizes inconsistent labels (`"Youtube"` → `"YouTube"`, `"3- 5 hours"` → `"3-5 hours"`).
- `load_uploaded_survey()` lets you upload any `.csv` or `.xlsx` file from the sidebar (minimum 20 rows, validated against `REQUIRED_SURVEY_COLUMNS`).

### 3.2 Engineered Composite Features (`enrich_features`)
- **`Engagement_Index`**: Mean of `Regularly_Engage_With_Product_Content` and `Social_Media_Product_Discovery` (1–5 scale).
- **`Promo_Influence_Index`**: Mean of `User_Reviews_Influence`, `Influencer_Influence`, and `Trends_Influence` (1–5 scale).
- **`Trust_Value_Index`**: Mean of `Recommendation_Credibility_Trust` and `Product_Information_Usefulness` (1–5 scale).
- **`High_Purchase_Intention`**: Binary target (`1` if `Purchase_Intention_Score >= 4`, else `0`) used for classification models.
- **`Trust_Tier` & `Engagement_Tier`**: Binned into Low, Moderate, and High tiers to analyze interaction effects.

---

## 4. Complete Study Guide: Statistical Concepts (`src/stats_engine.py`)

### 4.1 Correlation: Spearman $\rho$ vs. Pearson $r$
- **What it measures:** The strength and direction of the relationship between two variables, ranging from **$-1.0$** (perfect negative relationship) to **$+1.0$** (perfect positive relationship). **$0$** means no relationship.
- **Pearson ($r$):** Measures **linear** correlation assuming continuous, normally distributed data.
- **Spearman Rank Correlation ($\rho$):** Measures **monotonic** rank-order correlation. **Recommended for this project** because survey responses on a 1–5 Likert scale are *ordinal* (ranked categories), not continuous measurements.
- **Observed Result on `data_augmented.csv` ($n = 347$):**
  - `Recommendation_Credibility_Trust` vs. `Purchase_Intention_Score`: **$\rho = 0.7348$** (strongest predictor)
  - `Overall_Social_Media_Influence`: **$\rho = 0.6333$**
  - `Product_Information_Usefulness`: **$\rho = 0.5877$**
  - `User_Reviews_Influence`: **$\rho = 0.4779$**

### 4.2 $p$-value & Statistical Significance ($\alpha = 0.05$)
- **What it defines:** The probability of observing a relationship or group difference at least as extreme as the one in your sample **if the null hypothesis (no real effect) were true**.
- **Rule of thumb:** If **$p < 0.05$**, the result is considered **statistically significant** (unlikely to be due to random chance alone).

### 4.3 Group Comparison Tests (`run_group_comparison_tests`)
Used to check whether `Purchase_Intention_Score` differs significantly across groups (e.g., across platforms or age cohorts):
- **Kruskal-Wallis $H$ Test:** Non-parametric test for **3 or more groups** (e.g., `Instagram` vs. `YouTube` vs. `Facebook` vs. `X` vs. `Other`). Does not assume normal distribution—ideal for Likert data.
- **Mann-Whitney $U$ Test:** Non-parametric test for **2 groups** (e.g., `Male` vs. `Female`, or `Primary Cohort` vs. `Vietnam Cohort`).
- **One-Way ANOVA ($F$-Statistic):** Parametric test comparing group means; included alongside non-parametric tests for robustness.

### 4.4 Chi-Square ($\chi^2$) Test & Cramér's $V$ (`run_chi_square_tests`)
- **Chi-Square ($\chi^2$):** Tests whether two **categorical** variables are independent or associated (e.g., *Does `Trust_Tier` relate to `High_Purchase_Intention`?*).
- **df (Degrees of Freedom):** $(rows - 1) \times (columns - 1)$.
- **Cramér's $V$:** Measures the **strength of association** from `0` (no association) to `1` (complete association). Unlike $\chi^2$, it does not inflate simply because sample size is large.

### 4.5 Multiple Linear Regression (OLS) (`run_ols_regression`)
Models `Purchase_Intention_Score` as a weighted sum of all behavioral and trust predictors simultaneously:
$$\hat{y} = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \dots + \beta_k x_k$$
- **$R^2$ (Coefficient of Determination):** Defines the **proportion of variance** in `Purchase_Intention_Score` explained by the predictors together.
  - Range: `0.0` to `1.0`. On `data_augmented.csv`, **OLS $R^2 = 0.6056$** means ~**60.6%** of the variation in Gen Z purchase intention is explained by the survey factors.
- **Adjusted $R^2$:** Adjusts $R^2$ downward if unnecessary predictors are added, penalizing model complexity. On `data_augmented.csv`, **Adjusted $R^2 = 0.5951$**.
- **Coefficient ($\beta$):** Expected change in `Purchase_Intention_Score` for a 1-unit increase in that predictor, holding all other predictors constant.
- **Std. Beta:** Standardized coefficient (in standard-deviation units) so you can fairly compare which predictor has the largest relative effect.
- **$t$-Statistic & $p$-value:** Tests whether each individual predictor's $\beta$ is significantly different from `0`.

---

## 5. Complete Study Guide: Machine Learning (`src/ml_engine.py`)

### 5.1 Train/Test Split & 5-Fold Cross-Validation
- **80/20 Stratified Split:** 80% of the data trains the model; 20% is held out as unseen test data to measure real generalization.
- **5-Fold Cross-Validation (CV):** Splits the training set into 5 folds, trains on 4 and validates on 1 (repeating 5 times), then averages the score (`5-Fold CV R²` or `5-Fold CV AUC`). This prevents overfitting and proves stability.

### 5.2 Regression Models (Predicting Exact Score `1–5`)
- **Models Compared:** `Ridge Regression` (linear model with L2 regularization), `Random Forest Regressor` (ensemble of decision trees), `Gradient Boosting Regressor` (sequentially error-correcting trees).
- **Metrics:**
  - **Test $R^2$:** Variance explained on the unseen 20% test set (higher is better; max `1.0`).
  - **RMSE (Root Mean Squared Error):** Average prediction error magnitude in Likert units, penalizing larger errors more heavily (lower is better).
  - **MAE (Mean Absolute Error):** Average absolute difference between predicted and actual score (lower is better).

### 5.3 Classification Models (Predicting `High_Purchase_Intention` $\ge 4$)
- **Models Compared:** `Logistic Regression`, `Random Forest Classifier`, `Gradient Boosting Classifier`.
- **Metrics:**
  - **Test Accuracy:** Percentage of test consumers correctly classified as High Intent vs. Low/Moderate Intent. (Observed Random Forest Accuracy: **84.29%**).
  - **F1-Score:** Harmonic mean of **Precision** (how many predicted high-intent buyers actually are) and **Recall** (how many true high-intent buyers were caught).
  - **ROC-AUC (Area Under the ROC Curve):** Measures how well the model separates High Intent from Low/Moderate Intent across all probability thresholds (`0.5` = random guessing, `1.0` = perfect separation). Observed Random Forest ROC-AUC: **0.9201**.

### 5.4 Permutation Feature Importance & Explainable AI
- **Permutation Feature Importance:** Randomly shuffles one feature at a time on the test set and measures how much the model's $R^2$ drops. A larger drop means the model relies heavily on that feature.
- **Explainable AI Simulator (`explain_single_prediction`):** Compares your custom slider inputs against the dataset's median consumer profile and shows **Positive Lift** (green) vs. **Negative Drag** (red) for each driver.

---

## 6. Business Expansion Planner & Cross-Country Study

### 6.1 Business Expansion Metrics (`src/recommender.py`)
- **Fit Score (`0–100`):** Weighted combination of category-specific driver scores (35%), average purchase intention (25%), primary marketing goal score (20%), and platform audience share (20%).
- **95% Confidence Interval ($\pm 1.96 \times SE$):** Shows the statistical precision of each platform's mean purchase intention score.
- **ROI & Break-Even Estimator (`estimate_roi_breakeven`):**
  - $\text{Profit per Order} = \text{Avg Order Value} \times (\text{Gross Margin \%} / 100)$
  - $\text{Break-Even Orders/Month} = \lceil \text{Monthly Budget} / \text{Profit per Order} \rceil$
  - $\text{Max Target CPA} = \text{Profit per Order}$ (spending more per acquisition than this loses money).

### 6.2 Vietnam Cross-Country Constructs (`src/vietnam_comparison.py`)
The Vietnam dataset (`S-COMMERCE_GenZ_UniversityStudent_757_DIB.csv`, $n = 757$, ages 18–27) uses Technology Acceptance & Social Commerce constructs:
- **`PU_Usefulness` (PU1–PU4):** Perceived Usefulness of social commerce platforms.
- **`PEU_EaseOfUse` (PEU1–PEU4):** Perceived Ease of Use.
- **`FSC_Familiarity` (FSC1–FSC3):** Familiarity with Social Commerce.
- **`SP_SocialPresence` (SP1–SP4):** Social Presence & peer interaction frequency.
- **`TP_Trust` (TP1–TP3):** Trust in social commerce platforms.
- **`IB_PurchaseIntention` (IB1–IB4):** Intention to Buy / follow friend recommendations.
- **`AUB_ActualUsage` (AUB1–AUB4):** Actual Usage Behavior.

---

## 7. Setup, Running & Testing

```powershell
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run automated unit tests (7 tests covering data, stats, ML, recommender & Vietnam study)
python -m unittest discover -s tests -v

# 3. Launch the interactive dashboard
streamlit run app.py
```
Open `http://localhost:8501` in your browser.
