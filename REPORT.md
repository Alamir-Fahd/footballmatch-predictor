# Technical Report: Multi-League Football Match Outcome Prediction & Performance Analytics Using Apache Spark

---

## 1. Problem Statement & Motivation

Football (soccer) match outcome prediction is a high-variance, low-scoring **3-class classification problem**—predicting whether a match ends in a **Home Win (`H`)**, **Draw (`D`)**, or **Away Win (`A`)** strictly from pre-match information. Across decades and dozens of domestic leagues, match records, historical Elo ratings, and betting markets form a large longitudinal dataset well-suited to distributed data processing.

The goal of this project is to design and validate an end-to-end **Apache Spark** analytics and machine learning pipeline that:
1. Cleans, joins, and transforms **238,854+ historical matches** and **273,972+ Elo snapshots** with **zero data leakage**.
2. Extracts multi-league football performance insights using **Spark SQL** and Exploratory Data Analysis (EDA).
3. Benchmarks scalable **Spark MLlib** 3-class classifiers on a strict **chronological holdout split**.
4. Surfaces all findings, model diagnostics, and live match predictions through an interactive **Streamlit + Plotly** dashboard.

---

## 2. Dataset & Source Attribution

- **Dataset:** Club Football Match Data (2000–2025)
- **Source:** Kaggle — <https://www.kaggle.com/datasets/adamgbor/club-football-match-data-2000-2025>
- **Attribution:** Compiled by **Adam Gábor**.
- **Files Processed:**
  - `archive/Matches.csv` — `238,858` raw match records across `48` columns covering **38 domestic divisions** from `2000-07-28` to `2026-09-03`.
  - `archive/EloRatings.csv` — `273,972` historical club Elo rating records across `4` columns (`date`, `club`, `country`, `elo`).

After filtering `4` invalid records with missing full-time targets (`FTResult`, `FTHome`, `FTAway`) and verifying `0` duplicate fixtures on `(division, match_date, home_team, away_team)`, the clean dataset comprises **`238,854` unique matches**.

---

## 3. Methodology & Zero-Data-Leakage Design

A common pitfall in sports analytics is **temporal or target leakage**—accidentally incorporating in-match statistics (e.g., shots, half-time score) or future matches into training features or random train/test splits. We enforced three strict safeguards:

1. **Strictly Pre-Match Window Functions:** Matches were unpivoted into a two-rows-per-match team ledger (`team_matches`) and processed with `Window.partitionBy("team").orderBy("match_date", "match_id").rowsBetween(-5, -1)`. Every rolling 5-game metric (points, average goals scored/conceded/difference, win/draw rate, venue-specific form, and rest days) looks exclusively at prior fixtures. An automated assertion confirmed `0` first-match records contained current or future match information.
2. **Pre-Match Feature Whitelist:** All `30` ML input features are strictly pre-match (Elo ratings & win expectancy, rolling overall & venue 5-match form, rest days, normalized pre-match implied betting probabilities, and league tier). All post-kickoff fields (`ft_home`, `ft_away`, `ht_*`, shots, cards) were excluded from modeling.
3. **Chronological Train / Test Split:**
   - **Training Set (`2000/01 – 2021/22`):** `197,906` matches (`82.9%`)
   - **Holdout Test Set (`2022/23 – 2026/27`):** `40,948` unseen future matches (`17.1%`)
   - Verified with an explicit temporal assertion (`max_train_date < min_test_date`).

---

## 4. Apache Spark / PySpark Architecture

All heavy data processing, feature engineering, analytical aggregation, and machine learning were implemented natively in **Apache Spark 3.5.10**:

- **PySpark DataFrames & Cleaning (`notebooks/01_pyspark_data_pipeline.ipynb`):** Schema casting, missing-value audits, deduplication, deterministic SHA-256 `match_id` generation, and football season derivation (`season_start_year`, `season`).
- **Broadcast Join:** Mapped all 38 division codes to human-readable league names, countries, and tiers using `F.broadcast(league_lookup_df)`.
- **Multi-Table Join (`Matches` × `EloRatings`):** Deduplicated `EloRatings.csv` to earliest pre-match monthly club snapshots via `row_number()` windowing, left-joined onto both `home_team` and `away_team` to backfill missing Elo ratings, and imputed remaining nulls with league-level median Elo (`percentile_approx`) while preserving a `has_elo` flag.
- **Window Functions & Self-Joins:** Unpivoted matches via `unionByName`, computed overall and venue-specific rolling 5-game windows (`rowsBetween(-5, -1)`) and `lag()` rest days, then joined Home and Away pre-match features back onto the match table.
- **Spark SQL:** Registered temporary views (`matches_features`, `team_matches`, `elo_ratings`) to generate analytical Parquet tables (`league_season_summary.parquet`, `team_season_summary.parquet`, `elo_trends.parquet`).
- **Spark MLlib Pipelines (`notebooks/02_eda_and_ml_modeling.ipynb`):** Constructed `VectorAssembler` + `StandardScaler` + multiclass estimator pipelines for `LogisticRegression`, `RandomForestClassifier`, and `MultilayerPerceptronClassifier`, evaluated with `MulticlassClassificationEvaluator` and distributed PySpark Multi-Class Log-Loss.

---

## 5. Exploratory Data Analysis Findings

1. **Persistent Home-Field Advantage:** Across all `238,854` matches, Home teams win **44.57%** of the time, Away teams win **28.93%**, and **26.50%** end in Draws. Longitudinal tracking clearly reveals the historic **2020/21 COVID-19 dip**, when matches played behind closed doors sharply narrowed the gap between Home and Away win rates.
2. **Top-5 European League Profiles:**
   - **Bundesliga (Germany)** leads in scoring (`2.96` goals/match), followed by **Premier League** (`2.72`), **La Liga** (`2.67`), **Serie A** (`2.67`), and **Ligue 1** (`2.50`).
   - **La Liga** exhibits the highest average club Elo (`1741.2`) and strongest home win rate (`47.18%`) among the Top-5 leagues.
3. **Elo Differential Signal:** Observed Home Win probability follows a smooth, monotonic sigmoid curve with respect to `elo_diff = home_elo - away_elo`, while Draw probability peaks near `elo_diff ≈ 0` (~28–30%) and declines sharply in mismatched fixtures.

---

## 6. Spark MLlib Model Results & Evaluation

All models were evaluated strictly on the **`40,948`-match chronological holdout set (`2022/23–2026/27`)**:

| Model | Accuracy | Weighted F1 | Macro F1 | Multi-Class Log-Loss |
|---|---:|---:|---:|---:|
| Majority-Class Baseline | 43.67% | 0.2655 | 0.2026 | 1.0747 |
| Random Forest (100 trees, depth 8) | 50.43% | 0.4208 | 0.3707 | 1.0026 |
| Logistic Regression (Multinomial, L2) | 50.45% | 0.4243 | 0.3752 | 1.0008 |
| **Multilayer Perceptron (`[30, 32, 16, 3]`)** | **50.46%** | **0.4248** | **0.3757** | **1.0005** |

### Key Analytical Takeaways
- **Substantial Lift Over Baseline:** All three Spark MLlib models outperform the naive Majority-Class baseline by **+6.8 percentage points in Accuracy** and **−0.074 in Multi-Class Log-Loss**, achieving results consistent with established academic benchmarks for zero-leakage multi-league football prediction.
- **Best Probabilistic Calibration:** The **Multilayer Perceptron (MLlib)** achieved the best overall Accuracy (`50.46%`), Weighted F1 (`0.4248`), Macro F1 (`0.3757`), and Log-Loss (`1.0005`), closely followed by **Multinomial Logistic Regression** (`50.45%` accuracy, `1.0008` Log-Loss).
- **Draw Class Difficulty (Confusion Matrix Insight):** As expected in football modeling, Draws are the hardest class to predict as the argmax outcome because their predicted probability rarely exceeds ~32–35% even in evenly matched games; consequently, models optimize Log-Loss by outputting well-calibrated Draw probabilities rather than over-predicting Draw as the hard label.
- **Top Predictive Features (Random Forest):** Pre-match market implied probabilities (`prob_home_implied`: `0.307`, `prob_away_implied`: `0.299`, `prob_draw_implied`: `0.077`), Elo strength (`elo_expected_home`: `0.100`, `elo_diff`: `0.074`), and our engineered PySpark rolling form differentials (`venue_form5_points_diff`: `0.029`, `form5_gd_diff`: `0.028`, `form5_points_diff`: `0.017`).

---

## 7. Interactive Dashboard

The **Streamlit + Plotly** dashboard (`dashboard/app.py`) reads directly from the PySpark Parquet/CSV/JSON outputs in `output/` and provides:
- **Dynamic KPI Cards** (Filtered Matches, Home/Away Win Rates, Avg Goals, Best MLlib Accuracy & Log-Loss).
- **Sidebar Filters** (League presets/multiselect, Season Start Year slider, Spotlight Team selector).
- **Four Organized Views:** (1) *Macro & League EDA*, (2) *Team & Elo Analytics*, (3) *Spark MLlib Evaluation* (with interactive 3×3 confusion matrix, feature importances, and holdout predictions explorer), and (4) *Interactive Match Outcome Predictor* computing exact live 3-class probabilities using exported Spark MLlib Logistic Regression weights.

---

## 8. Conclusion & Future Work

This project demonstrates a complete, reproducible Big Data Analytics workflow built on **Apache Spark**—from raw multi-table ingestion and zero-leakage Window feature engineering to scalable Spark MLlib 3-class classification and interactive visual delivery.

**Future Enhancements:**
- Incorporate player-level expected goals (`xG`), injury/lineup availability, and head-to-head historical records.
- Apply class-threshold tuning or cost-sensitive weighting to improve hard-label Draw recall where desired.
- Automate seasonal retraining and Parquet refreshes via a scheduled Spark job (e.g., Apache Airflow).
