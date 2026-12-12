# Big Data Analytics Project Proposal

## 1. Project Title
**Multi-League Football Match Outcome Prediction & Performance Analytics Using Apache Spark**

---

## 2. Team Information (5–7 Students)

| # | Student Name | Student ID | Primary Role / Responsibility |
|---|---|---|---|
| 1 | `[Student 1 Name]` | `[ID]` | Project Lead & PySpark Pipeline Architecture |
| 2 | `[Student 2 Name]` | `[ID]` | Data Cleaning, Schema Validation & Spark SQL Analytics |
| 3 | `[Student 3 Name]` | `[ID]` | Window-Function Feature Engineering (Zero-Leakage) |
| 4 | `[Student 4 Name]` | `[ID]` | Exploratory Data Analysis (EDA) & Visualizations |
| 5 | `[Alamir Fahd Mohamed` | `[692400111]` | Spark MLlib Modeling, Tuning & Evaluation |
| 6 | `[Student 6 Name]` | `[ID]` | Interactive Streamlit & Plotly Dashboard Development |
| 7 | `[Student 7 Name]` | `[ID]` | Documentation, Technical Report & Presentation Prep |

---

## 3. Dataset Selection & Source Attribution

- **Dataset Name:** Club Football Match Data (2000–2025)
- **Platform:** Kaggle (Approved Recommended Source)
- **Dataset Link:** <https://www.kaggle.com/datasets/adamgbor/club-football-match-data-2000-2025>
- **Source Attribution:** Compiled and maintained by **Adam Gábor** on Kaggle, aggregating historical club football match results, match statistics, betting odds, and ClubElo ratings across 27+ domestic European and international football divisions from 2000 through 2025.
- **Local Files (`archive/`):**
  - `archive/Matches.csv` — **238,859 match records** across **48 columns** (division, match date/time, home/away teams, Elo ratings, form metrics, full-time & half-time scores/results, shots, shots on target, fouls, corners, cards, and market odds).
  - `archive/EloRatings.csv` — **273,973 historical club Elo records** across **4 columns** (`date`, `club`, `country`, `elo`), enabling multi-table PySpark joins and historical club strength tracking.

---

## 4. Project Description & Problem Statement

Football (soccer) is the world's most widely followed sport, generating massive longitudinal datasets spanning decades, leagues, and clubs. Predicting match outcomes—framed as a **3-class classification problem (Home Win `H`, Draw `D`, Away Win `A`)**—is a classic, challenging Big Data and Machine Learning problem due to low scoring rates, high variance, and evolving team strength across seasons.

In this project, we will build an end-to-end Big Data Analytics pipeline powered by **Apache Spark (PySpark, Spark SQL, and Spark MLlib)** to process over 238,000 matches and 273,000 club Elo records, uncover multi-league performance patterns, train and compare scalable classification models, and deliver an interactive analytics dashboard.

### Key Objectives
1. **Scalable Data Processing with PySpark:** Perform schema inspection, deduplication, missing-value handling, date/season parsing, multi-table joins (`Matches.csv` × `EloRatings.csv`), and analytical aggregations using PySpark DataFrames and Spark SQL.
2. **Leakage-Free Feature Engineering:** Engineer strictly *pre-match* predictive features using PySpark `Window` functions (`rowsBetween(-5, -1)` ordered chronologically by `MatchDate`), including rolling 5-match points, goals scored/conceded, goal difference, win rate, and pre-match Elo differentials.
3. **Exploratory Data Analysis (EDA):** Analyze long-term trends such as home-field advantage across leagues and decades, goal-scoring distributions, Elo rating vs. win probability curves, and league competitiveness.
4. **Machine Learning with Spark MLlib:** Train and benchmark multiple 3-class classifiers (e.g., Logistic Regression, Random Forest, and Multilayer Perceptron / Gradient-Boosted baselines) using a **strict chronological train/test split** (training on older seasons, evaluating on recent seasons) measured by **Accuracy, Macro/Weighted F1-Score, and Multi-Class Log-Loss**.
5. **Interactive Analytics Dashboard:** Build a clean **Streamlit + Plotly** dashboard backed by PySpark-generated Parquet/CSV outputs featuring KPI cards, dynamic League/Season/Team filters, EDA charts, model evaluation visuals (confusion matrix, feature importance), and an interactive match outcome predictor.

---

## 5. Planned Technology Stack

| Layer | Technology |
|---|---|
| **Big Data Processing & SQL** | Apache Spark / PySpark (`pyspark.sql`, Window Functions, Spark SQL) |
| **Machine Learning** | Spark MLlib (`pyspark.ml` Pipelines, Classifiers, Evaluators) |
| **Storage Format** | Apache Parquet (cleaned & aggregated pipeline outputs in `output/`) |
| **Notebooks & EDA** | Jupyter Notebook, Plotly, Matplotlib |
| **Interactive Dashboard** | Streamlit + Plotly |

---

## 6. Project Roadmap & Milestones

| Phase | Scope of Work | Deliverable |
|---|---|---|
| **Phase 1** | Repository setup, team formation & dataset selection | Folder structure + `PROPOSAL.md` |
| **Phase 2** | PySpark data cleaning, joins, window feature engineering & Spark SQL | `notebooks/01_pyspark_data_pipeline.ipynb` + Parquet outputs in `output/` |
| **Phase 3** | Exploratory Data Analysis & Spark MLlib 3-class modeling | `notebooks/02_eda_and_ml_modeling.ipynb` + model metrics & predictions |
| **Phase 4** | Interactive dashboard with KPIs, filters, EDA & ML views | `dashboard/app.py` (Streamlit + Plotly) |
| **Phase 5** | Final integration, documentation & presentation prep | `README.md`, `REPORT.md`, and slide-by-slide presentation outline |