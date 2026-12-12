# Multi-League Football Match Outcome Prediction & Performance Analytics

An end-to-end **Apache Spark (PySpark, Spark SQL, Spark MLlib)** Big Data Analytics project predicting 3-class football match outcomes (**Home Win `H`**, **Draw `D`**, **Away Win `A`**) and analyzing multi-league performance trends across **238,854 matches** and **38 domestic divisions (2000–2025)**.

---

## 1. Dataset & Source Attribution

- **Dataset:** Club Football Match Data (2000–2025)
- **Source:** [Kaggle — `adamgbor/club-football-match-data-2000-2025`](https://www.kaggle.com/datasets/adamgbor/club-football-match-data-2000-2025)
- **Attribution:** Compiled and maintained by **Adam Gábor** on Kaggle.
- **Local Raw Files (`archive/`):**
  - `archive/Matches.csv` (`238,858` raw match rows, `48` columns)
  - `archive/EloRatings.csv` (`273,972` historical club Elo snapshots, `4` columns)

> Place the downloaded Kaggle CSV files inside the `archive/` folder at the repository root before running Phase 2.

---

## 2. Repository Structure

```text
sportspredictionproj/
├── archive/                               # Raw Kaggle CSV files (Matches.csv, EloRatings.csv)
├── data/                                  # Optional staging directory
├── notebooks/
│   ├── 01_pyspark_data_pipeline.ipynb     # Phase 2: PySpark cleaning, joins, Window features & Spark SQL
│   └── 02_eda_and_ml_modeling.ipynb       # Phase 3: EDA visualizations & Spark MLlib 3-class modeling
├── output/                                # Clean Parquet, CSV, JSON & PNG artifacts from PySpark
│   ├── matches_features.parquet/          # 238,854 rows x 70 cols (ML-ready, 0 nulls in features)
│   ├── league_season_summary.parquet/     # 792 rows x 14 cols (Spark SQL aggregation)
│   ├── team_season_summary.parquet/       # 14,804 rows x 17 cols (Spark SQL aggregation)
│   ├── elo_trends.parquet/                # 13,337 rows x 7 cols (Spark SQL aggregation)
│   ├── test_predictions.parquet/          # 40,948 holdout test predictions with probabilities
│   ├── model_metrics.csv                  # Model comparison metrics (Accuracy, F1, Log-Loss)
│   ├── feature_importance.csv             # Random Forest importances & LR coefficients
│   ├── confusion_matrix.csv               # 3x3 confusion matrices for all MLlib models
│   ├── lr_model_weights.json              # Exported Spark MLlib LR + StandardScaler weights
│   └── figures/                           # Saved EDA & ML evaluation PNG figures
├── dashboard/
│   └── app.py                             # Phase 4: Interactive Streamlit + Plotly dashboard
├── PROPOSAL.md                            # Phase 1: Project proposal & team roles
├── REPORT.md                              # Phase 5: Concise technical report
├── requirements.txt                       # Python dependencies
└── README.md                              # Setup & execution guide
```

---

## 3. Environment Setup (macOS / Linux)

### Prerequisites
- **Java 17 (OpenJDK 17)** — required by Apache Spark 3.5.x
- **Python 3.12**

On macOS with Homebrew:
```bash
brew install openjdk@17 python@3.12
```

### Create Virtual Environment & Install Dependencies
```bash
/opt/homebrew/bin/python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

*(Optional)* Export `JAVA_HOME` in your shell if not already configured (the notebooks also auto-detect Homebrew OpenJDK 17):
```bash
export JAVA_HOME="/opt/homebrew/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home"
```

---

## 4. How to Run the Full Pipeline

### Step 1 — Run Phase 2: PySpark ETL, Window Feature Engineering & Spark SQL
Execute `notebooks/01_pyspark_data_pipeline.ipynb` interactively in Jupyter or headlessly via `nbconvert`:
```bash
.venv/bin/jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=600 notebooks/01_pyspark_data_pipeline.ipynb
```
This produces all cleaned and aggregated Parquet datasets in `output/`.

### Step 2 — Run Phase 3: Exploratory Data Analysis & Spark MLlib Modeling
Execute `notebooks/02_eda_and_ml_modeling.ipynb`:
```bash
.venv/bin/jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=900 notebooks/02_eda_and_ml_modeling.ipynb
```
This trains and evaluates **Logistic Regression**, **Random Forest**, and **Multilayer Perceptron** in Spark MLlib on a strict chronological split (`Train <= 2021/22`, `Test >= 2022/23`) and exports metrics, confusion matrices, feature importances, holdout predictions, and model weights to `output/`.

### Step 3 — Launch Phase 4: Interactive Streamlit + Plotly Dashboard
```bash
.venv/bin/streamlit run dashboard/app.py
```
Open the local URL printed in the terminal (default: `http://localhost:8501`) to explore:
- **Macro & League EDA** (outcome share, Home-Field Advantage trend, league scoring profiles, Elo win-rate curve)
- **Team & Elo Analytics** (club leaderboard & single-club season/Elo deep dive)
- **Spark MLlib Evaluation** (benchmark metrics, interactive 3×3 confusion matrix, feature importances, holdout predictions explorer)
- **Interactive Match Outcome Predictor** (live 3-class softmax probabilities powered by the trained Spark MLlib Logistic Regression weights)

---

## 5. Key Results Summary

| Model (Chronological Holdout: 40,948 Matches) | Accuracy | Weighted F1 | Macro F1 | Multi-Class Log-Loss |
|---|---:|---:|---:|---:|
| Majority-Class Baseline | 43.67% | 0.2655 | 0.2026 | 1.0747 |
| Random Forest (Spark MLlib) | 50.43% | 0.4208 | 0.3707 | 1.0026 |
| Logistic Regression (Spark MLlib) | 50.45% | 0.4243 | 0.3752 | 1.0008 |
| **Multilayer Perceptron (Spark MLlib)** | **50.46%** | **0.4248** | **0.3757** | **1.0005** |
