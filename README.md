# Group-Project-Machine-Learning
# Machine Learning-Based Prediction of FFB Rejection and Free Fatty Acid Levels in Palm Oil Supply Chain Logistics

BSD3523 Machine Learning – Group Project, Universiti Malaysia Pahang Al-Sultan Abdullah (UMPSA)

This project predicts the **free fatty acid (FFA) percentage** of fresh fruit bunch (FFB) loads and the **likelihood of batch rejection** at the mill, using truck trip, road, truck, mill and weather data. The aim is to flag high-risk trips early and reduce fruit waste, wasted fuel and lost income, in line with ESG principles for the Malaysian palm oil sector.

## Team

| Name | Role |
|---|---|
| Nur Shakila Shahira binti Shamsuri | Team Leader |
| Muhammad Hafiz bin Muhammad Helmi | Data Engineer |
| Vasanth Kumar A/L Batumalai | Data Analyst |
| Nor Iskandar Iman bin Noorazlind | Machine Learning Engineer |
| Aina Najiha binti Abdul Samad | System Developer |

## Dataset

Synthetic FFB collection logistics dataset supplied by the course lecturer (client). Plantation blocks and mills are fictional and placed in the Pahang region of Malaysia. Period: 1 October 2025 – 30 September 2026.

| Table | Rows | One row is |
|---|---|---|
| `trips.csv` | 9,748 | One truck trip, block → mill (main table, holds both targets) |
| `harvest_daily.csv` | 1,885 | One block harvest event |
| `blocks.csv` | 60 | One plantation block |
| `mills.csv` | 5 | One mill |
| `trucks.csv` | 30 | One truck |
| `weather_daily.csv` | 365 | One day of rainfall and season index |

Join keys: `block_id`, `mill_id`, `truck_id`, `date` (and `date` + `block_id` for harvest).

**Targets:** `ffa_pct` (regression) and `batch_rejected_flag` (classification, 34 of 9,748 trips = 0.35%).

## Repository structure

```
FFB_Project/
├── 00_raw_data/                 original 6 CSV files (never modified)
├── 01_cleaning/                 01_data_cleaning.ipynb  -> *_clean.csv
├── 02_merging/                  02_data_merging.ipynb   -> ffb_merged.csv, data dictionary
├── 03_feature_engineering/      03_feature_engineering.ipynb -> ffb_features.csv,
│                                feature_catalogue.csv, excluded_columns.csv
├── 04_pipeline/                 04_preprocessing_pipeline.ipynb -> train.csv, test.csv
├── 05_modelling/                05_model_training.ipynb -> results/, figures/, models/
│                                ML_methodology_and_results.md (report draft)
├── requirements.txt
└── README.md
```

Each step reads the output of the previous step and saves its own output in its folder.

## How to run

1. Install the libraries:
   ```
   pip install -r requirements.txt
   ```
2. Open the `FFB_Project` folder in VS Code (or upload it to Google Colab, keeping the folder structure).
3. Run the notebooks **in order**, using *Run All* in each:
   `01_cleaning` → `02_merging` → `03_feature_engineering` → `04_pipeline` → `05_modelling`
   (Step 05 takes about 9 minutes on a laptop CPU; no GPU needed.)

## Data engineering pipeline

| Step | What it does | Key result |
|---|---|---|
| 01 Cleaning | Header cleaning, null and duplicate checks, data type conversion, midnight-crossing fix, referential integrity, 6 logical consistency rules, IQR outlier report | No nulls, no duplicates, 0 rule violations; outliers kept as genuine operational events |
| 02 Merging | Left-joins blocks, trucks, mills, weather and harvest onto trips with validated many-to-one joins | 9,748 trips × 48 columns, row count unchanged, 6 post-merge checks passed |
| 03 Feature engineering | Time, calendar, rainfall (categories and lags), palm age group, truck age, dispatch order, mill workload and delay features | 47 features, each tagged **pre-trip** (34) or **on-arrival** (13) |
| 04 Pipeline | Leakage guard, stratified 80/20 train/test split, `ColumnTransformer` (scaling + one-hot encoding), optional SMOTE inside an imbalanced-learn pipeline | 7,798 train / 1,950 test; baseline FFA R² ≈ 0.46 (pre-trip) and 0.47 (full) in 5-fold CV |

**Leakage prevention:** `rejection_pct` (a grading outcome) and all identifiers are excluded from the features. Scaling, encoding and SMOTE are fitted on training folds only, inside the pipeline.

## Modelling and evaluation

Notebook: `05_modelling/05_model_training.ipynb`. Every model is a scikit-learn / imbalanced-learn pipeline (preprocessing + optional SMOTE + model), tuned with **GridSearchCV** (5-fold CV on the training set only) and evaluated **once** on the held-out test set.

**FFA regression (`ffa_pct`)**: Linear Regression, Random Forest, XGBoost

| Model | Features | Test R² | Test RMSE | Test MAE | Train time |
|---|---|---|---|---|---|
| Linear Regression | full (47) | 0.471 | 0.152 | 0.121 | 0.07 s |
| Random Forest | full (47) | 0.464 | 0.153 | 0.122 | 79 s |
| **XGBoost** (selected, lowest CV RMSE) | full (47) | 0.466 | 0.152 | 0.122 | 35 s |
| **XGBoost** (selected) | pre-trip (34) | 0.455 | 0.154 | 0.123 | 0.9 s |

* All models reach the noise ceiling of the data (R² ≈ 0.47); Linear Regression is as accurate as XGBoost at a fraction of the cost.
* Pre-trip features alone give R² ≈ 0.455, so FFA can be estimated before dispatch.
* Main drivers (SHAP + permutation importance): **rainfall / heavy rain** and **harvest-to-mill hours** (plus hours beyond 6 h).
* Permutation test: p = 0.0099, so the model learns real signal.

**Rejection classification (`batch_rejected_flag`)**: Logistic Regression, Random Forest, XGBoost, SVM

* Class imbalance (0.35%, 1:288) is handled by testing SMOTE (inside the pipeline) and class weights as part of each grid search.
* The best CV ROC-AUC is 0.553 (XGBoost + SMOTE). All models are at chance level (test PR-AUC 0.003–0.007 vs 0.0036 chance), and the permutation test gives p = 0.277 (not significant).
* Always predicting "accepted" scores 99.6% accuracy with zero recall, so accuracy is not used to judge models.
* Conclusion: rejection is **not predictable** from the available features, which is consistent with the dataset notes below.

**Exported models** (for the Streamlit app, in `05_modelling/models/`)

| File | Use |
|---|---|
| `ffa_model_pretrip.joblib` | Predicted FFA % before dispatch (34 inputs) |
| `ffa_model_full.joblib` | Predicted FFA % on arrival (47 inputs) |
| `rejection_model.joblib` | Rejection probability: **experimental**, not better than chance |
| `model_metadata.json` | Input feature order, types, valid ranges and categories, metrics, library versions |

Each joblib file is a complete pipeline: pass a one-row `pandas.DataFrame` with the columns in `feature_order` and call `.predict()` (FFA) or `.predict_proba()[:, 1]` (rejection).

## Deployment

*(To be completed by the System Developer: app link and usage instructions.)*

## Notes and limitations

- The data are synthetic, so relationships are simplified and results demonstrate the method rather than a real mill.
- In the data generator, FFA has a random noise component, which limits the achievable R² for FFA to about 0.47.
- Batch rejections occur only at random in this dataset (no load exceeds the 4% FFA rejection threshold used by the generator), so rejection cannot be predicted from the features.

## Acknowledgement

AI tools (Claude) were used for code development support and debugging, as permitted by the course policy. All results were run and checked by the team.
