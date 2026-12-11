# 📱 Mobile Price Range Classification

An end-to-end Machine Learning and Statistical Analysis project built to help Bob estimate mobile phone price tiers (`0`: Low Cost, `1`: Medium Cost, `2`: High Cost, `3`: Very High Cost) based on hardware specifications.

---

## 🎯 Problem Statement

Bob has started his own mobile company and wants to compete with major brands like Apple and Samsung. Instead of guessing prices in a competitive market, Bob collected mobile sales and hardware data across various manufacturers. 

The goal of this project is to identify which hardware features drive mobile pricing and build a reliable, reproducible classification pipeline that predicts a phone's **price range tier (`0` to `3`)**.

---

## 📊 Dataset Overview

* **Training Set:** `2,000` rows and `21` columns (20 features + target `price_range`)
* **Test Set:** `1,000` rows and `21` columns (`id` + 20 features)
* **Data Quality:** `0` missing (`NULL`) values and `0` duplicate rows.
* **Target Variable (`price_range`):** Balanced across 4 ordered classes (`0` = Low, `1` = Medium, `2` = High, `3` = Very High).

### Feature Dictionary

| Feature | Description | Feature | Description |
| :--- | :--- | :--- | :--- |
| `battery_power` | Total energy a battery can store (mAh) | `pc` | Primary camera megapixels |
| `blue` | Has Bluetooth (`1`) or not (`0`) | `px_height` | Pixel resolution height |
| `clock_speed` | Microprocessor execution speed | `px_width` | Pixel resolution width |
| `dual_sim` | Has dual SIM support (`1`) or not (`0`) | `ram` | Random Access Memory (MB) |
| `fc` | Front camera megapixels | `sc_h` | Screen height of mobile (cm) |
| `four_g` | Has 4G (`1`) or not (`0`) | `sc_w` | Screen width of mobile (cm) |
| `int_memory` | Internal memory (GB) | `talk_time` | Longest single battery charge call time |
| `m_dep` | Mobile depth (cm) | `three_g` | Has 3G (`1`) or not (`0`) |
| `mobile_wt` | Weight of mobile phone (g) | `touch_screen` | Has touch screen (`1`) or not (`0`) |
| `n_cores` | Number of processor cores | `wifi` | Has Wi-Fi (`1`) or not (`0`) |

---

## 📈 Statistical Inference (`OrderedModel` Results)

Before building predictive classifiers, an **Ordinal Logistic Regression (`OrderedModel`)** was fitted to validate the statistical significance of top continuous predictors:

* **Log-Likelihood:** `-175.77` | **AIC:** `365.5` | **BIC:** `404.7`
* **Key Drivers (p < 0.001):**
  * **`ram`:** `coef = 0.0287` (z = 13.351, p = 0.000) — Strongest positive driver of price tier.
  * **`battery_power`:** `coef = 0.0180` (z = 13.019, p = 0.000) — Highly significant positive impact.
  * **`px_height`:** `coef = 0.0104` (z = 12.250, p = 0.000) — Significant positive impact.
  * **`px_width`:** `coef = 0.0104` (z = 12.044, p = 0.000) — Significant positive impact.

---

## ⚙️ Preprocessing & Modeling Workflow

1. **Data Ingestion & Cleaning:** Removed helper/ID columns and aligned feature schemas across train and test splits.
2. **Skewness Handling:** Applied `np.log1p` transformation to right-skewed continuous columns (`fc`, `px_height`, `sc_w`).
3. **Feature Scaling:** Applied `StandardScaler` inside a leak-free Scikit-Learn `ColumnTransformer` and `Pipeline`, keeping binary `0/1` flags untouched.
4. **Validation Strategy:** Evaluated models on a stratified holdout validation split and **5-Fold Stratified Cross-Validation** across the training set.

### 🏆 Model Benchmark Results

| Model | Single Holdout Val Accuracy (%) | 5-Fold Mean CV Accuracy (%) | CV Std Dev (%) |
| :--- | :---: | :---: | :---: |
| **Logistic Regression (`C=10.0`)** | **94.17%** | **94.45%** | **± 1.58%** |
| **SVM (Linear Kernel, `C=10.0`)** | 93.50% | 94.10% | ± 0.51% |
| **Linear Discriminant Analysis (LDA)** | 93.75% | 92.90% | ± 1.01% |
| **XGBoost Classifier** | 94.25% | 91.15% | ± 2.00% |
| **SVM (RBF Kernel)** | 90.50% | — | — |
| **Random Forest Classifier** | 90.25% | — | — |

### ✅ Final Model Selection & Test Predictions
**Logistic Regression (`C=10.0`)** was selected as the final production model because it achieved the highest **5-Fold Mean CV Accuracy (`94.45%`)** and **`94.17%` Validation Accuracy**, outperforming tree-based models due to the strong linear boundaries of `ram` and `battery_power`.

On the `1,000` unseen test phones, the final pipeline generated a well-balanced distribution across all four tiers:
* **Tier `0` (Low):** `259` phones
* **Tier `1` (Medium):** `225` phones
* **Tier `2` (High):** `259` phones
* **Tier `3` (Very High):** `257` phones

---

## 🔄 Project Structure & DVC Pipeline

This repository uses **Git** for code tracking and **DVC (Data Version Control)** for dataset, model, and metric versioning across a 4-stage pipeline (`data_ingestion` → `preprocessing` → `train` → `evaluate`).

### Pipeline DAG
```mermaid
flowchart TD
        node1["data\raw\test.csv.dvc"]
        node2["data\raw\train.csv.dvc"]
        node3["data_ingestion"]
        node4["evaluate"]
        node5["preprocessing"]
        node6["train"]
        node1-->node3
        node2-->node3
        node3-->node5
        node5-->node4
        node5-->node6
        node6-->node4
```

### Repository Layout
```text
├── config/
│   └── config.yaml           # Dataset, feature, and artifact paths
├── data/
│   ├── raw/                  # Tracked via DVC (.dvc pointer files)
│   ├── data_ingestion/       # Cleaned datasets
│   ├── processed/            # Train/val/test splits
│   └── train/                # Validation predictions
├── experiments/              # Exploratory Data Analysis & statistical notebooks
├── models/
│   └── logistic_model.pkl    # Tracked via DVC
├── reports/
│   └── metrics.json          # Tracked CV & validation accuracy metrics
├── src/
│   ├── data_ingestion.py
│   ├── preprocessing.py
│   ├── train.py
│   └── evaluate.py
├── dvc.yaml                  # DVC reproducible pipeline stages
├── dvc.lock                  # DVC pipeline state lockfile
├── params.yaml               # Tunable model hyperparameters
└── README.md
```

### Quickstart Commands

1. **Clone the repository and install dependencies:**
   ```bash
   git clone <your-repo-url>
   cd mobile-price-classification
   pip install -r requirements.txt
   ```

2. **Reproduce the entire DVC pipeline:**
   ```bash
   dvc repro
   ```

3. **Inspect tracked model metrics:**
   ```bash
   dvc metrics show
   ```
