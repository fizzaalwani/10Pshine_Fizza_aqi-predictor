# 🌍 AQI Predictor — Serverless ML Pipeline

Predict Air Quality Index (AQI) for the next **3 days** using a fully automated, serverless ML pipeline.

---

## 📐 Architecture

```
Weather & Pollution API
        │
        ▼ (every 1h via GitHub Actions)
┌─────────────────────┐
│  Feature Pipeline   │  → computes features + targets
└─────────────────────┘
        │
        ▼
┌─────────────────────┐
│  Hopsworks Feature  │  ← Feature Store + Model Registry
│  Store              │
└─────────────────────┘
        │
        ▼ (every 24h via GitHub Actions)
┌─────────────────────┐
│  Training Pipeline  │  → trains best model, logs metrics
└─────────────────────┘
        │
        ▼
┌─────────────────────┐
│  Streamlit Web App  │  → 3-day AQI forecast dashboard
└─────────────────────┘
```

---

## 🚀 Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/your-username/aqi-predictor
cd aqi-predictor
pip install -r requirements.txt
```

### 2. Set Environment Variables

Copy `.env.example` to `.env` and fill in your keys:

```bash
cp .env.example .env
```

| Variable | Where to get it |
|---|---|
| `AQICN_API_KEY` | https://aqicn.org/api/ (free) |
| `OPENWEATHER_API_KEY` | https://openweathermap.org/api (free tier) |
| `HOPSWORKS_API_KEY` | https://app.hopsworks.ai (free tier) |
| `HOPSWORKS_PROJECT` | Your Hopsworks project name |

### 3. Backfill Historical Data

```bash
python src/feature_pipeline/backfill.py --city "Karachi" --days 90
```

### 4. Train the Model

```bash
python src/training_pipeline/train.py
```

### 5. Launch the Dashboard

```bash
streamlit run app/dashboard.py
```

---

## 📁 Project Structure

```
aqi_predictor/
├── src/
│   ├── feature_pipeline/
│   │   ├── fetch_data.py        # API data fetching
│   │   ├── feature_engineering.py  # Feature computation
│   │   ├── feature_store.py     # Hopsworks integration
│   │   └── backfill.py          # Historical data backfill
│   ├── training_pipeline/
│   │   ├── train.py             # Model training + evaluation
│   │   ├── models.py            # Model definitions
│   │   └── model_registry.py    # Save/load from Hopsworks
│   ├── inference/
│   │   └── predict.py           # Real-time predictions
│   └── utils/
│       ├── alerts.py            # AQI hazard alerts
│       └── logger.py            # Logging setup
├── app/
│   └── dashboard.py             # Streamlit web app
├── tests/
│   ├── test_features.py
│   └── test_models.py
├── .github/workflows/
│   ├── feature_pipeline.yml     # Runs every hour
│   └── training_pipeline.yml    # Runs every day
├── config/
│   └── settings.py              # Global config
├── notebooks/
│   └── EDA.ipynb                # Exploratory Data Analysis
├── requirements.txt
└── .env.example
```

---

## 🔧 CI/CD (GitHub Actions)

- **Feature Pipeline**: runs every hour → fetches fresh data → writes to Hopsworks
- **Training Pipeline**: runs every day → retrains best model → saves to Model Registry

Secrets to add in GitHub → Settings → Secrets:
`AQICN_API_KEY`, `OPENWEATHER_API_KEY`, `HOPSWORKS_API_KEY`, `HOPSWORKS_PROJECT`

---

## 📊 Models Used

| Model | Library | Notes |
|---|---|---|
| Ridge Regression | scikit-learn | Baseline |
| Random Forest | scikit-learn | Good all-rounder |
| XGBoost | xgboost | Usually best tabular |
| LSTM | TensorFlow/Keras | Sequence modelling |

Best model selected automatically by lowest validation RMSE.

---

## 📈 Metrics

- RMSE (Root Mean Squared Error)
- MAE (Mean Absolute Error)
- R² (Coefficient of Determination)

---

## ⚠️ AQI Alert Levels

| AQI | Category | Color |
|---|---|---|
| 0–50 | Good | 🟢 Green |
| 51–100 | Moderate | 🟡 Yellow |
| 101–150 | Unhealthy for Sensitive Groups | 🟠 Orange |
| 151–200 | Unhealthy | 🔴 Red |
| 201–300 | Very Unhealthy | 🟣 Purple |
| 301+ | Hazardous | 🔴 Maroon |
