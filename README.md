# King County House Price Prediction — MLOps Pipeline

This is an end-to-end machine learning pipeline for King County house price prediction, combining scikit-learn preprocessing/tuning, SQLite-backed MLflow tracking, Apache Airflow orchestration, and a FastAPI inference service.

## Architecture & Components

* **Feature Engineering (`src/features.py`):** Shared feature transformation logic used across training, Airflow verification, and inference to maintain train/serve parity.
* **Training & Selection:** I implemented multi-model hyperparameter tuning (Ridge, Random Forest, and Gradient Boosting Regressor) inside scikit-learn `Pipeline` objects (`StandardScaler` / `OneHotEncoder`), with `skops_trusted_types` support for `ColumnTransformer` serialization and best-model export to `models/best_model.joblib` + `models/best_model_meta.json`.
* **Experiment Tracking:** SQLite-backed MLflow (`mlflow.db` and `mlruns/`), selecting `GBR_est200_lr008_d5` as the best model.
* **Orchestration:** Airflow 3 DAG (`king_county_house_price_mlops_dag` under `dags/`) covering input validation/splitting, feature verification, training/selection, and unseen inference checks.
* **Inference API (`api/main.py`):** FastAPI service using `lifespan` model loading, a flexible `HouseFeatures` Pydantic schema (handling mixed numeric/string inputs such as `waterfront: "N"` and `condition: "Average"`), `GET /health`, `POST /predict`, and `POST /predict/batch`.

## Repository Layout

* `api/` — FastAPI application (`main.py`)
* `dags/` — Airflow DAG definitions
* `models/` — Persisted best model (`best_model.joblib`) and metadata (`best_model_meta.json`)
* `src/` — Feature engineering and training/selection modules
* `mlruns/` & `mlflow.db` — MLflow experiment tracking artifacts and SQLite backend
* `cleaned_house_prices.csv`, `train.csv`, `test.csv`, `unseen_sample.json` — Dataset splits and held-out sample payload

## Running the API

uvicorn main:app --app-dir api --host 0.0.0.0 --port 8000

## Health Check for the FirstAPI 
curl [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)

## Single Prediction
When running locally without a UI
curl -X POST [http://127.0.0.1:8000/predict](http://127.0.0.1:8000/predict) \
  -H "Content-Type: application/json" \
  -d @unseen_sample.json

  Alternatively, we published it on AI Studio for the demo: https://king-county-house-price-estimator.ai.studio
## Batch Prediction

curl -X POST [http://127.0.0.1:8000/predict/batch](http://127.0.0.1:8000/predict/batch) \
  -H "Content-Type: application/json" \
  -d '{"records": [<house_json_1>, <house_json_2>]}'
