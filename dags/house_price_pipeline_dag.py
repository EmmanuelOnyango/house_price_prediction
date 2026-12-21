import json
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

try:
    from airflow.sdk import DAG
    from airflow.providers.standard.operators.python import PythonOperator
except ImportError:
    from airflow import DAG
    from airflow.operators.python import PythonOperator

PROJECT_DIR = Path(
    os.environ.get("PROJECT_DIR", "/content/drive/MyDrive/datasets/house_price_mlops")
)
SRC_DIR = PROJECT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def _pull_path(ti, key: str, task_id: str, fallback: Path) -> Path:
    val = ti.xcom_pull(key=key, task_ids=task_id)
    return Path(val) if val else fallback


def validate_inputs_and_split(**context):
    clean_csv = PROJECT_DIR / "cleaned_house_prices.csv"
    unseen_json = PROJECT_DIR / "unseen_sample.json"
    train_csv = PROJECT_DIR / "train.csv"
    test_csv = PROJECT_DIR / "test.csv"

    if not clean_csv.exists():
        raise FileNotFoundError(f"Missing cleaned dataset: {clean_csv}")
    if not unseen_json.exists():
        raise FileNotFoundError(f"Missing unseen sample payload: {unseen_json}")

    df_clean = pd.read_csv(clean_csv)
    if df_clean.empty:
        raise ValueError("cleaned_house_prices.csv is empty.")

    if not train_csv.exists() or not test_csv.exists():
        train_df, test_df = train_test_split(
            df_clean, test_size=0.2, random_state=42, shuffle=True
        )
        train_df.reset_index(drop=True).to_csv(train_csv, index=False)
        test_df.reset_index(drop=True).to_csv(test_csv, index=False)
        print(f"Created train.csv ({train_df.shape}) and test.csv ({test_df.shape})")
    else:
        print(f"Found existing train.csv and test.csv in {PROJECT_DIR}")

    ti = context["ti"]
    ti.xcom_push(key="clean_csv", value=str(clean_csv))
    ti.xcom_push(key="train_csv", value=str(train_csv))
    ti.xcom_push(key="test_csv", value=str(test_csv))
    ti.xcom_push(key="unseen_json", value=str(unseen_json))


def verify_feature_engineering(**context):
    from features import engineer_features, get_feature_columns

    ti = context["ti"]
    train_csv = _pull_path(ti, "train_csv", "validate_inputs_and_split", PROJECT_DIR / "train.csv")
    test_csv = _pull_path(ti, "test_csv", "validate_inputs_and_split", PROJECT_DIR / "test.csv")
    unseen_json = _pull_path(
        ti, "unseen_json", "validate_inputs_and_split", PROJECT_DIR / "unseen_sample.json"
    )

    train_df = pd.read_csv(train_csv)
    test_df = pd.read_csv(test_csv)
    with open(unseen_json, encoding="utf-8") as f:
        unseen_payload = json.load(f)

    X_train_feat = engineer_features(train_df.drop(columns=["price"], errors="ignore"))
    X_test_feat = engineer_features(test_df.drop(columns=["price"], errors="ignore"))
    X_unseen_feat = engineer_features(pd.DataFrame([unseen_payload]))

    if list(X_train_feat.columns) != list(X_test_feat.columns):
        raise ValueError("Train and test engineered feature columns do not match.")
    if list(X_train_feat.columns) != list(X_unseen_feat.columns):
        raise ValueError("Train and unseen_sample engineered feature columns do not match.")

    num_cols, cat_cols = get_feature_columns(X_train_feat, target_col="price")
    print(
        f"Feature schema verified: {len(num_cols)} numeric + {len(cat_cols)} categorical features."
    )


def run_train_and_select(**context):
    from train_and_select import train_and_select_best_model

    ti = context["ti"]
    train_csv = _pull_path(ti, "train_csv", "validate_inputs_and_split", PROJECT_DIR / "train.csv")
    test_csv = _pull_path(ti, "test_csv", "validate_inputs_and_split", PROJECT_DIR / "test.csv")

    meta = train_and_select_best_model(train_path=train_csv, test_path=test_csv)
    meta_path = PROJECT_DIR / "models" / "best_model_meta.json"

    ti.xcom_push(key="best_model_path", value=meta["model_path"])
    ti.xcom_push(key="best_model_meta_path", value=str(meta_path))
    print(f"Best model selected: {meta['run_name']} (RMSE={meta['metrics']['rmse']:.2f})")


def verify_unseen_inference(**context):
    from features import engineer_features

    ti = context["ti"]
    model_path = _pull_path(
        ti,
        "best_model_path",
        "train_and_select_model",
        PROJECT_DIR / "models" / "best_model.joblib",
    )
    unseen_json = _pull_path(
        ti, "unseen_json", "validate_inputs_and_split", PROJECT_DIR / "unseen_sample.json"
    )

    model = joblib.load(model_path)
    with open(unseen_json, encoding="utf-8") as f:
        unseen_payload = json.load(f)

    unseen_feat = engineer_features(pd.DataFrame([unseen_payload]))
    pred = float(model.predict(unseen_feat)[0])
    print(f"Verified unseen inference -> predicted price: ${pred:,.2f}")


default_args = {
    "owner": "mlops",
    "depends_on_past": False,
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 1,
    "retry_delay": timedelta(seconds=15),
}

with DAG(
    dag_id="king_county_house_price_mlops_dag",
    default_args=default_args,
    description="End-to-end training, MLflow tuning, model selection, and unseen inference check",
    schedule=None,
    start_date=datetime(2026, 1, 1),
    catchup=False,
    tags=["mlops", "house-price", "mlflow", "king-county"],
) as dag:
    t_validate = PythonOperator(
        task_id="validate_inputs_and_split",
        python_callable=validate_inputs_and_split,
    )
    t_features = PythonOperator(
        task_id="verify_feature_engineering",
        python_callable=verify_feature_engineering,
    )
    t_train = PythonOperator(
        task_id="train_and_select_model",
        python_callable=run_train_and_select,
    )
    t_infer = PythonOperator(
        task_id="verify_unseen_inference",
        python_callable=verify_unseen_inference,
    )

    t_validate >> t_features >> t_train >> t_infer
