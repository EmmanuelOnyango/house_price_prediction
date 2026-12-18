import json
import os
import sys
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_DIR = Path(
    os.environ.get("PROJECT_DIR", "/content/drive/MyDrive/datasets/house_price_mlops")
)
SRC_DIR = PROJECT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from features import engineer_features, get_feature_columns  # noqa: E402

SKOPS_TRUSTED_TYPES = [
    "sklearn.compose._column_transformer._RemainderColsList",
    "sklearn.tree._tree.Tree",
]


def build_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                cat_cols,
            ),
        ],
        remainder="drop",
    )


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return {"rmse": rmse, "mae": mae, "r2": r2}


def _prepare_split(df: pd.DataFrame, target_col: str) -> tuple[pd.DataFrame, np.ndarray]:
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataframe.")
    y = pd.to_numeric(df[target_col], errors="coerce")
    mask = y.notna()
    df_valid = df.loc[mask].reset_index(drop=True)
    y_valid = y.loc[mask].to_numpy(dtype=float)
    X_feat = engineer_features(df_valid.drop(columns=[target_col]))
    return X_feat, y_valid


def get_hyperparameter_candidates(random_state: int = 42) -> list[tuple[str, object]]:
    """Define hyperparameter configurations across multiple model families."""
    candidates: list[tuple[str, object]] = []

    # 1. Ridge hyperparameter tuning (regularization strength alpha)
    for alpha in [1.0, 10.0, 100.0]:
        candidates.append(
            (f"Ridge_alpha_{alpha}", Ridge(alpha=alpha, random_state=random_state))
        )

    # 2. Random Forest hyperparameter tuning (n_estimators, max_depth, min_samples_leaf)
    rf_grid = [
        {"n_estimators": 100, "max_depth": 12, "min_samples_leaf": 2},
        {"n_estimators": 150, "max_depth": 18, "min_samples_leaf": 1},
        {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 2},
    ]
    for cfg in rf_grid:
        name = (
            f"RF_est{cfg['n_estimators']}"
            f"_d{cfg['max_depth']}_leaf{cfg['min_samples_leaf']}"
        )
        candidates.append(
            (
                name,
                RandomForestRegressor(
                    n_estimators=cfg["n_estimators"],
                    max_depth=cfg["max_depth"],
                    min_samples_leaf=cfg["min_samples_leaf"],
                    n_jobs=-1,
                    random_state=random_state,
                ),
            )
        )

    # 3. Gradient Boosting hyperparameter tuning (n_estimators, learning_rate, max_depth)
    gb_grid = [
        {"n_estimators": 150, "learning_rate": 0.05, "max_depth": 4},
        {"n_estimators": 200, "learning_rate": 0.08, "max_depth": 5},
        {"n_estimators": 250, "learning_rate": 0.10, "max_depth": 6},
    ]
    for cfg in gb_grid:
        name = (
            f"GBR_est{cfg['n_estimators']}"
            f"_lr{str(cfg['learning_rate']).replace('.', '')}_d{cfg['max_depth']}"
        )
        candidates.append(
            (
                name,
                GradientBoostingRegressor(
                    n_estimators=cfg["n_estimators"],
                    learning_rate=cfg["learning_rate"],
                    max_depth=cfg["max_depth"],
                    random_state=random_state,
                ),
            )
        )

    return candidates


def train_and_select_best_model(
    train_path: Path | None = None,
    test_path: Path | None = None,
    target_col: str = "price",
    random_state: int = 42,
    experiment_name: str = "king_county_house_price_mlops",
    registered_model_name: str = "king_county_house_price_best_model",
) -> dict:
    train_csv = train_path or (PROJECT_DIR / "train.csv")
    test_csv = test_path or (PROJECT_DIR / "test.csv")
    models_dir = PROJECT_DIR / "models"
    artifacts_dir = PROJECT_DIR / "mlruns"
    db_path = PROJECT_DIR / "mlflow.db"

    models_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(train_csv)
    test_df = pd.read_csv(test_csv)

    X_train, y_train = _prepare_split(train_df, target_col)
    X_test, y_test = _prepare_split(test_df, target_col)

    num_cols, cat_cols = get_feature_columns(X_train, target_col=target_col)

    tracking_uri = f"sqlite:///{db_path.as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    candidates = get_hyperparameter_candidates(random_state=random_state)
    best_result = None
    leaderboard = []

    for run_name, estimator in candidates:
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(num_cols, cat_cols)),
                ("model", estimator),
            ]
        )

        with mlflow.start_run(run_name=run_name) as run:
            pipeline.fit(X_train, y_train)
            test_preds = pipeline.predict(X_test)
            metrics = evaluate_predictions(y_test, test_preds)

            mlflow.log_param("model_class", estimator.__class__.__name__)
            mlflow.log_param("random_state", random_state)
            mlflow.log_param("train_rows", len(X_train))
            mlflow.log_param("test_rows", len(X_test))
            mlflow.log_param("num_features_count", len(num_cols))
            mlflow.log_param("cat_features_count", len(cat_cols))

            for k, v in estimator.get_params().items():
                if isinstance(v, (int, float, str, bool)) or v is None:
                    mlflow.log_param(f"hp_{k}", v)

            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(
                sk_model=pipeline,
                name="model",
                skops_trusted_types=SKOPS_TRUSTED_TYPES,
            )

            leaderboard.append(
                {
                    "run_name": run_name,
                    "run_id": run.info.run_id,
                    "rmse": metrics["rmse"],
                    "mae": metrics["mae"],
                    "r2": metrics["r2"],
                }
            )

            if best_result is None or metrics["rmse"] < best_result["metrics"]["rmse"]:
                best_result = {
                    "run_id": run.info.run_id,
                    "run_name": run_name,
                    "model_class": estimator.__class__.__name__,
                    "metrics": metrics,
                    "pipeline": pipeline,
                }

    assert best_result is not None

    with mlflow.start_run(run_name=f"BEST_{best_result['run_name']}") as best_run:
        mlflow.log_param("selected_from_run_id", best_result["run_id"])
        mlflow.log_param("selected_run_name", best_result["run_name"])
        mlflow.log_param("model_class", best_result["model_class"])
        mlflow.log_metrics(best_result["metrics"])
        mlflow.sklearn.log_model(
            sk_model=best_result["pipeline"],
            name="best_model",
            registered_model_name=registered_model_name,
            skops_trusted_types=SKOPS_TRUSTED_TYPES,
        )
        best_registry_run_id = best_run.info.run_id

    best_model_path = models_dir / "best_model.joblib"
    joblib.dump(best_result["pipeline"], best_model_path)

    meta = {
        "run_id": best_result["run_id"],
        "best_registry_run_id": best_registry_run_id,
        "run_name": best_result["run_name"],
        "registered_model_name": registered_model_name,
        "model_class": best_result["model_class"],
        "metrics": best_result["metrics"],
        "model_path": str(best_model_path),
        "tracking_uri": tracking_uri,
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "leaderboard": sorted(leaderboard, key=lambda x: x["rmse"]),
    }
    meta_path = models_dir / "best_model_meta.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print("\nHyperparameter Tuning Leaderboard (sorted by Test RMSE):")
    print(pd.DataFrame(meta["leaderboard"]).to_string(index=False))
    print(
        f"\nSelected Best Model: {meta['run_name']} "
        f"(RMSE: {meta['metrics']['rmse']:,.2f} | MAE: {meta['metrics']['mae']:,.2f} | R2: {meta['metrics']['r2']:.4f})"
    )
    print(f"Saved best pipeline: {best_model_path}")
    return meta


if __name__ == "__main__":
    train_and_select_best_model()
