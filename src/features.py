import numpy as np
import pandas as pd

CATEGORICAL_COLS = ["zipcode", "waterfront", "condition"]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create deterministic, leak-free features from preprocessed King County data."""
    out = df.copy()

    # Parse sale date (e.g., '20141013T000000') into sale_year and sale_month
    if "date" in out.columns:
        raw_date = out["date"].astype(str).str.strip()
        yyyymmdd = raw_date.str.extract(r"(\d{8})", expand=False)
        parsed_dt = pd.to_datetime(yyyymmdd, format="%Y%m%d", errors="coerce")
        fallback_dt = pd.to_datetime(raw_date, errors="coerce")
        parsed_dt = parsed_dt.fillna(fallback_dt)

        out["sale_year"] = parsed_dt.dt.year.fillna(2015).astype(int)
        out["sale_month"] = parsed_dt.dt.month.fillna(6).astype(int)
        out = out.drop(columns=["date"])
    else:
        out["sale_year"] = 2015
        out["sale_month"] = 6

    # House age and renovation features
    if "yr_built" in out.columns:
        out["house_age"] = np.maximum(0, out["sale_year"] - out["yr_built"]).astype(int)

    if "yr_renovated" in out.columns:
        renov_yr = pd.to_numeric(out["yr_renovated"], errors="coerce").fillna(0)
        built_yr = pd.to_numeric(
            out.get("yr_built", out["sale_year"]), errors="coerce"
        ).fillna(out["sale_year"])
        out["was_renovated"] = (renov_yr > 0).astype(int)
        ref_yr = np.where(renov_yr > 0, renov_yr, built_yr)
        out["years_since_renov"] = np.maximum(0, out["sale_year"] - ref_yr).astype(int)

    # Spatial and structural ratios
    if {"sqft_living", "sqft_lot"}.issubset(out.columns):
        out["living_to_lot_ratio"] = out["sqft_living"] / (
            out["sqft_lot"].clip(lower=0) + 1.0
        )

    if {"sqft_living", "sqft_living15"}.issubset(out.columns):
        out["living_vs_neighbors15"] = out["sqft_living"] / (
            out["sqft_living15"].clip(lower=0) + 1.0
        )

    if {"bathrooms", "bedrooms"}.issubset(out.columns):
        out["bath_per_bed"] = out["bathrooms"] / (
            out["bedrooms"].clip(lower=0) + 1.0
        )

    if "sqft_basement" in out.columns:
        out["has_basement"] = (
            pd.to_numeric(out["sqft_basement"], errors="coerce").fillna(0) > 0
        ).astype(int)

    # Keep categorical columns as clean strings
    for col in CATEGORICAL_COLS:
        if col in out.columns:
            out[col] = out[col].astype(str).str.strip()

    return out


def get_feature_columns(
    df_engineered: pd.DataFrame, target_col: str = "price"
) -> tuple[list[str], list[str]]:
    """Return (numeric_cols, categorical_cols) excluding the target column."""
    cols = [c for c in df_engineered.columns if c != target_col]
    cat_cols = [c for c in CATEGORICAL_COLS if c in cols]
    num_cols = [c for c in cols if c not in cat_cols]
    return num_cols, cat_cols
