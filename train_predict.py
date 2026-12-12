"""Train CatBoost freight-rate models and create assessment predictions.

Run from the repository root:
    python train_predict.py --data-dir data --output-dir outputs

The script also runs EDA and writes plots/summary under outputs/eda.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from eda import run_eda

CATEGORICAL_FEATURES = ["pickup", "delivery", "equipment", "route"]
BASE_NUMERIC_FEATURES = [
    "distance", "log_distance", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
    "haversine_distance", "road_to_straight_ratio", "latitude_difference", "longitude_difference",
    "weight_clean", "weight_missing_or_invalid", "weight_per_mile", "log_weight",
    "year", "month", "day", "day_of_week", "day_of_year", "week_of_year", "is_weekend",
    "month_sin", "month_cos", "day_of_week_sin", "day_of_week_cos",
]
FULL_FEATURES = CATEGORICAL_FEATURES + BASE_NUMERIC_FEATURES + ["market_index", "quote_signal"]
DECEMBER_FEATURES = CATEGORICAL_FEATURES + BASE_NUMERIC_FEATURES


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Required input file not found: {path}")
    return pd.read_csv(path)


def haversine_miles(lat1, lon1, lat2, lon2):
    radius_miles = 3958.7613
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 2 * radius_miles * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def build_city_lookup(train: pd.DataFrame) -> dict[str, tuple[float, float]]:
    pickup = train[["pickup", "pickup_lat", "pickup_lon"]].rename(
        columns={"pickup": "city", "pickup_lat": "lat", "pickup_lon": "lon"}
    )
    delivery = train[["delivery", "delivery_lat", "delivery_lon"]].rename(
        columns={"delivery": "city", "delivery_lat": "lat", "delivery_lon": "lon"}
    )
    coords = pd.concat([pickup, delivery], ignore_index=True).drop_duplicates()
    consistency = coords.groupby("city")[["lat", "lon"]].nunique()
    inconsistent = consistency[(consistency > 1).any(axis=1)]
    if not inconsistent.empty:
        raise ValueError(f"City coordinate lookup is ambiguous for: {inconsistent.index.tolist()[:10]}")
    return {
        row.city: (float(row.lat), float(row.lon))
        for row in coords.drop_duplicates("city").itertuples(index=False)
    }


def enrich_december_coordinates(december: pd.DataFrame, city_lookup: dict[str, tuple[float, float]]) -> pd.DataFrame:
    result = december.copy()
    unknown = (set(result["pickup"]) | set(result["delivery"])) - set(city_lookup)
    if unknown:
        raise ValueError(f"No historical coordinates found for December cities: {sorted(unknown)}")
    result["pickup_lat"] = result["pickup"].map(lambda city: city_lookup[city][0])
    result["pickup_lon"] = result["pickup"].map(lambda city: city_lookup[city][1])
    result["delivery_lat"] = result["delivery"].map(lambda city: city_lookup[city][0])
    result["delivery_lon"] = result["delivery"].map(lambda city: city_lookup[city][1])
    return result


def make_features(frame: pd.DataFrame) -> pd.DataFrame:
    x = frame.copy()
    x["date"] = pd.to_datetime(x["date"], errors="coerce")
    if x["date"].isna().any():
        raise ValueError("Invalid dates found in input data")
    x["route"] = x["pickup"].astype(str) + " -> " + x["delivery"].astype(str)
    x["log_distance"] = np.log1p(pd.to_numeric(x["distance"], errors="coerce").clip(lower=0))
    x["haversine_distance"] = haversine_miles(
        x["pickup_lat"].astype(float), x["pickup_lon"].astype(float),
        x["delivery_lat"].astype(float), x["delivery_lon"].astype(float),
    )
    x["road_to_straight_ratio"] = x["distance"] / x["haversine_distance"].replace(0, np.nan)
    x["latitude_difference"] = (x["pickup_lat"] - x["delivery_lat"]).abs()
    x["longitude_difference"] = (x["pickup_lon"] - x["delivery_lon"]).abs()

    raw_weight = pd.to_numeric(x["weight"], errors="coerce")
    invalid_weight = raw_weight.isna() | (raw_weight <= 0)
    x["weight_missing_or_invalid"] = invalid_weight.astype(int)
    x["weight_clean"] = raw_weight.where(raw_weight > 0)
    x["weight_per_mile"] = x["weight_clean"] / x["distance"].replace(0, np.nan)
    x["log_weight"] = np.log1p(x["weight_clean"].clip(lower=0))

    x["year"] = x["date"].dt.year
    x["month"] = x["date"].dt.month
    x["day"] = x["date"].dt.day
    x["day_of_week"] = x["date"].dt.dayofweek
    x["day_of_year"] = x["date"].dt.dayofyear
    x["week_of_year"] = x["date"].dt.isocalendar().week.astype(int)
    x["is_weekend"] = (x["day_of_week"] >= 5).astype(int)
    x["month_sin"] = np.sin(2 * np.pi * x["month"] / 12)
    x["month_cos"] = np.cos(2 * np.pi * x["month"] / 12)
    x["day_of_week_sin"] = np.sin(2 * np.pi * x["day_of_week"] / 7)
    x["day_of_week_cos"] = np.cos(2 * np.pi * x["day_of_week"] / 7)

    for col in CATEGORICAL_FEATURES:
        x[col] = x[col].fillna("Unknown").astype(str)
    return x


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mape_pct": float(np.mean(np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), 1e-8))) * 100),
        "r2": float(r2_score(y_true, y_pred)),
    }


def make_model(iterations: int = 2500) -> CatBoostRegressor:
    return CatBoostRegressor(
        iterations=iterations,
        depth=8,
        learning_rate=0.05,
        loss_function="RMSE",
        eval_metric="RMSE",
        l2_leaf_reg=5.0,
        random_seed=42,
        verbose=False,
        allow_writing_files=False,
        thread_count=-1,
    )


def fit_cv_model(
    x_train: pd.DataFrame, y_train: np.ndarray,
    x_valid: pd.DataFrame, y_valid: np.ndarray,
    features: list[str],
) -> tuple[CatBoostRegressor, int, np.ndarray]:
    model = make_model()
    cat_features = [name for name in CATEGORICAL_FEATURES if name in features]
    model.fit(
        x_train[features], y_train,
        cat_features=cat_features,
        eval_set=(x_valid[features], y_valid),
        early_stopping_rounds=150,
        verbose=False,
    )
    best_iteration = max(1, int(model.get_best_iteration()))
    pred_rate_per_mile = model.predict(x_valid[features])
    return model, best_iteration, pred_rate_per_mile


def temporal_folds(frame: pd.DataFrame) -> list[tuple[str, str, str]]:
    return [
        ("2025-04-30", "2025-05-01", "2025-06-30"),
        ("2025-06-30", "2025-07-01", "2025-08-31"),
        ("2025-08-31", "2025-09-01", "2025-10-31"),
    ]


def run_rolling_cv(
    raw: pd.DataFrame,
    features_df: pd.DataFrame,
    feature_names: list[str],
    model_label: str,
) -> tuple[list[dict], list[int]]:
    results: list[dict] = []
    best_iterations: list[int] = []
    dates = pd.to_datetime(raw["date"])
    target = raw["posted_rate"].to_numpy(dtype=float)
    target_rpm = target / raw["distance"].to_numpy(dtype=float)

    for train_end, valid_start, valid_end in temporal_folds(raw):
        train_mask = dates <= pd.Timestamp(train_end)
        valid_mask = (dates >= pd.Timestamp(valid_start)) & (dates <= pd.Timestamp(valid_end))
        model, best_iter, pred_rpm = fit_cv_model(
            features_df.loc[train_mask], target_rpm[train_mask],
            features_df.loc[valid_mask], target_rpm[valid_mask], feature_names,
        )
        y_true = target[valid_mask]
        y_pred = np.maximum(pred_rpm, 0.01) * raw.loc[valid_mask, "distance"].to_numpy(dtype=float)
        fold_metrics = metrics(y_true, y_pred)
        results.append({
            "model": model_label,
            "train_end": train_end,
            "validation_period": f"{valid_start} to {valid_end}",
            "train_rows": int(train_mask.sum()),
            "validation_rows": int(valid_mask.sum()),
            "best_iteration": best_iter,
            **fold_metrics,
        })
        best_iterations.append(best_iter)
    return results, best_iterations


def main() -> None:
    parser = argparse.ArgumentParser(description="Train freight-rate models and create validation/December predictions.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--skip-eda", action="store_true", help="Skip automatic EDA generation")
    args = parser.parse_args()
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_raw = read_csv(data_dir / "train_test.csv")
    validation_raw = read_csv(data_dir / "validation.csv")
    template = read_csv(data_dir / "validation_predictions_template.csv")
    december_raw = read_csv(data_dir / "december_chart_inputs.csv")

    required_train = {"load_id", "pickup", "delivery", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "distance", "equipment", "weight", "date", "market_index", "quote_signal", "posted_rate"}
    if required_train - set(train_raw.columns):
        raise ValueError(f"Training data missing columns: {sorted(required_train - set(train_raw.columns))}")
    if (train_raw["distance"] <= 0).any() or (validation_raw["distance"] <= 0).any():
        raise ValueError("Distance must be positive for every training and validation row")

    # EDA is part of the reproducible pipeline, not just a report-only description.
    if not args.skip_eda:
        eda_findings = run_eda(train_raw, output_dir / "eda")
        print(f"EDA: analyzed {eda_findings['rows']:,} rows; charts saved to {output_dir / 'eda' / 'figures'}")

    city_lookup = build_city_lookup(train_raw)
    december_with_coords = enrich_december_coordinates(december_raw, city_lookup)

    train_features = make_features(train_raw)
    validation_features = make_features(validation_raw)
    december_features = make_features(december_with_coords)

    # Rolling-window CV provides a time-aware iteration estimate and stability check.
    cv_full, iterations_full = run_rolling_cv(train_raw, train_features, FULL_FEATURES, "full_features")
    cv_dec, iterations_dec = run_rolling_cv(train_raw, train_features, DECEMBER_FEATURES, "december_available_features")
    cv_results = cv_full + cv_dec
    pd.DataFrame(cv_results).to_csv(output_dir / "rolling_cv_metrics.csv", index=False)

    # Fit final full-feature model on all labeled data for the 12,000 validation loads.
    y_rpm = train_raw["posted_rate"].to_numpy(dtype=float) / train_raw["distance"].to_numpy(dtype=float)
    final_iterations_full = max(100, int(np.median(iterations_full)))
    validation_model = make_model(final_iterations_full)
    validation_model.fit(train_features[FULL_FEATURES], y_rpm, cat_features=CATEGORICAL_FEATURES, verbose=False)
    validation_rpm = validation_model.predict(validation_features[FULL_FEATURES])
    validation_rates = np.maximum(validation_rpm, 0.01) * validation_raw["distance"].to_numpy(dtype=float)

    # Preserve the assessment template order and verify exact ID alignment.
    if list(template.columns) != ["load_id", "predicted_rate"]:
        raise ValueError("Validation template must contain exactly load_id,predicted_rate")
    if set(template["load_id"].astype(str)) != set(validation_raw["load_id"].astype(str)):
        raise ValueError("Validation template IDs do not exactly match validation.csv")
    validation_output = pd.DataFrame({"load_id": validation_raw["load_id"].astype(str), "predicted_rate": validation_rates})
    validation_output = template[["load_id"]].merge(validation_output, on="load_id", how="left", validate="one_to_one")
    if validation_output["predicted_rate"].isna().any() or (validation_output["predicted_rate"] <= 0).any():
        raise ValueError("Invalid final validation predictions")
    validation_output.to_csv(output_dir / "validation_predictions.csv", index=False)

    # December lacks market_index/quote_signal, so fit a compatible model without those fields.
    final_iterations_dec = max(100, int(np.median(iterations_dec)))
    december_model = make_model(final_iterations_dec)
    december_model.fit(train_features[DECEMBER_FEATURES], y_rpm, cat_features=CATEGORICAL_FEATURES, verbose=False)
    december_rpm = december_model.predict(december_features[DECEMBER_FEATURES])
    december_rates = np.maximum(december_rpm, 0.01) * december_with_coords["distance"].to_numpy(dtype=float)
    december_output = december_raw.copy()
    december_output["predicted_rate"] = december_rates
    december_output.to_csv(output_dir / "december_chart_inputs.csv", index=False)

    # Report the last rolling fold (Jan-Aug train, Sep-Oct validation) as the primary temporal holdout.
    full_holdout = cv_full[-1]
    december_holdout = cv_dec[-1]
    baseline_train_mask = pd.to_datetime(train_raw["date"]) <= pd.Timestamp("2025-08-31")
    baseline_rates = train_raw.loc[baseline_train_mask].assign(rate_per_mile=lambda x: x["posted_rate"] / x["distance"]).groupby("equipment")["rate_per_mile"].median()
    holdout_mask = (pd.to_datetime(train_raw["date"]) >= "2025-09-01") & (pd.to_datetime(train_raw["date"]) <= "2025-10-31")
    holdout = train_raw.loc[holdout_mask]
    baseline_pred = holdout["equipment"].map(baseline_rates).fillna(train_raw["posted_rate"].median() / train_raw["distance"].median()).to_numpy() * holdout["distance"].to_numpy()
    baseline_metrics = metrics(holdout["posted_rate"].to_numpy(), baseline_pred)

    # Fit diagnostics and feature importance for the final full-feature model.
    importance = pd.DataFrame({"feature": FULL_FEATURES, "importance": validation_model.get_feature_importance()})
    importance = importance.sort_values("importance", ascending=False)
    importance.to_csv(output_dir / "feature_importance.csv", index=False)
    validation_model.save_model(str(output_dir / "validation_model.cbm"))
    december_model.save_model(str(output_dir / "december_model.cbm"))

    summary = {
        "dataset": {
            "train_rows": int(len(train_raw)),
            "validation_rows": int(len(validation_raw)),
            "train_start": str(pd.to_datetime(train_raw["date"]).min().date()),
            "train_end": str(pd.to_datetime(train_raw["date"]).max().date()),
        },
        "main_temporal_holdout": {
            "train_period": "2025-01-01 to 2025-08-31",
            "validation_period": "2025-09-01 to 2025-10-31",
            "model": {k: full_holdout[k] for k in ["mae", "rmse", "mape_pct", "r2"]},
            "equipment_median_rate_per_mile_baseline": baseline_metrics,
            "december_available_features_model": {k: december_holdout[k] for k in ["mae", "rmse", "mape_pct", "r2"]},
        },
        "final_models": {
            "validation_iterations": final_iterations_full,
            "december_iterations": final_iterations_dec,
            "validation_features": FULL_FEATURES,
            "december_features": DECEMBER_FEATURES,
        },
        "data_quality": {
            "train_missing_weight": int(train_raw["weight"].isna().sum()),
            "train_nonpositive_weight": int((train_raw["weight"] <= 0).sum()),
            "validation_missing_weight": int(validation_raw["weight"].isna().sum()),
            "validation_nonpositive_weight": int((validation_raw["weight"] <= 0).sum()),
            "train_missing_market_index": int(train_raw["market_index"].isna().sum()),
            "validation_missing_market_index": int(validation_raw["market_index"].isna().sum()),
            "train_duplicate_rows": int(train_raw.duplicated().sum()),
            "city_coordinate_lookup_cities": int(len(city_lookup)),
        },
    }
    (output_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nPrimary chronological holdout (Sep-Oct 2025):")
    print(json.dumps(summary["main_temporal_holdout"], indent=2))
    print(f"\nWrote: {output_dir / 'validation_predictions.csv'} ({len(validation_output):,} rows)")
    print(f"Wrote: {output_dir / 'december_chart_inputs.csv'} ({len(december_output):,} rows)")


if __name__ == "__main__":
    main()
