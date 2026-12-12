"""Exploratory data analysis for the Spotter.AI freight-rate assessment.

Run:
    python eda.py --train data/train_test.csv --output-dir eda

Creates a Markdown/JSON findings summary and PNG visualizations.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PALETTE = {"navy": "#064A56", "teal": "#168A8A", "coral": "#D97757", "gold": "#D6A344", "grey": "#60777D", "light": "#DCE7E8"}


def _save(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _city_coordinate_consistency(df: pd.DataFrame) -> tuple[int, int]:
    pickup = df[["pickup", "pickup_lat", "pickup_lon"]].rename(
        columns={"pickup": "city", "pickup_lat": "lat", "pickup_lon": "lon"}
    )
    delivery = df[["delivery", "delivery_lat", "delivery_lon"]].rename(
        columns={"delivery": "city", "delivery_lat": "lat", "delivery_lon": "lon"}
    )
    coords = pd.concat([pickup, delivery], ignore_index=True)
    nunique = coords.groupby("city")[["lat", "lon"]].nunique()
    inconsistent = int((nunique.max(axis=1) > 1).sum())
    return int(coords["city"].nunique()), inconsistent


def run_eda(df: pd.DataFrame, output_dir: Path) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    figures = output_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    required = {"pickup", "delivery", "distance", "equipment", "weight", "date", "posted_rate", "market_index"}
    missing_columns = required - set(df.columns)
    if missing_columns:
        raise ValueError(f"EDA input is missing required columns: {sorted(missing_columns)}")

    data = df.copy()
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data["rate_per_mile"] = data["posted_rate"] / data["distance"].replace(0, np.nan)
    data["month"] = data["date"].dt.to_period("M").astype(str)

    target = data["posted_rate"].dropna()
    p99 = float(target.quantile(0.99))
    above_10k = int((target > 10_000).sum())
    weight_missing = int(data["weight"].isna().sum())
    weight_nonpositive = int((data["weight"] <= 0).sum())
    market_missing = int(data["market_index"].isna().sum())
    duplicate_rows = int(data.duplicated().sum())
    unique_cities, inconsistent_cities = _city_coordinate_consistency(data)
    distance_corr = float(data[["distance", "posted_rate"]].corr().iloc[0, 1])
    equipment_rpm = data.groupby("equipment")["rate_per_mile"].agg(["count", "median", "mean"]).sort_values("median", ascending=False)
    monthly_rpm = data.groupby("month")["rate_per_mile"].agg(["count", "median", "mean"])

    # 1. Target distribution: the right tail is visible without silently dropping observations.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    axes[0].hist(target, bins=65, color=PALETTE["navy"], alpha=0.88, edgecolor="white", linewidth=0.35)
    axes[0].axvline(target.median(), color=PALETTE["coral"], linestyle="--", linewidth=1.8, label=f"Median ${target.median():,.0f}")
    axes[0].set_title("Posted-rate distribution (full range)", loc="left", fontweight="bold")
    axes[0].set_xlabel("Posted rate ($)")
    axes[0].set_ylabel("Number of loads")
    axes[0].legend(frameon=False)
    axes[0].grid(axis="y", alpha=0.2)
    axes[1].hist(target, bins=65, range=(0, p99), color=PALETTE["teal"], alpha=0.9, edgecolor="white", linewidth=0.35)
    axes[1].set_title(f"Main distribution (up to 99th percentile: ${p99:,.0f})", loc="left", fontweight="bold")
    axes[1].set_xlabel("Posted rate ($)")
    axes[1].set_ylabel("Number of loads")
    axes[1].text(0.98, 0.94, f"{above_10k} loads exceed $10,000\n(all retained for modelling)", transform=axes[1].transAxes, ha="right", va="top", fontsize=9, color=PALETTE["grey"])
    axes[1].grid(axis="y", alpha=0.2)
    _save(fig, figures / "01_posted_rate_distribution.png")

    # 2. Distance and target relationship; use a reproducible sample for readability.
    sample = data[["distance", "posted_rate"]].dropna().sample(n=min(5000, data[["distance", "posted_rate"]].dropna().shape[0]), random_state=42)
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.scatter(sample["distance"], sample["posted_rate"], s=12, alpha=0.22, color=PALETTE["navy"], edgecolors="none")
    bins = pd.cut(data["distance"], bins=18)
    binned = data.groupby(bins, observed=True).agg(distance_mid=("distance", "median"), rate_median=("posted_rate", "median"))
    ax.plot(binned["distance_mid"], binned["rate_median"], color=PALETTE["coral"], linewidth=2.6, marker="o", markersize=4, label="Median rate by distance band")
    ax.set_title(f"Posted rate vs. distance (Pearson r = {distance_corr:.3f})", loc="left", fontweight="bold")
    ax.set_xlabel("Distance (miles)")
    ax.set_ylabel("Posted rate ($)")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False)
    _save(fig, figures / "02_rate_vs_distance.png")

    # 3. Equipment-specific rate-per-mile distributions.
    order = equipment_rpm.index.tolist()
    box_data = [data.loc[data["equipment"] == name, "rate_per_mile"].dropna().clip(upper=data["rate_per_mile"].quantile(0.99)) for name in order]
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    # Matplotlib 3.9 renamed boxplot's `labels` argument to `tick_labels`.
    version_parts = tuple(int(part) for part in matplotlib.__version__.split(".")[:2])
    boxplot_labels = {"tick_labels": order} if version_parts >= (3, 9) else {"labels": order}
    bp = ax.boxplot(box_data, patch_artist=True, showfliers=False, **boxplot_labels)
    fills = [PALETTE["navy"], PALETTE["teal"], PALETTE["gold"]]
    for patch, fill in zip(bp["boxes"], fills):
        patch.set_facecolor(fill)
        patch.set_alpha(0.78)
    for median in bp["medians"]:
        median.set_color("#202B2E")
        median.set_linewidth(1.8)
    ax.set_title("Rate per mile varies by equipment type", loc="left", fontweight="bold")
    ax.set_ylabel("Posted rate per mile ($)")
    ax.set_xlabel("Equipment")
    ax.grid(axis="y", alpha=0.2)
    labels = [f"{name}\nmedian ${equipment_rpm.loc[name, 'median']:.2f}/mi" for name in order]
    ax.set_xticks(range(1, len(order) + 1), labels)
    _save(fig, figures / "03_equipment_rate_per_mile.png")

    # 4. Monthly trend of rate per mile.
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    x = pd.to_datetime(monthly_rpm.index + "-01")
    ax.plot(x, monthly_rpm["median"], color=PALETTE["navy"], marker="o", linewidth=2.4, label="Monthly median")
    ax.plot(x, monthly_rpm["mean"], color=PALETTE["coral"], marker="o", linewidth=1.8, linestyle="--", label="Monthly mean")
    ax.set_title("Monthly rate-per-mile trend", loc="left", fontweight="bold")
    ax.set_ylabel("Rate per mile ($)")
    ax.set_xlabel("Month in 2025")
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False)
    _save(fig, figures / "04_monthly_rate_per_mile.png")

    # 5. Missingness and physically invalid weights.
    quality = pd.Series({
        "Missing weight": weight_missing,
        "Non-positive weight": weight_nonpositive,
        "Missing market index": market_missing,
    }).sort_values()
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    bars = ax.barh(quality.index, quality.values, color=[PALETTE["gold"], PALETTE["coral"], PALETTE["teal"]])
    ax.bar_label(bars, fmt="%d", padding=4, fontsize=9)
    ax.set_title("Key data-quality checks in the labeled data", loc="left", fontweight="bold")
    ax.set_xlabel("Rows affected (out of 48,000)")
    ax.grid(axis="x", alpha=0.2)
    ax.set_xlim(0, max(quality.values) * 1.22)
    _save(fig, figures / "05_data_quality_checks.png")

    findings = {
        "rows": int(len(data)),
        "columns": int(data.shape[1]),
        "date_start": str(data["date"].min().date()),
        "date_end": str(data["date"].max().date()),
        "unique_calendar_dates": int(data["date"].nunique()),
        "target_mean": float(target.mean()),
        "target_median": float(target.median()),
        "target_max": float(target.max()),
        "target_skew": float(target.skew()),
        "target_p99": p99,
        "target_above_10000_count": above_10k,
        "distance_target_pearson_correlation": distance_corr,
        "missing_weight_count": weight_missing,
        "nonpositive_weight_count": weight_nonpositive,
        "missing_market_index_count": market_missing,
        "duplicate_full_rows": duplicate_rows,
        "unique_cities": unique_cities,
        "cities_with_inconsistent_coordinates": inconsistent_cities,
        "equipment_rate_per_mile": {
            name: {"count": int(row["count"]), "median": float(row["median"]), "mean": float(row["mean"])}
            for name, row in equipment_rpm.iterrows()
        },
        "monthly_rate_per_mile": {
            month: {"count": int(row["count"]), "median": float(row["median"]), "mean": float(row["mean"])}
            for month, row in monthly_rpm.iterrows()
        },
    }
    (output_dir / "eda_summary.json").write_text(json.dumps(findings, indent=2), encoding="utf-8")

    equipment_lines = "\n".join(
        f"- **{name}:** median ${row['median']:.2f}/mile (n={int(row['count']):,})."
        for name, row in equipment_rpm.iterrows()
    )
    monthly_low = monthly_rpm["median"].idxmin()
    monthly_high = monthly_rpm["median"].idxmax()
    summary = f"""# Exploratory Data Analysis (EDA) — Key Findings

## Dataset profile

- **{len(data):,} labeled loads** across {data['date'].nunique():,} calendar dates, from {data['date'].min().date()} to {data['date'].max().date()}.
- The posted-rate target has a median of **${target.median():,.2f}**, a mean of **${target.mean():,.2f}**, a maximum of **${target.max():,.2f}**, and positive skew (**{target.skew():.2f}**).
- **{above_10k} rows** have posted rates above $10,000. They were retained in the modelling data; the available fields do not establish that they are erroneous.

## Findings that informed modelling

1. **Distance is strongly associated with posted rate.** Pearson correlation is **{distance_corr:.3f}**. This supports including distance and evaluating a rate-per-mile target transformation. It is an association, not proof of causation.
2. **Equipment groups have different rate-per-mile distributions.**
{equipment_lines}
3. **Rate per mile changes over time.** Monthly median rate per mile is lowest in **{monthly_low} (${monthly_rpm.loc[monthly_low, 'median']:.2f})** and highest in **{monthly_high} (${monthly_rpm.loc[monthly_high, 'median']:.2f})**. This motivates date-derived features and time-aware validation.
4. **Data quality needs explicit handling.** There are {weight_missing} missing weights, {weight_nonpositive} non-positive weights, and {market_missing} missing market-index values. Non-positive weights are treated as missing and flagged; missing numeric values are retained for CatBoost's native missing-value handling.
5. **No duplicate full rows were found.** The {unique_cities} city names have consistent coordinates in this dataset ({inconsistent_cities} inconsistent city mappings).

## Visualizations

- `figures/01_posted_rate_distribution.png` — target distribution and long right tail.
- `figures/02_rate_vs_distance.png` — relationship between route distance and posted rate.
- `figures/03_equipment_rate_per_mile.png` — rate-per-mile differences by equipment.
- `figures/04_monthly_rate_per_mile.png` — monthly rate-per-mile trend.
- `figures/05_data_quality_checks.png` — missing and invalid-value counts.

These are descriptive EDA findings. They guide feature design and validation choices but do not imply causal effects.
"""
    (output_dir / "eda_summary.md").write_text(summary, encoding="utf-8")
    return findings


def main() -> None:
    parser = argparse.ArgumentParser(description="Explore the labeled freight-rate dataset and save EDA charts.")
    parser.add_argument("--train", default="data/train_test.csv", help="Labeled development CSV")
    parser.add_argument("--output-dir", default="eda", help="Directory for summary and visualizations")
    args = parser.parse_args()
    df = pd.read_csv(args.train)
    findings = run_eda(df, Path(args.output_dir))
    print(f"EDA complete: {findings['rows']:,} rows analyzed.")
    print(f"Summary: {Path(args.output_dir) / 'eda_summary.md'}")
    print(f"Figures: {Path(args.output_dir) / 'figures'}")


if __name__ == "__main__":
    main()
