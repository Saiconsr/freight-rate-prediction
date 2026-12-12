# Exploratory Data Analysis (EDA) — Key Findings

## Dataset profile

- **48,000 labeled loads** across 304 calendar dates, from 2025-01-01 to 2025-10-31.
- The posted-rate target has a median of **$2,030.76**, a mean of **$2,373.98**, a maximum of **$25,533.00**, and positive skew (**1.90**).
- **103 rows** have posted rates above $10,000. They were retained in the modelling data; the available fields do not establish that they are erroneous.

## Findings that informed modelling

1. **Distance is strongly associated with posted rate.** Pearson correlation is **0.909**. This supports including distance and evaluating a rate-per-mile target transformation. It is an association, not proof of causation.
2. **Equipment groups have different rate-per-mile distributions.**
- **Reefer:** median $2.31/mile (n=12,045).
- **Flatbed:** median $2.22/mile (n=8,753).
- **Dry Van:** median $2.05/mile (n=27,202).
3. **Rate per mile changes over time.** Monthly median rate per mile is lowest in **2025-01 ($2.03)** and highest in **2025-06 ($2.25)**. This motivates date-derived features and time-aware validation.
4. **Data quality needs explicit handling.** There are 300 missing weights, 292 non-positive weights, and 374 missing market-index values. Non-positive weights are treated as missing and flagged; missing numeric values are retained for CatBoost's native missing-value handling.
5. **No duplicate full rows were found.** The 64 city names have consistent coordinates in this dataset (0 inconsistent city mappings).

## Visualizations

- `figures/01_posted_rate_distribution.png` — target distribution and long right tail.
- `figures/02_rate_vs_distance.png` — relationship between route distance and posted rate.
- `figures/03_equipment_rate_per_mile.png` — rate-per-mile differences by equipment.
- `figures/04_monthly_rate_per_mile.png` — monthly rate-per-mile trend.
- `figures/05_data_quality_checks.png` — missing and invalid-value counts.

These are descriptive EDA findings. They guide feature design and validation choices but do not imply causal effects.
