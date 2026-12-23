import numpy as np
import pandas as pd


def audit_missing(df: pd.DataFrame) -> pd.DataFrame:
    missing_count = df.isna().sum()
    missing_pct = (df.isna().mean() * 100).round(2)
    report = pd.DataFrame(
        {
            "missing_count": missing_count,
            "missing_pct": missing_pct,
            "dtype": df.dtypes.astype(str),
        }
    )
    return report[report["missing_count"] > 0].sort_values(
        by="missing_pct", ascending=False
    )


def clean_and_engineer(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    for col in out.select_dtypes(include=[np.number]).columns:
        if out[col].isna().any():
            out[col] = out[col].fillna(out[col].median())

    for col in out.select_dtypes(exclude=[np.number]).columns:
        if out[col].isna().any():
            out[col] = out[col].fillna("Unknown")

    if "price" in out.columns:
        q1, q3 = out["price"].quantile(0.25), out["price"].quantile(0.75)
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        out["price_clipped"] = out["price"].clip(lower=low, upper=high)

    if {"points", "price"}.issubset(out.columns):
        safe_price = out["price"].replace(0, np.nan)
        out["points_per_dollar"] = out["points"] / safe_price

    return out

if __name__ == "__main__":
    sample = pd.DataFrame(
        {
            "country": ["US", "France", None, "Canada"],
            "points": [88, 92, 85, 95],
            "price": [20.0, np.nan, 15.0, 250.0],
        }
    )

    missing = audit_missing(sample)
    cleaned = clean_and_engineer(sample)

    assert cleaned.isna().sum().sum() == 0
    assert (cleaned["country"] == "Unknown").sum() == 1
    print("Day 3 Pandas checks passed:", cleaned.shape)