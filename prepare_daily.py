"""Build the daily total of the fixed city 0, category 15 basket."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
KEYS = ["store_id", "product_id"]
START = pd.Timestamp("2024-04-14")
END = pd.Timestamp("2025-07-20")
OFFICIAL_START = pd.Timestamp("2025-07-14")
WEATHER = ["avg_temperature", "precpt", "avg_humidity", "avg_wind_level"]
DAILY_COLUMNS = KEYS + [
    "dt", "city_id", "first_category_id", "sale_amount", "discount", "activity_flag",
    "stock_hour6_22_cnt", "holiday_flag", *WEATHER,
]
SOURCE_HASHES = {
    "train.parquet": "e744c537ed16a8254c50f8456de7c5614866d4d8b6787e3cc3b67be02ea2f1e3",
    "eval.parquet": "370ca7f995d2a059744e1659eb681e60db694bec2f80a84252426afdd2b6d626",
}


def read_panel(raw_dir, processed_dir, basket):
    if processed_dir is not None:
        frame = pd.read_parquet(processed_dir / "selected_daily_panel.parquet", columns=DAILY_COLUMNS)
        return frame, {"source": str(processed_dir / "selected_daily_panel.parquet")}

    for name, expected in SOURCE_HASHES.items():
        with (raw_dir / name).open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"Unexpected source revision for {name}: {actual}")
    train = pd.read_parquet(raw_dir / "train.parquet", columns=DAILY_COLUMNS,
                            filters=[("dt", ">=", START.date().isoformat())])
    train["dt"] = pd.to_datetime(train.dt)
    evaluation = pd.read_parquet(raw_dir / "eval.parquet", columns=DAILY_COLUMNS)
    evaluation["dt"] = pd.to_datetime(evaluation.dt)
    frame = pd.concat(
        [split.merge(basket[KEYS], on=KEYS, validate="many_to_one") for split in (train, evaluation)],
        ignore_index=True,
    )
    return frame, {
        "source": "Dingdong-Inc/FreshRetailNet-LT",
        "source_revision": "dcf724623c45d4b0029521297618eff1a95668ec",
        "source_sha256": SOURCE_HASHES,
        "basket_source": "Pre-validation screened roster, city_id=0 and first_category_id=15",
        "evaluation_identities_used_for_roster": True,
        "evaluation_sales_used_for_roster": False,
    }


def build_daily(frame, basket):
    frame = frame.copy()
    frame["dt"] = pd.to_datetime(frame.dt)
    frame = frame.loc[frame.dt.between(START, END)]
    if basket.duplicated(KEYS).any() or len(basket) != 240:
        raise ValueError("The fixed basket must have exactly 240 unique pairs.")
    if frame.duplicated(KEYS + ["dt"]).any():
        raise ValueError("Duplicate pair-date rows found.")
    identity_check = frame.merge(basket, on=KEYS + ["city_id", "first_category_id"], how="inner",
                                 validate="many_to_one")
    if len(identity_check) != len(frame) or frame.sale_amount.isna().any():
        raise ValueError("Missing measurements or unexpected basket identities.")
    if frame.groupby("dt").holiday_flag.nunique().gt(1).any():
        raise ValueError("Holiday labels differ within the same target date.")

    frame["promotion"] = frame.discount.lt(1 - 1e-9) | frame.activity_flag.eq(1)
    frame["discount_depth"] = 1 - frame.discount
    frame["stockout_day"] = frame.stock_hour6_22_cnt.gt(0)
    frame["weather_suspect"] = frame[["avg_temperature", "avg_humidity", "avg_wind_level"]].eq(0).all(axis=1)
    # Weather is a fixed basket-weighted average of available row measurements.
    frame.loc[frame.weather_suspect, WEATHER] = np.nan
    daily = frame.groupby("dt").agg(
        observed_pairs=("sale_amount", "size"),
        total_sales=("sale_amount", "sum"),
        holiday_flag=("holiday_flag", "first"),
        promotion_share=("promotion", "mean"),
        mean_discount_depth=("discount_depth", "mean"),
        activity_share=("activity_flag", "mean"),
        mean_stockout_hours=("stock_hour6_22_cnt", "mean"),
        stockout_pair_share=("stockout_day", "mean"),
        suspect_weather_share=("weather_suspect", "mean"),
        **{name: (name, "mean") for name in WEATHER},
    )
    dates = pd.date_range(START, END, name="dt")
    daily = daily.reindex(dates)
    if not daily.observed_pairs.eq(len(basket)).all():
        raise ValueError("The daily basket is incomplete. An incomplete sum is not a comparable target.")
    daily["source_split"] = np.where(daily.index < OFFICIAL_START, "train", "official_eval")
    daily["day_of_week"] = daily.index.day_name()
    daily["basket_size"] = len(basket)
    return daily


def prepare(raw_dir, processed_dir, output, basket_path):
    basket = pd.read_csv(basket_path)
    assert basket.city_id.eq(0).all() and basket.first_category_id.eq(15).all()
    frame, provenance = read_panel(raw_dir, processed_dir, basket)
    daily = build_daily(frame, basket)
    output.mkdir(parents=True, exist_ok=True)
    daily.to_csv(output / "daily_total.csv", date_format="%Y-%m-%d")
    basket.sort_values(KEYS).to_csv(output / "basket.csv", index=False)
    train = daily.loc[daily.source_split.eq("train")]
    profile = {
        **provenance,
        "target": "Sum of observed normalized daily sales for 240 fixed store-product pairs in city 0 and category 15",
        "dates": {"first": START.date().isoformat(), "last": END.date().isoformat()},
        "training_calendar_days": len(train),
        "official_eval_days": len(daily) - len(train),
        "source_rows": len(daily) * len(basket),
        "pairs": len(basket),
        "stores": int(basket.store_id.nunique()),
        "products": int(basket.product_id.nunique()),
        "cities": int(basket.city_id.nunique()),
        "first_level_categories": int(basket.first_category_id.nunique()),
        "incomplete_basket_days": 0,
        "historical_daily_sales_mean": float(train.total_sales.mean()),
        "historical_daily_sales_std": float(train.total_sales.std()),
        "historical_rows_with_suspect_weather": int(round(train.suspect_weather_share.sum() * len(basket))),
        "historical_days_with_missing_weather_aggregate": int(train[WEATHER].isna().any(axis=1).sum()),
        "planned_promotion_assumption": "Target-day realized promotion fields proxy known plans.",
    }
    (output / "data_profile.json").write_text(json.dumps(profile, indent=2) + "\n")
    print(json.dumps(profile, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--raw-dir", type=Path)
    source.add_argument("--processed-dir", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "data")
    parser.add_argument("--basket", type=Path, default=ROOT / "data/basket.csv")
    args = parser.parse_args()
    prepare(args.raw_dir, args.processed_dir, args.output, args.basket)
