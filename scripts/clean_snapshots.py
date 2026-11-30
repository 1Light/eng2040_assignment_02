from pathlib import Path

import pandas as pd


# 1. Define the input and output paths.
ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data/raw/snapshots.parquet"
EXCHANGE_RATES = ROOT / "data/exchange_rates.csv"
OUTPUT = ROOT / "data/cleaned/snapshots.parquet"


# 2. Load historical ECB exchange rates.
def load_exchange_rates():
    exchange_rates = pd.read_csv(
        EXCHANGE_RATES,
        usecols=["Date", "USD", "GBP", "NZD"],
        parse_dates=["Date"]
    )

    exchange_rates["Date"] = exchange_rates["Date"].astype(
        "datetime64[ns]"
    )
    exchange_rates["EUR"] = 1.0

    return exchange_rates


# 3. Clean snapshot records and return the cleaned data
#    and cleaning statistics without saving any files.
def clean_snapshots(snapshots, exchange_rates):
    original_count = len(snapshots)

    # Remove identical duplicate records.
    snapshots = snapshots.drop_duplicates().copy()
    duplicates_removed = original_count - len(snapshots)

    # Standardize date and advertised price data types.
    snapshots["snapshot_date"] = pd.to_datetime(
        snapshots["snapshot_date"]
    ).astype("datetime64[ns]")

    snapshots["night"] = pd.to_datetime(
        snapshots["night"]
    ).astype("datetime64[ns]")

    snapshots["rate"] = pd.to_numeric(
        snapshots["rate"], errors="coerce"
    )

    # Remove records with missing or invalid advertised prices.
    before_price_filter = len(snapshots)

    snapshots = snapshots[
        snapshots["rate"].notna() &
        (snapshots["rate"] > 0) &
        (snapshots["rate"] < float("inf"))
    ].copy()

    invalid_prices_removed = before_price_filter - len(snapshots)

    # Convert prices to EUR using historical ECB exchange rates.
    unique_snapshot_dates = pd.DataFrame({
        "snapshot_date": snapshots["snapshot_date"].unique()
    }).sort_values("snapshot_date")

    # Use the most recent exchange rates published before each snapshot date.
    daily_exchange_rates = pd.merge_asof(
        unique_snapshot_dates,
        exchange_rates.sort_values("Date"),
        left_on="snapshot_date",
        right_on="Date",
        direction="backward",
        allow_exact_matches=False
    )

    daily_exchange_rates = daily_exchange_rates.melt(
        id_vars=["snapshot_date", "Date"],
        value_vars=["EUR", "USD", "GBP", "NZD"],
        var_name="currency",
        value_name="exchange_rate"
    )

    snapshots = snapshots.merge(
        daily_exchange_rates,
        on=["snapshot_date", "currency"],
        how="left",
        validate="many_to_one"
    )

    # Verify that every snapshot record has a matching historical exchange rate.
    if snapshots["exchange_rate"].isna().any():
        raise ValueError(
            "Some snapshot records have no matching historical exchange rate."
        )

    snapshots["rate_eur"] = (
        snapshots["rate"] / snapshots["exchange_rate"]
    )

    snapshots = snapshots.rename(
        columns={"Date": "exchange_rate_date"}
    )

    # Preserve original prices and currencies for traceability.
    # Keep rate, currency, exchange_rate and exchange_rate_date.

    cleaning_statistics = {
        "original_count": original_count,
        "duplicates_removed": duplicates_removed,
        "invalid_prices_removed": invalid_prices_removed,
        "cleaned_count": len(snapshots)
    }

    return snapshots, cleaning_statistics


# 4. Preserve the original standalone snapshot cleaning pipeline.
def main():
    snapshots = pd.read_parquet(INPUT)
    exchange_rates = load_exchange_rates()

    snapshots, cleaning_statistics = clean_snapshots(
        snapshots, exchange_rates
    )

    # Save the cleaned dataset without modifying the original file.
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    snapshots.to_parquet(OUTPUT, index=False)

    # Report the cleaning results.
    print("Snapshot cleaning completed.")
    print(
        f"Number of original snapshot records: "
        f"{cleaning_statistics['original_count']:,}"
    )
    print(
        f"Number of identical duplicate records removed: "
        f"{cleaning_statistics['duplicates_removed']:,}"
    )
    print(
        f"Number of records removed due to missing or invalid advertised prices: "
        f"{cleaning_statistics['invalid_prices_removed']:,}"
    )
    print(
        f"Number of cleaned snapshot records: "
        f"{cleaning_statistics['cleaned_count']:,}"
    )

    print("\nNumber of cleaned snapshot records by original currency:")
    print(snapshots["currency"].value_counts().to_string())

    print("\nSample prices converted to EUR:")
    print(
        snapshots[
            ["snapshot_date", "rate", "currency", "exchange_rate_date",
             "exchange_rate", "rate_eur"]
        ]
        .drop_duplicates()
        .head(10)
        .to_string(index=False)
    )

    print(f"\nCleaned dataset saved to: {OUTPUT.relative_to(ROOT)}")


# 5. Execute the standalone pipeline only when the script is run directly.
if __name__ == "__main__":
    main()