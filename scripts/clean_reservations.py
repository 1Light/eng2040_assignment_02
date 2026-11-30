from pathlib import Path

import pandas as pd


# 1. Define the input and output paths.
ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data/raw/reservations.parquet"
OUTPUT = ROOT / "data/cleaned/reservations.parquet"


# 2. Clean reservation records and return the cleaned data
#    without saving any files.
def clean_reservations(reservations):
    reservations = reservations.copy()

    # Standardize reservation statuses.
    reservations["status"] = (
        reservations["status"]
        .str.strip()
        .str.upper()
    )

    # Replace missing statuses with UNKNOWN.
    reservations["status"] = (
        reservations["status"]
        .replace("", "UNKNOWN")
        .fillna("UNKNOWN")
    )

    # Convert reservation dates to consistent datetime types.
    reservations["check_in"] = pd.to_datetime(
        reservations["check_in"]
    )
    reservations["check_out"] = pd.to_datetime(
        reservations["check_out"]
    )
    reservations["created_at"] = pd.to_datetime(
        reservations["created_at"]
    )

    # Remove reservations with invalid stay durations.
    reservations = reservations[
        reservations["check_out"] > reservations["check_in"]
    ].copy()

    # Create booking_time_valid.
    reservations["booking_time_valid"] = (
        reservations["created_at"].dt.normalize()
        <= reservations["check_in"].dt.normalize()
    )

    # Preserve unreliable reservation creation dates without modifying them.
    # Retain overlapping reservations.
    # Avoid unnecessary cleaning of unused columns.

    return reservations


# 3. Preserve the original standalone reservation cleaning pipeline.
def main():
    reservations = pd.read_parquet(INPUT)
    original_count = len(reservations)

    cleaned_reservations = clean_reservations(reservations)

    # Save the cleaned dataset without modifying the original file.
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    cleaned_reservations.to_parquet(OUTPUT, index=False)

    # Report the cleaning results.
    print("Reservation cleaning completed.")
    print(f"Number of original reservation records: {original_count:,}")
    print(f"Number of cleaned reservation records: {len(cleaned_reservations):,}")
    print(
        f"Number of reservations removed due to invalid stay durations: "
        f"{original_count - len(cleaned_reservations):,}"
    )

    print("\nReservation creation date validity:")
    print(
        f"Number of reservations with valid reservation creation dates: "
        f"{cleaned_reservations['booking_time_valid'].sum():,}"
    )
    print(
        f"Number of reservations with unreliable reservation creation dates: "
        f"{(~cleaned_reservations['booking_time_valid']).sum():,}"
    )

    print("\nNumber of reservations by status:")
    print(cleaned_reservations["status"].value_counts().to_string())

    print(f"\nCleaned dataset saved to: {OUTPUT.relative_to(ROOT)}")


# 4. Execute the standalone pipeline only when the script is run directly.
if __name__ == "__main__":
    main()