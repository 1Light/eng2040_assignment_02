from pathlib import Path

import pandas as pd


# 1. Define the input and output paths.
ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data/raw/listings.parquet"
OUTPUT = ROOT / "data/cleaned/listings.parquet"


# 2. Normalize amenity names.
amenity_mapping = {
    "parking possible": "parking",
    "free parking on street": "parking",
    "air conditioned": "air conditioning",
    "communal pool": "pool",
    "outdoor pool": "pool"
}


def normalize_amenities(amenities):
    normalized = set()

    for amenity in amenities:
        name = amenity.strip().lower()
        normalized.add(amenity_mapping.get(name, name))

    return normalized


# 3. Clean listing records and return the cleaned data
#    without saving any files.
def clean_listings(listings):
    listings = listings.copy()

    # Clean country and area values.
    listings["country"] = (
        listings["country"]
        .str.strip()
        .replace({"al": "albania"})
        .fillna("unknown")
    )

    listings["area"] = (
        listings["area"]
        .str.strip()
        .fillna("unknown")
    )

    # Extract capacity, bedrooms and bathrooms.
    listings["capacity"] = pd.to_numeric(
        listings["capacity"].str.extract(r"^\s*(\d+)", expand=False),
        errors="coerce"
    )

    listings["bedrooms"] = pd.to_numeric(
        listings["listing_type"].str.extract(r"Bedrooms:\s*(\d+)", expand=False),
        errors="coerce"
    )

    listings["bathrooms"] = pd.to_numeric(
        listings["listing_type"].str.extract(
            r"Bathrooms:\s*(\d+(?:\.\d+)?)", expand=False
        ),
        errors="coerce"
    )

    # Standardize and group property types.
    property_groups = {
        "apartment": "apartment",
        "condominium": "apartment",
        "house": "house",
        "townhouse": "house",
        "tiny house": "house",
        "cycladic house": "house",
        "villa": "house",
        "cottage": "house",
        "farm stay": "other",
        "treehouse": "other"
    }

    property_types = (
        listings["listing_type"]
        .str.split("Bedrooms:").str[0]
        .str.strip(" ,")
        .str.lower()
        .str.replace("_", " ", regex=False)
        .str.rsplit(" in ", n=1).str[-1]
        .str.strip()
    )

    listings["property_type"] = (
        property_types.map(property_groups).fillna("unknown")
    )

    # Normalize amenities and generate amenity features.
    normalized_amenities = listings["amenities"].apply(
        normalize_amenities
    )

    listings["amenity_count"] = normalized_amenities.apply(len)

    selected_amenities = [
        "kitchen",
        "parking",
        "air conditioning",
        "heating",
        "washing machine",
        "pool",
        "hot tub"
    ]

    for amenity in selected_amenities:
        column = "has_" + amenity.replace(" ", "_")
        listings[column] = normalized_amenities.apply(
            lambda values: int(amenity in values)
        )

    # Preserve missing numerical values for later imputation.
    # Treat zero capacity as missing.
    listings["capacity"] = listings["capacity"].replace(
        0, float("nan")
    )

    # Retain listing and host IDs alongside the selected property features.
    cleaned_listings = listings[
        [
            "listing_id",
            "host_id",
            "country",
            "area",
            "capacity",
            "bedrooms",
            "bathrooms",
            "property_type",
            "amenity_count",
            "has_kitchen",
            "has_parking",
            "has_air_conditioning",
            "has_heating",
            "has_washing_machine",
            "has_pool",
            "has_hot_tub"
        ]
    ].copy()

    return cleaned_listings


# 4. Preserve the original standalone listing cleaning pipeline.
def main():
    listings = pd.read_parquet(INPUT)
    cleaned_listings = clean_listings(listings)

    # Save the cleaned dataset without modifying the original file.
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    cleaned_listings.to_parquet(OUTPUT, index=False)

    # Report the cleaning results.
    print("Listing cleaning completed.")
    print(f"Number of original listing records: {len(listings):,}")
    print(f"Number of cleaned listing records: {len(cleaned_listings):,}")
    print(f"Number of property features: {len(cleaned_listings.columns) - 2}")

    print("\nMissing numerical values remaining for later imputation:")
    print(
        cleaned_listings[["capacity", "bedrooms", "bathrooms"]]
        .isna()
        .sum()
        .to_string()
    )

    print(f"\nCleaned dataset saved to: {OUTPUT.relative_to(ROOT)}")


# 5. Execute the standalone pipeline only when the script is run directly.
if __name__ == "__main__":
    main()