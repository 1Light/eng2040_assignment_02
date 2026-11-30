from pathlib import Path

import numpy as np
import pandas as pd


# Define the cleaned snapshot path and historical pricing requirements.
ROOT = Path(__file__).resolve().parents[1]
SNAPSHOTS_PATH = ROOT / "data/cleaned/snapshots.parquet"

MIN_HISTORICAL_RECORDS = 30
MIN_FALLBACK_LISTINGS = 3
MAX_CANDIDATES = 21

OWN_LISTING_SOURCE = "historical_snapshot_records_of_same_listing"
FIRST_FALLBACK_SOURCE = "historical_snapshot_records_of_other_listings_in_same_country_and_property_type"
SECOND_FALLBACK_SOURCE = "historical_snapshot_records_of_other_listings_in_same_country"


class InsufficientPricingDataError(Exception):
    pass


class PriceRecommender:

    def __init__(self, predictor):
        self.predictor = predictor

        # 1. Load the cleaned snapshot data.
        self.snapshots = pd.read_parquet(SNAPSHOTS_PATH)

        # Associate historical snapshot records with listing countries and property types.
        self.snapshots = self.snapshots.merge(
            predictor.listings[["country", "property_type"]],
            left_on="listing_id",
            right_index=True,
            how="left",
            validate="many_to_one"
        )

    # 2. Filter eligible historical pricing records.
    def get_historical_records(self, snapshot_date):
        snapshot_date = pd.Timestamp(snapshot_date)

        historical_records = self.snapshots[
            (self.snapshots["snapshot_date"] < snapshot_date)
            & (self.snapshots["available"] == True)
            & self.snapshots["rate_eur"].notna()
            & np.isfinite(self.snapshots["rate_eur"])
            & (self.snapshots["rate_eur"] > 0)
        ]

        return historical_records

    # 3. Apply the three approved historical pricing source strategies.
    def select_historical_prices(self, listing_id, snapshot_date):
        listing_features = self.predictor.get_listing_features(listing_id)
        historical_records = self.get_historical_records(snapshot_date)

        # Use the requested listing's own historical prices when sufficient records exist.
        own_records = historical_records[
            historical_records["listing_id"] == listing_id
        ]

        if len(own_records) >= MIN_HISTORICAL_RECORDS:
            return own_records, OWN_LISTING_SOURCE

        # Restrict fallback pricing records to other listings in the same country.
        same_country_records = historical_records[
            (historical_records["listing_id"] != listing_id)
            & (historical_records["country"] == listing_features["country"])
        ]

        # First fallback: other listings in the same country and property type.
        same_property_type_records = same_country_records[
            same_country_records["property_type"]
            == listing_features["property_type"]
        ]

        if (
            len(same_property_type_records) >= MIN_HISTORICAL_RECORDS
            and same_property_type_records["listing_id"].nunique()
            >= MIN_FALLBACK_LISTINGS
        ):
            return same_property_type_records, FIRST_FALLBACK_SOURCE

        # Second fallback: other listings in the same country regardless of property type.
        if (
            len(same_country_records) >= MIN_HISTORICAL_RECORDS
            and same_country_records["listing_id"].nunique()
            >= MIN_FALLBACK_LISTINGS
        ):
            return same_country_records, SECOND_FALLBACK_SOURCE

        raise InsufficientPricingDataError(
            "Insufficient valid historical pricing records."
        )

    # 4. Calculate P10 and P90 and generate up to 21 unique candidate prices.
    def generate_candidate_prices(self, listing_id, snapshot_date):
        historical_records, pricing_source = self.select_historical_prices(
            listing_id,
            snapshot_date
        )

        p10 = float(historical_records["rate_eur"].quantile(0.10))
        p90 = float(historical_records["rate_eur"].quantile(0.90))

        candidate_prices = np.linspace(p10, p90, MAX_CANDIDATES)
        candidate_prices = np.unique(np.round(candidate_prices, 2))

        pricing_details = {
            "pricing_source": pricing_source,
            "number_of_valid_historical_rental_night_records": len(
                historical_records
            ),
            "number_of_distinct_listings_considered": int(
                historical_records["listing_id"].nunique()
            ),
            "p10": p10,
            "p90": p90,
            "candidate_count": len(candidate_prices)
        }

        return candidate_prices, pricing_details

    def recommend_price(self, listing_id, night, snapshot_date):
        candidate_prices, pricing_details = self.generate_candidate_prices(
            listing_id,
            snapshot_date
        )

        # 5. Construct inference features and predict booking probabilities in one batch.
        features = self.predictor.construct_features(
            listing_id=listing_id,
            nights=[night] * len(candidate_prices),
            rates_eur=candidate_prices,
            snapshot_date=snapshot_date
        )

        probabilities = self.predictor.predict(features)

        # 6. Calculate expected revenue for every candidate.
        expected_revenues = calculate_expected_revenue(
            candidate_prices,
            probabilities
        )

        # 7. Select the candidate with the highest expected revenue.
        best_index = select_recommended_price(
            candidate_prices,
            expected_revenues
        )

        # 8. Return the recommendation and information required for logging.
        pricing_details["candidates"] = build_candidate_details(
            candidate_prices,
            probabilities,
            expected_revenues
        )

        return {
            "recommended_rate_eur": float(candidate_prices[best_index]),
            "booking_probability": float(probabilities[best_index]),
            "expected_revenue_eur": float(expected_revenues[best_index]),
            "inference_inputs": features.iloc[best_index].to_dict(),
            "pricing_details": pricing_details
        }


# Calculate expected revenue as candidate price multiplied by booking probability.
def calculate_expected_revenue(candidate_prices, probabilities):
    return np.asarray(candidate_prices) * np.asarray(probabilities)


# Select the candidate with the highest expected revenue, resolving ties by selecting the lower price.
def select_recommended_price(candidate_prices, expected_revenues):
    candidate_prices = np.asarray(candidate_prices)
    expected_revenues = np.asarray(expected_revenues)

    highest_revenue = expected_revenues.max()

    tied_indices = np.flatnonzero(
        expected_revenues == highest_revenue
    )

    best_index = tied_indices[
        np.argmin(candidate_prices[tied_indices])
    ]

    return int(best_index)


# Construct the candidate evaluation records required for request logging.
def build_candidate_details(
    candidate_prices,
    probabilities,
    expected_revenues
):
    return [
        {
            "rate_eur": float(price),
            "booking_probability": float(probability),
            "expected_revenue_eur": float(revenue)
        }
        for price, probability, revenue in zip(
            candidate_prices,
            probabilities,
            expected_revenues
        )
    ]