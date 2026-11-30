from pathlib import Path

import numpy as np
import pandas as pd

from inference.recommend_price import (
    InsufficientPricingDataError,
    calculate_expected_revenue,
    select_recommended_price,
    build_candidate_details
)


# Define the raw snapshot path and assessment window.
ROOT = Path(__file__).resolve().parents[1]
RAW_SNAPSHOTS_PATH = ROOT / "data/raw/snapshots.parquet"

NIGHTS_REQUESTED = 60

INSUFFICIENT_PRICING_DATA_MESSAGE = (
    "We're unable to recommend a price for this listing because there isn't "
    "enough historical pricing data for this property or similar properties "
    "in the same country. You can still provide your own nightly price to "
    "estimate its booking probability."
)

CALENDAR_FEATURES = [
    "days_from_snapshot_to_rental_night",
    "day_of_week_of_rental_night",
    "month_of_rental_night",
    "rental_night_is_weekend",
    "day_of_week_of_snapshot"
]


class SnapshotDataUnavailableError(Exception):
    pass


class NoEligibleRentalNightsError(Exception):
    pass


class RiskAssessor:

    def __init__(self, predictor, recommender):
        self.predictor = predictor
        self.recommender = recommender

        # 1. Load raw snapshot existence information.
        raw_snapshots = pd.read_parquet(
            RAW_SNAPSHOTS_PATH,
            columns=["listing_id", "snapshot_date"]
        )

        raw_snapshots["snapshot_date"] = pd.to_datetime(
            raw_snapshots["snapshot_date"]
        )

        self.snapshot_dates = set(
            raw_snapshots.drop_duplicates().itertuples(
                index=False,
                name=None
            )
        )

    # 2. Check whether the requested listing and snapshot date combination exists.
    def snapshot_exists(self, listing_id, snapshot_date):
        snapshot_date = pd.Timestamp(snapshot_date)

        return (listing_id, snapshot_date) in self.snapshot_dates

    # 3. Retrieve eligible rental nights from the cleaned snapshot data.
    def get_eligible_rental_nights(self, listing_id, snapshot_date):
        snapshot_date = pd.Timestamp(snapshot_date)

        first_night = snapshot_date + pd.Timedelta(days=1)
        last_night = snapshot_date + pd.Timedelta(days=NIGHTS_REQUESTED)

        snapshots = self.recommender.snapshots

        eligible_nights = snapshots[
            (snapshots["listing_id"] == listing_id)
            & (snapshots["snapshot_date"] == snapshot_date)
            & snapshots["night"].between(first_night, last_night)
            & (snapshots["available"] == True)
            & snapshots["rate_eur"].notna()
            & np.isfinite(snapshots["rate_eur"])
            & (snapshots["rate_eur"] > 0)
        ]

        return eligible_nights[["night", "rate_eur"]].copy()

    def assess_risk(self, listing_id, snapshot_date):
        snapshot_date = pd.Timestamp(snapshot_date)

        listing_features = self.predictor.get_listing_features(listing_id)

        if not self.snapshot_exists(listing_id, snapshot_date):
            raise SnapshotDataUnavailableError(
                "No snapshot records exist for the requested listing and date."
            )

        eligible_nights = self.get_eligible_rental_nights(
            listing_id,
            snapshot_date
        )

        if eligible_nights.empty:
            raise NoEligibleRentalNightsError(
                "No upcoming rental nights satisfy the eligibility requirements."
            )

        nights_assessed = len(eligible_nights)

        # 4. Predict booking probabilities at existing advertised prices in one batch.
        features = self.predictor.construct_features(
            listing_id=listing_id,
            nights=eligible_nights["night"].tolist(),
            rates_eur=eligible_nights["rate_eur"].to_numpy(),
            snapshot_date=snapshot_date
        )

        probabilities = self.predictor.predict(features)

        # 5. Calculate risk as one minus the booking probability.
        risks = calculate_risk(probabilities)

        rental_nights = eligible_nights.rename(
            columns={"rate_eur": "current_rate_eur"}
        ).reset_index(drop=True)

        rental_nights["booking_probability"] = probabilities
        rental_nights["risk"] = risks

        for feature in CALENDAR_FEATURES:
            rental_nights[feature] = features[feature].to_numpy()

        # 6. Rank rental nights from highest to lowest risk.
        rental_nights = rank_rental_nights(rental_nights)

        result = {
            "nights_requested": NIGHTS_REQUESTED,
            "nights_assessed": nights_assessed,
            "nights_not_assessed": NIGHTS_REQUESTED - nights_assessed,
            "listing_features": listing_features
        }

        # 7. Generate the shared historical candidate price range.
        try:
            candidate_prices, pricing_details = (
                self.recommender.generate_candidate_prices(
                    listing_id,
                    snapshot_date
                )
            )

        # 10. Handle partial success when historical pricing information is insufficient.
        except InsufficientPricingDataError:
            result["rental_night_details"] = (
                rental_nights.to_dict(orient="records")
            )

            result["rental_nights"] = build_rental_night_responses(
                result["rental_night_details"]
            )

            result["pricing_error"] = {
                "error_code": "INSUFFICIENT_PRICING_DATA",
                "message": INSUFFICIENT_PRICING_DATA_MESSAGE
            }

            return result

        candidate_count = len(candidate_prices)

        # 8. Evaluate all candidate prices across all eligible rental nights in one batch.
        candidate_features = self.predictor.construct_features(
            listing_id=listing_id,
            nights=np.repeat(
                rental_nights["night"].to_numpy(),
                candidate_count
            ),
            rates_eur=np.tile(
                candidate_prices,
                nights_assessed
            ),
            snapshot_date=snapshot_date
        )

        candidate_probabilities = self.predictor.predict(
            candidate_features
        ).reshape(nights_assessed, candidate_count)

        candidate_expected_revenues = calculate_expected_revenue(
            candidate_prices,
            candidate_probabilities
        )

        # 9. Select the recommended price independently for each rental night.
        rental_night_details = rental_nights.to_dict(orient="records")

        for index, rental_night in enumerate(rental_night_details):
            night_probabilities = candidate_probabilities[index]
            night_expected_revenues = candidate_expected_revenues[index]

            best_index = select_recommended_price(
                candidate_prices,
                night_expected_revenues
            )

            rental_night["recommended_rate_eur"] = float(
                candidate_prices[best_index]
            )

            rental_night["booking_probability_at_recommended_rate"] = float(
                night_probabilities[best_index]
            )

            rental_night["recommended_expected_revenue_eur"] = float(
                night_expected_revenues[best_index]
            )

            rental_night["candidates"] = build_candidate_details(
                candidate_prices,
                night_probabilities,
                night_expected_revenues
            )

        # 11. Return the assessment and all information required for logging.
        result["pricing_details"] = pricing_details
        result["rental_night_details"] = rental_night_details

        result["rental_nights"] = build_rental_night_responses(
            rental_night_details
        )

        return result


# Calculate risk using booking probabilities at existing advertised prices.
def calculate_risk(probabilities):
    return 1.0 - np.asarray(probabilities)


# Rank all eligible rental nights from highest to lowest risk.
def rank_rental_nights(rental_nights):
    ranked_nights = rental_nights.sort_values(
        by="risk",
        ascending=False,
        kind="stable"
    ).reset_index(drop=True)

    ranked_nights["risk_rank"] = np.arange(
        1,
        len(ranked_nights) + 1
    )

    ranked_nights["night"] = (
        ranked_nights["night"].dt.strftime("%Y-%m-%d")
    )

    return ranked_nights


# Construct the user-facing rental night objects without internal pricing details.
def build_rental_night_responses(rental_night_details):
    rental_night_responses = []

    for rental_night in rental_night_details:
        response = {
            "risk_rank": rental_night["risk_rank"],
            "night": rental_night["night"],
            "current_rate_eur": rental_night["current_rate_eur"],
            "booking_probability": rental_night["booking_probability"],
            "risk": rental_night["risk"]
        }

        if "recommended_rate_eur" in rental_night:
            response["recommended_rate_eur"] = (
                rental_night["recommended_rate_eur"]
            )

            response["booking_probability_at_recommended_rate"] = (
                rental_night["booking_probability_at_recommended_rate"]
            )

        rental_night_responses.append(response)

    return rental_night_responses