
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# Project Paths and Imports
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from inference.predict_booking_probability import (
    BookingPredictor,
    MODEL_FEATURES,
    MODEL_PATH,
    PREPROCESSING_PATH
)

from inference.recommend_price import (
    calculate_expected_revenue,
    select_recommended_price
)

from inference.assess_risk import (
    CALENDAR_FEATURES,
    NIGHTS_REQUESTED,
    calculate_risk,
    rank_rental_nights,
    build_rental_night_responses
)

from scripts.training_utils import calculate_file_hash


LOG_PATH = ROOT / "logs/requests.jsonl"

TOLERANCE = 1e-6


# ============================================================
# Retrieve the Original Request
# ============================================================

def get_request_record(request_id):

    if not LOG_PATH.exists():
        raise FileNotFoundError(f"Request log not found: {LOG_PATH}")

    # Search for the record with the requested "request_id".
    with LOG_PATH.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            record = json.loads(line)

            if record["request_id"] == request_id:
                return record

    raise ValueError(f"Request ID not found: {request_id}")


# ============================================================
# Verify Deployment Artifacts and Load the Model
# ============================================================

def load_verified_predictor(record):

    # Verify the paths and SHA-256 hashes recorded in
    # "references.model" and "references.preprocessing".
    artifact_paths = {
        "model": MODEL_PATH,
        "preprocessing": PREPROCESSING_PATH
    }

    for name, path in artifact_paths.items():

        reference = record["references"][name]

        recorded_path = reference["path"]
        recorded_hash = reference["sha256"]

        if str(path.relative_to(ROOT)) != recorded_path:
            raise ValueError(f"{name} artifact path does not match.")

        if not path.exists():
            raise FileNotFoundError(f"Artifact not found: {path}")

        current_hash = calculate_file_hash(path)

        if current_hash != recorded_hash:
            raise ValueError(f"{name} SHA-256 hash does not match.")

        print(f"[VERIFIED] {recorded_path}")

    # Load the deployed model, model configuration and fitted
    # preprocessing configuration without loading current listings.
    predictor = BookingPredictor(
        listings=pd.DataFrame(columns=["listing_id"])
    )

    # Verify the recorded model version.
    if predictor.model_version != record["model_version"]:
        raise ValueError("Model version does not match.")

    if (
        predictor.config["model_features"]
        != predictor.preprocessing_config["model_features"]
    ):
        raise ValueError("Model and preprocessing features do not match.")

    print(f"[VERIFIED] Model version: {predictor.model_version}")

    return predictor


# ============================================================
# Compare Reproduced and Recorded Values
# ============================================================

def compare_value(name, reproduced, recorded, exact=False):

    if exact:
        matches = reproduced == recorded

    else:
        matches = math.isclose(
            float(reproduced),
            float(recorded),
            rel_tol=TOLERANCE,
            abs_tol=TOLERANCE
        )

    if not matches:
        raise ValueError(
            f"{name} does not match.\n"
            f"Recorded:   {recorded}\n"
            f"Reproduced: {reproduced}"
        )


def compare_candidates(prices, probabilities, revenues, recorded_candidates):

    compare_value(
        "Candidate count",
        len(prices),
        len(recorded_candidates),
        exact=True
    )

    for index, candidate in enumerate(recorded_candidates):

        compare_value(
            f"Candidate {index + 1}: rate_eur",
            prices[index],
            candidate["rate_eur"],
            exact=True
        )

        compare_value(
            f"Candidate {index + 1}: booking_probability",
            probabilities[index],
            candidate["booking_probability"]
        )

        compare_value(
            f"Candidate {index + 1}: expected_revenue_eur",
            revenues[index],
            candidate["expected_revenue_eur"]
        )


# ============================================================
# Booking Probability Prediction
# ============================================================

def reproduce_booking_probability(record, predictor):

    # 1. Retrieve the 20 original features from "inference_inputs".
    original_features = pd.DataFrame(
        [record["inference_inputs"]]
    )[MODEL_FEATURES]

    # 2. Apply the verified preprocessing configuration and
    #    generate one booking probability using the deployed model.
    probability = float(
        predictor.predict(original_features)[0]
    )

    # 3. Compare the reproduced probability against
    #    "response.booking_probability".
    recorded_probability = record["response"]["booking_probability"]

    compare_value(
        "Booking probability",
        probability,
        recorded_probability
    )

    print("\nBooking Probability Prediction")
    print("-" * 50)

    print(f"Recorded probability:   {recorded_probability:.10f}")
    print(f"Reproduced probability: {probability:.10f}")

    print("[MATCH] Booking probability")


# ============================================================
# Price Recommendation
# ============================================================

def reproduce_price_recommendation(record, predictor):

    # 1. Retrieve the 20 original features from "inference_inputs"
    #    and candidate prices from "pricing_details.candidates[*].rate_eur".
    original_features = record["inference_inputs"]

    recorded_candidates = record["pricing_details"]["candidates"]

    candidate_prices = np.array([
        candidate["rate_eur"]
        for candidate in recorded_candidates
    ])

    # 2. Replace "rate_eur" in the original features with each
    #    candidate price, apply preprocessing and generate probabilities.
    candidate_features = pd.DataFrame([
        {
            **original_features,
            "rate_eur": float(price)
        }
        for price in candidate_prices
    ])[MODEL_FEATURES]

    probabilities = predictor.predict(candidate_features)

    # 3. Calculate expected revenues and compare the results against
    #    "pricing_details.candidates[*].booking_probability" and
    #    "pricing_details.candidates[*].expected_revenue_eur".
    expected_revenues = calculate_expected_revenue(
        candidate_prices,
        probabilities
    )

    compare_candidates(
        candidate_prices,
        probabilities,
        expected_revenues,
        recorded_candidates
    )

    # 4. Repeat the original price selection procedure and compare
    #    the selected results against:
    #    - "response.recommended_rate_eur"
    #    - "response.booking_probability"
    #    - "response.expected_revenue_eur"
    best_index = select_recommended_price(
        candidate_prices,
        expected_revenues
    )

    reproduced_response = {
        "recommended_rate_eur": float(candidate_prices[best_index]),
        "booking_probability": float(probabilities[best_index]),
        "expected_revenue_eur": float(expected_revenues[best_index])
    }

    recorded_response = record["response"]

    print("\nPrice Recommendation")
    print("-" * 50)

    print(f"[MATCH] All {len(candidate_prices)} candidate evaluations")

    for field, value in reproduced_response.items():

        compare_value(
            field,
            value,
            recorded_response[field],
            exact=(field == "recommended_rate_eur")
        )

        print(f"\n{field}")
        print(f"Recorded:   {recorded_response[field]:.10f}")
        print(f"Reproduced: {value:.10f}")
        print("[MATCH]")


# ============================================================
# Risk Assessment
# ============================================================

def reproduce_risk_assessment(record, predictor):

    # 1. Retrieve the 14 listing features from "listing_features".
    #    For each record in "rental_night_details", retrieve:
    #    - "current_rate_eur" (used as the rate_eur feature)
    #    - "days_from_snapshot_to_rental_night"
    #    - "day_of_week_of_rental_night"
    #    - "month_of_rental_night"
    #    - "rental_night_is_weekend"
    #    - "day_of_week_of_snapshot"
    #    Combine these values to reconstruct the 20 original features.
    listing_features = record["listing_features"]

    recorded_nights = record["rental_night_details"]

    original_features = pd.DataFrame([
        {
            **listing_features,
            "rate_eur": night["current_rate_eur"],
            **{
                feature: night[feature]
                for feature in CALENDAR_FEATURES
            }
        }
        for night in recorded_nights
    ])[MODEL_FEATURES]

    # 2. Apply preprocessing, generate booking probabilities,
    #    calculate risks and rank the rental nights.
    probabilities = predictor.predict(original_features)

    risks = calculate_risk(probabilities)

    rental_nights = pd.DataFrame([
        {
            "night": night["night"],
            "current_rate_eur": night["current_rate_eur"]
        }
        for night in recorded_nights
    ])

    rental_nights["night"] = pd.to_datetime(rental_nights["night"])
    rental_nights["booking_probability"] = probabilities
    rental_nights["risk"] = risks

    rental_nights = rank_rental_nights(rental_nights)

    reproduced_nights = rental_nights.to_dict(orient="records")

    recorded_nights_by_date = {
        night["night"]: night
        for night in recorded_nights
    }

    reproduced_revenues = {}

    total_candidates = 0

    if record["status"] == "success":

        # 3. Retrieve candidate prices for each rental night from
        #    "rental_night_details[*].candidates[*].rate_eur".
        #    Recalculate candidate probabilities and expected revenues.
        all_candidate_features = []
        candidate_prices_by_night = []

        for night in recorded_nights:

            prices = np.array([
                candidate["rate_eur"]
                for candidate in night["candidates"]
            ])

            candidate_prices_by_night.append(prices)

            for price in prices:

                all_candidate_features.append({
                    **listing_features,
                    "rate_eur": float(price),
                    **{
                        feature: night[feature]
                        for feature in CALENDAR_FEATURES
                    }
                })

        candidate_features = pd.DataFrame(
            all_candidate_features
        )[MODEL_FEATURES]

        # Evaluate all candidate prices in one batch,
        # as in the original risk assessment implementation.
        all_probabilities = predictor.predict(candidate_features)

        reproduced_recommendations = {}

        offset = 0

        for night, prices in zip(
            recorded_nights,
            candidate_prices_by_night
        ):

            candidate_count = len(prices)

            probabilities = all_probabilities[
                offset:offset + candidate_count
            ]

            revenues = calculate_expected_revenue(
                prices,
                probabilities
            )

            offset += candidate_count

            total_candidates += candidate_count

            # 4. Compare candidate evaluation results against:
            #    - "rental_night_details[*].candidates[*].booking_probability"
            #    - "rental_night_details[*].candidates[*].expected_revenue_eur"
            compare_candidates(
                prices,
                probabilities,
                revenues,
                night["candidates"]
            )

            # 5. Repeat price selection independently for each rental night.
            best_index = select_recommended_price(
                prices,
                revenues
            )

            reproduced_recommendations[night["night"]] = {
                "recommended_rate_eur": float(prices[best_index]),
                "booking_probability_at_recommended_rate": float(
                    probabilities[best_index]
                )
            }

            reproduced_revenues[night["night"]] = float(
                revenues[best_index]
            )

        for night in reproduced_nights:
            night.update(
                reproduced_recommendations[night["night"]]
            )

    # 6. Compare the reproduced risk assessment results against:
    #    - "response.nights_requested"
    #    - "response.nights_assessed"
    #    - "response.nights_not_assessed"
    #    - "response.rental_nights[*].risk_rank"
    #    - "response.rental_nights[*].night"
    #    - "response.rental_nights[*].current_rate_eur"
    #    - "response.rental_nights[*].booking_probability"
    #    - "response.rental_nights[*].risk"
    #    - "response.rental_nights[*].recommended_rate_eur"
    #    - "response.rental_nights[*].booking_probability_at_recommended_rate"
    recorded_response = record["response"]

    reproduced_response = {
        "nights_requested": NIGHTS_REQUESTED,
        "nights_assessed": len(reproduced_nights),
        "nights_not_assessed": (
            NIGHTS_REQUESTED - len(reproduced_nights)
        ),
        "rental_nights": build_rental_night_responses(
            reproduced_nights
        )
    }

    for field in [
        "nights_requested",
        "nights_assessed",
        "nights_not_assessed"
    ]:

        compare_value(
            field,
            reproduced_response[field],
            recorded_response[field],
            exact=True
        )

    compare_value(
        "Rental night count",
        len(reproduced_response["rental_nights"]),
        len(recorded_response["rental_nights"]),
        exact=True
    )

    exact_fields = {
        "risk_rank",
        "night",
        "current_rate_eur",
        "recommended_rate_eur"
    }

    for reproduced, recorded in zip(
        reproduced_response["rental_nights"],
        recorded_response["rental_nights"]
    ):

        if set(reproduced) != set(recorded):
            raise ValueError("Rental night response fields do not match.")

        for field, value in reproduced.items():

            compare_value(
                f"{reproduced['night']}: {field}",
                value,
                recorded[field],
                exact=(field in exact_fields)
            )

    # 7. Compare the reproduced expected revenue for each recommended
    #    price against
    #    "rental_night_details[*].recommended_expected_revenue_eur".
    for night, revenue in reproduced_revenues.items():

        compare_value(
            f"{night}: recommended_expected_revenue_eur",
            revenue,
            recorded_nights_by_date[night][
                "recommended_expected_revenue_eur"
            ]
        )

    print("\nRisk Assessment")
    print("-" * 50)

    print(f"[MATCH] Nights requested: {NIGHTS_REQUESTED}")
    print(f"[MATCH] Nights assessed: {len(reproduced_nights)}")

    print(
        f"[MATCH] Nights not assessed: "
        f"{NIGHTS_REQUESTED - len(reproduced_nights)}"
    )

    print("[MATCH] Booking probabilities")
    print("[MATCH] Risk scores")
    print("[MATCH] Risk rankings")

    if record["status"] == "success":

        print(f"[MATCH] All {total_candidates} candidate evaluations")
        print("[MATCH] Recommended prices")
        print("[MATCH] Booking probabilities at recommended prices")
        print("[MATCH] Expected revenues at recommended prices")

    else:

        print(
            "[NOT REPLAYED] Historical pricing availability. "
            "The original request was partially successful."
        )


# ============================================================
# Main Execution
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Reproduce a previous API request using its recorded inputs."
    )

    parser.add_argument(
        "--request-id",
        required=True,
        help="Unique identifier of the original API request."
    )

    args = parser.parse_args()

    try:

        # Retrieve the original request record.
        record = get_request_record(args.request_id)

        print("\nRequest Reproduction")
        print("=" * 50)

        print(f"Request ID: {record['request_id']}")
        print(f"Endpoint: {record['endpoint']}")
        print(f"Original status: {record['status']}")

        # Failed requests have no successful inference result to reproduce.
        if record["status"] not in ["success", "partial_success"]:
            raise ValueError(
                "Only successful or partially successful "
                "inference requests can be reproduced."
            )

        # Verify deployment artifacts and load the original model.
        print("\nArtifact Verification")
        print("-" * 50)

        predictor = load_verified_predictor(record)

        # Determine the original endpoint and reproduce its results.
        endpoint = record["endpoint"]

        if endpoint == "/v1/predict-booking-probability":
            reproduce_booking_probability(record, predictor)

        elif endpoint == "/v1/recommend-price":
            reproduce_price_recommendation(record, predictor)

        elif endpoint == "/v1/assess-risk":
            reproduce_risk_assessment(record, predictor)

        else:
            raise ValueError(f"Unsupported endpoint: {endpoint}")

        print("\n" + "=" * 50)

        if record["status"] == "partial_success":
            print("REPRODUCTION SUCCESSFUL FOR AVAILABLE INFERENCE RESULTS")
        else:
            print("REPRODUCTION SUCCESSFUL")

        print("All reproduced numerical results match recorded values.")
        print(f"Numerical tolerance: {TOLERANCE}")

        return 0

    except Exception as error:

        print("\n" + "=" * 50)
        print("REPRODUCTION FAILED")
        print(f"Reason: {error}")

        return 1


if __name__ == "__main__":
    sys.exit(main())