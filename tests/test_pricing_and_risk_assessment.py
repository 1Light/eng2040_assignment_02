import math
from unittest.mock import Mock
from uuid import UUID

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from inference.api import create_app

from inference.predict_booking_probability import BookingPredictor

from inference.recommend_price import (
    PriceRecommender,
    calculate_expected_revenue,
    select_recommended_price
)

from inference.assess_risk import (
    RiskAssessor,
    calculate_risk,
    rank_rental_nights
)


# 1. Define the controlled test inputs and numerical tolerance.
LISTING_ID = "L0001"
SNAPSHOT_DATE = pd.Timestamp("2026-11-01")
HISTORICAL_DATE = pd.Timestamp("2026-10-31")
TOLERANCE = 1e-6


# Construct artificial listing information.
def create_listings():
    listings = pd.DataFrame({
        "listing_id": [
            "L0001", "L0002", "L0003", "L0004",
            "L0005", "L0006", "L0007", "L0008"
        ],
        "country": [
            "greece", "greece", "greece", "greece",
            "greece", "greece", "greece", "italy"
        ],
        "property_type": [
            "apartment", "apartment", "apartment", "apartment",
            "house", "house", "house", "apartment"
        ],
        "area": ["A001"] * 8,
        "capacity": [4] * 8,
        "bedrooms": [2] * 8,
        "bathrooms": [1] * 8,
        "amenity_count": [15] * 8,
        "has_kitchen": [1] * 8,
        "has_parking": [1] * 8,
        "has_air_conditioning": [1] * 8,
        "has_heating": [1] * 8,
        "has_washing_machine": [1] * 8,
        "has_pool": [0] * 8,
        "has_hot_tub": [0] * 8
    })

    return listings.set_index("listing_id")


# Construct artificial historical rental night records.
def create_historical_records(
    listing_id,
    prices,
    snapshot_date=HISTORICAL_DATE
):
    return pd.DataFrame({
        "listing_id": listing_id,
        "snapshot_date": snapshot_date,
        "night": pd.date_range(
            start=snapshot_date + pd.Timedelta(days=1),
            periods=len(prices)
        ),
        "available": True,
        "rate_eur": prices
    })


# Initialize inference components using artificial data instead of actual files.
def create_test_components(snapshots):
    predictor = BookingPredictor.__new__(BookingPredictor)

    predictor.listings = create_listings()
    predictor.model_version = "v1"

    recommender = PriceRecommender.__new__(PriceRecommender)
    recommender.predictor = predictor

    recommender.snapshots = snapshots.merge(
        predictor.listings[["country", "property_type"]],
        left_on="listing_id",
        right_index=True,
        how="left",
        validate="many_to_one"
    )

    assessor = RiskAssessor.__new__(RiskAssessor)
    assessor.predictor = predictor
    assessor.recommender = recommender

    assessor.snapshot_dates = set(
        snapshots[
            ["listing_id", "snapshot_date"]
        ].drop_duplicates().itertuples(
            index=False,
            name=None
        )
    )

    return predictor, recommender, assessor


# 2. Verify historical pricing record eligibility.
def test_historical_pricing_eligibility():
    # Only available rental night records with finite positive prices from snapshot dates strictly before the requested snapshot date are considered.
    snapshots = pd.DataFrame({
        "listing_id": [LISTING_ID] * 9,
        "snapshot_date": pd.to_datetime([
            "2026-10-30",
            "2026-10-31",
            "2026-11-01",
            "2026-11-02",
            "2026-10-31",
            "2026-10-31",
            "2026-10-31",
            "2026-10-31",
            "2026-10-31"
        ]),
        "night": pd.Timestamp("2026-11-20"),
        "available": [
            True, True, True, True,
            False, None, True, True, True
        ],
        "rate_eur": [
            80.0, 100.0, 120.0, 140.0,
            160.0, 180.0, np.nan, 0.0, np.inf
        ]
    })

    negative_price_record = create_historical_records(
        LISTING_ID,
        [-50.0]
    )

    snapshots = pd.concat(
        [snapshots, negative_price_record],
        ignore_index=True
    )

    _, recommender, _ = create_test_components(snapshots)

    historical_records = recommender.get_historical_records(
        SNAPSHOT_DATE
    )

    assert len(historical_records) == 2, (
        "Incorrect number of eligible historical pricing records."
    )

    assert historical_records["rate_eur"].tolist() == [
        80.0, 100.0
    ], "Incorrect historical pricing records were selected."


# 3. Verify the three historical pricing source strategies.
def test_own_listing_pricing():
    # Historical prices from the requested listing are used when at least 30 valid records exist.
    snapshots = pd.concat([
        create_historical_records("L0001", [80.0] * 30),
        create_historical_records("L0002", [100.0] * 15),
        create_historical_records("L0003", [120.0] * 15),
        create_historical_records("L0004", [140.0] * 15)
    ], ignore_index=True)

    _, recommender, _ = create_test_components(snapshots)

    records, pricing_source = recommender.select_historical_prices(
        LISTING_ID,
        SNAPSHOT_DATE
    )

    assert pricing_source == (
        "historical_snapshot_records_of_same_listing"
    ), "Incorrect historical pricing source."

    assert len(records) == 30
    assert records["listing_id"].nunique() == 1
    assert set(records["listing_id"]) == {LISTING_ID}
    assert (records["rate_eur"] == 80.0).all()


def test_first_fallback_pricing():
    # Historical prices from other listings in the same country and property type are used when the requested listing has fewer than 30 valid historical records and the first fallback contains at least 30 valid records from at least 3 distinct other listings.
    snapshots = pd.concat([
        create_historical_records("L0001", [80.0] * 29),
        create_historical_records("L0002", [100.0] * 10),
        create_historical_records("L0003", [110.0] * 10),
        create_historical_records("L0004", [120.0] * 10),
        create_historical_records("L0005", [200.0] * 30),
        create_historical_records("L0008", [300.0] * 30)
    ], ignore_index=True)

    _, recommender, _ = create_test_components(snapshots)

    records, pricing_source = recommender.select_historical_prices(
        LISTING_ID,
        SNAPSHOT_DATE
    )

    assert pricing_source == (
        "historical_snapshot_records_of_other_listings_in_same_country_and_property_type"
    ), "Incorrect historical pricing source."

    assert len(records) == 30
    assert records["listing_id"].nunique() == 3

    assert set(records["listing_id"]) == {
        "L0002", "L0003", "L0004"
    }, "Incorrect fallback listings."

    assert (records["country"] == "greece").all()
    assert (records["property_type"] == "apartment").all()
    assert LISTING_ID not in records["listing_id"].values


def test_second_fallback_pricing():
    # Historical prices from other listings in the same country are used when the requested listing and the first fallback have insufficient historical pricing data and the second fallback contains at least 30 valid records from at least 3 distinct other listings.

    # Case A: The first fallback contains fewer than 30 valid records.
    snapshots = pd.concat([
        create_historical_records("L0001", [80.0] * 29),
        create_historical_records("L0002", [100.0] * 9),
        create_historical_records("L0003", [110.0] * 10),
        create_historical_records("L0004", [120.0] * 10),
        create_historical_records("L0005", [140.0]),
        create_historical_records("L0008", [300.0] * 30)
    ], ignore_index=True)

    _, recommender, _ = create_test_components(snapshots)

    records, pricing_source = recommender.select_historical_prices(
        LISTING_ID,
        SNAPSHOT_DATE
    )

    assert pricing_source == (
        "historical_snapshot_records_of_other_listings_in_same_country"
    ), "Incorrect historical pricing source."

    assert len(records) == 30
    assert records["listing_id"].nunique() == 4

    assert set(records["listing_id"]) == {
        "L0002", "L0003", "L0004", "L0005"
    }

    assert (records["country"] == "greece").all()
    assert set(records["property_type"]) == {"apartment", "house"}
    assert LISTING_ID not in records["listing_id"].values

    # Case B: The first fallback contains 30 records but only 2 distinct listings.
    snapshots = pd.concat([
        create_historical_records("L0001", [80.0] * 29),
        create_historical_records("L0002", [100.0] * 15),
        create_historical_records("L0003", [110.0] * 15),
        create_historical_records("L0005", [140.0])
    ], ignore_index=True)

    _, recommender, _ = create_test_components(snapshots)

    records, pricing_source = recommender.select_historical_prices(
        LISTING_ID,
        SNAPSHOT_DATE
    )

    assert pricing_source == (
        "historical_snapshot_records_of_other_listings_in_same_country"
    ), "The minimum distinct-listing requirement was not enforced."

    assert len(records) == 31
    assert records["listing_id"].nunique() == 3

    assert set(records["listing_id"]) == {
        "L0002", "L0003", "L0005"
    }


# 4. Verify percentile calculation and candidate price generation.
def test_candidate_price_generation():
    # Up to 21 unique candidate prices are generated from the P10-P90 historical price range using equal spacing before rounding to two decimal places.

    # Case A: Historical prices produce known P10 and P90 values.
    historical_prices = (
        [50.0] * 10
        + [100.0] * 10
        + [150.0] * 10
    )

    snapshots = create_historical_records(
        LISTING_ID,
        historical_prices
    )

    _, recommender, _ = create_test_components(snapshots)

    candidate_prices, pricing_details = (
        recommender.generate_candidate_prices(
            LISTING_ID,
            SNAPSHOT_DATE
        )
    )

    assert pricing_details["p10"] == 50.0
    assert pricing_details["p90"] == 150.0
    assert pricing_details["candidate_count"] == 21

    expected_prices = np.array([
        50, 55, 60, 65, 70, 75, 80,
        85, 90, 95, 100, 105, 110, 115,
        120, 125, 130, 135, 140, 145, 150
    ], dtype=float)

    np.testing.assert_allclose(
        candidate_prices,
        expected_prices,
        rtol=TOLERANCE,
        atol=TOLERANCE
    )

    # Case B: A narrow price range requires rounding and duplicate removal.
    snapshots = create_historical_records(
        LISTING_ID,
        [100.0] * 15 + [100.02] * 15
    )

    _, recommender, _ = create_test_components(snapshots)

    candidate_prices, pricing_details = (
        recommender.generate_candidate_prices(
            LISTING_ID,
            SNAPSHOT_DATE
        )
    )

    expected_prices = np.array([
        100.00, 100.01, 100.02
    ])

    np.testing.assert_array_equal(
        candidate_prices,
        expected_prices
    )

    assert pricing_details["candidate_count"] == 3

    # Case C: Identical P10 and P90 values produce one unique candidate.
    snapshots = create_historical_records(
        LISTING_ID,
        [100.0] * 30
    )

    _, recommender, _ = create_test_components(snapshots)

    candidate_prices, pricing_details = (
        recommender.generate_candidate_prices(
            LISTING_ID,
            SNAPSHOT_DATE
        )
    )

    assert pricing_details["p10"] == 100.0
    assert pricing_details["p90"] == 100.0
    assert pricing_details["candidate_count"] == 1

    np.testing.assert_array_equal(
        candidate_prices,
        np.array([100.0])
    )


# 5. Verify expected revenue calculation and recommendation selection.
def test_expected_revenue():
    # The expected revenue for every candidate price equals that candidate price multiplied by its predicted probability of being booked within the next seven days.
    candidate_prices = np.array([
        50.0, 100.0, 150.0
    ])

    probabilities = np.array([
        0.4, 0.3, 0.1
    ])

    expected_revenues = calculate_expected_revenue(
        candidate_prices,
        probabilities
    )

    np.testing.assert_allclose(
        expected_revenues,
        np.array([20.0, 30.0, 15.0]),
        rtol=TOLERANCE,
        atol=TOLERANCE
    )


def test_recommended_price_selection():
    # The candidate price with the highest unrounded expected revenue is selected, with exact expected revenue ties resolved by selecting the lower candidate price.

    # Case A: Select the candidate with the highest expected revenue.
    candidate_prices = np.array([
        50.0, 100.0, 150.0
    ])

    expected_revenues = np.array([
        20.0, 30.0, 15.0
    ])

    best_index = select_recommended_price(
        candidate_prices,
        expected_revenues
    )

    assert candidate_prices[best_index] == 100.0

    # Case B: Resolve exact expected revenue ties using the lower price.
    candidate_prices = np.array([
        150.0, 100.0, 50.0
    ])

    expected_revenues = np.array([
        30.0, 30.0, 20.0
    ])

    best_index = select_recommended_price(
        candidate_prices,
        expected_revenues
    )

    assert candidate_prices[best_index] == 100.0, (
        "An expected revenue tie was not resolved using the lower price."
    )

    # Case C: Do not round expected revenue before selecting a price.
    candidate_prices = np.array([
        100.0, 150.0
    ])

    expected_revenues = np.array([
        30.001, 30.002
    ])

    best_index = select_recommended_price(
        candidate_prices,
        expected_revenues
    )

    assert candidate_prices[best_index] == 150.0, (
        "Expected revenue was incorrectly rounded before selection."
    )


# 6. Verify rental night eligibility, risk calculation and ranking.
def test_rental_night_eligibility():
    # Only rental nights belonging to the requested listing and snapshot date, falling within the next 1 to 60 days, marked as available and having finite positive advertised prices are assessed.
    snapshots = pd.DataFrame({
        "listing_id": [
            LISTING_ID,
            LISTING_ID,
            "L0002",
            LISTING_ID,
            LISTING_ID,
            LISTING_ID,
            LISTING_ID,
            LISTING_ID,
            LISTING_ID,
            LISTING_ID,
            LISTING_ID,
            LISTING_ID,
            LISTING_ID
        ],
        "snapshot_date": [
            SNAPSHOT_DATE,
            SNAPSHOT_DATE,
            SNAPSHOT_DATE,
            HISTORICAL_DATE,
            SNAPSHOT_DATE,
            SNAPSHOT_DATE,
            SNAPSHOT_DATE,
            SNAPSHOT_DATE,
            SNAPSHOT_DATE,
            SNAPSHOT_DATE,
            SNAPSHOT_DATE,
            SNAPSHOT_DATE,
            SNAPSHOT_DATE
        ],
        "night": SNAPSHOT_DATE + pd.to_timedelta(
            [
                1, 60, 10, 10, 0, 61, 20,
                21, 22, 23, 24, 25, -1
            ],
            unit="D"
        ),
        "available": [
            True, True, True, True, True,
            True, False, None, True, True,
            True, True, True
        ],
        "rate_eur": [
            80.0, 120.0, 100.0, 100.0, 100.0,
            100.0, 100.0, 100.0, np.nan, 0.0,
            -50.0, np.inf, 100.0
        ]
    })

    _, _, assessor = create_test_components(snapshots)

    eligible_nights = assessor.get_eligible_rental_nights(
        LISTING_ID,
        SNAPSHOT_DATE
    )

    assert len(eligible_nights) == 2, (
        "Incorrect number of eligible rental nights."
    )

    assert eligible_nights["night"].tolist() == [
        SNAPSHOT_DATE + pd.Timedelta(days=1),
        SNAPSHOT_DATE + pd.Timedelta(days=60)
    ], "Incorrect rental nights were selected."

    assert eligible_nights["rate_eur"].tolist() == [
        80.0, 120.0
    ], "Incorrect advertised prices were selected."


def test_risk_calculation():
    # The risk for each eligible rental night equals one minus its predicted booking probability at the current advertised price.
    probabilities = np.array([
        0.0, 0.2, 0.5, 0.8, 1.0
    ])

    risks = calculate_risk(probabilities)

    np.testing.assert_allclose(
        risks,
        np.array([1.0, 0.8, 0.5, 0.2, 0.0]),
        rtol=TOLERANCE,
        atol=TOLERANCE
    )


def test_risk_ranking():
    # All eligible rental nights are ranked from highest to lowest risk and receive consecutive risk ranks starting from 1.
    rental_nights = pd.DataFrame({
        "night": pd.to_datetime([
            "2026-11-02",
            "2026-11-03",
            "2026-11-04",
            "2026-11-05"
        ]),
        "current_rate_eur": [
            100.0, 110.0, 120.0, 130.0
        ],
        "booking_probability": [
            0.4, 0.1, 0.3, 0.2
        ],
        "risk": [
            0.6, 0.9, 0.7, 0.8
        ]
    })

    ranked_nights = rank_rental_nights(rental_nights)

    assert ranked_nights["risk_rank"].tolist() == [
        1, 2, 3, 4
    ], "Incorrect rental night risk ranks."

    assert ranked_nights["night"].tolist() == [
        "2026-11-03",
        "2026-11-05",
        "2026-11-04",
        "2026-11-02"
    ], "Rental nights were ranked incorrectly."

    assert ranked_nights["risk"].tolist() == [
        0.9, 0.8, 0.7, 0.6
    ]

    assert ranked_nights["current_rate_eur"].tolist() == [
        110.0, 130.0, 120.0, 100.0
    ], "Advertised prices were not preserved during ranking."


# 7. Verify partial-success risk assessment through the API.
def test_partial_success_risk_assessment():
    # When historical pricing data is insufficient, the risk assessment endpoint returns HTTP 200 with the ranked eligible rental nights, omits recommendation fields and includes the approved pricing_error object.
    snapshots = pd.DataFrame({
        "listing_id": [LISTING_ID] * 3,
        "snapshot_date": [SNAPSHOT_DATE] * 3,
        "night": pd.to_datetime([
            "2026-11-02",
            "2026-11-03",
            "2026-11-04"
        ]),
        "available": [True, True, True],
        "rate_eur": [80.0, 100.0, 120.0]
    })

    predictor, recommender, assessor = (
        create_test_components(snapshots)
    )

    # Return controlled booking probabilities for the three rental nights.
    predictor.predict = Mock(
        return_value=np.array([0.4, 0.2, 0.6])
    )

    # Initialize the API with controlled in-memory inference components.
    app = create_app()

    app.state.predictor = predictor
    app.state.recommender = recommender
    app.state.assessor = assessor
    app.state.logger = Mock()

    # Avoid running startup, which would load the actual data and model.
    client = TestClient(app)

    try:
        response = client.post(
            "/v1/assess-risk",
            json={
                "listing_id": LISTING_ID,
                "snapshot_date": SNAPSHOT_DATE.strftime("%Y-%m-%d")
            }
        )

    finally:
        client.close()

    assert response.status_code == 200, response.text

    result = response.json()

    expected_fields = {
        "request_id",
        "model_version",
        "listing_id",
        "snapshot_date",
        "nights_requested",
        "nights_assessed",
        "nights_not_assessed",
        "rental_nights",
        "pricing_error"
    }

    assert set(result) == expected_fields, (
        "Incorrect partial-success response fields."
    )

    assert UUID(result["request_id"]).version == 4
    assert result["model_version"] == "v1"
    assert result["listing_id"] == LISTING_ID
    assert result["snapshot_date"] == "2026-11-01"

    assert result["nights_requested"] == 60
    assert result["nights_assessed"] == 3
    assert result["nights_not_assessed"] == 57

    expected_pricing_error = {
        "error_code": "INSUFFICIENT_PRICING_DATA",
        "message": (
            "We're unable to recommend a price for this listing because "
            "there isn't enough historical pricing data for this property "
            "or similar properties in the same country. You can still "
            "provide your own nightly price to estimate its booking "
            "probability."
        )
    }

    assert result["pricing_error"] == expected_pricing_error, (
        "Incorrect partial-success pricing error."
    )

    rental_nights = result["rental_nights"]

    assert len(rental_nights) == 3

    expected_night_fields = {
        "risk_rank",
        "night",
        "current_rate_eur",
        "booking_probability",
        "risk"
    }

    expected_nights = [
        ("2026-11-03", 100.0, 0.2, 0.8),
        ("2026-11-02", 80.0, 0.4, 0.6),
        ("2026-11-04", 120.0, 0.6, 0.4)
    ]

    # Verify that risk assessment results are preserved without recommendations.
    for rank, (rental_night, expected_night) in enumerate(
        zip(rental_nights, expected_nights),
        start=1
    ):
        night, current_price, probability, risk = expected_night

        assert set(rental_night) == expected_night_fields, (
            "Incorrect partial-success rental night fields."
        )

        assert rental_night["risk_rank"] == rank
        assert rental_night["night"] == night
        assert rental_night["current_rate_eur"] == current_price

        assert math.isclose(
            rental_night["booking_probability"],
            probability,
            rel_tol=TOLERANCE,
            abs_tol=TOLERANCE
        )

        assert math.isclose(
            rental_night["risk"],
            risk,
            rel_tol=TOLERANCE,
            abs_tol=TOLERANCE
        )

    # Verify that only current-price inference was performed.
    assert predictor.predict.call_count == 1, (
        "Unexpected candidate-price inference was performed."
    )


def main():
    # Define the eleven approved tests using their expected-result descriptions.
    tests = [
        (
            "Only available rental night records with finite positive prices from snapshot dates strictly before the requested snapshot date are considered.",
            test_historical_pricing_eligibility
        ),
        (
            "Historical prices from the requested listing are used when at least 30 valid records exist.",
            test_own_listing_pricing
        ),
        (
            "Historical prices from other listings in the same country and property type are used when the requested listing has fewer than 30 valid historical records and the first fallback contains at least 30 valid records from at least 3 distinct other listings.",
            test_first_fallback_pricing
        ),
        (
            "Historical prices from other listings in the same country are used when the requested listing and the first fallback have insufficient historical pricing data and the second fallback contains at least 30 valid records from at least 3 distinct other listings.",
            test_second_fallback_pricing
        ),
        (
            "Up to 21 unique candidate prices are generated from the P10-P90 historical price range using equal spacing before rounding to two decimal places.",
            test_candidate_price_generation
        ),
        (
            "The expected revenue for every candidate price equals that candidate price multiplied by its predicted probability of being booked within the next seven days.",
            test_expected_revenue
        ),
        (
            "The candidate price with the highest unrounded expected revenue is selected, with exact expected revenue ties resolved by selecting the lower candidate price.",
            test_recommended_price_selection
        ),
        (
            "Only rental nights belonging to the requested listing and snapshot date, falling within the next 1 to 60 days, marked as available and having finite positive advertised prices are assessed.",
            test_rental_night_eligibility
        ),
        (
            "The risk for each eligible rental night equals one minus its predicted booking probability at the current advertised price.",
            test_risk_calculation
        ),
        (
            "All eligible rental nights are ranked from highest to lowest risk and receive consecutive risk ranks starting from 1.",
            test_risk_ranking
        ),
        (
            "When historical pricing data is insufficient, the risk assessment endpoint returns HTTP 200 with the ranked eligible rental nights, omits recommendation fields and includes the approved pricing_error object.",
            test_partial_success_risk_assessment
        )
    ]

    passed = 0
    failed = 0

    print("\nPricing and Risk Assessment Verification")
    print("-" * 50)

    # 8. Execute each test and report its result.
    for test_name, test_function in tests:
        try:
            test_function()
            print(f"[PASS] {test_name}")
            passed += 1

        except Exception as exception:
            print(f"[FAIL] {test_name}")
            print(f"       Reason: {exception}")
            failed += 1

    # Report the final testing summary.
    print("\nTesting Summary")
    print("-" * 50)
    print(f"Total tests: {len(tests)}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()