import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID

from fastapi.testclient import TestClient

from inference.api import create_app


# 1. Define valid request inputs and numerical tolerance.
LISTING_ID = "L0006"
SNAPSHOT_DATE = "2026-11-01"
NIGHT = "2026-11-20"
RATE_EUR = 130.0
MODEL_VERSION = "v1"
TOLERANCE = 1e-6


# Verify that a returned request ID is a valid UUID4.
def validate_request_id(request_id):
    assert UUID(request_id).version == 4, "Invalid UUID4 request ID."


# 2. Implement the six approved successful request tests.
def test_health(client):
    # GET /health returns HTTP 200 with status healthy.
    response = client.get("/health")

    assert response.status_code == 200, response.text

    assert response.json() == {
        "status": "healthy"
    }, "Incorrect health response."


def test_readiness(client):
    # GET /ready returns HTTP 200 with status ready and model version v1.
    response = client.get("/ready")

    assert response.status_code == 200, response.text

    assert response.json() == {
        "status": "ready",
        "model_version": MODEL_VERSION
    }, "Incorrect readiness response."


def test_booking_probability_prediction(client):
    # POST /v1/predict-booking-probability returns HTTP 200 with all approved response fields and a finite booking probability between 0 and 1.
    response = client.post(
        "/v1/predict-booking-probability",
        json={
            "listing_id": LISTING_ID,
            "night": NIGHT,
            "snapshot_date": SNAPSHOT_DATE,
            "rate_eur": RATE_EUR
        }
    )

    assert response.status_code == 200, response.text

    result = response.json()

    expected_fields = {
        "request_id",
        "model_version",
        "listing_id",
        "night",
        "snapshot_date",
        "rate_eur",
        "booking_probability"
    }

    assert set(result) == expected_fields, (
        "Incorrect prediction response fields."
    )

    validate_request_id(result["request_id"])

    assert result["model_version"] == MODEL_VERSION
    assert result["listing_id"] == LISTING_ID
    assert result["night"] == NIGHT
    assert result["snapshot_date"] == SNAPSHOT_DATE
    assert result["rate_eur"] == RATE_EUR

    probability = result["booking_probability"]

    assert math.isfinite(probability), (
        "Booking probability is not finite."
    )

    assert 0 <= probability <= 1, (
        "Booking probability is outside the valid range."
    )


def test_price_recommendation(client):
    # POST /v1/recommend-price returns HTTP 200 with all approved response fields, a finite positive recommended price, a valid booking probability and the corresponding expected revenue.
    response = client.post(
        "/v1/recommend-price",
        json={
            "listing_id": LISTING_ID,
            "night": NIGHT,
            "snapshot_date": SNAPSHOT_DATE
        }
    )

    assert response.status_code == 200, response.text

    result = response.json()

    expected_fields = {
        "request_id",
        "model_version",
        "listing_id",
        "night",
        "snapshot_date",
        "recommended_rate_eur",
        "booking_probability",
        "expected_revenue_eur"
    }

    assert set(result) == expected_fields, (
        "Incorrect price recommendation response fields."
    )

    validate_request_id(result["request_id"])

    assert result["model_version"] == MODEL_VERSION
    assert result["listing_id"] == LISTING_ID
    assert result["night"] == NIGHT
    assert result["snapshot_date"] == SNAPSHOT_DATE

    recommended_price = result["recommended_rate_eur"]
    probability = result["booking_probability"]
    expected_revenue = result["expected_revenue_eur"]

    assert math.isfinite(recommended_price)
    assert recommended_price > 0

    assert math.isfinite(probability)
    assert 0 <= probability <= 1

    assert math.isfinite(expected_revenue)
    assert expected_revenue >= 0

    assert math.isclose(
        expected_revenue,
        recommended_price * probability,
        rel_tol=TOLERANCE,
        abs_tol=TOLERANCE
    ), "Incorrect expected revenue."


def test_risk_assessment(client):
    # POST /v1/assess-risk returns HTTP 200 with all approved response fields, assessment coverage, eligible rental nights ranked from highest to lowest risk and individual price recommendations.
    response = client.post(
        "/v1/assess-risk",
        json={
            "listing_id": LISTING_ID,
            "snapshot_date": SNAPSHOT_DATE
        }
    )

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
        "rental_nights"
    }

    assert set(result) == expected_fields, (
        "Incorrect risk assessment response fields."
    )

    validate_request_id(result["request_id"])

    assert result["model_version"] == MODEL_VERSION
    assert result["listing_id"] == LISTING_ID
    assert result["snapshot_date"] == SNAPSHOT_DATE

    rental_nights = result["rental_nights"]

    # Verify the assessment coverage.
    assert result["nights_requested"] == 60
    assert 1 <= result["nights_assessed"] <= 60
    assert result["nights_assessed"] == len(rental_nights)

    assert (
        result["nights_not_assessed"]
        == result["nights_requested"] - result["nights_assessed"]
    ), "Incorrect number of unassessed rental nights."

    expected_night_fields = {
        "risk_rank",
        "night",
        "current_rate_eur",
        "booking_probability",
        "risk",
        "recommended_rate_eur",
        "booking_probability_at_recommended_rate"
    }

    snapshot_date = datetime.strptime(
        SNAPSHOT_DATE,
        "%Y-%m-%d"
    ).date()

    # Verify every assessed rental night's response fields and values.
    for rank, rental_night in enumerate(rental_nights, start=1):
        assert set(rental_night) == expected_night_fields, (
            "Incorrect assessed rental night response fields."
        )

        assert rental_night["risk_rank"] == rank, (
            "Incorrect rental night risk rank."
        )

        night = datetime.strptime(
            rental_night["night"],
            "%Y-%m-%d"
        ).date()

        days_until_night = (night - snapshot_date).days

        assert 1 <= days_until_night <= 60

        current_price = rental_night["current_rate_eur"]
        probability = rental_night["booking_probability"]
        risk = rental_night["risk"]

        recommended_price = rental_night["recommended_rate_eur"]

        recommended_probability = rental_night[
            "booking_probability_at_recommended_rate"
        ]

        assert math.isfinite(current_price)
        assert current_price > 0

        assert math.isfinite(probability)
        assert 0 <= probability <= 1

        assert math.isfinite(risk)
        assert 0 <= risk <= 1

        assert math.isclose(
            risk,
            1 - probability,
            rel_tol=TOLERANCE,
            abs_tol=TOLERANCE
        ), "Incorrect rental night risk."

        assert math.isfinite(recommended_price)
        assert recommended_price > 0

        assert math.isfinite(recommended_probability)
        assert 0 <= recommended_probability <= 1

    # Verify that rental nights are ranked from highest to lowest risk.
    risks = [
        rental_night["risk"]
        for rental_night in rental_nights
    ]

    assert risks == sorted(risks, reverse=True), (
        "Rental nights are not ranked from highest to lowest risk."
    )


def test_default_snapshot_date(client):
    # When snapshot_date is omitted from a valid booking probability prediction request, the API returns HTTP 200 and uses the current UTC date as the reference date.
    current_date_before_request = datetime.now(timezone.utc).date()

    night = current_date_before_request + timedelta(days=10)

    response = client.post(
        "/v1/predict-booking-probability",
        json={
            "listing_id": LISTING_ID,
            "night": night.isoformat(),
            "rate_eur": RATE_EUR
        }
    )

    current_date_after_request = datetime.now(timezone.utc).date()

    assert response.status_code == 200, response.text

    result = response.json()

    assert result["snapshot_date"] in {
        current_date_before_request.isoformat(),
        current_date_after_request.isoformat()
    }, "The API did not use the current UTC date."

    assert result["night"] == night.isoformat()

    assert result["listing_id"] == LISTING_ID
    assert result["rate_eur"] == RATE_EUR
    assert result["model_version"] == MODEL_VERSION

    validate_request_id(result["request_id"])

    probability = result["booking_probability"]

    assert math.isfinite(probability)
    assert 0 <= probability <= 1


def main():
    # Define the six approved tests using their expected-result descriptions.
    tests = [
        (
            "GET /health returns HTTP 200 with status healthy.",
            test_health
        ),
        (
            "GET /ready returns HTTP 200 with status ready and model version v1.",
            test_readiness
        ),
        (
            "POST /v1/predict-booking-probability returns HTTP 200 with all approved response fields and a finite booking probability between 0 and 1.",
            test_booking_probability_prediction
        ),
        (
            "POST /v1/recommend-price returns HTTP 200 with all approved response fields, a finite positive recommended price, a valid booking probability and the corresponding expected revenue.",
            test_price_recommendation
        ),
        (
            "POST /v1/assess-risk returns HTTP 200 with all approved response fields, assessment coverage, eligible rental nights ranked from highest to lowest risk and individual price recommendations.",
            test_risk_assessment
        ),
        (
            "When snapshot_date is omitted from a valid booking probability prediction request, the API returns HTTP 200 and uses the current UTC date as the reference date.",
            test_default_snapshot_date
        )
    ]

    passed = 0
    failed = 0

    print("\nSuccessful API Request Verification")
    print("-" * 50)

    # 3. Initialize the API using a temporary log file.
    with TemporaryDirectory() as temporary_directory:
        log_path = Path(temporary_directory) / "requests.jsonl"

        app = create_app(log_path=log_path)

        with TestClient(app) as client:

            # 4. Execute each test and report its result.
            for test_name, test_function in tests:
                try:
                    test_function(client)
                    print(f"[PASS] {test_name}")
                    passed += 1

                except Exception as exception:
                    print(f"[FAIL] {test_name}")
                    print(f"       Reason: {exception}")
                    failed += 1

    # 5. Report the final testing summary.
    print("\nTesting Summary")
    print("-" * 50)
    print(f"Total tests: {len(tests)}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()