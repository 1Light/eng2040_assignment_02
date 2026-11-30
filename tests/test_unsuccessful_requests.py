import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import UUID

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from inference.api import create_app


# 1. Define valid base request inputs and endpoint paths.
LISTING_ID = "L0006"
SNAPSHOT_DATE = "2026-11-01"
NIGHT = "2026-11-20"
RATE_EUR = 130.0

PREDICTION_ENDPOINT = "/v1/predict-booking-probability"
RECOMMENDATION_ENDPOINT = "/v1/recommend-price"
ASSESSMENT_ENDPOINT = "/v1/assess-risk"

VALID_PREDICTION_REQUEST = {
    "listing_id": LISTING_ID,
    "night": NIGHT,
    "snapshot_date": SNAPSHOT_DATE,
    "rate_eur": RATE_EUR
}

VALID_RECOMMENDATION_REQUEST = {
    "listing_id": LISTING_ID,
    "night": NIGHT,
    "snapshot_date": SNAPSHOT_DATE
}

VALID_ASSESSMENT_REQUEST = {
    "listing_id": LISTING_ID,
    "snapshot_date": SNAPSHOT_DATE
}


# Define the independently expected error messages.
EXPECTED_ERROR_MESSAGES = {
    "LISTING_NOT_FOUND": (
        "The requested listing could not be found. "
        "Please provide a valid listing ID."
    ),
    "INVALID_NIGHT": (
        "Please provide a valid rental night in YYYY-MM-DD format."
    ),
    "INVALID_PRICE": (
        "Please provide a finite numerical price greater than zero, "
        "in EUR, without currency symbols, currency codes or other "
        "text. For example, 100.50."
    ),
    "INVALID_SNAPSHOT_DATE": (
        "Please provide a valid snapshot date in YYYY-MM-DD format."
    ),
    "INVALID_DATE_RANGE": (
        "The rental night must be between 1 and 60 days after "
        "the snapshot date."
    ),
    "MISSING_REQUIRED_FIELD": (
        "A required input field is missing."
    ),
    "INSUFFICIENT_PRICING_DATA": (
        "We're unable to recommend a price for this listing because there "
        "isn't enough historical pricing data for this property or similar "
        "properties in the same country. You can still provide your own "
        "nightly price to estimate its booking probability."
    ),
    "SNAPSHOT_DATA_UNAVAILABLE": (
        "We're unable to assess upcoming rental nights because "
        "availability or pricing information is unavailable for the "
        "requested date. Please select a date with available snapshot data."
    ),
    "NO_ELIGIBLE_RENTAL_NIGHTS": (
        "We're unable to assess the upcoming 60 rental nights because "
        "the nights are either missing from the snapshot, unavailable, "
        "or lack valid advertised nightly prices. Please select another "
        "snapshot date or try again when updated availability and "
        "pricing information becomes available."
    ),
    "INTERNAL_SERVER_ERROR": (
        "An unexpected error occurred while processing your request. "
        "Please try again later."
    )
}


# 2. Verify the HTTP status and complete unsuccessful response structure.
def validate_error_response(response, expected_status, expected_error_code):
    assert response.status_code == expected_status, (
        f"Expected HTTP {expected_status}, "
        f"received HTTP {response.status_code}: {response.text}"
    )

    result = response.json()

    assert set(result) == {
        "request_id",
        "error_code",
        "message"
    }, "Incorrect error response fields."

    assert UUID(result["request_id"]).version == 4, (
        "Invalid UUID4 request ID."
    )

    assert result["error_code"] == expected_error_code, (
        f"Expected error code {expected_error_code}, "
        f"received {result['error_code']}."
    )

    assert (
        result["message"]
        == EXPECTED_ERROR_MESSAGES[expected_error_code]
    ), "Incorrect error message."


# 3. Implement the six approved request validation tests.
def test_listing_not_found(client):
    # Requests containing a nonexistent listing ID return HTTP 404 with LISTING_NOT_FOUND and the approved error response.
    invalid_listing_id = "NONEXISTENT_LISTING"

    requests = [
        (PREDICTION_ENDPOINT, VALID_PREDICTION_REQUEST),
        (RECOMMENDATION_ENDPOINT, VALID_RECOMMENDATION_REQUEST),
        (ASSESSMENT_ENDPOINT, VALID_ASSESSMENT_REQUEST)
    ]

    for endpoint, valid_request in requests:
        request = {
            **valid_request,
            "listing_id": invalid_listing_id
        }

        response = client.post(endpoint, json=request)

        validate_error_response(
            response,
            404,
            "LISTING_NOT_FOUND"
        )


def test_invalid_night(client):
    # Prediction and price recommendation requests containing invalid rental nights return HTTP 422 with INVALID_NIGHT and the approved error response.
    invalid_nights = [
        "2026-02-30",
        "20-11-2026",
        "2026/11/20",
        "2026-11-20T12:00:00",
        "invalid-date",
        "",
        None,
        20261120
    ]

    requests = [
        (PREDICTION_ENDPOINT, VALID_PREDICTION_REQUEST),
        (RECOMMENDATION_ENDPOINT, VALID_RECOMMENDATION_REQUEST)
    ]

    for endpoint, valid_request in requests:
        for invalid_night in invalid_nights:
            request = {
                **valid_request,
                "night": invalid_night
            }

            response = client.post(endpoint, json=request)

            validate_error_response(
                response,
                422,
                "INVALID_NIGHT"
            )


def test_invalid_price(client):
    # Booking probability prediction requests containing nonpositive, nonfinite or nonnumerical prices return HTTP 422 with INVALID_PRICE and the approved error response.
    invalid_prices = [
        0,
        -10,
        "130",
        "130 EUR",
        "€130",
        "invalid-price",
        "",
        True,
        False,
        None,
        float("nan"),
        float("inf"),
        float("-inf")
    ]

    for invalid_price in invalid_prices:
        request = {
            **VALID_PREDICTION_REQUEST,
            "rate_eur": invalid_price
        }

        # Submit the raw JSON body so nonfinite prices reach the API.
        response = client.post(
            PREDICTION_ENDPOINT,
            content=json.dumps(request),
            headers={"Content-Type": "application/json"}
        )

        validate_error_response(
            response,
            422,
            "INVALID_PRICE"
        )


def test_invalid_snapshot_date(client):
    # Requests containing invalid or explicitly null snapshot dates return HTTP 422 with INVALID_SNAPSHOT_DATE and the approved error response.
    invalid_snapshot_dates = [
        "2026-02-30",
        "01-11-2026",
        "2026/11/01",
        "2026-11-01T12:00:00",
        "invalid-date",
        "",
        None,
        20261101
    ]

    requests = [
        (PREDICTION_ENDPOINT, VALID_PREDICTION_REQUEST),
        (RECOMMENDATION_ENDPOINT, VALID_RECOMMENDATION_REQUEST),
        (ASSESSMENT_ENDPOINT, VALID_ASSESSMENT_REQUEST)
    ]

    for endpoint, valid_request in requests:
        for invalid_snapshot_date in invalid_snapshot_dates:
            request = {
                **valid_request,
                "snapshot_date": invalid_snapshot_date
            }

            response = client.post(endpoint, json=request)

            validate_error_response(
                response,
                422,
                "INVALID_SNAPSHOT_DATE"
            )


def test_invalid_date_range(client):
    # Prediction and price recommendation requests containing rental nights outside the upcoming 1-to-60-day window return HTTP 422 with INVALID_DATE_RANGE and the approved error response.
    snapshot_date = pd.Timestamp(SNAPSHOT_DATE)

    invalid_nights = [
        (snapshot_date - pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
        snapshot_date.strftime("%Y-%m-%d"),
        (snapshot_date + pd.Timedelta(days=61)).strftime("%Y-%m-%d")
    ]

    requests = [
        (PREDICTION_ENDPOINT, VALID_PREDICTION_REQUEST),
        (RECOMMENDATION_ENDPOINT, VALID_RECOMMENDATION_REQUEST)
    ]

    for endpoint, valid_request in requests:
        for invalid_night in invalid_nights:
            request = {
                **valid_request,
                "night": invalid_night
            }

            response = client.post(endpoint, json=request)

            validate_error_response(
                response,
                422,
                "INVALID_DATE_RANGE"
            )


def test_missing_required_field(client):
    # Requests omitting any required input field return HTTP 422 with MISSING_REQUIRED_FIELD and the approved error response.
    requests = [
        (
            PREDICTION_ENDPOINT,
            VALID_PREDICTION_REQUEST,
            ["listing_id", "night", "rate_eur"]
        ),
        (
            RECOMMENDATION_ENDPOINT,
            VALID_RECOMMENDATION_REQUEST,
            ["listing_id", "night"]
        ),
        (
            ASSESSMENT_ENDPOINT,
            VALID_ASSESSMENT_REQUEST,
            ["listing_id"]
        )
    ]

    for endpoint, valid_request, required_fields in requests:
        for missing_field in required_fields:
            request = valid_request.copy()
            del request[missing_field]

            response = client.post(endpoint, json=request)

            validate_error_response(
                response,
                422,
                "MISSING_REQUIRED_FIELD"
            )


# 4. Implement the three approved data availability tests.
def test_insufficient_pricing_data(client):
    # Price recommendation requests without sufficient historical pricing records for the requested listing or either approved fallback source return HTTP 422 with INSUFFICIENT_PRICING_DATA and the approved error response.
    earliest_snapshot_date = (
        client.app.state.recommender.snapshots["snapshot_date"].min()
    )

    # Use a reference date before any cleaned historical snapshot exists.
    snapshot_date = earliest_snapshot_date - pd.Timedelta(days=1)
    night = snapshot_date + pd.Timedelta(days=10)

    request = {
        "listing_id": LISTING_ID,
        "snapshot_date": snapshot_date.strftime("%Y-%m-%d"),
        "night": night.strftime("%Y-%m-%d")
    }

    response = client.post(
        RECOMMENDATION_ENDPOINT,
        json=request
    )

    validate_error_response(
        response,
        422,
        "INSUFFICIENT_PRICING_DATA"
    )


def test_snapshot_data_unavailable(client):
    # Risk assessment requests for listing and reference date combinations absent from the raw snapshot dataset return HTTP 404 with SNAPSHOT_DATA_UNAVAILABLE and the approved error response.
    raw_snapshot_dates = (
        client.app.state.assessor.snapshot_dates
    )

    earliest_snapshot_date = min(
        snapshot_date
        for listing_id, snapshot_date in raw_snapshot_dates
    )

    # Use a reference date before any raw snapshot exists.
    snapshot_date = earliest_snapshot_date - pd.Timedelta(days=1)

    request = {
        "listing_id": LISTING_ID,
        "snapshot_date": snapshot_date.strftime("%Y-%m-%d")
    }

    response = client.post(
        ASSESSMENT_ENDPOINT,
        json=request
    )

    validate_error_response(
        response,
        404,
        "SNAPSHOT_DATA_UNAVAILABLE"
    )


def test_no_eligible_rental_nights(client):
    # Risk assessment requests for existing raw snapshots containing no eligible rental nights within the upcoming 60-night window return HTTP 422 with NO_ELIGIBLE_RENTAL_NIGHTS and the approved error response.
    snapshots = client.app.state.recommender.snapshots
    raw_snapshot_dates = client.app.state.assessor.snapshot_dates
    valid_listing_ids = set(client.app.state.predictor.listings.index)

    # Identify listing and snapshot date combinations with eligible rental nights.
    days_until_night = (
        snapshots["night"] - snapshots["snapshot_date"]
    ).dt.days

    eligible_records = snapshots[
        days_until_night.between(1, 60)
        & (snapshots["available"] == True)
        & snapshots["rate_eur"].notna()
        & np.isfinite(snapshots["rate_eur"])
        & (snapshots["rate_eur"] > 0)
    ]

    eligible_snapshot_dates = set(
        eligible_records[
            ["listing_id", "snapshot_date"]
        ].drop_duplicates().itertuples(
            index=False,
            name=None
        )
    )

    # Identify existing raw snapshots without any eligible rental nights.
    snapshots_without_eligible_nights = [
        (listing_id, snapshot_date)
        for listing_id, snapshot_date in raw_snapshot_dates
        if listing_id in valid_listing_ids
        and (listing_id, snapshot_date) not in eligible_snapshot_dates
    ]

    assert snapshots_without_eligible_nights, (
        "No existing raw snapshot without eligible rental nights was found."
    )

    # Select one actual listing and snapshot date deterministically.
    listing_id, snapshot_date = sorted(
        snapshots_without_eligible_nights
    )[0]

    request = {
        "listing_id": listing_id,
        "snapshot_date": snapshot_date.strftime("%Y-%m-%d")
    }

    response = client.post(
        ASSESSMENT_ENDPOINT,
        json=request
    )

    validate_error_response(
        response,
        422,
        "NO_ELIGIBLE_RENTAL_NIGHTS"
    )


# 5. Implement controlled internal failure and readiness tests.
def test_internal_server_error(client):
    # An unexpected exception during booking probability prediction returns HTTP 500 with INTERNAL_SERVER_ERROR and the approved error response without exposing internal exception details.
    with patch.object(
        client.app.state.predictor,
        "predict",
        side_effect=RuntimeError("Controlled prediction failure.")
    ):
        response = client.post(
            PREDICTION_ENDPOINT,
            json=VALID_PREDICTION_REQUEST
        )

        validate_error_response(
            response,
            500,
            "INTERNAL_SERVER_ERROR"
        )


def test_service_not_ready(client):
    # GET /ready returns HTTP 503 with status not_ready and the approved readiness message when a required inference component is unavailable.
    with patch.object(
        client.app.state,
        "predictor",
        None
    ):
        response = client.get("/ready")

        assert response.status_code == 503, response.text

        assert response.json() == {
            "status": "not_ready",
            "message": "The service is not ready to process requests."
        }, "Incorrect unavailable service readiness response."


def main():
    # Define the eleven approved tests using their expected-result descriptions.
    tests = [
        (
            "Requests containing a nonexistent listing ID return HTTP 404 with LISTING_NOT_FOUND and the approved error response.",
            test_listing_not_found
        ),
        (
            "Prediction and price recommendation requests containing invalid rental nights return HTTP 422 with INVALID_NIGHT and the approved error response.",
            test_invalid_night
        ),
        (
            "Booking probability prediction requests containing nonpositive, nonfinite or nonnumerical prices return HTTP 422 with INVALID_PRICE and the approved error response.",
            test_invalid_price
        ),
        (
            "Requests containing invalid or explicitly null snapshot dates return HTTP 422 with INVALID_SNAPSHOT_DATE and the approved error response.",
            test_invalid_snapshot_date
        ),
        (
            "Prediction and price recommendation requests containing rental nights outside the upcoming 1-to-60-day window return HTTP 422 with INVALID_DATE_RANGE and the approved error response.",
            test_invalid_date_range
        ),
        (
            "Requests omitting any required input field return HTTP 422 with MISSING_REQUIRED_FIELD and the approved error response.",
            test_missing_required_field
        ),
        (
            "Price recommendation requests without sufficient historical pricing records for the requested listing or either approved fallback source return HTTP 422 with INSUFFICIENT_PRICING_DATA and the approved error response.",
            test_insufficient_pricing_data
        ),
        (
            "Risk assessment requests for listing and reference date combinations absent from the raw snapshot dataset return HTTP 404 with SNAPSHOT_DATA_UNAVAILABLE and the approved error response.",
            test_snapshot_data_unavailable
        ),
        (
            "Risk assessment requests for existing raw snapshots containing no eligible rental nights within the upcoming 60-night window return HTTP 422 with NO_ELIGIBLE_RENTAL_NIGHTS and the approved error response.",
            test_no_eligible_rental_nights
        ),
        (
            "An unexpected exception during booking probability prediction returns HTTP 500 with INTERNAL_SERVER_ERROR and the approved error response without exposing internal exception details.",
            test_internal_server_error
        ),
        (
            "GET /ready returns HTTP 503 with status not_ready and the approved readiness message when a required inference component is unavailable.",
            test_service_not_ready
        )
    ]

    passed = 0
    failed = 0

    print("\nUnsuccessful API Request Verification")
    print("-" * 50)

    # 6. Initialize the API using a temporary log file.
    with TemporaryDirectory() as temporary_directory:
        log_path = Path(temporary_directory) / "requests.jsonl"

        app = create_app(log_path=log_path)

        with TestClient(app) as client:

            # 7. Execute each test and report its result.
            for test_name, test_function in tests:
                try:
                    test_function(client)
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