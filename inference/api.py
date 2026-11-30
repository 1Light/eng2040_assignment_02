import re
from contextlib import asynccontextmanager
from datetime import date, datetime, timezone

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from inference.predict_booking_probability import BookingPredictor

from inference.recommend_price import (
    PriceRecommender,
    InsufficientPricingDataError
)

from inference.assess_risk import (
    RiskAssessor,
    SnapshotDataUnavailableError,
    NoEligibleRentalNightsError,
    INSUFFICIENT_PRICING_DATA_MESSAGE
)

from inference.request_logging import (
    LOG_PATH,
    RequestLogger,
    create_request_context,
    capture_exception_details
)

from inference.schemas import (
    PredictBookingProbabilityRequest,
    PredictBookingProbabilityResponse,
    RecommendPriceRequest,
    RecommendPriceResponse,
    AssessRiskRequest,
    AssessRiskResponse,
    ErrorResponse,
    HealthResponse,
    ReadinessResponse
)


# 1. Define the ten approved error codes, HTTP status codes and messages.
ERRORS = {
    "LISTING_NOT_FOUND": {
        "status_code": 404,
        "message": (
            "The requested listing could not be found. "
            "Please provide a valid listing ID."
        )
    },
    "INVALID_NIGHT": {
        "status_code": 422,
        "message": (
            "Please provide a valid rental night in YYYY-MM-DD format."
        )
    },
    "INVALID_PRICE": {
        "status_code": 422,
        "message": (
            "Please provide a finite numerical price greater than zero, "
            "in EUR, without currency symbols, currency codes or other "
            "text. For example, 100.50."
        )
    },
    "INVALID_SNAPSHOT_DATE": {
        "status_code": 422,
        "message": (
            "Please provide a valid snapshot date in YYYY-MM-DD format."
        )
    },
    "INVALID_DATE_RANGE": {
        "status_code": 422,
        "message": (
            "The rental night must be between 1 and 60 days after "
            "the snapshot date."
        )
    },
    "MISSING_REQUIRED_FIELD": {
        "status_code": 422,
        "message": "A required input field is missing."
    },
    "INSUFFICIENT_PRICING_DATA": {
        "status_code": 422,
        "message": INSUFFICIENT_PRICING_DATA_MESSAGE
    },
    "SNAPSHOT_DATA_UNAVAILABLE": {
        "status_code": 404,
        "message": (
            "We're unable to assess upcoming rental nights because "
            "availability or pricing information is unavailable for the "
            "requested date. Please select a date with available "
            "snapshot data."
        )
    },
    "NO_ELIGIBLE_RENTAL_NIGHTS": {
        "status_code": 422,
        "message": (
            "We're unable to assess the upcoming 60 rental nights because "
            "the nights are either missing from the snapshot, unavailable, "
            "or lack valid advertised nightly prices. Please select another "
            "snapshot date or try again when updated availability and "
            "pricing information becomes available."
        )
    },
    "INTERNAL_SERVER_ERROR": {
        "status_code": 500,
        "message": (
            "An unexpected error occurred while processing your request. "
            "Please try again later."
        )
    }
}


class APIError(Exception):

    def __init__(self, error_code):
        self.error_code = error_code
        self.status_code = ERRORS[error_code]["status_code"]
        self.message = ERRORS[error_code]["message"]

        super().__init__(self.message)


# 2. Initialize all required inference components during service startup.
def create_app(log_path=LOG_PATH):

    @asynccontextmanager
    async def lifespan(app):
        app.state.predictor = BookingPredictor()

        app.state.recommender = PriceRecommender(
            app.state.predictor
        )

        app.state.assessor = RiskAssessor(
            app.state.predictor,
            app.state.recommender
        )

        app.state.logger = RequestLogger(log_path=log_path)

        yield

    app = FastAPI(
        title="Rental Booking and Pricing API",
        description=(
            "Predict booking probabilities, recommend nightly prices "
            "and assess upcoming rental nights."
        ),
        version="1.0.0",
        lifespan=lifespan
    )

    app.state.predictor = None
    app.state.recommender = None
    app.state.assessor = None
    app.state.logger = None

    # 4. Implement the health and readiness endpoints.
    @app.get("/health", response_model=HealthResponse)
    def health():
        return HealthResponse(status="healthy")

    @app.get(
        "/ready",
        response_model=ReadinessResponse,
        response_model_exclude_none=True,
        responses={503: {"model": ReadinessResponse}}
    )
    def readiness():
        if not service_is_ready(app):
            response = ReadinessResponse(
                status="not_ready",
                message="The service is not ready to process requests."
            )

            return JSONResponse(
                status_code=503,
                content=response.model_dump(
                    mode="json",
                    exclude_none=True
                )
            )

        return ReadinessResponse(
            status="ready",
            model_version=app.state.predictor.model_version
        )

    # 5. Implement the booking probability prediction endpoint.
    @app.post(
        "/v1/predict-booking-probability",
        response_model=PredictBookingProbabilityResponse,
        responses=ERROR_RESPONSES,
        openapi_extra=request_body_schema(
            PredictBookingProbabilityRequest
        )
    )
    async def predict_booking_probability(request: Request):
        return await handle_request(
            request=request,
            request_schema=PredictBookingProbabilityRequest,
            operation=process_prediction
        )

    # 6. Implement the individual price recommendation endpoint.
    @app.post(
        "/v1/recommend-price",
        response_model=RecommendPriceResponse,
        responses=ERROR_RESPONSES,
        openapi_extra=request_body_schema(
            RecommendPriceRequest
        )
    )
    async def recommend_price(request: Request):
        return await handle_request(
            request=request,
            request_schema=RecommendPriceRequest,
            operation=process_recommendation
        )

    # 7. Implement the upcoming 60-night risk assessment endpoint.
    @app.post(
        "/v1/assess-risk",
        response_model=AssessRiskResponse,
        response_model_exclude_none=True,
        responses=ERROR_RESPONSES,
        openapi_extra=request_body_schema(
            AssessRiskRequest
        )
    )
    async def assess_risk(request: Request):
        return await handle_request(
            request=request,
            request_schema=AssessRiskRequest,
            operation=process_risk_assessment
        )

    return app


# Check whether all required service components are available.
def service_is_ready(app):
    return all(
        component is not None
        for component in [
            app.state.predictor,
            app.state.recommender,
            app.state.assessor,
            app.state.logger
        ]
    )


# Define the documented error responses for business endpoints.
ERROR_RESPONSES = {
    404: {"model": ErrorResponse},
    422: {"model": ErrorResponse},
    500: {"model": ErrorResponse}
}


# Include request schemas in the automatically generated API documentation.
def request_body_schema(schema):
    return {
        "requestBody": {
            "required": True,
            "content": {
                "application/json": {
                    "schema": schema.model_json_schema()
                }
            }
        }
    }


# 3. Validate dates, required fields and request-specific inputs.
def validate_date(value, error_code):
    if not isinstance(value, str):
        raise APIError(error_code)

    if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
        raise APIError(error_code)

    try:
        return date.fromisoformat(value)

    except ValueError:
        raise APIError(error_code)


def validate_request(request_data, request_schema):
    if not isinstance(request_data, dict):
        raise APIError("MISSING_REQUIRED_FIELD")

    # Validate required fields and input types using the request schema.
    try:
        validated_request = request_schema.model_validate(request_data)

    except ValidationError as exception:
        error = exception.errors()[0]

        if error["type"] == "missing":
            raise APIError("MISSING_REQUIRED_FIELD")

        field = error["loc"][0]

        field_error_codes = {
            "listing_id": "LISTING_NOT_FOUND",
            "night": "INVALID_NIGHT",
            "rate_eur": "INVALID_PRICE",
            "snapshot_date": "INVALID_SNAPSHOT_DATE"
        }

        raise APIError(
            field_error_codes.get(field, "MISSING_REQUIRED_FIELD")
        )

    # Use the current UTC date only when snapshot_date is omitted.
    if "snapshot_date" not in request_data:
        snapshot_date = datetime.now(timezone.utc).date()

    else:
        snapshot_date = validate_date(
            validated_request.snapshot_date,
            "INVALID_SNAPSHOT_DATE"
        )

    # Validate rental nights for prediction and recommendation requests.
    if hasattr(validated_request, "night"):
        night = validate_date(
            validated_request.night,
            "INVALID_NIGHT"
        )

        days_until_night = (night - snapshot_date).days

        if not 1 <= days_until_night <= 60:
            raise APIError("INVALID_DATE_RANGE")

    return validated_request, snapshot_date


# Verify that the requested listing exists.
def validate_listing(predictor, listing_id, reference_names):
    reference_names.append("listings")

    if listing_id not in predictor.listings.index:
        raise APIError("LISTING_NOT_FOUND")


# Process an individual booking probability prediction.
def process_prediction(
    app,
    request_data,
    snapshot_date,
    request_id,
    reference_names,
    logging_details
):
    predictor = app.state.predictor

    # Construct the original inference features.
    features = predictor.construct_features(
        listing_id=request_data.listing_id,
        nights=[request_data.night],
        rates_eur=[request_data.rate_eur],
        snapshot_date=snapshot_date
    )

    logging_details["inference_inputs"] = (
        features.iloc[0].to_dict()
    )

    # Predict the booking probability using the deployed model.
    reference_names.extend(["preprocessing", "model"])

    probability = float(predictor.predict(features)[0])

    # Construct the approved prediction response.
    response = PredictBookingProbabilityResponse(
        request_id=request_id,
        model_version=predictor.model_version,
        listing_id=request_data.listing_id,
        night=request_data.night,
        snapshot_date=snapshot_date,
        rate_eur=request_data.rate_eur,
        booking_probability=probability
    )

    return response


# Process an individual price recommendation.
def process_recommendation(
    app,
    request_data,
    snapshot_date,
    request_id,
    reference_names,
    logging_details
):
    predictor = app.state.predictor
    recommender = app.state.recommender

    # Generate and evaluate the historical candidate prices.
    reference_names.append("snapshots")

    result = recommender.recommend_price(
        listing_id=request_data.listing_id,
        night=request_data.night,
        snapshot_date=snapshot_date
    )

    reference_names.extend(["preprocessing", "model"])

    # Preserve the inference features and pricing details for logging.
    logging_details["inference_inputs"] = result["inference_inputs"]
    logging_details["pricing_details"] = result["pricing_details"]

    # Construct the approved price recommendation response.
    response = RecommendPriceResponse(
        request_id=request_id,
        model_version=predictor.model_version,
        listing_id=request_data.listing_id,
        night=request_data.night,
        snapshot_date=snapshot_date,
        recommended_rate_eur=result["recommended_rate_eur"],
        booking_probability=result["booking_probability"],
        expected_revenue_eur=result["expected_revenue_eur"]
    )

    return response


# Process an upcoming 60-night risk assessment.
def process_risk_assessment(
    app,
    request_data,
    snapshot_date,
    request_id,
    reference_names,
    logging_details
):
    predictor = app.state.predictor
    assessor = app.state.assessor

    # Assess eligible rental nights and generate price recommendations.
    reference_names.append("raw_snapshots")

    try:
        result = assessor.assess_risk(
            listing_id=request_data.listing_id,
            snapshot_date=snapshot_date
        )

    except NoEligibleRentalNightsError:
        reference_names.append("snapshots")
        raise

    reference_names.extend([
        "snapshots",
        "preprocessing",
        "model"
    ])

    # Preserve shared listing features and night-specific assessment details.
    logging_details["listing_features"] = result["listing_features"]

    logging_details["rental_night_details"] = (
        result["rental_night_details"]
    )

    if "pricing_details" in result:
        logging_details["pricing_details"] = result["pricing_details"]

    # Construct the approved risk assessment response.
    response = AssessRiskResponse(
        request_id=request_id,
        model_version=predictor.model_version,
        listing_id=request_data.listing_id,
        snapshot_date=snapshot_date,
        nights_requested=result["nights_requested"],
        nights_assessed=result["nights_assessed"],
        nights_not_assessed=result["nights_not_assessed"],
        rental_nights=result["rental_nights"],
        pricing_error=result.get("pricing_error")
    )

    return response


# Capture request metadata and read the original submitted request body.
async def handle_request(request, request_schema, operation):
    request_context = create_request_context()

    try:
        request_data = await request.json()

    except (ValueError, UnicodeDecodeError):
        request_data = (
            await request.body()
        ).decode("utf-8", errors="replace")

    # Run synchronous inference and logging outside the asynchronous event loop.
    return await run_in_threadpool(
        process_request,
        request.app,
        request.url.path,
        request_context,
        request_data,
        request_schema,
        operation
    )


# 8. Handle successful, partially successful and unsuccessful requests.
def process_request(
    app,
    endpoint,
    request_context,
    original_request,
    request_schema,
    operation
):
    predictor = app.state.predictor

    model_version = (
        predictor.model_version
        if predictor is not None
        else None
    )

    request_id = request_context["request_id"]

    reference_names = []
    logging_details = {}

    exception_details = None

    try:
        if not service_is_ready(app):
            raise APIError("INTERNAL_SERVER_ERROR")

        # Validate the request before accessing inference resources.
        request_data, snapshot_date = validate_request(
            original_request,
            request_schema
        )

        validate_listing(
            predictor,
            request_data.listing_id,
            reference_names
        )

        # Execute the requested business operation.
        response = operation(
            app=app,
            request_data=request_data,
            snapshot_date=snapshot_date,
            request_id=request_id,
            reference_names=reference_names,
            logging_details=logging_details
        )

        response_data = response.model_dump(
            mode="json",
            exclude_none=True
        )

        http_status_code = 200

        if "pricing_error" in response_data:
            status = "partial_success"

        else:
            status = "success"

    # Handle expected request and inference errors.
    except (
        APIError,
        InsufficientPricingDataError,
        SnapshotDataUnavailableError,
        NoEligibleRentalNightsError
    ) as exception:

        if isinstance(exception, APIError):
            error_code = exception.error_code

        elif isinstance(exception, InsufficientPricingDataError):
            error_code = "INSUFFICIENT_PRICING_DATA"

        elif isinstance(exception, SnapshotDataUnavailableError):
            error_code = "SNAPSHOT_DATA_UNAVAILABLE"

        else:
            error_code = "NO_ELIGIBLE_RENTAL_NIGHTS"

        http_status_code = ERRORS[error_code]["status_code"]
        status = "failed"

        response_data = ErrorResponse(
            request_id=request_id,
            error_code=error_code,
            message=ERRORS[error_code]["message"]
        ).model_dump(mode="json")

    # Handle unexpected exceptions without exposing internal details.
    except Exception as exception:
        error_code = "INTERNAL_SERVER_ERROR"
        http_status_code = ERRORS[error_code]["status_code"]
        status = "failed"

        exception_details = capture_exception_details(exception)

        response_data = ErrorResponse(
            request_id=request_id,
            error_code=error_code,
            message=ERRORS[error_code]["message"]
        ).model_dump(mode="json")

    # 9. Record every business POST request exactly once.
    if app.state.logger is not None:
        app.state.logger.log_request(
            request_context=request_context,
            endpoint=endpoint,
            status=status,
            http_status_code=http_status_code,
            model_version=model_version,
            request=original_request,
            response=response_data,
            reference_names=reference_names,
            exception_details=exception_details,
            **logging_details
        )

    return JSONResponse(
        status_code=http_status_code,
        content=response_data
    )


# Create the application served by Uvicorn.
app = create_app()