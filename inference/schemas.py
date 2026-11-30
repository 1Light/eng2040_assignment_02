from datetime import date

from pydantic import BaseModel, Field


# 1. Define the booking probability prediction request.
class PredictBookingProbabilityRequest(BaseModel):
    listing_id: str
    night: str
    rate_eur: float = Field(strict=True, gt=0, allow_inf_nan=False)
    snapshot_date: str | None = None


# 2. Define the successful booking probability prediction response.
class PredictBookingProbabilityResponse(BaseModel):
    request_id: str
    model_version: str
    listing_id: str
    night: date
    snapshot_date: date
    rate_eur: float
    booking_probability: float = Field(ge=0, le=1)


# 3. Define the individual price recommendation request.
class RecommendPriceRequest(BaseModel):
    listing_id: str
    night: str
    snapshot_date: str | None = None


# 4. Define the successful individual price recommendation response.
class RecommendPriceResponse(BaseModel):
    request_id: str
    model_version: str
    listing_id: str
    night: date
    snapshot_date: date
    recommended_rate_eur: float
    booking_probability: float = Field(ge=0, le=1)
    expected_revenue_eur: float


# 5. Define the upcoming 60-night risk assessment request.
class AssessRiskRequest(BaseModel):
    listing_id: str
    snapshot_date: str | None = None


# 6. Define an individual assessed rental night.
class AssessedRentalNight(BaseModel):
    risk_rank: int
    night: date
    current_rate_eur: float
    booking_probability: float = Field(ge=0, le=1)
    risk: float = Field(ge=0, le=1)
    recommended_rate_eur: float | None = None
    booking_probability_at_recommended_rate: float | None = Field(
        default=None,
        ge=0,
        le=1
    )


# 7. Define the pricing error for partially successful risk assessments.
class PricingError(BaseModel):
    error_code: str
    message: str


# 8. Define the complete or partially successful risk assessment response.
class AssessRiskResponse(BaseModel):
    request_id: str
    model_version: str
    listing_id: str
    snapshot_date: date
    nights_requested: int
    nights_assessed: int
    nights_not_assessed: int
    rental_nights: list[AssessedRentalNight]
    pricing_error: PricingError | None = None


# 9. Define the standard error response for unsuccessful POST requests.
class ErrorResponse(BaseModel):
    request_id: str
    error_code: str
    message: str


# 10. Define the service health response.
class HealthResponse(BaseModel):
    status: str


# 11. Define the service readiness response.
class ReadinessResponse(BaseModel):
    status: str
    model_version: str | None = None
    message: str | None = None