import pandas as pd

from sklearn.metrics import (
    log_loss,
    brier_score_loss,
    roc_auc_score,
    average_precision_score
)


# 1. Define the approved monitoring configuration and output fields.
TARGET_COLUMN = "booked_within_7_days"

PROBABILITY_COLUMN = "booking_probability"

ROLLING_EVALUATION_WINDOW_DAYS = 3

DETERIORATION_THRESHOLD_PERCENTAGE = 20

METRIC_NAMES = [
    "log_loss",
    "brier_score",
    "roc_auc",
    "average_precision"
]

DAILY_METRICS_COLUMNS = [
    "snapshot_date",
    "evaluated_snapshot_record_count",
    "log_loss",
    "brier_score",
    "roc_auc",
    "average_precision"
]

ROLLING_METRICS_COLUMNS = [
    "first_snapshot_date",
    "last_snapshot_date",
    "evaluated_snapshot_record_count",
    "log_loss",
    "brier_score",
    "roc_auc",
    "average_precision"
]

PERFORMANCE_MONITORING_COLUMNS = [
    "snapshot_date",
    "evaluation_date",
    "daily_log_loss_percentage_change_from_validation_reference",
    "daily_brier_score_percentage_change_from_validation_reference",
    "rolling_log_loss_percentage_change_from_validation_reference",
    "rolling_brier_score_percentage_change_from_validation_reference",
    "monitoring_status",
    "monitoring_message",
    "recommended_action"
]


# ============================================================
# Evaluation Metric Calculation
# ============================================================


# 2. Calculate the four approved evaluation metrics using
# actual booking outcomes and previously generated probabilities.
def calculate_metrics(targets, probabilities):

    # If no evaluated records exist, all four metrics are unavailable.
    if len(targets) == 0:
        return {
            metric: None
            for metric in METRIC_NAMES
        }

    # Log Loss and Brier Score can be calculated even when
    # only one booking outcome class is present.
    metrics = {
        "log_loss": float(
            log_loss(
                targets,
                probabilities,
                labels=[0, 1]
            )
        ),
        "brier_score": float(
            brier_score_loss(
                targets,
                probabilities
            )
        ),
        "roc_auc": None,
        "average_precision": None
    }

    # ROC-AUC and Average Precision are reported only when
    # both positive and negative booking outcomes exist.
    if pd.Series(targets).nunique() == 2:
        metrics["roc_auc"] = float(
            roc_auc_score(
                targets,
                probabilities
            )
        )

        metrics["average_precision"] = float(
            average_precision_score(
                targets,
                probabilities
            )
        )

    return metrics


# ============================================================
# Fixed Validation Reference Metrics
# ============================================================


# 3. Calculate the fixed performance reference using the deployed
# model and the existing preprocessed validation dataset.
def calculate_validation_reference_metrics(
    predictor,
    validation_path
):

    validation = pd.read_parquet(validation_path)

    model_features = predictor.preprocessing_config["model_features"]

    # Use the existing 67 preprocessed model input features.
    # No preprocessing parameters are fitted or reapplied.
    model_inputs = validation[model_features]

    # Generate validation probabilities using the fixed deployed model.
    probabilities = predictor.predict_preprocessed(model_inputs)

    # Calculate all four metrics across the complete validation dataset.
    metrics = calculate_metrics(
        validation[TARGET_COLUMN],
        probabilities
    )

    # Record the deployed model version, reference dataset,
    # validation date range, record count and evaluation metrics.
    return {
        "model_version": predictor.model_version,
        "reference_dataset": "validation",
        "first_snapshot_date": (
            validation["snapshot_date"].min().strftime("%Y-%m-%d")
        ),
        "last_snapshot_date": (
            validation["snapshot_date"].max().strftime("%Y-%m-%d")
        ),
        "snapshot_record_count": len(validation),
        **metrics
    }


# ============================================================
# Daily Performance Metrics
# ============================================================


# 4. Calculate the four evaluation metrics for an individual
# snapshot date after its complete booking outcome window.
def calculate_daily_metrics(
    snapshot_date,
    evaluated_predictions
):

    snapshot_date = pd.Timestamp(snapshot_date).strftime("%Y-%m-%d")

    # If evaluated predictions are unavailable, record zero evaluated
    # records and leave all four performance metrics unavailable.
    if evaluated_predictions is None or evaluated_predictions.empty:
        return {
            "snapshot_date": snapshot_date,
            "evaluated_snapshot_record_count": 0,
            **{
                metric: None
                for metric in METRIC_NAMES
            }
        }

    # Calculate metrics using the actual booking outcomes and
    # previously stored booking probabilities.
    metrics = calculate_metrics(
        evaluated_predictions[TARGET_COLUMN],
        evaluated_predictions[PROBABILITY_COLUMN]
    )

    return {
        "snapshot_date": snapshot_date,
        "evaluated_snapshot_record_count": len(evaluated_predictions),
        **metrics
    }


# ============================================================
# Three-Day Rolling Performance Metrics
# ============================================================


# 5. Calculate performance metrics across three consecutive
# non-empty evaluated snapshot dates.
def calculate_rolling_metrics(
    snapshot_date,
    evaluated_predictions_by_date
):

    last_snapshot_date = pd.Timestamp(snapshot_date).normalize()

    first_snapshot_date = (
        last_snapshot_date
        - pd.Timedelta(days=ROLLING_EVALUATION_WINDOW_DAYS - 1)
    )

    # Determine the three consecutive snapshot dates required
    # for the current rolling evaluation window.
    window_dates = pd.date_range(
        start=first_snapshot_date,
        end=last_snapshot_date,
        freq="D"
    )

    window_predictions = []

    # Require evaluated prediction records for every date in
    # the three-day rolling window.
    for date in window_dates:

        date_key = date.strftime("%Y-%m-%d")

        evaluated_predictions = evaluated_predictions_by_date.get(
            date_key
        )

        # Do not calculate rolling metrics if any required date
        # is missing or contains zero evaluated prediction records.
        if evaluated_predictions is None or evaluated_predictions.empty:
            return None

        window_predictions.append(evaluated_predictions)

    # Pool all evaluated prediction records across the three dates.
    # Rolling metrics are not calculated by averaging daily metrics.
    pooled_predictions = pd.concat(
        window_predictions,
        ignore_index=True
    )

    # Calculate all four metrics across the pooled records.
    metrics = calculate_metrics(
        pooled_predictions[TARGET_COLUMN],
        pooled_predictions[PROBABILITY_COLUMN]
    )

    return {
        "first_snapshot_date": first_snapshot_date.strftime("%Y-%m-%d"),
        "last_snapshot_date": last_snapshot_date.strftime("%Y-%m-%d"),
        "evaluated_snapshot_record_count": len(pooled_predictions),
        **metrics
    }


# ============================================================
# Relative Performance Changes from the Validation Reference
# ============================================================


# 6. Calculate the relative percentage change of a performance
# metric compared with its fixed validation reference.
def calculate_percentage_change(
    current_value,
    reference_value
):

    # A relative percentage change cannot be calculated when
    # either value is unavailable or the reference value is zero.
    if (
        pd.isna(current_value)
        or pd.isna(reference_value)
        or reference_value == 0
    ):
        return None

    return round(
        float(
            (current_value - reference_value)
            / reference_value
            * 100
        ),
        12
    )


# ============================================================
# Performance Deterioration Status
# ============================================================


# 7. Determine the monitoring status using Log Loss and Brier Score.
#
# Critical: At least one three-day rolling performance indicator
# increased by 20% or more relative to the validation reference.
#
# Warning: At least one daily performance indicator increased
# by 20% or more, and no rolling indicator triggered a critical alert.
#
# Normal: At least one performance indicator is available,
# and none reached the 20% deterioration threshold.
#
# Unavailable: No performance indicator can be calculated.
def determine_monitoring_status(
    daily_changes,
    rolling_changes
):

    # Identify daily indicators reaching the deterioration threshold.
    daily_deterioration = {
        metric: change
        for metric, change in daily_changes.items()
        if pd.notna(change)
        and change >= DETERIORATION_THRESHOLD_PERCENTAGE
    }

    # Identify rolling indicators reaching the deterioration threshold.
    rolling_deterioration = {
        metric: change
        for metric, change in rolling_changes.items()
        if pd.notna(change)
        and change >= DETERIORATION_THRESHOLD_PERCENTAGE
    }

    # Critical alerts take priority over warning alerts.
    if rolling_deterioration:
        return "critical", rolling_deterioration

    if daily_deterioration:
        return "warning", daily_deterioration

    # Determine whether at least one primary performance
    # indicator is available.
    available_changes = [
        change
        for change in [
            *daily_changes.values(),
            *rolling_changes.values()
        ]
        if pd.notna(change)
    ]

    if available_changes:
        return "normal", {}

    # Leave the monitoring status empty when no conclusion
    # about model performance deterioration can be made.
    return None, {}


# ============================================================
# Monitoring Messages and Recommended Actions
# ============================================================


# 8. Construct the approved monitoring message and recommended
# action according to the determined monitoring status.
def create_monitoring_message(
    monitoring_status,
    deteriorated_metrics
):

    if monitoring_status == "normal":

        monitoring_message = (
            "None of the available daily or three-day rolling "
            "performance indicators reached the 20% deterioration "
            "threshold relative to the validation reference."
        )

        recommended_action = (
            "Continue using the deployed model and monitoring "
            "its performance."
        )

    elif monitoring_status in ["warning", "critical"]:

        # Use the approved metric display names in alert messages.
        metric_display_names = {
            "log_loss": "Log Loss",
            "brier_score": "Brier Score"
        }

        # Include every metric that triggered the applicable
        # monitoring status, displaying percentages to two decimals.
        deterioration_descriptions = [
            (
                f"{metric_display_names[metric]} increased "
                f"by {change:.2f}%"
            )
            for metric, change in deteriorated_metrics.items()
        ]

        deterioration_description = " and ".join(
            deterioration_descriptions
        )

        if monitoring_status == "warning":

            monitoring_message = (
                "Daily model performance deterioration detected. "
                f"{deterioration_description} relative to the "
                "validation reference. The acceptable relative "
                "increase is below 20%."
            )

            recommended_action = (
                "Investigate the daily performance deterioration "
                "and continue monitoring subsequent dates."
            )

        else:

            monitoring_message = (
                "Three-day rolling model performance deterioration "
                f"detected. {deterioration_description} relative "
                "to the validation reference. The acceptable "
                "relative increase is below 20%."
            )

            recommended_action = (
                "Investigate the deterioration observed across "
                "the three-day rolling window and consider "
                "retraining the model using more recent labeled data."
            )

    elif monitoring_status is None:

        monitoring_message = (
            "Insufficient evaluated prediction records to determine "
            "whether model performance has deteriorated."
        )

        recommended_action = (
            "Performance could not be evaluated. No conclusion "
            "about model deterioration can be made."
        )

    else:
        raise ValueError(
            f"Unknown monitoring status: {monitoring_status}"
        )

    return monitoring_message, recommended_action


# ============================================================
# Final Performance Monitoring Record
# ============================================================


# 9. Compare daily and rolling performance against the fixed
# validation reference and construct the final monitoring record.
def monitor_model_performance(
    snapshot_date,
    evaluation_date,
    daily_metrics,
    rolling_metrics,
    validation_reference_metrics
):

    snapshot_date = pd.Timestamp(snapshot_date).strftime("%Y-%m-%d")
    evaluation_date = pd.Timestamp(evaluation_date).strftime("%Y-%m-%d")

    # Log Loss and Brier Score are the primary deterioration indicators.
    # ROC-AUC and Average Precision are supporting evaluation metrics
    # and do not directly trigger monitoring alerts.
    primary_metrics = [
        "log_loss",
        "brier_score"
    ]

    # Calculate daily percentage changes from the validation reference.
    daily_changes = {
        metric: calculate_percentage_change(
            daily_metrics[metric],
            validation_reference_metrics[metric]
        )
        for metric in primary_metrics
    }

    # Calculate rolling percentage changes only when a complete
    # three-day rolling evaluation window is available.
    rolling_changes = {
        metric: calculate_percentage_change(
            rolling_metrics[metric] if rolling_metrics is not None else None,
            validation_reference_metrics[metric]
        )
        for metric in primary_metrics
    }

    # Determine the monitoring status and identify the metrics
    # that triggered the applicable deterioration threshold.
    monitoring_status, deteriorated_metrics = (
        determine_monitoring_status(
            daily_changes,
            rolling_changes
        )
    )

    # Construct the approved monitoring message and recommended action.
    monitoring_message, recommended_action = create_monitoring_message(
        monitoring_status,
        deteriorated_metrics
    )

    # snapshot_date:
    # Original snapshot date associated with the evaluated predictions.
    #
    # evaluation_date:
    # Simulated date on which the complete seven-day booking outcome
    # window became available.
    #
    # daily_log_loss_percentage_change_from_validation_reference:
    # Relative percentage change in daily Log Loss.
    #
    # daily_brier_score_percentage_change_from_validation_reference:
    # Relative percentage change in daily Brier Score.
    #
    # rolling_log_loss_percentage_change_from_validation_reference:
    # Relative percentage change in pooled three-day rolling Log Loss.
    #
    # rolling_brier_score_percentage_change_from_validation_reference:
    # Relative percentage change in pooled three-day rolling Brier Score.
    #
    # monitoring_status:
    # Normal, warning, critical or unavailable.
    #
    # monitoring_message:
    # Description of the determined monitoring outcome.
    #
    # recommended_action:
    # Recommended response to the determined monitoring outcome.
    return {
        "snapshot_date": snapshot_date,
        "evaluation_date": evaluation_date,
        "daily_log_loss_percentage_change_from_validation_reference": (
            daily_changes["log_loss"]
        ),
        "daily_brier_score_percentage_change_from_validation_reference": (
            daily_changes["brier_score"]
        ),
        "rolling_log_loss_percentage_change_from_validation_reference": (
            rolling_changes["log_loss"]
        ),
        "rolling_brier_score_percentage_change_from_validation_reference": (
            rolling_changes["brier_score"]
        ),
        "monitoring_status": monitoring_status,
        "monitoring_message": monitoring_message,
        "recommended_action": recommended_action
    }