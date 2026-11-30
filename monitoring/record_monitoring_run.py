import json
import time
import uuid
import platform
import subprocess

from datetime import datetime, timezone
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path

from scripts.training_utils import calculate_file_hash

from inference.predict_booking_probability import (
    MODEL_PATH,
    CONFIG_PATH,
    PREPROCESSING_PATH
)

from monitoring.evaluate_daily_predictions import (
    BOOKING_PREDICTION_WINDOW_DAYS
)

from monitoring.monitor_model_performance import (
    ROLLING_EVALUATION_WINDOW_DAYS,
    DETERIORATION_THRESHOLD_PERCENTAGE
)


# 1. Define project paths, input datasets, relevant source code
# files and required library names.
ROOT = Path(__file__).resolve().parents[1]

MONITORING_DIR = ROOT / "results/monitoring"

RUN_HISTORY_PATH = (
    MONITORING_DIR / "monitoring_pipeline_run_history.jsonl"
)

DATA_PATHS = {
    "raw_snapshots": ROOT / "data/raw/snapshots.parquet",
    "raw_listings": ROOT / "data/raw/listings.parquet",
    "raw_reservations": ROOT / "data/raw/reservations.parquet",
    "exchange_rates": ROOT / "data/exchange_rates.csv",
    "preprocessed_validation": ROOT / "data/preprocessed/validation.parquet"
}

SOURCE_CODE_PATHS = [
    "scripts/clean_snapshots.py",
    "scripts/clean_listings.py",
    "scripts/clean_reservations.py",
    "scripts/build_targets.py",
    "scripts/build_features.py",
    "scripts/preprocess_data.py",
    "scripts/model.py",
    "scripts/training_utils.py",
    "inference/predict_booking_probability.py",
    "monitoring/validate_monitoring_data.py",
    "monitoring/generate_daily_predictions.py",
    "monitoring/evaluate_daily_predictions.py",
    "monitoring/monitor_model_performance.py",
    "monitoring/record_monitoring_run.py",
    "scripts/run_monitoring_pipeline.py"
]

LIBRARY_NAMES = [
    "ipykernel",
    "pandas",
    "pyarrow",
    "torch",
    "numpy",
    "scikit-learn",
    "matplotlib",
    "fastapi",
    "httpx",
    "pydantic",
    "uvicorn"
]


# ============================================================
# Run Identification and Execution Timing
# ============================================================


# 2. Initialize a unique run identifier and record the actual
# execution start time.
def initialize_monitoring_run():

    return {
        "run_id": str(uuid.uuid4()),
        "started_at": datetime.now(timezone.utc).isoformat(),
        "start_timer": time.perf_counter()
    }


# ============================================================
# Simulation Configuration
# ============================================================


# 3. Record the simulation dates, booking prediction window,
# rolling evaluation window and deterioration threshold.
def create_simulation_configuration(
    first_snapshot_date,
    last_snapshot_date,
    last_evaluation_date
):

    return {
        "first_snapshot_date": str(first_snapshot_date),
        "last_snapshot_date": str(last_snapshot_date),
        "last_evaluation_date": str(last_evaluation_date),
        "booking_prediction_window_days": (
            BOOKING_PREDICTION_WINDOW_DAYS
        ),
        "rolling_evaluation_window_days": (
            ROLLING_EVALUATION_WINDOW_DAYS
        ),
        "deterioration_threshold_percentage": (
            DETERIORATION_THRESHOLD_PERCENTAGE
        )
    }


# ============================================================
# File References and SHA-256 Hashes
# ============================================================


# 4. Record a file's project-relative path and SHA-256 hash.
def create_file_reference(path):

    path = Path(path)

    if not path.is_absolute():
        path = ROOT / path

    relative_path = str(path.relative_to(ROOT))

    # If a file is unavailable or unreadable, retain its expected
    # path and record a null hash instead of preventing run logging.
    try:
        file_hash = calculate_file_hash(path)

    except OSError:
        file_hash = None

    return {
        "path": relative_path,
        "sha256": file_hash
    }


# ============================================================
# Deployed Model Information
# ============================================================


# 5. Record the deployed model version, model weights,
# model configuration and fitted preprocessing configuration.
def collect_model_information():

    model_version = None

    # Read the deployed model version from its saved configuration.
    # If the configuration is unavailable or invalid, retain a
    # null model version so that a failed run can still be recorded.
    try:
        with CONFIG_PATH.open("r") as file:
            model_configuration = json.load(file)

        model_version = model_configuration.get("model_version")

    except (OSError, ValueError, AttributeError):
        pass

    # Record the model artifact paths and their SHA-256 hashes.
    model_reference = create_file_reference(MODEL_PATH)

    model_configuration_reference = create_file_reference(
        CONFIG_PATH
    )

    preprocessing_configuration_reference = create_file_reference(
        PREPROCESSING_PATH
    )

    return {
        "model_version": model_version,
        "model_path": model_reference["path"],
        "model_sha256": model_reference["sha256"],
        "model_configuration_path": (
            model_configuration_reference["path"]
        ),
        "model_configuration_sha256": (
            model_configuration_reference["sha256"]
        ),
        "preprocessing_configuration_path": (
            preprocessing_configuration_reference["path"]
        ),
        "preprocessing_configuration_sha256": (
            preprocessing_configuration_reference["sha256"]
        )
    }


# ============================================================
# Input Dataset References
# ============================================================


# 6. Record the paths and SHA-256 hashes of all five input datasets.
def collect_data_references():

    return {
        name: create_file_reference(path)
        for name, path in DATA_PATHS.items()
    }


# ============================================================
# Git Information and Source Code References
# ============================================================


# 7. Record the current Git commit and whether the working tree
# contains uncommitted changes.
def collect_git_information():

    git_commit = None
    git_working_tree_is_dirty = None

    # Retrieve the current Git commit without modifying the repository.
    try:
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL
        ).strip()

    except (OSError, subprocess.CalledProcessError):
        pass

    # Determine whether tracked or untracked files contain changes.
    # This includes staged and unstaged changes.
    try:
        git_status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL
        ).strip()

        git_working_tree_is_dirty = bool(git_status)

    except (OSError, subprocess.CalledProcessError):
        pass

    return {
        "git_commit": git_commit,
        "git_working_tree_is_dirty": git_working_tree_is_dirty
    }


# Record the paths and SHA-256 hashes of all relevant source code files.
def collect_source_code_references():

    return [
        create_file_reference(path)
        for path in SOURCE_CODE_PATHS
    ]


# ============================================================
# Execution Environment and Library Versions
# ============================================================


# 8. Record the actual installed versions of all 11 required libraries.
def collect_library_versions():

    library_versions = {}

    for library in LIBRARY_NAMES:

        try:
            library_versions[library] = version(library)

        except PackageNotFoundError:
            library_versions[library] = None

    return library_versions


# Record the execution environment used by the monitoring pipeline.
def collect_execution_environment():

    git_information = collect_git_information()

    return {
        "git_commit": git_information["git_commit"],
        "git_working_tree_is_dirty": (
            git_information["git_working_tree_is_dirty"]
        ),
        "source_code_references": collect_source_code_references(),
        "python_version": platform.python_version(),
        "operating_system": platform.platform(),
        "device": "cpu",
        "library_versions": collect_library_versions()
    }


# ============================================================
# Monitoring Pipeline Execution Status
# ============================================================


# 9. Determine the final execution status.
#
# Success:
# All requested snapshot dates were successfully predicted and evaluated.
#
# Partial success:
# At least one, but not all, requested snapshot dates were successfully
# predicted and evaluated.
#
# Failed:
# No requested snapshot dates were successfully predicted and evaluated,
# or an unexpected fatal execution error prevented pipeline completion.
def determine_run_status(
    requested_snapshot_date_count,
    successfully_completed_snapshot_date_count,
    execution_error_message
):

    # Unexpected fatal execution errors take priority.
    if execution_error_message is not None:
        return "failed"

    # No snapshot dates were successfully predicted and evaluated.
    if successfully_completed_snapshot_date_count == 0:
        return "failed"

    # All requested snapshot dates were successfully completed.
    if (
        successfully_completed_snapshot_date_count
        == requested_snapshot_date_count
    ):
        return "success"

    return "partial_success"


# ============================================================
# Monitoring Pipeline Execution Results
# ============================================================


# 10. Record the execution counts, monitoring outcomes,
# generated artifact references and unexpected error message.
def create_execution_results(
    requested_snapshot_date_count,
    successfully_predicted_snapshot_date_count,
    failed_snapshot_date_count,
    skipped_snapshot_date_count,
    rolling_window_evaluation_count,
    performance_monitoring_records,
    generated_artifact_paths,
    execution_error_message=None
):

    # Count the number of snapshot dates associated with
    # each performance monitoring status.
    normal_count = 0
    warning_count = 0
    critical_count = 0
    unavailable_count = 0

    for record in performance_monitoring_records:

        status = record["monitoring_status"]

        if status == "normal":
            normal_count += 1

        elif status == "warning":
            warning_count += 1

        elif status == "critical":
            critical_count += 1

        elif status is None:
            unavailable_count += 1

        else:
            raise ValueError(
                f"Unknown monitoring status: {status}"
            )

    # Record the paths and hashes of artifacts generated during
    # the current pipeline execution.
    #
    # Exclude the append-only run history file because its
    # contents change whenever a new run record is appended.
    generated_artifacts = []

    for path in sorted(set(generated_artifact_paths), key=str):

        path = Path(path)

        if not path.is_absolute():
            path = ROOT / path

        if path.resolve() == RUN_HISTORY_PATH.resolve():
            continue

        generated_artifacts.append(
            create_file_reference(path)
        )

    # requested_snapshot_date_count:
    # Number of snapshot dates requested for prediction and evaluation.
    #
    # successfully_predicted_snapshot_date_count:
    # Number of snapshot dates for which daily prediction files
    # were successfully generated.
    #
    # failed_snapshot_date_count:
    # Number of snapshot dates that failed prediction or evaluation.
    #
    # skipped_snapshot_date_count:
    # Number of snapshot dates skipped because no raw records existed.
    #
    # rolling_window_evaluation_count:
    # Number of successfully calculated three-day rolling windows.
    #
    # normal_monitoring_status_count:
    # Number of snapshot dates with normal monitoring status.
    #
    # warning_monitoring_status_count:
    # Number of snapshot dates with warning monitoring status.
    #
    # critical_monitoring_status_count:
    # Number of snapshot dates with critical monitoring status.
    #
    # unavailable_monitoring_status_count:
    # Number of snapshot dates with insufficient information
    # to determine a monitoring status.
    #
    # generated_artifacts:
    # Project-relative paths and SHA-256 hashes of generated artifacts.
    #
    # execution_error_message:
    # Unexpected fatal execution error, or null if none occurred.
    return {
        "requested_snapshot_date_count": (
            requested_snapshot_date_count
        ),
        "successfully_predicted_snapshot_date_count": (
            successfully_predicted_snapshot_date_count
        ),
        "failed_snapshot_date_count": failed_snapshot_date_count,
        "skipped_snapshot_date_count": skipped_snapshot_date_count,
        "rolling_window_evaluation_count": (
            rolling_window_evaluation_count
        ),
        "normal_monitoring_status_count": normal_count,
        "warning_monitoring_status_count": warning_count,
        "critical_monitoring_status_count": critical_count,
        "unavailable_monitoring_status_count": unavailable_count,
        "generated_artifacts": generated_artifacts,
        "execution_error_message": execution_error_message
    }


# ============================================================
# Complete Monitoring Run Record
# ============================================================


# 11. Construct the complete monitoring run record after
# the pipeline finishes or encounters a fatal execution error.
def create_monitoring_run_record(
    run_information,
    simulation_configuration,
    model_information,
    data_references,
    execution_environment,
    execution_results,
    successfully_completed_snapshot_date_count
):

    # Determine the final run status using the number of snapshot
    # dates that were both successfully predicted and evaluated.
    run_status = determine_run_status(
        requested_snapshot_date_count=(
            execution_results["requested_snapshot_date_count"]
        ),
        successfully_completed_snapshot_date_count=(
            successfully_completed_snapshot_date_count
        ),
        execution_error_message=(
            execution_results["execution_error_message"]
        )
    )

    # Record the actual execution completion time and duration.
    completed_at = datetime.now(timezone.utc).isoformat()

    duration_seconds = (
        time.perf_counter() - run_information["start_timer"]
    )

    return {
        "run_id": run_information["run_id"],
        "started_at": run_information["started_at"],
        "completed_at": completed_at,
        "duration_seconds": duration_seconds,
        "run_status": run_status,
        "simulation_configuration": simulation_configuration,
        "model_information": model_information,
        "data_references": data_references,
        "execution_environment": execution_environment,
        "execution_results": execution_results
    }


# ============================================================
# Append-Only Monitoring Pipeline Run History
# ============================================================


# 12. Append exactly one JSON record to the monitoring run history
# without overwriting any previously recorded executions.
def append_monitoring_run_record(
    run_record,
    history_path=RUN_HISTORY_PATH
):

    history_path = Path(history_path)

    history_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Serialize the complete run record before opening the history file.
    # Unavailable values are stored as JSON null.
    serialized_record = json.dumps(
        run_record,
        allow_nan=False
    )

    # Open the history file in append mode to preserve all
    # previously recorded monitoring pipeline executions.
    with history_path.open("a", encoding="utf-8") as file:
        file.write(serialized_record + "\n")