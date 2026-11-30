import json
import time
import traceback
from datetime import date, datetime, timezone
from pathlib import Path
from threading import Lock
from uuid import uuid4

import numpy as np
import pandas as pd

from scripts.training_utils import calculate_file_hash


# 1. Define the log path and referenced artifact paths.
ROOT = Path(__file__).resolve().parents[1]

LOG_PATH = ROOT / "logs/requests.jsonl"

REFERENCE_PATHS = {
    "model": ROOT / "models/v1/model.pt",
    "preprocessing": ROOT / "models/v1/preprocessing_config.json",
    "listings": ROOT / "data/cleaned/listings.parquet",
    "snapshots": ROOT / "data/cleaned/snapshots.parquet",
    "raw_snapshots": ROOT / "data/raw/snapshots.parquet"
}


class RequestLogger:

    def __init__(self, log_path=LOG_PATH):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = Lock()

        # 2. Calculate file references and SHA-256 hashes during initialization.
        self.references = {
            name: {
                "path": str(path.relative_to(ROOT)),
                "sha256": calculate_file_hash(path)
            }
            for name, path in REFERENCE_PATHS.items()
        }

    def log_request(
        self,
        request_context,
        endpoint,
        status,
        http_status_code,
        model_version,
        request,
        response,
        reference_names,
        inference_inputs=None,
        pricing_details=None,
        listing_features=None,
        rental_night_details=None,
        exception_details=None
    ):
        # 4. Construct the common logging fields.
        duration_ms = (
            time.perf_counter() - request_context["start_time"]
        ) * 1000

        log_entry = {
            "request_id": request_context["request_id"],
            "timestamp": request_context["timestamp"],
            "endpoint": endpoint,
            "status": status,
            "http_status_code": http_status_code
        }

        if model_version is not None:
            log_entry["model_version"] = model_version

        log_entry["duration_ms"] = round(duration_ms, 3)
        log_entry["request"] = request
        log_entry["response"] = response

        # 5. Include only the relevant file references.
        if reference_names:
            log_entry["references"] = {
                name: self.references[name]
                for name in reference_names
            }

        # 6. Include endpoint-specific inference and pricing information.
        if inference_inputs is not None:
            log_entry["inference_inputs"] = inference_inputs

        if pricing_details is not None:
            log_entry["pricing_details"] = pricing_details

        if listing_features is not None:
            log_entry["listing_features"] = listing_features

        if rental_night_details is not None:
            log_entry["rental_night_details"] = rental_night_details

        if exception_details is not None:
            log_entry["exception_details"] = exception_details

        # 8. Convert the completed log record into a JSON-compatible format.
        log_entry = make_json_compatible(log_entry)

        json_record = json.dumps(
            log_entry,
            ensure_ascii=False,
            allow_nan=False
        )

        # 9. Append the completed record without overwriting previous records.
        with self.lock:
            with self.log_path.open("a", encoding="utf-8") as file:
                file.write(json_record + "\n")


# 3. Generate a unique request ID and capture request timing information.
def create_request_context():
    return {
        "request_id": str(uuid4()),
        "timestamp": datetime.now(timezone.utc).isoformat().replace(
            "+00:00",
            "Z"
        ),
        "start_time": time.perf_counter()
    }


# 7. Capture unexpected Python exception details.
def capture_exception_details(exception):
    return {
        "exception_type": type(exception).__name__,
        "exception_message": str(exception),
        "stack_trace": traceback.format_exc()
    }


# 8. Convert NumPy, pandas and Python values into JSON-compatible values.
def make_json_compatible(value):
    if isinstance(value, dict):
        return {
            key: make_json_compatible(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [
            make_json_compatible(item)
            for item in value
        ]

    if isinstance(value, np.ndarray):
        return make_json_compatible(value.tolist())

    if value is None or value is pd.NA or value is pd.NaT:
        return None

    if isinstance(value, np.generic):
        return make_json_compatible(value.item())

    if isinstance(value, (datetime, date)):
        return value.isoformat()

    if isinstance(value, float) and not np.isfinite(value):
        return None

    return value