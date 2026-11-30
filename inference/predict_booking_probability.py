import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.build_features import construct_calendar_features
from scripts.model import BookingModel
from scripts.preprocess_data import apply_preprocessing


# 1. Define the deployment paths and required feature names.
ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT / "models/v1"
MODEL_PATH = MODEL_DIR / "model.pt"
CONFIG_PATH = MODEL_DIR / "config.json"
PREPROCESSING_PATH = MODEL_DIR / "preprocessing_config.json"

LISTINGS_PATH = ROOT / "data/cleaned/listings.parquet"

LISTING_FEATURES = [
    "country",
    "area",
    "capacity",
    "bedrooms",
    "bathrooms",
    "property_type",
    "amenity_count",
    "has_kitchen",
    "has_parking",
    "has_air_conditioning",
    "has_heating",
    "has_washing_machine",
    "has_pool",
    "has_hot_tub"
]

MODEL_FEATURES = LISTING_FEATURES + [
    "rate_eur",
    "days_from_snapshot_to_rental_night",
    "day_of_week_of_rental_night",
    "month_of_rental_night",
    "rental_night_is_weekend",
    "day_of_week_of_snapshot"
]


class BookingPredictor:

    def __init__(self, listings=None):
        # 2. Load the deployed model and fitted preprocessing configuration.
        with CONFIG_PATH.open("r") as file:
            self.config = json.load(file)

        with PREPROCESSING_PATH.open("r") as file:
            self.preprocessing_config = json.load(file)

        self.model_version = self.config["model_version"]

        self.model = BookingModel(
            input_size=self.config["input_size"],
            hidden_layers=self.config["hidden_layers"]
        )

        model_weights = torch.load(
            MODEL_PATH,
            map_location="cpu",
            weights_only=True
        )

        self.model.load_state_dict(model_weights)
        self.model.eval()

        # 3. Use the provided cleaned listing data or load the existing
        #    cleaned listing dataset if no listing data is provided.
        if listings is None:
            listings = pd.read_parquet(LISTINGS_PATH)

        self.listings = listings.set_index("listing_id")

    # 4. Retrieve the 14 listing features for a requested listing.
    def get_listing_features(self, listing_id):
        if listing_id not in self.listings.index:
            raise KeyError(f"Listing {listing_id} not found.")

        return self.listings.loc[
            listing_id, LISTING_FEATURES
        ].to_dict()

    # 5. Construct the 20 original inference features.
    def construct_features(self, listing_id, nights, rates_eur, snapshot_date):
        listing_features = self.get_listing_features(listing_id)

        features = pd.DataFrame({
            "night": pd.to_datetime(nights),
            "rate_eur": rates_eur
        })

        features["snapshot_date"] = pd.Timestamp(snapshot_date)

        for feature, value in listing_features.items():
            features[feature] = value

        features = construct_calendar_features(features)

        return features[MODEL_FEATURES].copy()

    # 6. Apply fitted preprocessing before predicting from original features.
    def predict(self, features):
        preprocessed_features = apply_preprocessing(
            features,
            self.preprocessing_config
        )

        return self.predict_preprocessed(preprocessed_features)

    # 7. Perform model inference directly on preprocessed model inputs.
    def predict_preprocessed(self, preprocessed_features):
        model_inputs = torch.from_numpy(
            preprocessed_features.to_numpy(
                dtype=np.float32,
                copy=True
            )
        )

        with torch.inference_mode():
            logits = self.model(model_inputs)

            # 8. Convert the output logits into booking probabilities.
            probabilities = torch.sigmoid(logits)

        return probabilities.numpy()