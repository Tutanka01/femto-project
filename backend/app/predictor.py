import os
import pickle
import logging
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

MODELS_PATH = os.environ.get("MODELS_PATH", "/app/models")

# Column definitions (must match training order exactly)
NUM_COLS = [
    "exercise_hours_per_week", "sleep_hours_per_night", "self_reported_happiness",
    "body_mass_index", "blood_pressure_systolic", "blood_pressure_diastolic",
    "daily_steps_count", "weekly_work_hours", "hobbies_count",
    "social_events_per_month", "books_read_per_year", "volunteer_hours_per_month",
    "travel_frequency_per_year", "notification_response_rate", "linked_accounts_count",
    "daily_active_minutes_instagram", "sessions_per_day", "posts_created_per_week",
    "stories_viewed_per_day", "likes_given_per_day", "comments_written_per_day",
    "dms_sent_per_week", "dms_received_per_week", "ads_viewed_per_day",
    "ads_clicked_per_day", "time_on_explore_per_day", "time_on_messages_per_day",
    "time_on_reels_per_day", "average_session_length_minutes",
    "perceived_stress_score", "age_of_account",
]

CAT_COLS = [
    "gender", "country", "urban_rural", "income_level", "employment_status",
    "education_level", "relationship_status", "has_children", "diet_quality",
    "smoking", "alcohol_frequency", "privacy_setting_level",
    "two_factor_auth_enabled", "biometric_login_used", "subscription_status",
    "uses_premium_features", "content_type_preference", "preferred_content_theme",
    "age_group", "reels_watch_segment", "usage_level",
]

ALL_COLS = NUM_COLS + CAT_COLS

# Numeric defaults (median/typical values for non-asked features)
NUMERIC_DEFAULTS = {
    "exercise_hours_per_week": 4.0,
    "sleep_hours_per_night": 7.0,
    "self_reported_happiness": 7.0,
    "body_mass_index": 23.5,
    "blood_pressure_systolic": 120.0,
    "blood_pressure_diastolic": 80.0,
    "daily_steps_count": 7500.0,
    "weekly_work_hours": 40.0,
    "hobbies_count": 3.0,
    "social_events_per_month": 4.0,
    "books_read_per_year": 5.0,
    "volunteer_hours_per_month": 2.0,
    "travel_frequency_per_year": 3.0,
    "notification_response_rate": 0.6,
    "linked_accounts_count": 2.0,
    "daily_active_minutes_instagram": 60.0,
    "sessions_per_day": 5.0,
    "posts_created_per_week": 2.0,
    "stories_viewed_per_day": 10.0,
    "likes_given_per_day": 20.0,
    "comments_written_per_day": 3.0,
    "dms_sent_per_week": 10.0,
    "dms_received_per_week": 10.0,
    "ads_viewed_per_day": 8.0,
    "ads_clicked_per_day": 1.0,
    "time_on_explore_per_day": 12.0,
    "time_on_messages_per_day": 8.0,
    "time_on_reels_per_day": 20.0,
    "average_session_length_minutes": 12.0,
    "perceived_stress_score": 5.0,
    "age_of_account": 4.0,
}


class ModelPredictor:
    def __init__(self):
        self.cat_pipeline = None
        self.lgbm_pipeline = None
        self.dnn_model = None
        self.ordinal_encoder = None
        self.scaler = None
        self.classes_ = None
        self.ready = False

    def load(self):
        logger.info("Loading models from %s", MODELS_PATH)
        try:
            with open(os.path.join(MODELS_PATH, "cat_pipeline.pkl"), "rb") as f:
                self.cat_pipeline = pickle.load(f)
            logger.info("CatBoost pipeline loaded")

            with open(os.path.join(MODELS_PATH, "lgbm_pipeline.pkl"), "rb") as f:
                self.lgbm_pipeline = pickle.load(f)
            logger.info("LightGBM pipeline loaded")

            with open(os.path.join(MODELS_PATH, "dnn_model.pkl"), "rb") as f:
                self.dnn_model = pickle.load(f)
            logger.info("DNN model loaded")

            with open(os.path.join(MODELS_PATH, "ordinal_encoder.pkl"), "rb") as f:
                self.ordinal_encoder = pickle.load(f)
            logger.info("Ordinal encoder loaded")

            with open(os.path.join(MODELS_PATH, "sclaer.pkl"), "rb") as f:
                self.scaler = pickle.load(f)
            logger.info("Scaler loaded")

            # Extract class names from CatBoost (most reliable)
            if hasattr(self.cat_pipeline, "classes_"):
                self.classes_ = [str(c) for c in self.cat_pipeline.classes_]
            elif hasattr(self.lgbm_pipeline, "classes_"):
                self.classes_ = [str(c) for c in self.lgbm_pipeline.classes_]
            else:
                # Fallback: try last step of pipeline
                for pipe in [self.cat_pipeline, self.lgbm_pipeline]:
                    if hasattr(pipe, "named_steps"):
                        last = list(pipe.named_steps.values())[-1]
                        if hasattr(last, "classes_"):
                            self.classes_ = [str(c) for c in last.classes_]
                            break
                if self.classes_ is None:
                    self.classes_ = ["Class_0", "Class_1", "Class_2", "Class_3"]

            logger.info("Classes: %s", self.classes_)
            self.ready = True
        except Exception as e:
            logger.error("Failed to load models: %s", e)
            raise

    def get_categorical_options(self) -> dict:
        """Return valid values for each categorical feature from the OrdinalEncoder."""
        options = {}
        if self.ordinal_encoder is None:
            return options
        try:
            for col, cats in zip(CAT_COLS, self.ordinal_encoder.categories_):
                options[col] = [str(c) for c in cats]
        except Exception as e:
            logger.warning("Could not extract categorical options: %s", e)
        return options

    def get_categorical_defaults(self) -> dict:
        """Return a neutral default (first category) for each categorical feature."""
        defaults = {}
        options = self.get_categorical_options()
        for col, cats in options.items():
            # Pick a reasonable neutral default (middle of sorted list when possible)
            if cats:
                idx = len(cats) // 2
                defaults[col] = cats[idx]
        return defaults

    def predict_quick(self, partial_data: dict) -> dict:
        """Predict from a partial set of features, filling rest with defaults."""
        cat_defaults = self.get_categorical_defaults()
        # Build full feature dict: start from defaults, override with provided values
        full_data = {}
        full_data.update(NUMERIC_DEFAULTS)
        full_data.update(cat_defaults)
        full_data.update(partial_data)

        try:
            df = self._build_df(full_data)
            df_dnn = df.copy()
            df_dnn[CAT_COLS] = self.ordinal_encoder.transform(df_dnn[CAT_COLS])
            df_dnn[NUM_COLS] = self.scaler.transform(df_dnn[NUM_COLS])
            X = df_dnn[NUM_COLS + CAT_COLS].values.astype(np.float32)
            raw = self.dnn_model.predict(X, verbose=0)

            if raw.ndim == 2:
                proba = raw[0]
            else:
                proba = np.array([1 - float(raw[0]), float(raw[0])])

            pred_idx = int(np.argmax(proba))
            n_classes = len(self.classes_)
            if len(proba) != n_classes:
                proba_aligned = np.zeros(n_classes)
                proba_aligned[:len(proba)] = proba[:n_classes]
                proba = proba_aligned

            return {
                "predicted_class": str(self.classes_[pred_idx]),
                "predicted_index": pred_idx,
                "confidence": float(proba[pred_idx]),
                "probabilities": {
                    str(self.classes_[i]): float(p) for i, p in enumerate(proba)
                },
                "all_classes": self.classes_,
            }
        except Exception as e:
            logger.error("Quick predict failed: %s", e)
            raise

    def _build_df(self, data: dict) -> pd.DataFrame:
        row = {col: data.get(col) for col in ALL_COLS}
        return pd.DataFrame([row])

    def predict(self, data: dict) -> list[dict]:
        df = self._build_df(data)
        results = []

        # --- CatBoost ---
        try:
            proba = self.cat_pipeline.predict_proba(df)[0]
            pred_idx = int(np.argmax(proba))
            results.append({
                "model": "CatBoost",
                "predicted_class": str(self.classes_[pred_idx]),
                "confidence": float(proba[pred_idx]),
                "probabilities": {
                    str(self.classes_[i]): float(p) for i, p in enumerate(proba)
                },
            })
        except Exception as e:
            logger.error("CatBoost prediction failed: %s", e)
            results.append({"model": "CatBoost", "error": str(e)})

        # --- LightGBM ---
        try:
            proba = self.lgbm_pipeline.predict_proba(df)[0]
            pred_idx = int(np.argmax(proba))
            results.append({
                "model": "LightGBM",
                "predicted_class": str(self.classes_[pred_idx]),
                "confidence": float(proba[pred_idx]),
                "probabilities": {
                    str(self.classes_[i]): float(p) for i, p in enumerate(proba)
                },
            })
        except Exception as e:
            logger.error("LightGBM prediction failed: %s", e)
            results.append({"model": "LightGBM", "error": str(e)})

        # --- DNN ---
        try:
            df_dnn = df.copy()
            df_dnn[CAT_COLS] = self.ordinal_encoder.transform(df_dnn[CAT_COLS])
            df_dnn[NUM_COLS] = self.scaler.transform(df_dnn[NUM_COLS])
            X = df_dnn[NUM_COLS + CAT_COLS].values.astype(np.float32)
            raw = self.dnn_model.predict(X, verbose=0)
            if raw.ndim == 2:
                proba = raw[0]
            else:
                # Binary-like output, build 2-class proba
                proba = np.array([1 - float(raw[0]), float(raw[0])])
            pred_idx = int(np.argmax(proba))
            n_classes = len(self.classes_)
            # Align proba length with classes
            if len(proba) != n_classes:
                proba_aligned = np.zeros(n_classes)
                proba_aligned[:len(proba)] = proba[:n_classes]
                proba = proba_aligned
            results.append({
                "model": "DNN",
                "predicted_class": str(self.classes_[pred_idx]),
                "confidence": float(proba[pred_idx]),
                "probabilities": {
                    str(self.classes_[i]): float(p) for i, p in enumerate(proba)
                },
            })
        except Exception as e:
            logger.error("DNN prediction failed: %s", e)
            results.append({"model": "DNN", "error": str(e)})

        return results

    def predict_batch(self, df_raw: pd.DataFrame) -> list[dict]:
        """Run prediction on each row of a DataFrame."""
        results = []
        for _, row in df_raw.iterrows():
            data = row.to_dict()
            preds = self.predict(data)
            results.append({
                "row": {k: str(v) for k, v in data.items()},
                "predictions": preds,
            })
        return results


predictor = ModelPredictor()
