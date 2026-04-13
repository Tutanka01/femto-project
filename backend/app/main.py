import io
import logging
from contextlib import asynccontextmanager
from collections import Counter
from typing import Optional

import pandas as pd
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .predictor import predictor, CAT_COLS, NUM_COLS
from .schema import (
    UserProfile,
    PredictionResponse,
    ModelPrediction,
    SchemaResponse,
    SchemaField,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s — %(name)s — %(message)s")
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    predictor.load()
    yield


app = FastAPI(
    title="Femto — Social Media User Segmentation",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

FIELD_META = {
    # section, label, numeric bounds
    "gender":                        ("Démographie",           "Genre",                       None),
    "age_group":                     ("Démographie",           "Tranche d'âge",               None),
    "country":                       ("Démographie",           "Pays",                        None),
    "urban_rural":                   ("Démographie",           "Zone géographique",           None),
    "income_level":                  ("Démographie",           "Niveau de revenu",            None),
    "education_level":               ("Démographie",           "Niveau d'éducation",          None),
    "relationship_status":           ("Démographie",           "Statut relationnel",          None),
    "has_children":                  ("Démographie",           "A des enfants",               None),
    "exercise_hours_per_week":       ("Santé & Lifestyle",     "Heures de sport/semaine",     (0, 40, 0.5)),
    "sleep_hours_per_night":         ("Santé & Lifestyle",     "Heures de sommeil/nuit",      (0, 12, 0.5)),
    "self_reported_happiness":       ("Santé & Lifestyle",     "Bonheur (1-10)",               (1, 10, 0.1)),
    "body_mass_index":               ("Santé & Lifestyle",     "IMC",                         (10, 60, 0.1)),
    "blood_pressure_systolic":       ("Santé & Lifestyle",     "Pression systolique",         (60, 200, 1)),
    "blood_pressure_diastolic":      ("Santé & Lifestyle",     "Pression diastolique",        (40, 130, 1)),
    "daily_steps_count":             ("Santé & Lifestyle",     "Pas quotidiens",              (0, 30000, 100)),
    "diet_quality":                  ("Santé & Lifestyle",     "Qualité alimentaire",         None),
    "smoking":                       ("Santé & Lifestyle",     "Tabac",                       None),
    "alcohol_frequency":             ("Santé & Lifestyle",     "Fréquence d'alcool",          None),
    "perceived_stress_score":        ("Santé & Lifestyle",     "Niveau de stress (0-10)",     (0, 10, 0.1)),
    "employment_status":             ("Vie pro & sociale",     "Statut professionnel",        None),
    "weekly_work_hours":             ("Vie pro & sociale",     "Heures de travail/semaine",   (0, 100, 1)),
    "hobbies_count":                 ("Vie pro & sociale",     "Nombre de loisirs",           (0, 20, 1)),
    "social_events_per_month":       ("Vie pro & sociale",     "Événements sociaux/mois",     (0, 60, 1)),
    "books_read_per_year":           ("Vie pro & sociale",     "Livres lus/an",               (0, 100, 1)),
    "volunteer_hours_per_month":     ("Vie pro & sociale",     "Bénévolat (h/mois)",          (0, 100, 1)),
    "travel_frequency_per_year":     ("Vie pro & sociale",     "Voyages/an",                  (0, 50, 1)),
    "daily_active_minutes_instagram":("Activité Instagram",    "Minutes actives/jour",        (0, 600, 1)),
    "sessions_per_day":              ("Activité Instagram",    "Sessions/jour",               (0, 50, 1)),
    "posts_created_per_week":        ("Activité Instagram",    "Posts créés/semaine",         (0, 50, 1)),
    "stories_viewed_per_day":        ("Activité Instagram",    "Stories vues/jour",           (0, 200, 1)),
    "likes_given_per_day":           ("Activité Instagram",    "Likes donnés/jour",           (0, 500, 1)),
    "comments_written_per_day":      ("Activité Instagram",    "Commentaires/jour",           (0, 100, 1)),
    "dms_sent_per_week":             ("Activité Instagram",    "DMs envoyés/semaine",         (0, 200, 1)),
    "dms_received_per_week":         ("Activité Instagram",    "DMs reçus/semaine",           (0, 200, 1)),
    "ads_viewed_per_day":            ("Activité Instagram",    "Pubs vues/jour",              (0, 100, 1)),
    "ads_clicked_per_day":           ("Activité Instagram",    "Pubs cliquées/jour",          (0, 50, 1)),
    "time_on_explore_per_day":       ("Activité Instagram",    "Temps Explore (min/jour)",    (0, 300, 1)),
    "time_on_messages_per_day":      ("Activité Instagram",    "Temps Messages (min/jour)",   (0, 300, 1)),
    "time_on_reels_per_day":         ("Activité Instagram",    "Temps Reels (min/jour)",      (0, 300, 1)),
    "average_session_length_minutes":("Activité Instagram",    "Durée session moyenne (min)", (0, 120, 0.5)),
    "notification_response_rate":    ("Activité Instagram",    "Taux réponse notif. (0-1)",   (0, 1, 0.01)),
    "content_type_preference":       ("Activité Instagram",    "Type de contenu préféré",     None),
    "preferred_content_theme":       ("Activité Instagram",    "Thème de contenu préféré",    None),
    "reels_watch_segment":           ("Activité Instagram",    "Segment Reels",               None),
    "usage_level":                   ("Activité Instagram",    "Niveau d'utilisation",        None),
    "age_of_account":                ("Activité Instagram",    "Ancienneté du compte (ans)",  (0, 20, 0.5)),
    "privacy_setting_level":         ("Sécurité & Paramètres", "Niveau de confidentialité",   None),
    "two_factor_auth_enabled":       ("Sécurité & Paramètres", "Double authentification",     None),
    "biometric_login_used":          ("Sécurité & Paramètres", "Connexion biométrique",       None),
    "subscription_status":           ("Sécurité & Paramètres", "Abonnement",                  None),
    "uses_premium_features":         ("Sécurité & Paramètres", "Fonctionnalités premium",     None),
    "linked_accounts_count":         ("Sécurité & Paramètres", "Comptes liés",                (0, 20, 1)),
}

SECTIONS_ORDER = [
    "Démographie",
    "Santé & Lifestyle",
    "Vie pro & sociale",
    "Activité Instagram",
    "Sécurité & Paramètres",
]


def _build_schema_fields(cat_options: dict) -> list[SchemaField]:
    defaults = UserProfile().model_dump()
    fields = []
    for col, (section, label, bounds) in FIELD_META.items():
        if col in CAT_COLS:
            opts = cat_options.get(col, [])
            fields.append(SchemaField(
                name=col, label=label, type="categorical",
                section=section, options=opts, default=defaults.get(col),
            ))
        else:
            mn, mx, step = bounds if bounds else (None, None, None)
            fields.append(SchemaField(
                name=col, label=label, type="numeric",
                section=section, min=mn, max=mx, step=step, default=defaults.get(col),
            ))
    return fields


def _build_response(raw_preds: list[dict]) -> PredictionResponse:
    predictions = []
    predicted_classes = []
    for p in raw_preds:
        if "error" in p:
            continue
        predictions.append(ModelPrediction(
            model=p["model"],
            predicted_class=p["predicted_class"],
            confidence=p["confidence"],
            probabilities=p["probabilities"],
        ))
        predicted_classes.append(p["predicted_class"])

    consensus = None
    agreement = False
    if predicted_classes:
        most_common, count = Counter(predicted_classes).most_common(1)[0]
        consensus = most_common
        agreement = count == len(predicted_classes)

    return PredictionResponse(
        predictions=predictions, consensus=consensus, agreement=agreement
    )


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/api/health")
def health():
    return {"status": "ok", "models_loaded": predictor.ready}


@app.get("/api/schema", response_model=SchemaResponse)
def schema():
    if not predictor.ready:
        raise HTTPException(503, "Models not loaded yet")
    cat_options = predictor.get_categorical_options()
    fields = _build_schema_fields(cat_options)
    return SchemaResponse(fields=fields, sections=SECTIONS_ORDER)


@app.post("/api/predict", response_model=PredictionResponse)
def predict(profile: UserProfile):
    if not predictor.ready:
        raise HTTPException(503, "Models not loaded yet")
    data = profile.model_dump()
    raw_preds = predictor.predict(data)
    return _build_response(raw_preds)


class QuizAnswers(BaseModel):
    """The 10 key questions asked in the quiz."""
    age_group: str = "Adult"
    usage_level: str = "Regular"
    daily_active_minutes_instagram: float = Field(60.0, ge=0, le=600)
    sessions_per_day: float = Field(5.0, ge=1, le=50)
    stories_viewed_per_day: float = Field(10.0, ge=0, le=200)
    time_on_reels_per_day: float = Field(20.0, ge=0, le=300)
    content_type_preference: str = "Videos"
    reels_watch_segment: str = "Moderate Viewer"
    posts_created_per_week: float = Field(2.0, ge=0, le=50)
    likes_given_per_day: float = Field(20.0, ge=0, le=500)


@app.post("/api/predict/quick")
def predict_quick(answers: QuizAnswers):
    if not predictor.ready:
        raise HTTPException(503, "Models not loaded yet")
    result = predictor.predict_quick(answers.model_dump())
    return result


@app.post("/api/predict/batch")
async def predict_batch(file: UploadFile = File(...)):
    if not predictor.ready:
        raise HTTPException(503, "Models not loaded yet")
    content = await file.read()
    try:
        df = pd.read_excel(io.BytesIO(content))
    except Exception as e:
        raise HTTPException(400, f"Impossible de lire le fichier Excel: {e}")

    results = predictor.predict_batch(df)

    # Summarise for response
    summary = []
    for i, r in enumerate(results):
        preds = r.get("predictions", [])
        valid_preds = [p for p in preds if "error" not in p]
        classes = [p["predicted_class"] for p in valid_preds]
        consensus = Counter(classes).most_common(1)[0][0] if classes else "N/A"
        summary.append({
            "row_index": i,
            "consensus": consensus,
            "predictions": valid_preds,
        })

    return {"total_rows": len(df), "results": summary}
