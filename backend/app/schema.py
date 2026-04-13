from pydantic import BaseModel, Field
from typing import Optional


class UserProfile(BaseModel):
    # --- Demographic ---
    gender: str = "Male"
    age_group: str = "25-34"
    country: str = "France"
    urban_rural: str = "Urban"
    income_level: str = "Medium"
    education_level: str = "Bachelor's"
    relationship_status: str = "Single"
    has_children: str = "No"

    # --- Health & Lifestyle ---
    exercise_hours_per_week: float = Field(3.0, ge=0)
    sleep_hours_per_night: float = Field(7.0, ge=0, le=24)
    self_reported_happiness: float = Field(6.0, ge=1, le=10)
    body_mass_index: float = Field(22.5, ge=10, le=60)
    blood_pressure_systolic: float = Field(120.0, ge=60, le=200)
    blood_pressure_diastolic: float = Field(80.0, ge=40, le=130)
    daily_steps_count: float = Field(7000.0, ge=0)
    diet_quality: str = "Good"
    smoking: str = "No"
    alcohol_frequency: str = "Occasionally"
    perceived_stress_score: float = Field(5.0, ge=0, le=10)

    # --- Work & Social Life ---
    employment_status: str = "Employed"
    weekly_work_hours: float = Field(40.0, ge=0, le=168)
    hobbies_count: float = Field(3.0, ge=0)
    social_events_per_month: float = Field(4.0, ge=0)
    books_read_per_year: float = Field(5.0, ge=0)
    volunteer_hours_per_month: float = Field(2.0, ge=0)
    travel_frequency_per_year: float = Field(2.0, ge=0)

    # --- Instagram Activity ---
    daily_active_minutes_instagram: float = Field(60.0, ge=0)
    sessions_per_day: float = Field(5.0, ge=0)
    posts_created_per_week: float = Field(2.0, ge=0)
    stories_viewed_per_day: float = Field(10.0, ge=0)
    likes_given_per_day: float = Field(20.0, ge=0)
    comments_written_per_day: float = Field(3.0, ge=0)
    dms_sent_per_week: float = Field(15.0, ge=0)
    dms_received_per_week: float = Field(12.0, ge=0)
    ads_viewed_per_day: float = Field(8.0, ge=0)
    ads_clicked_per_day: float = Field(2.0, ge=0)
    time_on_explore_per_day: float = Field(15.0, ge=0)
    time_on_messages_per_day: float = Field(10.0, ge=0)
    time_on_reels_per_day: float = Field(20.0, ge=0)
    average_session_length_minutes: float = Field(12.0, ge=0)
    notification_response_rate: float = Field(0.6, ge=0, le=1)
    content_type_preference: str = "Video"
    preferred_content_theme: str = "Entertainment"
    reels_watch_segment: str = "Moderate"
    usage_level: str = "Medium"
    age_of_account: float = Field(3.0, ge=0)

    # --- Security & Settings ---
    privacy_setting_level: str = "Medium"
    two_factor_auth_enabled: str = "Yes"
    biometric_login_used: str = "No"
    subscription_status: str = "Free"
    uses_premium_features: str = "No"
    linked_accounts_count: float = Field(2.0, ge=0)


class ModelPrediction(BaseModel):
    model: str
    predicted_class: str
    confidence: float
    probabilities: dict[str, float]


class PredictionResponse(BaseModel):
    predictions: list[ModelPrediction]
    consensus: Optional[str]
    agreement: bool


class SchemaField(BaseModel):
    name: str
    label: str
    type: str  # "categorical" | "numeric"
    section: str
    options: Optional[list[str]] = None
    min: Optional[float] = None
    max: Optional[float] = None
    step: Optional[float] = None
    default: object = None


class SchemaResponse(BaseModel):
    fields: list[SchemaField]
    sections: list[str]
