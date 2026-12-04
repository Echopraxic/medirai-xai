"""The /v1 contract (CONTRACT_VERSION). The app depends on these models only.

Compatibility rule: within /v1, fields are only added (never renamed, removed or given a new meaning) and enum values
are only added, so clients must ignore unknown fields and treat an unknown enum value as "show the text, recommend
review". A breaking change is served under /v2 alongside /v1.
"""
from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Mode = Literal["standard", "melanoma_sensitive"]
Language = Literal["en", "fr"]
Audience = Literal["dermatologist", "general_practitioner"]
ReviewReason = Literal["uncertain", "tone_unvalidated", "out_of_scope", "outline_unreliable", "surrogate_disagrees",
                       "independent_check_weak"]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ------------------------------------------------------------------------------------------------ request
class Capture(Strict):
    """Optional capture metadata. Stored with the audit record; never sent to any language model."""
    consent_storage: bool = Field(False, description="Patient consented to MedirAI keeping the photograph")
    consent_training: bool = Field(False, description="Patient consented to the photograph and outcome being used "
                                                      "to improve the model (needs consent_storage)")
    fitzpatrick: int | None = Field(None, ge=1, le=6, description="Skin type assessed by the clinician (I-VI as 1-6)")
    device: str | None = Field(None, max_length=80, description="Camera or phone model")
    body_site: str | None = Field(None, max_length=80)
    photo_type: Literal["clinical_closeup", "clinical_wide", "dermoscopic", "other"] | None = None
    patient_ref: str | None = Field(None, max_length=128, description="Opaque patient reference; stored only as a "
                                                                       "salted hash, used to group cases by patient")
    lesion_ref: str | None = Field(None, max_length=128, description="Opaque lesion reference; salted hash only")
    captured_at: datetime | None = None


class PredictOptions(Strict):
    mode: Mode | None = Field(None, description="Operating point; default set by the service configuration")
    language: Language = "en"
    audience: Audience = "dermatologist"
    include: list[Literal["heatmap"]] = Field(default_factory=list)
    client_request_id: str | None = Field(None, max_length=128, description="Echoed back; for the app's own logs")
    capture: Capture = Field(default_factory=Capture)


# ------------------------------------------------------------------------------------------------ response
class Prediction(Strict):
    label: Literal["malignant", "benign"] = Field(description="'malignant' = refer / biopsy recommended at this "
                                                              "operating point; 'benign' = not flagged")
    confidence_band: Literal["low", "moderate", "high"] = Field(description="Words, never a percentage, in the UI")
    mode: Mode
    operating_point_id: str
    flagged_by: list[Literal["malignancy_score", "melanoma_head"]] = Field(
        description="Which rule flagged the case (empty when benign)")


class Review(Strict):
    recommended: bool = Field(description="Route to a clinician before acting on this result")
    reasons: list[ReviewReason] = Field(description="Every signal present, whether or not it triggers review")


class Scope(Strict):
    in_scope: bool = Field(description="The photograph resembles the training data (close-up of a skin lesion)")
    tone_unvalidated: bool = Field(description="Likely darker skin (Fitzpatrick V-VI), where the model is not "
                                               "validated; show the warning before the reasons")
    outline_reliable: bool
    mask_quality: Literal["ok", "review", "fail"]


class Reason(Strict):
    feature_id: str
    concept: str
    direction: Literal["supports", "argues_against"]
    strength: Literal["weak", "moderate", "strong"] | None = None
    evidence: Literal["validated", "partial", "unvalidated", "image_property"] | None = Field(
        None, description="Whether this feature's clinical meaning was validated against expert labels")
    text: str


class Generator(Strict):
    backend: str = Field(description="openai, anthropic, vllm or template")
    model: str = Field(description="Model id that wrote the text ('template' for the verified template)")
    prompt_version: str
    evaluated: bool = Field(description="This model+prompt was evaluated on our test set; false = runs, unmeasured")
    fallback_used: bool = Field(description="The language model's text failed a check or was unavailable; the "
                                            "verified template text is shown instead")
    attempts: list[dict] = Field(default_factory=list)


class Explanation(Strict):
    language: Language
    audience: Audience
    summary: str
    uncertainty_note: str | None
    reasons: list[Reason]
    limitations: str
    glossary: list[str]
    text: str = Field(description="The whole explanation as display text")
    verified: bool | None = Field(description="Every claim passed the rule verifier (English); None for French, "
                                              "which is template-only")
    generator: Generator


class Heatmap(Strict):
    png_base64: str
    caption: str


class Versions(Strict):
    service: str
    contract: str
    bundle_id: str
    model_id: str
    weights_sha256_16: str
    feature_version: str
    phrase_bank: str
    llm_input: str
    explanation_module: str
    operating_point: dict


class Audit(Strict):
    """For logging and quality assurance only: never shown to clinicians or patients."""
    p_malignant: float = Field(description="Calibrated, 8-view probability")
    p_melanoma: float | None
    entropy: float
    surrogate_agrees: bool
    concept_share_band: str | None
    timings_ms: dict


class DataUse(Strict):
    image_stored: bool
    eligible_for_training: bool


class PredictResponse(Strict):
    contract_version: str
    request_id: str
    client_request_id: str | None
    created_at: datetime
    prediction: Prediction
    review: Review
    scope: Scope
    explanation: Explanation
    heatmap: Heatmap | None
    versions: Versions
    audit: Audit
    data: DataUse


# ------------------------------------------------------------------------------------------------ data loop
class ReasonRating(Strict):
    feature_id: str
    rating: Literal["agree", "disagree", "unsure"]


class FeedbackRequest(Strict):
    request_id: str
    reasons: list[ReasonRating] = Field(default_factory=list)
    explanation_helpful: bool | None = None
    clinician_decision: Literal["biopsy", "excision", "refer", "monitor", "reassure", "other"] | None = None
    clinician_impression: Literal["malignant", "benign", "unsure"] | None = None
    comment: str | None = Field(None, max_length=1000, description="Free text; must not contain patient identifiers")


class OutcomeRequest(Strict):
    request_id: str | None = Field(None, description="Link to one prediction...")
    lesion_ref: str | None = Field(None, max_length=128, description="...or to every prediction of this lesion")
    malignant: bool = Field(description="Histopathology result: malignant or not")
    category: Literal["melanoma", "bcc", "scc", "other_malignant", "nevus", "seborrheic_keratosis", "other_benign"]
    diagnosis_text: str | None = Field(None, max_length=200)
    source: Literal["histopathology", "clinical_follow_up"] = "histopathology"
    report_date: date | None = None


class Ack(Strict):
    ok: bool
    linked_predictions: int = 0


class Health(Strict):
    status: Literal["ok", "loading", "error"]
    contract_version: str
    service_version: str
    bundle_id: str | None
    device: str | None
    llm_chain: list[dict] = Field(description="Language-model chain in order; 'status' says whether each endpoint "
                                             "serves its configured model (ok, model_not_served, unreachable, not_checked)")
    detail: str | None = None
