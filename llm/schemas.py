"""
Pydantic schemas for the LLM diagnostic-report layer.

Two halves:

  DiagnosticContext   – structured INPUT to the LLM. Everything the LLM is
                        allowed to reason about must come from this object.
                        It is what the PI-LSTM + UQ + twin pipeline emits per
                        inference window.

  MaintenanceReport   – structured OUTPUT the LLM is required to fill.
                        Forced via Ollama's JSON-schema mode so we never have
                        to parse free-form prose.

Fault classes mirror notebooks/wtcm_io.py:CONDITIONS so a real PI-LSTM head
can map its softmax keys directly into FaultClass values.
"""
from __future__ import annotations

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Shared enums
# ---------------------------------------------------------------------------

class FaultClass(str, Enum):
    HEALTHY = "healthy"
    AERO_IMBALANCE = "aerodynamic_imbalance"
    MASS_IMBALANCE = "mass_imbalance"
    BEARING_INNER_RACE = "bearing_inner_race"
    BEARING_OUTER_RACE = "bearing_outer_race"
    BEARING_ROLLER = "bearing_roller_element"
    BEARING_COMPOUND = "bearing_inner_race_with_mass_imbalance"


class Urgency(str, Enum):
    INFO = "info"
    WATCH = "watch"
    PLAN_INTERVENTION = "plan_intervention"
    URGENT = "urgent"


# ---------------------------------------------------------------------------
# DiagnosticContext (input)
# ---------------------------------------------------------------------------

class OperatingPoint(BaseModel):
    rpm: float | None = None
    wind_speed_ms: float | None = None
    ambient_temp_c: float | None = None
    bearing_temp_front_c: float | None = None
    bearing_temp_rear_c: float | None = None
    power_w: float | None = None


class SpectralPeak(BaseModel):
    frequency_hz: float
    amplitude: float
    matches_fault_freq: list[str] = Field(
        default_factory=list,
        description=(
            "Symbolic match against bearing kinematics, e.g. "
            "'BPFO@1.001x', 'BPFI@2.00x (harmonic)', 'shaft_1x@1.00x'."
        ),
    )


class ConformalPrediction(BaseModel):
    top_class: FaultClass
    class_probabilities: dict[str, float]
    conformal_set: list[FaultClass] = Field(
        description="Classes inside the conformal prediction set at coverage_level."
    )
    coverage_level: float = 0.9
    epistemic_variance: float = Field(
        description="MC-Dropout variance on the top-class logit (or mean across classes)."
    )


class TwinDivergence(BaseModel):
    residual_rms: float
    divergent_channels: list[str]
    threshold_exceeded: bool


class FeatureContribution(BaseModel):
    name: str = Field(description="e.g. 'brng_f_z.kurtosis' or 'brng_f_y.envelope_BPFO_band'.")
    value: float
    contribution: float = Field(description="SHAP-style contribution to the top class.")


class DiagnosticContext(BaseModel):
    """Single source of truth handed to the LLM."""
    asset_id: str
    timestamp: datetime
    recording_path: str | None = None

    operating: OperatingPoint
    prediction: ConformalPrediction
    spectral_evidence: list[SpectralPeak]
    twin_divergence: TwinDivergence | None = None
    top_features: list[FeatureContribution]

    notes: str | None = None


# ---------------------------------------------------------------------------
# MaintenanceReport (output)
# ---------------------------------------------------------------------------

class SpectralCitation(BaseModel):
    """Citation of a peak from DiagnosticContext.spectral_evidence. Field-typed
    so the LLM cannot weld a feature value (e.g. kurtosis) onto a frequency
    label — the JSON-Schema enforcer rejects it before the response returns."""
    frequency_hz: float
    amplitude: float
    matched_label: str = Field(
        description="Symbolic match from spectral_evidence.matches_fault_freq, "
                    "e.g. 'BPFO@1.001x'. Must be copied verbatim from the input."
    )


class FeatureCitation(BaseModel):
    """Citation of one entry from DiagnosticContext.top_features."""
    feature_name: str
    value: float
    contribution: float


class PhysicalEvidence(BaseModel):
    spectral_citations: list[SpectralCitation] = Field(
        description="Drawn ONLY from DiagnosticContext.spectral_evidence."
    )
    feature_citations: list[FeatureCitation] = Field(
        description="Drawn ONLY from DiagnosticContext.top_features."
    )


class TwinAssessment(BaseModel):
    """Mirror of DiagnosticContext.twin_divergence with an interpretation.

    The slots mirror the input so the model copies values rather than choosing
    between a 'present' and 'absent' branch. twin_used is the gate."""
    twin_used: bool = Field(
        description="True iff DiagnosticContext.twin_divergence is non-null."
    )
    divergent_channels: list[str] = Field(
        default_factory=list,
        description="Verbatim copy of DiagnosticContext.twin_divergence.divergent_channels. "
                    "Empty when twin_used is false.",
    )
    residual_rms: float | None = Field(
        default=None,
        description="Verbatim copy of DiagnosticContext.twin_divergence.residual_rms. "
                    "Null when twin_used is false.",
    )
    threshold_exceeded: bool | None = Field(
        default=None,
        description="Verbatim copy of DiagnosticContext.twin_divergence.threshold_exceeded. "
                    "Null when twin_used is false.",
    )
    interpretation: str = Field(
        description=(
            "One sentence. When twin_used is true: link divergent_channels to "
            "the detected_condition. When false: 'Digital twin output not "
            "available for this window.'"
        )
    )


class RecommendedAction(BaseModel):
    action: str
    reason: str
    urgency: Urgency
    cited_sources: list[str] = Field(
        default_factory=list,
        description="RAG document IDs supporting this action; empty when RAG disabled.",
    )


class MaintenanceReport(BaseModel):
    asset_id: str
    report_timestamp: datetime
    detected_condition: FaultClass
    confidence_summary: str = Field(
        description=(
            "Plain-language summary of the conformal set + epistemic variance. "
            "Must reflect any ambiguity present in the prediction. Do NOT put "
            "twin-divergence information here — that goes in twin_assessment."
        )
    )
    physical_evidence: PhysicalEvidence
    twin_assessment: TwinAssessment
    recommended_actions: list[RecommendedAction]
    overall_urgency: Urgency
    spare_parts: list[str] = Field(default_factory=list)
    follow_up_window_hours: int | None = None
