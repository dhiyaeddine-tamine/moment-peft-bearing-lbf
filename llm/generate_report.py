"""
Convert a DiagnosticContext into a MaintenanceReport via local LLM.

The LLM is the *translation layer*: PI-LSTM does the diagnosis, the LLM
turns the structured numerical output into an actionable report. The LLM
never sees raw vibration; it sees only what DiagnosticContext exposes.
"""
from __future__ import annotations

from .ollama_client import chat_structured
from .schemas import DiagnosticContext, MaintenanceReport

DEFAULT_MODEL = "qwen2.5:3b-instruct"

SYSTEM_PROMPT = """You are an experienced reliability engineer at a Sonatrach \
petrochemical facility. You receive structured diagnostic outputs from a \
physics-informed LSTM monitoring a small wind turbine that supplies captive \
power. Your job is to translate these outputs into an actionable maintenance \
report for a field technician.

FIELD-PROVENANCE RULES (these are the most important rules):
- physical_evidence.spectral_citations: each entry's frequency_hz, amplitude, \
and matched_label MUST be copied verbatim from one entry of \
DiagnosticContext.spectral_evidence. Never combine a frequency from one peak \
with an amplitude from another. Never use a feature value here.
- physical_evidence.feature_citations: each entry's feature_name, value, and \
contribution MUST be copied verbatim from one entry of \
DiagnosticContext.top_features. Never invent feature names. Never put a \
spectral peak here.
- twin_assessment: set twin_used=true iff DiagnosticContext.twin_divergence \
is non-null in the input. When twin_used is true, copy divergent_channels, \
residual_rms, and threshold_exceeded VERBATIM from the input, and write a \
one-sentence interpretation linking the divergent channels to the detected \
condition. When twin_used is false, leave divergent_channels empty, the two \
numerical fields null, and set interpretation to "Digital twin output not \
available for this window." Never put twin information in confidence_summary.
- confidence_summary: discuss the conformal set and epistemic_variance only. \
If the conformal set has more than one class, acknowledge the ambiguity \
explicitly.

GENERAL RULES:
1. Never invent numbers. Every numerical claim in the report must trace to \
a specific input field.
2. Bearing kinematics: a peak whose matched_label contains 'BPFO' implicates \
the outer race; 'BPFI' the inner race; 'BSF' the rolling elements; 'FTF' \
the cage. Use these mappings in recommended_actions.reason.
3. recommended_actions: ordered by urgency, concrete enough that a \
technician can act without further interpretation.
4. spare_parts: only items clearly implicated by the detected condition. \
Empty list is acceptable.
5. follow_up_window_hours: integer. Tighter for urgent, wider for watch.

Cite EVERY relevant peak from spectral_evidence (including harmonics) in \
spectral_citations. Cite the top three top_features entries in \
feature_citations.
"""

USER_TEMPLATE = """Diagnostic context for the latest observation window:

```json
{context_json}
```

Return the maintenance report as a single JSON object that validates \
against the required schema. No prose outside the JSON.
"""


def generate_report(
    ctx: DiagnosticContext,
    model: str = DEFAULT_MODEL,
    temperature: float = 0.2,
) -> MaintenanceReport:
    user = USER_TEMPLATE.format(context_json=ctx.model_dump_json(indent=2))
    return chat_structured(
        model=model,
        system=SYSTEM_PROMPT,
        user=user,
        schema=MaintenanceReport,
        temperature=temperature,
    )
