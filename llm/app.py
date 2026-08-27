"""
Streamlit UI for the LBF Wind Turbine Diagnostic Assistant.

Launch from the project root:

    cd <repository root>
    llm/.venv/bin/streamlit run llm/app.py

The UI lets you pick a synthetic DiagnosticContext (representing one PI-LSTM
inference window), inspect the structured input the LLM will see, and trigger
a report generation. The generated MaintenanceReport is rendered as cards
plus the raw JSON.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

# Streamlit puts the script's directory on sys.path, not the project root.
# Insert the project root so `import llm.*` resolves regardless of where
# `streamlit run` is invoked from.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st

from llm.generate_report import DEFAULT_MODEL, generate_report
from llm.ollama_client import health, list_models
from llm.scenarios import SCENARIOS, list_scenarios
from llm.schemas import Urgency

URGENCY_COLOR = {
    Urgency.INFO: "blue",
    Urgency.WATCH: "orange",
    Urgency.PLAN_INTERVENTION: "violet",
    Urgency.URGENT: "red",
}

URGENCY_LABEL = {
    Urgency.INFO: "INFO",
    Urgency.WATCH: "WATCH",
    Urgency.PLAN_INTERVENTION: "PLAN INTERVENTION",
    Urgency.URGENT: "URGENT",
}


st.set_page_config(
    page_title="LBF PdM Diagnostic Assistant",
    page_icon="WT",
    layout="wide",
)

st.title("Wind Turbine Diagnostic Assistant")
st.caption(
    "Fraunhofer LBF rig · PI-LSTM + UQ + Simulink twin → local LLM "
    "(Sonatrach captive-power scenario)"
)


# ---------- sidebar -------------------------------------------------------

with st.sidebar:
    st.header("Configuration")

    if not health():
        st.error("Ollama is not reachable on http://localhost:11434.")
        st.code("ollama serve", language="bash")
        st.stop()
    st.success("Ollama up")

    models = list_models()
    if not models:
        st.error("No local models. Pull one first:")
        st.code(f"ollama pull {DEFAULT_MODEL}", language="bash")
        st.stop()

    default_idx = models.index(DEFAULT_MODEL) if DEFAULT_MODEL in models else 0
    model = st.selectbox("Local model", models, index=default_idx)
    temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.05,
                            help="Lower = more deterministic, recommended for reports.")

    st.divider()
    st.header("Diagnostic input")
    scenario_name = st.selectbox(
        "Synthetic PI-LSTM window",
        list_scenarios(),
        help="Each scenario mimics one inference window the trained PI-LSTM "
             "stack would emit. Replace with real inference once it exists.",
    )

    st.divider()
    st.caption(
        "The LLM is the *translation layer*. It never sees raw vibration — "
        "it only sees the DiagnosticContext shown on the left, and is "
        "constrained by JSON Schema to copy values verbatim into the report."
    )


# ---------- input column --------------------------------------------------

ctx = SCENARIOS[scenario_name]()

left, right = st.columns([1, 1], gap="large")

with left:
    st.subheader("DiagnosticContext  ←  PI-LSTM stack")

    pred = ctx.prediction
    st.markdown(
        f"**Top class:** `{pred.top_class.value}` · "
        f"**Conformal set ({int(pred.coverage_level*100)}% cov):** "
        + ", ".join(f"`{c.value}`" for c in pred.conformal_set)
    )
    st.markdown(
        f"**Epistemic variance (MC-Dropout):** {pred.epistemic_variance:.3f}"
    )

    op = ctx.operating
    cols = st.columns(4)
    cols[0].metric("RPM", f"{op.rpm:.0f}" if op.rpm else "—")
    cols[1].metric("Wind", f"{op.wind_speed_ms:.1f} m/s" if op.wind_speed_ms else "—")
    cols[2].metric("Brng front", f"{op.bearing_temp_front_c:.1f} °C" if op.bearing_temp_front_c else "—")
    cols[3].metric("Power", f"{op.power_w:.0f} W" if op.power_w else "—")

    with st.expander("Spectral evidence", expanded=True):
        for p in ctx.spectral_evidence:
            label = ", ".join(p.matches_fault_freq) if p.matches_fault_freq else "—"
            st.markdown(f"- **{p.frequency_hz:.2f} Hz**  amp={p.amplitude:.4f}  →  `{label}`")

    with st.expander("Twin divergence"):
        if ctx.twin_divergence is None:
            st.markdown("_Twin output not available for this window._")
        else:
            td = ctx.twin_divergence
            flag = "🔴 exceeded" if td.threshold_exceeded else "🟢 within threshold"
            st.markdown(f"- residual RMS = `{td.residual_rms}`  ·  {flag}")
            if td.divergent_channels:
                st.markdown("- channels: " +
                            ", ".join(f"`{c}`" for c in td.divergent_channels))

    with st.expander("Top features (SHAP-style)"):
        for f in ctx.top_features:
            st.markdown(
                f"- `{f.name}` = {f.value:.4f}  ·  contribution {f.contribution:.2f}"
            )

    if ctx.notes:
        st.info(ctx.notes)

    with st.expander("Raw JSON"):
        st.json(ctx.model_dump(mode="json"))


# ---------- report column -------------------------------------------------

with right:
    st.subheader("MaintenanceReport  ←  LLM")

    if "report" not in st.session_state:
        st.session_state["report"] = None
        st.session_state["latency_s"] = None
        st.session_state["report_scenario"] = None

    if st.button("Generate report", type="primary", use_container_width=True):
        with st.spinner(f"Calling {model} (10–40 s on M3 8 GB)…"):
            t0 = time.perf_counter()
            try:
                report = generate_report(ctx, model=model, temperature=temperature)
            except Exception as e:
                st.error(f"Generation failed: {e}")
                st.stop()
            st.session_state["report"] = report
            st.session_state["latency_s"] = time.perf_counter() - t0
            st.session_state["report_scenario"] = scenario_name

    report = st.session_state["report"]

    if report is None:
        st.markdown(
            "_Click **Generate report** to translate the DiagnosticContext "
            "into a structured maintenance report._"
        )
    else:
        if st.session_state["report_scenario"] != scenario_name:
            st.warning(
                "Showing report for a previous scenario "
                f"(`{st.session_state['report_scenario']}`). "
                "Click *Generate report* to refresh."
            )

        st.caption(
            f"Generated by `{model}` in "
            f"{st.session_state['latency_s']:.1f} s"
        )

        urgency = report.overall_urgency
        st.markdown(
            f"### Detected: `{report.detected_condition.value}`  ·  "
            f":{URGENCY_COLOR[urgency]}[**{URGENCY_LABEL[urgency]}**]"
        )

        st.info(report.confidence_summary)

        st.markdown("**Spectral evidence cited**")
        if report.physical_evidence.spectral_citations:
            for sc in report.physical_evidence.spectral_citations:
                st.markdown(
                    f"- {sc.frequency_hz:.2f} Hz  ·  amp = {sc.amplitude:.4f}  "
                    f"·  match = `{sc.matched_label}`"
                )
        else:
            st.markdown("_(none)_")

        st.markdown("**Feature evidence cited**")
        if report.physical_evidence.feature_citations:
            for fc in report.physical_evidence.feature_citations:
                st.markdown(
                    f"- `{fc.feature_name}` = {fc.value:.4f}  "
                    f"·  contribution = {fc.contribution:.2f}"
                )
        else:
            st.markdown("_(none)_")

        st.markdown("**Digital twin assessment**")
        ta = report.twin_assessment
        if ta.twin_used:
            st.markdown(
                f"- divergent channels: " +
                (", ".join(f"`{c}`" for c in ta.divergent_channels) or "_none_")
            )
            st.markdown(f"- residual RMS = `{ta.residual_rms}`")
            st.markdown(f"- threshold exceeded: `{ta.threshold_exceeded}`")
        st.markdown(f"_{ta.interpretation}_")

        st.markdown("**Recommended actions**")
        for i, ra in enumerate(report.recommended_actions, 1):
            st.markdown(
                f"{i}. **{ra.action}**  "
                f":{URGENCY_COLOR[ra.urgency]}[_{URGENCY_LABEL[ra.urgency]}_]  \n"
                f"   {ra.reason}"
            )
            if ra.cited_sources:
                st.caption("sources: " +
                           ", ".join(f"`{s}`" for s in ra.cited_sources))

        bottom = st.columns(2)
        with bottom[0]:
            if report.spare_parts:
                st.markdown("**Spare parts**")
                for sp in report.spare_parts:
                    st.markdown(f"- {sp}")
            else:
                st.markdown("**Spare parts**  \n_none flagged_")
        with bottom[1]:
            if report.follow_up_window_hours is not None:
                st.metric("Follow-up window",
                          f"{report.follow_up_window_hours} h")

        with st.expander("Full JSON"):
            st.json(report.model_dump(mode="json"))
