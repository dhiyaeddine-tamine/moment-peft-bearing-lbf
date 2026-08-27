"""
Pre-built synthetic DiagnosticContexts — one per condition class.

These let the LLM layer be exercised end-to-end before the PI-LSTM stack
exists. Numbers are physically plausible for the LBF rig (750 W small HAWT,
shaft ~1500 rpm at moderate wind, 8-ball bearings) but not measured —
they're stand-ins for what the trained pipeline will emit.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Callable

from .schemas import (
    ConformalPrediction,
    DiagnosticContext,
    FaultClass,
    FeatureContribution,
    OperatingPoint,
    SpectralPeak,
    TwinDivergence,
)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def healthy_context() -> DiagnosticContext:
    """Steady operation, clean spectrum, no fault-frequency matches."""
    return DiagnosticContext(
        asset_id="LBF-rig-001",
        timestamp=_now(),
        recording_path="Healthy/2018_05_22_103015.mat",
        operating=OperatingPoint(
            rpm=1485.0, wind_speed_ms=6.2, ambient_temp_c=21.4,
            bearing_temp_front_c=34.8, bearing_temp_rear_c=33.5, power_w=395.0,
        ),
        prediction=ConformalPrediction(
            top_class=FaultClass.HEALTHY,
            class_probabilities={
                "healthy": 0.94, "aerodynamic_imbalance": 0.03,
                "mass_imbalance": 0.02, "bearing_outer_race": 0.01,
            },
            conformal_set=[FaultClass.HEALTHY],
            coverage_level=0.9,
            epistemic_variance=0.011,
        ),
        spectral_evidence=[
            SpectralPeak(frequency_hz=24.75, amplitude=0.009,
                         matches_fault_freq=["shaft_1x@1.00x"]),
            SpectralPeak(frequency_hz=49.50, amplitude=0.004,
                         matches_fault_freq=["shaft_2x@1.00x"]),
        ],
        twin_divergence=TwinDivergence(
            residual_rms=0.008, divergent_channels=[], threshold_exceeded=False,
        ),
        top_features=[
            FeatureContribution(name="brng_f_z.kurtosis", value=3.04, contribution=0.18),
            FeatureContribution(name="brng_f_z.rms",       value=0.012, contribution=0.14),
            FeatureContribution(name="brng_f_y.crest",     value=3.21, contribution=0.10),
        ],
        notes="Baseline operation, no anomaly indicators above watch threshold.",
    )


def outer_race_context() -> DiagnosticContext:
    """Outer-race fault: BPFO peaks + harmonics, twin divergence on front bearing."""
    return DiagnosticContext(
        asset_id="LBF-rig-001",
        timestamp=_now(),
        recording_path="Bearing/OutterRace/2018_06_12_141530.mat",
        operating=OperatingPoint(
            rpm=1502.4, wind_speed_ms=6.8, ambient_temp_c=22.1,
            bearing_temp_front_c=41.7, bearing_temp_rear_c=38.2, power_w=410.0,
        ),
        prediction=ConformalPrediction(
            top_class=FaultClass.BEARING_OUTER_RACE,
            class_probabilities={
                "healthy": 0.04, "bearing_outer_race": 0.71,
                "bearing_inner_race": 0.18, "bearing_roller_element": 0.05,
                "mass_imbalance": 0.02,
            },
            conformal_set=[FaultClass.BEARING_OUTER_RACE,
                           FaultClass.BEARING_INNER_RACE],
            coverage_level=0.9,
            epistemic_variance=0.038,
        ),
        spectral_evidence=[
            SpectralPeak(frequency_hz=25.04, amplitude=0.012,
                         matches_fault_freq=["shaft_1x@1.00x"]),
            SpectralPeak(frequency_hz=76.31, amplitude=0.087,
                         matches_fault_freq=["BPFO@1.001x"]),
            SpectralPeak(frequency_hz=152.6, amplitude=0.041,
                         matches_fault_freq=["BPFO@2.00x (harmonic)"]),
            SpectralPeak(frequency_hz=228.9, amplitude=0.019,
                         matches_fault_freq=["BPFO@3.00x (harmonic)"]),
        ],
        twin_divergence=TwinDivergence(
            residual_rms=0.043,
            divergent_channels=["brng_f_z", "brng_f_y"],
            threshold_exceeded=True,
        ),
        top_features=[
            FeatureContribution(name="brng_f_z.kurtosis", value=8.74, contribution=0.31),
            FeatureContribution(name="brng_f_z.crest",    value=6.12, contribution=0.22),
            FeatureContribution(name="brng_f_y.envelope_BPFO_band",
                                value=0.087, contribution=0.19),
            FeatureContribution(name="tmp_brng_f", value=41.7, contribution=0.11),
        ],
        notes="Front bearing housing radial channel showing clear BPFO modulation.",
    )


def inner_race_context() -> DiagnosticContext:
    """Inner-race fault: BPFI peaks dominate, sidebands at shaft freq."""
    return DiagnosticContext(
        asset_id="LBF-rig-001",
        timestamp=_now(),
        recording_path="Bearing/InnerRace/2018_07_03_092212.mat",
        operating=OperatingPoint(
            rpm=1496.8, wind_speed_ms=6.5, ambient_temp_c=23.6,
            bearing_temp_front_c=44.2, bearing_temp_rear_c=39.1, power_w=405.0,
        ),
        prediction=ConformalPrediction(
            top_class=FaultClass.BEARING_INNER_RACE,
            class_probabilities={
                "healthy": 0.03, "bearing_inner_race": 0.68,
                "bearing_outer_race": 0.21, "bearing_roller_element": 0.06,
                "mass_imbalance": 0.02,
            },
            conformal_set=[FaultClass.BEARING_INNER_RACE,
                           FaultClass.BEARING_OUTER_RACE],
            coverage_level=0.9,
            epistemic_variance=0.045,
        ),
        spectral_evidence=[
            SpectralPeak(frequency_hz=24.95, amplitude=0.011,
                         matches_fault_freq=["shaft_1x@1.00x"]),
            SpectralPeak(frequency_hz=124.6, amplitude=0.094,
                         matches_fault_freq=["BPFI@1.000x"]),
            SpectralPeak(frequency_hz=99.65, amplitude=0.038,
                         matches_fault_freq=["BPFI-shaft_1x sideband"]),
            SpectralPeak(frequency_hz=149.5, amplitude=0.036,
                         matches_fault_freq=["BPFI+shaft_1x sideband"]),
            SpectralPeak(frequency_hz=249.2, amplitude=0.022,
                         matches_fault_freq=["BPFI@2.00x (harmonic)"]),
        ],
        twin_divergence=TwinDivergence(
            residual_rms=0.038,
            divergent_channels=["brng_f_x", "brng_f_z"],
            threshold_exceeded=True,
        ),
        top_features=[
            FeatureContribution(name="brng_f_z.kurtosis", value=9.21, contribution=0.34),
            FeatureContribution(name="brng_f_z.envelope_BPFI_band",
                                value=0.094, contribution=0.27),
            FeatureContribution(name="brng_f_z.crest", value=6.45, contribution=0.18),
            FeatureContribution(name="tmp_brng_f", value=44.2, contribution=0.09),
        ],
        notes="BPFI fundamental with shaft-rate sidebands — classic inner-race signature.",
    )


def aero_imbalance_context() -> DiagnosticContext:
    """5° pitch deviation: 1P/2P/3P harmonics on tower, no bearing-band activity."""
    return DiagnosticContext(
        asset_id="LBF-rig-001",
        timestamp=_now(),
        recording_path="5_Degrees/2018_08_18_111005.mat",
        operating=OperatingPoint(
            rpm=1478.0, wind_speed_ms=6.0, ambient_temp_c=20.8,
            bearing_temp_front_c=35.6, bearing_temp_rear_c=34.4, power_w=380.0,
        ),
        prediction=ConformalPrediction(
            top_class=FaultClass.AERO_IMBALANCE,
            class_probabilities={
                "healthy": 0.18, "aerodynamic_imbalance": 0.62,
                "mass_imbalance": 0.16, "bearing_outer_race": 0.04,
            },
            conformal_set=[FaultClass.AERO_IMBALANCE,
                           FaultClass.MASS_IMBALANCE,
                           FaultClass.HEALTHY],
            coverage_level=0.9,
            epistemic_variance=0.072,
        ),
        spectral_evidence=[
            SpectralPeak(frequency_hz=8.21, amplitude=0.054,
                         matches_fault_freq=["rotor_1P@1.00x"]),
            SpectralPeak(frequency_hz=16.42, amplitude=0.029,
                         matches_fault_freq=["rotor_2P@1.00x"]),
            SpectralPeak(frequency_hz=24.63, amplitude=0.018,
                         matches_fault_freq=["rotor_3P@1.00x"]),
        ],
        twin_divergence=None,
        top_features=[
            FeatureContribution(name="top_l_x.rms", value=0.054, contribution=0.28),
            FeatureContribution(name="Nacl_y.envelope_1P_band",
                                value=0.054, contribution=0.21),
            FeatureContribution(name="bot_f_x.rms", value=0.038, contribution=0.15),
        ],
        notes="Strong 1P content on tower bending channels, no bearing-band peaks. "
              "Conformal set spans aero/mass/healthy — separation is genuinely hard "
              "for low-amplitude pitch deviation.",
    )


SCENARIOS: dict[str, Callable[[], DiagnosticContext]] = {
    "Healthy operation": healthy_context,
    "Bearing — outer race fault": outer_race_context,
    "Bearing — inner race fault": inner_race_context,
    "Aerodynamic imbalance (5°)": aero_imbalance_context,
}


def list_scenarios() -> list[str]:
    return list(SCENARIOS.keys())
