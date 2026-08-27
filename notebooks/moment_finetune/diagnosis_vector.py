"""Extract ONE real diagnosis vector for the thesis LLM worked example.

The thesis (sec:llm-results) currently shows an *illustrative* work order built
from an invented diagnosis vector. This script finds a genuine test window whose
LAC conformal set (target coverage 0.90) is the ambiguous pair
{InnerRace, RollerElement}, and emits its real predicted class, softmax scores,
conformal set, and the bearing characteristic-frequency multipliers, so the
worked example can be relabelled as a real (not illustrative) diagnosis.

Bearing kinematics (UBC 6007-2Z, N=11 balls, d/D~0.166, negligible contact
angle), as multiples of shaft frequency f_r (verified in the writer brief):
    FTF 0.417, BPFO 4.593, BSF 2.929, 2*BSF 5.858, BPFI 6.407.
At the rig's ~50 rpm, f_r ~ 0.83 Hz.

USAGE:
    python -m notebooks.moment_finetune.diagnosis_vector
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import data as datamod
from .conformal_eval import conformal_q

RESULTS_DIR = datamod.wtcm_io.DATA_ROOT / "results" / "moment"
CLASS_NAMES = datamod.CLASS_NAMES

FAULT_FREQ_MULT = {"FTF": 0.417, "BPFO": 4.593, "BSF": 2.929,
                   "2xBSF": 5.858, "BPFI": 6.407}
F_R_HZ = 0.83  # ~50 rpm


def lac_set_for(probs_row, qhat):
    return [CLASS_NAMES[c] for c in range(len(probs_row))
            if (1.0 - probs_row[c]) <= qhat]


def main():
    z = np.load(RESULTS_DIR / "unc_seed0.npz", allow_pickle=True)
    cp, cy, tp, ty = z["cal_probs"], z["cal_y"], z["test_probs"], z["test_y"]
    rid = z["test_rid"]
    alpha = 0.10

    # LAC threshold from calibration
    idx = np.arange(len(cy))
    qhat = conformal_q(1.0 - cp[idx, cy], alpha)

    inner = CLASS_NAMES.index("InnerRace")
    roller = CLASS_NAMES.index("RollerElement")

    # candidate windows: true is inner or roller, top-1 is inner or roller,
    # and the LAC set is exactly {InnerRace, RollerElement}
    best = None
    for i in range(len(ty)):
        top = int(tp[i].argmax())
        if top not in (inner, roller):
            continue
        s = set(np.where((1.0 - tp[i]) <= qhat)[0].tolist())
        if s == {inner, roller}:
            conf = tp[i, top]
            # prefer a confident-but-ambiguous window (top prob 0.55-0.80)
            score = -abs(conf - 0.68)
            if best is None or score > best[0]:
                best = (score, i, top, conf)

    if best is None:
        raise SystemExit("no window with LAC set exactly {InnerRace, RollerElement}")

    _, i, top, conf = best
    probs = tp[i]
    true_c = int(ty[i])
    conf_set = lac_set_for(probs, qhat)

    vector = {
        "asset_id": "LBF-750W-frontbearing",
        "bearing": "UBC 6007-2Z (11 balls)",
        "true_class": CLASS_NAMES[true_c],
        "predicted_class": CLASS_NAMES[top],
        "softmax": {CLASS_NAMES[c]: round(float(probs[c]), 4) for c in range(len(probs))},
        "top1_confidence": round(float(conf), 4),
        "conformal_set_LAC_0.90": conf_set,
        "coverage_level": 0.90,
        "mc_epistemic_var_topclass": round(float(z["mc_var_top"][i]), 6),
        "fault_frequency_multipliers_of_fr": FAULT_FREQ_MULT,
        "f_r_hz_approx": F_R_HZ,
        "fault_frequencies_hz_approx": {k: round(v * F_R_HZ, 3)
                                        for k, v in FAULT_FREQ_MULT.items()},
        "note": ("Real window drawn from the seed-0 held-out test recordings; "
                 "conformal set computed by split LAC at target coverage 0.90. "
                 "The set widens along the physically predicted 2xBSF (5.86 f_r) "
                 "vs BPFI (6.41 f_r) confusion axis."),
        "source_recording_id": int(rid[i]),
    }
    out = RESULTS_DIR / "diagnosis_vector_real.json"
    with open(out, "w") as fh:
        json.dump(vector, fh, indent=2)

    print("=== REAL DIAGNOSIS VECTOR (thesis LLM worked example) ===")
    print(json.dumps(vector, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
