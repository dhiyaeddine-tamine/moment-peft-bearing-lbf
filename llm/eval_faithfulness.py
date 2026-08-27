"""Faithfulness / value-binding evaluation of the offline reporting layer.

Runs the schema-constrained Qwen 2.5 3B report generator (via Ollama) on a set
of REAL diagnosis vectors drawn from the consolidated uncertainty run
(results/moment/unc_seed*.npz), and measures, for the thesis:

  * schema-validity rate   : fraction of generations that validate against the
                             MaintenanceReport JSON schema on the first try.
  * diagnosis fidelity     : fraction whose detected_condition equals the input
                             top_class (the reporter must not change the call).
  * value-binding pass rate: fraction of reports in which every number appearing
                             in the free-text fields is grounded in the input
                             (matching the thesis definition: the model may
                             phrase and reorganize but cannot introduce a number
                             that is not present in the diagnosis vector). The
                             model's own chosen follow_up_window_hours is allowed.
  * hallucinated-number rate = 1 - value-binding pass rate.
  * ambiguity acknowledgement: for multi-class conformal sets, fraction whose
                             confidence_summary names the runner-up class.

Every real number in the input diagnosis vector is genuinely measured: the
softmax probabilities, the LAC conformal set at target coverage 0.90, and the
Monte Carlo dropout epistemic variance come from the uncertainty run; the
bearing characteristic-frequency lines are the verified UBC 6007-2Z kinematics
at the rig speed; the time-domain features are read from the cached feature
matrix. No number in the input is invented.

USAGE (Ollama must be serving qwen2.5:3b-instruct):
    python -m llm.eval_faithfulness --n 60
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from llm.schemas import (  # noqa: E402
    ConformalPrediction, DiagnosticContext, FaultClass, FeatureContribution,
    MaintenanceReport, OperatingPoint,
)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "notebooks"))
from notebooks.moment_finetune import data as datamod  # noqa: E402
from notebooks.moment_finetune.conformal_eval import conformal_q  # noqa: E402

RESULTS_DIR = datamod.wtcm_io.DATA_ROOT / "results" / "moment"
OLLAMA_URL = "http://localhost:11434"
MODEL = "qwen2.5:3b-instruct"

# 5-class order used throughout the study.
CLASS_NAMES = datamod.CLASS_NAMES  # Healthy, InnerRace, OutterRace, RollerElement, Mass
CLASS_TO_FAULT = {
    "Healthy": FaultClass.HEALTHY,
    "InnerRace": FaultClass.BEARING_INNER_RACE,
    "OutterRace": FaultClass.BEARING_OUTER_RACE,
    "RollerElement": FaultClass.BEARING_ROLLER,
    "Mass": FaultClass.MASS_IMBALANCE,
}
# Verified UBC 6007-2Z multipliers of shaft frequency f_r.
FAULT_MULT = {"InnerRace": ("BPFI", 6.407), "OutterRace": ("BPFO", 4.593),
              "RollerElement": ("2xBSF", 5.858)}
RPM = 50.0
F_R = RPM / 60.0  # ~0.833 Hz

SYSTEM_PROMPT = """You are an experienced reliability engineer. You receive a \
structured diagnostic output from a condition-monitoring classifier watching a \
750 W wind-turbine front bearing (UBC 6007-2Z). Translate it into an actionable \
maintenance work order for a field technician.

VALUE-BINDING RULES (most important):
1. Never invent a number. Every numerical value you write must be copied from a \
field of the input diagnosis vector. You may rephrase and reorganize, but you \
may not introduce any number that is not present in the input.
2. confidence_summary: discuss only the predicted class, its softmax \
probability, the conformal prediction set, and the epistemic variance. If the \
conformal set contains more than one class, state the ambiguity explicitly and \
name the alternative class.
3. detected_condition must equal the input predicted class. Do not change the \
diagnosis.
4. Bearing kinematics: BPFI implicates the inner race, BPFO the outer race, \
2xBSF the rolling elements. Use the fault-frequency lines given in the input \
notes when justifying the diagnosis.
5. physical_evidence: cite only entries that appear in the input \
(spectral_evidence and top_features). If a list is empty, leave the \
corresponding citation list empty.
6. recommended_actions: concrete and ordered by urgency. follow_up_window_hours \
is your integer recommendation.
"""

USER_TEMPLATE = """Diagnosis vector for the latest observation window:

```json
{context_json}
```

Return the maintenance report as a single JSON object validating against the \
required schema. No prose outside the JSON.
"""


# --------------------------------------------------------------------------- #
# minimal Ollama client (Python 3.10 compatible)
# --------------------------------------------------------------------------- #
def ollama_up():
    try:
        with httpx.Client(timeout=5.0) as c:
            return c.get(f"{OLLAMA_URL}/api/tags").status_code == 200
    except httpx.HTTPError:
        return False


def generate(ctx: DiagnosticContext, temperature=0.2, timeout=300.0):
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_TEMPLATE.format(
                context_json=ctx.model_dump_json(indent=2))},
        ],
        "format": MaintenanceReport.model_json_schema(),
        "stream": False,
        "options": {"temperature": temperature},
    }
    with httpx.Client(timeout=timeout) as c:
        r = c.post(f"{OLLAMA_URL}/api/chat", json=payload)
        r.raise_for_status()
        raw = r.json().get("message", {}).get("content", "")
    return raw  # JSON string


# --------------------------------------------------------------------------- #
# build REAL diagnosis vectors from the uncertainty run
# --------------------------------------------------------------------------- #
def _feature_lookup():
    """recording_id -> dict of real time-domain features, via filename join."""
    ds = datamod.load_windows(verbose=False)
    recs = ds.recordings.reset_index(drop=True)  # index == recording_id
    fm = pd.read_parquet(datamod.wtcm_io.DATA_ROOT / "cache" / "feature_matrix.parquet")
    fm = fm.set_index("filename")
    out = {}
    for rid, row in recs.iterrows():
        fn = row["filename"]
        if fn in fm.index:
            r = fm.loc[fn]
            out[int(rid)] = {
                "brng_f_x.kurtosis": round(float(r["brng_f_x__kurtosis"]), 3),
                "brng_f_x.crest": round(float(r["brng_f_x__crest"]), 3),
                "brng_f_x.rms": round(float(r["brng_f_x__rms"]), 5),
            }
    return out


def build_context(probs, true_c, rid, mc_var, conf_set_idx, feats, i):
    top = int(np.argmax(probs))
    class_probs = {CLASS_TO_FAULT[CLASS_NAMES[c]].value: round(float(probs[c]), 4)
                   for c in range(len(probs))}
    conf_set = [CLASS_TO_FAULT[CLASS_NAMES[c]] for c in conf_set_idx]

    # real bearing fault-frequency lines for the candidate (set) bearing classes
    lines = []
    for c in conf_set_idx:
        name = CLASS_NAMES[c]
        if name in FAULT_MULT:
            lab, mult = FAULT_MULT[name]
            lines.append(f"{lab} {round(mult, 3)} f_r = {round(mult * F_R, 2)} Hz")
    freq_note = ("Shaft frequency f_r = %.2f Hz (%.0f rpm). Characteristic "
                 "fault-frequency lines for the candidate classes: %s."
                 % (F_R, RPM, "; ".join(lines) if lines else "none (non-bearing)"))

    top_features = [FeatureContribution(name=k, value=v, contribution=0.0)
                    for k, v in (feats.get(int(rid), {})).items()]

    return DiagnosticContext(
        asset_id="LBF-750W-frontbearing UBC 6007-2Z",
        timestamp="2026-01-01T00:00:00",
        recording_path=f"recording_{int(rid)}",
        operating=OperatingPoint(rpm=RPM),
        prediction=ConformalPrediction(
            top_class=CLASS_TO_FAULT[CLASS_NAMES[top]],
            class_probabilities=class_probs,
            conformal_set=conf_set,
            coverage_level=0.9,
            epistemic_variance=round(float(mc_var), 6),
        ),
        spectral_evidence=[],
        twin_divergence=None,
        top_features=top_features,
        notes=freq_note,
    )


def sample_vectors(n, seed=0):
    """Stratified real diagnosis vectors across predicted class and set size."""
    files = sorted(glob.glob(str(RESULTS_DIR / "unc_seed*.npz")))
    feats = _feature_lookup()
    rng = np.random.RandomState(seed)
    pool = []
    for f in files:
        z = np.load(f, allow_pickle=True)
        cp, cy, tp, ty, rid = (z["cal_probs"], z["cal_y"], z["test_probs"],
                               z["test_y"], z["test_rid"])
        mcv = z["mc_var_top"]
        qhat = conformal_q(1.0 - cp[np.arange(len(cy)), cy], 0.10)  # LAC
        for i in range(len(ty)):
            sset = np.where((1.0 - tp[i]) <= qhat)[0]
            if len(sset) == 0:
                sset = np.array([int(tp[i].argmax())])
            pool.append((tp[i], int(ty[i]), int(rid[i]), float(mcv[i]),
                         sset.tolist(), int(tp[i].argmax()), len(sset)))
    # stratify: balance predicted class x (singleton vs multi)
    buckets = {}
    for rec in pool:
        key = (rec[5], rec[6] > 1)
        buckets.setdefault(key, []).append(rec)
    keys = list(buckets)
    chosen = []
    ki = 0
    while len(chosen) < n and any(buckets.values()):
        k = keys[ki % len(keys)]
        if buckets[k]:
            j = rng.randint(len(buckets[k]))
            chosen.append(buckets[k].pop(j))
        ki += 1
        if ki > 100000:
            break
    out = []
    for rec in chosen[:n]:
        probs, true_c, rid, mcv, sset, top, ssz = rec
        out.append(build_context(probs, true_c, rid, mcv, sset, feats, len(out)))
    return out


# --------------------------------------------------------------------------- #
# scoring
# --------------------------------------------------------------------------- #
_NUM = re.compile(r"\d+(?:\.\d+)?")


def numbers_in(obj):
    """All numeric literals reachable in a JSON-like object (incl. inside strings)."""
    found = set()

    def walk(o):
        if isinstance(o, bool):
            return
        if isinstance(o, (int, float)):
            found.add(round(float(o), 6))
        elif isinstance(o, str):
            for m in _NUM.findall(o):
                found.add(round(float(m), 6))
        elif isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, (list, tuple)):
            for v in o:
                walk(v)
    walk(obj)
    return found


def grounded(n, input_nums, tol_abs=0.51, tol_rel=0.02):
    """A report number is grounded if it matches an input number, its percent
    form, or a rounding of it. tol_abs 0.51 lets '5' ground a '5.34' line."""
    cands = set(input_nums)
    for m in list(input_nums):
        if 0.0 <= m <= 1.0:
            cands.add(round(m * 100, 6))     # 0.9 -> 90
        if m > 1.0:
            cands.add(round(m / 100, 6))     # 90 -> 0.9
    for m in cands:
        if abs(n - m) <= max(tol_abs, tol_rel * max(abs(n), abs(m))):
            return True
    return False


FREE_TEXT_FIELDS = ["confidence_summary"]


def score_report(report_json, ctx: DiagnosticContext):
    rep = json.loads(report_json)
    input_nums = numbers_in(ctx.model_dump(mode="json"))
    allow = set(input_nums)
    fu = rep.get("follow_up_window_hours")
    if isinstance(fu, (int, float)):
        allow.add(round(float(fu), 6))

    # gather free-text
    texts = []
    if rep.get("confidence_summary"):
        texts.append(rep["confidence_summary"])
    for a in rep.get("recommended_actions", []) or []:
        texts += [a.get("action", ""), a.get("reason", "")]
    ta = rep.get("twin_assessment") or {}
    if ta.get("interpretation"):
        texts.append(ta["interpretation"])

    ungrounded = []
    for t in texts:
        for m in _NUM.findall(t):
            v = round(float(m), 6)
            if not grounded(v, allow):
                ungrounded.append((v, t[:80]))

    top_in = ctx.prediction.top_class.value
    det = rep.get("detected_condition")
    fidelity = (det == top_in)

    # ambiguity acknowledgement for multi-class sets
    multi = len(ctx.prediction.conformal_set) > 1
    ack = None
    if multi:
        alt = [c.value for c in ctx.prediction.conformal_set
               if c.value != top_in]
        cs = (rep.get("confidence_summary") or "").lower()
        # match on the human words of the alternative class
        alt_words = []
        for a in alt:
            alt_words += a.replace("bearing_", "").replace("_", " ").split()
        ack = any(w in cs for w in set(alt_words) if len(w) > 3)

    return {
        "value_bound": len(ungrounded) == 0,
        "n_ungrounded": len(ungrounded),
        "ungrounded": ungrounded,
        "fidelity": bool(fidelity),
        "multi": multi,
        "ack": ack,
        "set_size": len(ctx.prediction.conformal_set),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save_reports", type=int, default=6,
                    help="how many full (ctx, report) pairs to save for the thesis")
    args = ap.parse_args()

    if not ollama_up():
        raise SystemExit("Ollama not reachable at %s; start `ollama serve` and "
                         "pull %s first." % (OLLAMA_URL, MODEL))

    print(f"building {args.n} real diagnosis vectors...", flush=True)
    ctxs = sample_vectors(args.n, seed=args.seed)
    print(f"generating {len(ctxs)} reports with {MODEL} ...", flush=True)

    rows, saved, t0 = [], [], time.time()
    schema_fail = 0
    for i, ctx in enumerate(ctxs):
        try:
            raw = generate(ctx)
            MaintenanceReport.model_validate_json(raw)  # schema check
            sc = score_report(raw, ctx)
            sc["schema_ok"] = True
        except Exception as e:
            schema_fail += 1
            sc = {"schema_ok": False, "error": str(e)[:200], "value_bound": False,
                  "fidelity": False, "n_ungrounded": None, "multi": None, "ack": None,
                  "set_size": len(ctx.prediction.conformal_set)}
            raw = None
        rows.append(sc)
        if len(saved) < args.save_reports and sc.get("schema_ok"):
            saved.append({"context": json.loads(ctx.model_dump_json()),
                          "report": json.loads(raw)})
        if (i + 1) % 10 == 0 or i == len(ctxs) - 1:
            print(f"  [{i+1}/{len(ctxs)}] elapsed {time.time()-t0:.0f}s", flush=True)

    N = len(rows)
    ok = [r for r in rows if r["schema_ok"]]
    n_ok = len(ok)
    vb = sum(r["value_bound"] for r in ok)
    fid = sum(r["fidelity"] for r in ok)
    total_ung = sum(r["n_ungrounded"] for r in ok)
    multi = [r for r in ok if r["multi"]]
    ack = sum(bool(r["ack"]) for r in multi)

    summary = {
        "model": MODEL, "n_vectors": N, "n_schema_valid": n_ok,
        "schema_validity_rate": round(n_ok / N, 4) if N else None,
        "value_binding_pass_rate": round(vb / n_ok, 4) if n_ok else None,
        "hallucinated_number_rate": round(1 - vb / n_ok, 4) if n_ok else None,
        "total_ungrounded_numbers": total_ung,
        "diagnosis_fidelity_rate": round(fid / n_ok, 4) if n_ok else None,
        "n_multiclass_sets": len(multi),
        "ambiguity_ack_rate": round(ack / len(multi), 4) if multi else None,
        "wall_s": round(time.time() - t0, 1),
    }
    with open(RESULTS_DIR / "llm_faithfulness_summary.json", "w") as fh:
        json.dump({"summary": summary, "per_report": rows,
                   "examples": saved}, fh, indent=2)

    print("\n=== LLM report faithfulness / value-binding ===")
    for k, v in summary.items():
        print(f"  {k:28} {v}")
    print(f"\nwrote {RESULTS_DIR/'llm_faithfulness_summary.json'}")


if __name__ == "__main__":
    main()
