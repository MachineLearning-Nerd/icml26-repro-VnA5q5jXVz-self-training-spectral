#!/usr/bin/env python3
"""Validate the committed evidence for the three scoped linear claims."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def sha256(relative: str) -> str:
    return hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()


def main() -> None:
    result = json.loads((ROOT / "outputs/independent_verification.json").read_text())
    source = json.loads((ROOT / "sources.json").read_text())
    require(result["paper"] == "VnA5q5jXVz", "wrong verification paper")
    require(source["openreview_id"] == result["paper"], "source/result identity mismatch")
    require(source["implementation"].startswith("clean-room"), "implementation provenance changed")
    require(sha256(source["active_tex"]) == source["active_tex_sha256"], "source TeX hash mismatch")
    require(
        result["protocol"] == {
            "n": 500,
            "p": 1000,
            "trials_per_spike": 10,
            "iterations": 15,
            "noise_std": 1.0,
            "source_scope": "Appendix spiked-covariance protocol; clean-room minimum-norm projections",
        },
        "wrong or reduced-scale protocol",
    )

    audit = result["claim_1_deterministic_recursion"]
    require(audit["cells"] == 200000, "deterministic audit cell count changed")
    require(audit["max_recurrence_vs_closed_form_error"] < 1e-10, "recursion audit failed")
    for key in (
        "bias_monotonicity_violations",
        "convergence_condition_violations",
        "strong_to_weak_survival_violations",
    ):
        require(audit[key] == 0, f"theory invariant failed: {key}")
    require(audit["no_signal_geometric_control_max_error"] < 1e-12, "no-signal control failed")
    require(audit["isotropic_increment_sign_changes"] == 0, "isotropic control failed")

    expected_stops = {"5": 1, "25": 2, "100": 3}
    early_stopping = result["claim_2_early_stopping"]
    for spike, expected in expected_stops.items():
        claim = early_stopping[spike]
        require(
            claim["theory_argmin"] == expected == claim["population_argmin"],
            f"early-stop mismatch for spike {spike}",
        )
        require(
            claim["trajectory_correlation"] > 0.999
            and claim["heldout_trajectory_correlation"] > 0.999,
            f"trajectory agreement failed for spike {spike}",
        )

    spectral = result["claim_3_spectral_filter"]
    require(spectral["trials"] == 40 and spectral["iterations"] == 10, "spectral protocol changed")
    require(spectral["strict_observed_ordering"], "strong-to-weak ordering failed")
    require(spectral["log_absolute_retention_correlation"] > 0.99, "spectral agreement failed")

    rows = list(csv.DictReader((ROOT / "outputs/risk_trajectories.csv").open(newline="")))
    require(len(rows) == 48, "risk trajectory row count changed")
    require(
        result["artifacts"]["risk_trajectories_csv"] == "outputs/risk_trajectories.csv",
        "risk artifact path changed",
    )
    require(
        result["artifacts"]["sha256"] == sha256("outputs/risk_trajectories.csv"),
        "risk artifact hash mismatch",
    )

    claims = {
        "claim_1_deterministic_recursion": {
            "status": "VERIFIED_SCOPED",
            "evidence": "200,000 scalar cells plus independent convolution and controls",
        },
        "claim_2_early_stopping": {
            "status": "VERIFIED_SCOPED",
            "evidence": "paper-scale finite simulation agrees with theory for three spikes",
        },
        "claim_3_spectral_filter": {
            "status": "VERIFIED_SCOPED",
            "evidence": "independent four-spike random-projection simulation",
        },
        "claim_4_iterated_gcv": {
            "status": "NOT_REPRODUCED",
            "evidence": None,
        },
        "claim_5_resnet50_cifar10": {
            "status": "NOT_REPRODUCED",
            "evidence": None,
        },
    }
    payload = {
        "paper": "VnA5q5jXVz",
        "gate_version": "scoped-v2",
        "status": "SCOPED_PASS",
        "strict_status": "NOT_READY",
        "claims": claims,
        "controls": {
            "no_signal_geometric": True,
            "isotropic_no_u_shape": True,
            "qr_projection_and_interpolation": True,
        },
        "evidence": {
            "verification_json_sha256": sha256("outputs/independent_verification.json"),
            "risk_trajectories_sha256": sha256("outputs/risk_trajectories.csv"),
            "source_tex_sha256": source["active_tex_sha256"],
        },
        "score_forecast": None,
    }
    (ROOT / "outputs/CUMULATIVE_SCIENCE_GATE.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
