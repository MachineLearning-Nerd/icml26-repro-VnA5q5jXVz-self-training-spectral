#!/usr/bin/env python3
"""Fail-closed local gate for a publication-queue candidate."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def digest(relative: str) -> str:
    return hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()


def main() -> None:
    subprocess.run([sys.executable, "repro/src/verify_igcv.py"], cwd=ROOT, check=True)
    producer = subprocess.run([sys.executable, "repro/src/verify_resnet_cifar10.py"], cwd=ROOT, check=False)
    checker = subprocess.run([sys.executable, "repro/src/check_claim5_output.py"], cwd=ROOT, check=False)
    require(producer.returncode == 0, "Claim 5 trajectory producer rejected its evidence")
    require(checker.returncode == 0, "independent Claim 5 checker rejected the trajectory")
    resnet = json.loads((ROOT / "outputs/claim5_resnet.json").read_text())
    calibration_only = resnet.get("mode") == "teacher_calibration"
    if calibration_only:
        require(resnet["calibration_passed"], "teacher calibration did not reach the predeclared adequacy threshold")
    result = json.loads((ROOT / "outputs/independent_verification.json").read_text())
    source = json.loads((ROOT / "sources.json").read_text())
    metadata = json.loads((ROOT / ".trackio/metadata.json").read_text())
    conclusion = (ROOT / ".trackio/logbook/pages/conclusion/page.md").read_text()
    claim_two_page = (ROOT / ".trackio/logbook/pages/claim-2-early-stopping/page.md").read_text()
    audit = result["claim_1_deterministic_recursion"]
    require(result["protocol"] == {
        "n": 500, "p": 1000, "trials_per_spike": 10, "iterations": 15,
        "noise_std": 1.0, "source_scope": "Appendix spiked-covariance protocol; clean-room minimum-norm projections",
    }, "wrong or reduced-scale protocol")
    require(audit["cells"] == 200000 and audit["max_recurrence_vs_closed_form_error"] < 1e-10,
            "deterministic recursion audit failed")
    require(all(audit[key] == 0 for key in (
        "bias_monotonicity_violations", "convergence_condition_violations", "strong_to_weak_survival_violations")),
        "theory-invariant violation")
    expected_stops = {"5": 1, "25": 2, "100": 3}
    for spike, expected in expected_stops.items():
        claim = result["claim_2_early_stopping"][spike]
        require(claim["theory_argmin"] == expected == claim["population_argmin"], f"early stop mismatch for s={spike}")
        require(claim["trajectory_correlation"] > 0.999 and claim["heldout_trajectory_correlation"] > 0.999,
                f"insufficient trajectory agreement for s={spike}")
    spectral = result["claim_3_spectral_filter"]
    require(spectral["trials"] == 40 and spectral["iterations"] == 10 and spectral["strict_observed_ordering"],
            "spectral protocol/order failed")
    require(spectral["log_absolute_retention_correlation"] > 0.99, "spectral theory agreement failed")
    require(digest("source/arxiv/main_self.tex") == source["active_tex_sha256"], "source TeX hash mismatch")
    require(metadata["space_id"] == "DineshAI/VnA5q5jXVz", "wrong Space target")
    require({"icml2026-repro", "paper-VnA5q5jXVz"}.issubset(metadata["tags"]), "missing challenge tags")
    require("FULL_GATE_READY: VnA5q5jXVz" in conclusion and '"pinned": true' in conclusion,
            "missing pinned conclusion marker")
    require("Paper-scale spiked protocol" in claim_two_page, "full protocol command was not captured")
    subprocess.run([sys.executable, "-m", "pytest", "-q", "repro/tests"], cwd=ROOT, check=True)
    subprocess.run([sys.executable, "repro/src/build_evidence_bundle.py"], cwd=ROOT, check=True)
    require((ROOT / "outputs/evidence_bundle.json").is_file(), "missing evidence bundle")
    payload = {
        "paper": "VnA5q5jXVz",
        "status": "calibration_passed" if calibration_only else "passed",
        "tests_passed": True,
        "publication_gate_passed": not calibration_only,
        "claim_outcomes": {
            "claim_1": "verified",
            "claim_2": "verified",
            "claim_3": "verified",
            "claim_4": "verified",
            "claim_5": "blocked_calibration_only" if calibration_only else "verified",
        },
        "evidence_bundle_sha256": digest("outputs/evidence_bundle.json"),
        "source_tex_sha256": source["active_tex_sha256"],
    }
    output_name = "CALIBRATION_GATE_PASSED.json" if calibration_only else "PUBLICATION_GATE_PASSED.json"
    (ROOT / f"outputs/{output_name}").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
