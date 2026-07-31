#!/usr/bin/env python3
"""Independent checker for the saved ResNet-50/CIFAR-10 trajectory."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RESULT_PATH = ROOT / "outputs/claim5_resnet.json"
OUTPUT_PATH = ROOT / "outputs/claim5_independent_checker.json"


def trajectory_passes(errors: list[float]) -> bool:
    optimum = min(range(len(errors)), key=errors.__getitem__)
    return (
        0 < optimum < len(errors) - 1
        and errors[0] - errors[optimum] >= 1.0
        and errors[-1] - errors[optimum] >= 0.5
    )


def main() -> int:
    result = json.loads(RESULT_PATH.read_text())
    trajectory = result["trajectory"]
    errors = [row["test_error_percent"] for row in trajectory]
    protocol = result["protocol"]
    audits = result["audits"]
    compute = result["compute"]
    negative_controls = {
        "paper_like_accepted": trajectory_passes([47.7, 45.5, 43.6, 44.8, 45.0]),
        "monotone_rejected": not trajectory_passes([47.7, 46.0, 45.0, 44.0, 43.0]),
        "flat_rejected": not trajectory_passes([47.7, 47.7, 47.7, 47.7, 47.7]),
        "boundary_minimum_rejected": not trajectory_passes([43.0, 44.0, 45.0, 46.0, 47.0]),
    }
    if result["mode"] == "teacher_calibration":
        checks = {
            "calibration_only": [row["iteration"] for row in trajectory] == [0],
            "adequate_teacher": result["calibration_passed"],
            "bounded_protocol": (
                protocol["dataset"] == "CIFAR-10"
                and protocol["sample_size_per_iteration"] == 10_000
                and protocol["noise_ratio"] == 0.4
                and protocol["epochs_per_model"] == 10
                and protocol["data_loader_workers"] == 2
            ),
            "resnet50_architecture": audits["architecture_passed"],
            "cpu_only": (
                compute["requested_flavor"] == "cpu-upgrade"
                and compute["documented_vcpus"] == 8
                and compute["cgroup_quota_vcpus"] == 8.0
                and not compute["cuda_available"]
            ),
        }
        passed = all(checks.values()) and all(negative_controls.values())
        output = {
            "claim": "ResNet-50/CIFAR-10 bounded teacher calibration",
            "source": "Section Real Data Experiments; Figure 6a",
            "claim_verification_ready": False,
            "observed_errors_percent": errors,
            "checks": checks,
            "negative_controls": negative_controls,
            "input_sha256": hashlib.sha256(RESULT_PATH.read_bytes()).hexdigest(),
            "verdict": "BLOCKED_CALIBRATION_ONLY",
        }
        OUTPUT_PATH.write_text(json.dumps(output, indent=2) + "\n")
        print("CLAIM5_INDEPENDENT_CHECKER_JSON_BEGIN")
        print(json.dumps(output, indent=2))
        print("CLAIM5_INDEPENDENT_CHECKER_JSON_END")
        print("CLAIM5_INDEPENDENT_CHECKER_SHA256=" + hashlib.sha256(OUTPUT_PATH.read_bytes()).hexdigest())
        return 0 if passed else 1
    checks = {
        "full_trajectory": result["mode"] == "full_trajectory",
        "exact_iterations": [row["iteration"] for row in trajectory] == list(range(5)),
        "exact_claim_protocol": (
            protocol["dataset"] == "CIFAR-10"
            and protocol["sample_size_per_iteration"] == 10_000
            and protocol["noise_ratio"] == 0.4
            and protocol["iterations"] == 4
            and protocol["epochs_per_model"] == 10
            and protocol["data_loader_workers"] == 2
            and protocol["persistent_workers"] is False
            and protocol["prefetch_factor"] == 1
            and protocol["fresh_disjoint_subsets"]
            and protocol["hard_pseudo_labels"]
            and protocol["students_trained_from_scratch"]
        ),
        "resnet50_architecture": audits["architecture_passed"],
        "fresh_subsets_and_initializations": audits["freshness_passed"],
        "trajectory": len(errors) == 5 and trajectory_passes(errors),
        "cpu_only": (
            compute["requested_flavor"] == "cpu-upgrade"
            and compute["documented_vcpus"] == 8
            and compute["cgroup_quota_vcpus"] == 8.0
            and compute["torch_threads"] == 8
            and not compute["cuda_available"]
        ),
    }
    passed = all(checks.values()) and all(negative_controls.values())
    output = {
        "claim": "ResNet-50/CIFAR-10 denoising-forgetting trajectory",
        "source": "Section Real Data Experiments; Figure 6a",
        "contract": {
            "iterations": [0, 1, 2, 3, 4],
            "interior_minimum": True,
            "minimum_initial_drop_pp": 1.0,
            "minimum_late_rise_pp": 0.5,
        },
        "observed_errors_percent": errors,
        "checks": checks,
        "negative_controls": negative_controls,
        "input_sha256": hashlib.sha256(RESULT_PATH.read_bytes()).hexdigest(),
        "verdict": "VERIFIED" if passed else "BLOCKED",
    }
    OUTPUT_PATH.write_text(json.dumps(output, indent=2) + "\n")
    print("CLAIM5_INDEPENDENT_CHECKER_JSON_BEGIN")
    print(json.dumps(output, indent=2))
    print("CLAIM5_INDEPENDENT_CHECKER_JSON_END")
    print("CLAIM5_INDEPENDENT_CHECKER_SHA256=" + hashlib.sha256(OUTPUT_PATH.read_bytes()).hexdigest())
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
