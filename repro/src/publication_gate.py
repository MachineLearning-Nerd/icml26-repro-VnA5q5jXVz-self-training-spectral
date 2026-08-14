#!/usr/bin/env python3
"""Fail-closed gate for the scoped reproduction evidence."""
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
    subprocess.run(
        [sys.executable, str(ROOT / "repro/src/cumulative_science_gate.py")],
        cwd=ROOT,
        check=True,
    )
    subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "repro/tests"],
        cwd=ROOT,
        check=True,
    )
    subprocess.run(
        [sys.executable, str(ROOT / "repro/src/build_evidence_bundle.py")],
        cwd=ROOT,
        check=True,
    )

    source = json.loads((ROOT / "sources.json").read_text())
    cumulative = json.loads((ROOT / "outputs/CUMULATIVE_SCIENCE_GATE.json").read_text())
    bundle = json.loads((ROOT / "outputs/evidence_bundle.json").read_text())
    require(source["openreview_id"] == "VnA5q5jXVz", "wrong OpenReview paper")
    require(
        digest(source["active_tex"]) == source["active_tex_sha256"],
        "active source TeX hash mismatch",
    )
    require(cumulative["status"] == "SCOPED_PASS", "scoped science gate failed")
    expected_paths = {
        item["path"] for item in bundle["records"]
    }
    require(
        expected_paths == {
            "README.md",
            "STATUS.md",
            "sources.json",
            "source/arxiv/main_self.tex",
            "repro/requirements.txt",
            "repro/src/verify_self_training.py",
            "repro/src/build_evidence_bundle.py",
            "repro/src/cumulative_science_gate.py",
            "repro/src/publication_gate.py",
            "repro/tests/test_self_training.py",
            "outputs/independent_verification.json",
            "outputs/risk_trajectories.csv",
            "docs/CLAIM_AUDIT.md",
            "docs/BRANCH_AUDIT.md",
            "docs/PUBLICATION_GATE.md",
            "docs/SOURCE_AUDIT.md",
        },
        "evidence bundle manifest is incomplete or unexpected",
    )
    for relative in (
        "README.md",
        "STATUS.md",
        "docs/CLAIM_AUDIT.md",
        "docs/PUBLICATION_GATE.md",
        "outputs/CUMULATIVE_SCIENCE_GATE.json",
    ):
        text = (ROOT / relative).read_text()
        require("FULL_GATE_READY" not in text, f"stale full-ready marker in {relative}")

    payload = {
        "paper": "VnA5q5jXVz",
        "gate_version": "scoped-v2",
        "status": "SCOPED_PASS",
        "strict_status": "NOT_READY",
        "overall_status": "VERIFIED_SCOPED_WITH_UNREPRODUCED_COMPONENTS",
        "tests_passed": True,
        "cumulative_science_gate_passed": True,
        "publication_gate_passed": False,
        "claims": cumulative["claims"],
        "unreproduced_paper_components": [
            "iterated-GCV uniform consistency claim",
            "ResNet-50/CIFAR-10 experiment",
        ],
        "evidence_bundle_sha256": digest("outputs/evidence_bundle.json"),
        "source_tex_sha256": source["active_tex_sha256"],
        "score_forecast": None,
    }
    for relative in ("outputs/publication_gate.json", "publication_gate.json"):
        (ROOT / relative).write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
