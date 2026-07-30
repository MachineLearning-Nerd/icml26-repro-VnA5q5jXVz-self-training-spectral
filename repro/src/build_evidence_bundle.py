#!/usr/bin/env python3
"""Create a hash-bound, public evidence manifest for the reproduction."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
INCLUDE = [
    "README.md", "STATUS.md", "sources.json", "source/arxiv/main_self.tex",
    "repro/requirements.txt", "repro/src/verify_self_training.py",
    "repro/src/build_evidence_bundle.py", "repro/src/publication_gate.py",
    "repro/src/verify_igcv.py", "repro/src/verify_resnet_cifar10.py",
    "repro/src/check_claim5_output.py",
    "repro/tests/test_self_training.py", "outputs/independent_verification.json",
    "outputs/risk_trajectories.csv", "outputs/claim4_igcv.json",
    "outputs/claim5_resnet.json", "outputs/claim5_resnet.csv",
    "outputs/claim5_independent_checker.json", ".trackio/metadata.json",
    ".trackio/logbook/pages/claim-5-resnet-cifar10/page.md",
    ".trackio/logbook/pages/conclusion/page.md",
]


def record(relative: str) -> dict:
    path = ROOT / relative
    if not path.is_file():
        raise FileNotFoundError(relative)
    payload = path.read_bytes()
    return {"path": relative, "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}


def main() -> None:
    records = [record(relative) for relative in INCLUDE]
    manifest = {
        "paper": "VnA5q5jXVz",
        "kind": "hash-bound local evidence bundle",
        "records": records,
        "aggregate_sha256": hashlib.sha256(
            "\n".join(f"{item['path']}:{item['sha256']}" for item in records).encode()
        ).hexdigest(),
    }
    target = ROOT / "outputs/evidence_bundle.json"
    target.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
