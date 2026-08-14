# Output contract

| File | Producer | Meaning |
| --- | --- | --- |
| `independent_verification.json` | `repro/src/verify_self_training.py` | Summary of the paper-scale theory audit and finite simulations |
| `risk_trajectories.csv` | `repro/src/verify_self_training.py` | Full theory, population-risk, and held-out-MSE rows for spikes 5, 25, and 100 |
| `evidence_bundle.json` | `repro/src/build_evidence_bundle.py` | Hash manifest for the public source, code, docs, and committed evidence |
| `CUMULATIVE_SCIENCE_GATE.json` | `repro/src/cumulative_science_gate.py` | Scoped Claim 1–3 validation result |
| `publication_gate.json` | `repro/src/publication_gate.py` | Canonical scoped/strict publication status |
| `PUBLICATION_GATE_PASSED.json` | historical | Retained pre-audit marker; not used by the current gate |

The current gate requires the CSV hash in `independent_verification.json` to
match the committed CSV. It also requires the root and `outputs/` publication
gate copies to be identical.
