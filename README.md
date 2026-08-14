# Why Self-Training Helps and Hurts: Denoising vs. Signal Forgetting

Clean-room reproduction and audit for:

- OpenReview: [`VnA5q5jXVz`](https://openreview.net/forum?id=VnA5q5jXVz)
- arXiv: [`2602.14029v1`](https://arxiv.org/abs/2602.14029)
- Authors: Mingqi Wu, Archer Y. Yang, and Qiang Sun

## Current status

`VERIFIED_SCOPED_WITH_UNREPRODUCED_COMPONENTS`

The committed CPU evidence verifies the three spiked linear-model claims
listed below. The paper's iterated-GCV consistency result and its ResNet-50 on
CIFAR-10 experiment are explicitly not reproduced here. The strict full-paper
gate is therefore `NOT_READY`. No score forecast is made.

This is a clean-room implementation. The pinned source archive contains no
author implementation, so this repository does not claim author-code parity.

## What the paper studies

Each student is a minimum-norm fit on fresh covariates whose labels are the
previous student's predictions. In the overparameterized spiked-covariance
model, the paper separates prediction risk into systematic signal forgetting
and stochastic denoising. Repeated projections preserve strong covariance
directions longer than weak ones.

## Claim-to-evidence ledger

| Paper claim | Status | Evidence producer | Independent check | Committed evidence |
| --- | --- | --- | --- | --- |
| Deterministic-equivalent risk recursion separates signal forgetting and denoising | `VERIFIED_SCOPED` | `formula_audit()` and `deterministic_curve()` in `repro/src/verify_self_training.py` | `closed_form_variance()` plus no-signal and isotropic controls | 200,000 scalar cells; maximum recurrence error `1.42e-14`; zero invariant violations |
| The trade-off produces a U-shaped trajectory and finite early stopping | `VERIFIED_SCOPED` | `deterministic_curve()` and `simulate_single_spike()` | Theory/finite-simulation argmin and full-trajectory correlations | `s=5,25,100` stop at `t=1,2,3`; 10 trials per spike; correlations above `0.9997` |
| Iteration is a direction-dependent spectral filter | `VERIFIED_SCOPED` | `spectral_simulation()` | Four-spike ordering and log-retention correlation | 40 trials, 10 transfers; strict strong-to-weak ordering; correlation `0.99897` |
| Iterated GCV is uniformly consistent for risk and stopping selection | `NOT_REPRODUCED` | No implementation in this package | No independent checker | Source theorem is documented; no score or verification claim |
| ResNet-50/CIFAR-10 corroborates the dynamics | `NOT_REPRODUCED` | Historical exploratory branches only | No complete faithful multi-seed run | Not included in the publication gate |

The exact paths from source claim to result, checker, and gate are documented
in [`docs/CLAIM_AUDIT.md`](docs/CLAIM_AUDIT.md).

## Reproduction protocol

The committed paper-scale synthetic run uses `n=500`, `p=1000`, 10 trials per
single-spike setting, 16 points (`t=0,...,15`), signal power one, initial label
noise standard deviation one, and a 2,000-point held-out test set. The source
TeX is byte-pinned in [`sources.json`](sources.json).

Install the small CPU environment and run the evidence producer:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r repro/requirements.txt
.venv/bin/python repro/src/verify_self_training.py --output outputs/independent_verification.json
.venv/bin/python -m pytest -q repro/tests
.venv/bin/python repro/src/publication_gate.py
```

The simulation command regenerates `outputs/independent_verification.json` and
`outputs/risk_trajectories.csv`. The publication gate checks the committed
evidence, runs the focused tests, and writes identical canonical summaries to
`outputs/CUMULATIVE_SCIENCE_GATE.json` and `outputs/publication_gate.json`.
It does not silently treat the unimplemented GCV or deep-learning components
as reproduced.

See [`outputs/README.md`](outputs/README.md) for the artifact contract and
[`docs/PUBLICATION_GATE.md`](docs/PUBLICATION_GATE.md) for the fail-closed
rules.

## Branch map

The old automated branches are normalized into readable names. Their roles,
limitations, and exact source tips are recorded in
[`docs/BRANCH_AUDIT.md`](docs/BRANCH_AUDIT.md). The ResNet branches are
engineering experiments, not evidence for the strict gate.

## Citation

```bibtex
@article{wu2026selftraining,
  title         = {Why Self-Training Helps and Hurts: Denoising vs. Signal Forgetting},
  author        = {Wu, Mingqi and Yang, Archer Y. and Sun, Qiang},
  journal       = {arXiv preprint arXiv:2602.14029},
  year          = {2026},
  url           = {https://arxiv.org/abs/2602.14029}
}
```

## Thank you

Thank you to Mingqi Wu, Archer Y. Yang, and Qiang Sun for making the paper and
its mathematical source available. The source made it possible to build this
independent audit of the denoising, signal-forgetting, and spectral-filter
dynamics while keeping the unreproduced components clearly identified.

## Limits and provenance

- The source archive is `2602.14029v1`; its archive and active TeX hashes are
  recorded in [`docs/SOURCE_AUDIT.md`](docs/SOURCE_AUDIT.md).
- The implementation is independent of the authors' code, because no author
  implementation was included in the pinned source archive.
- The verified results are scoped to the synthetic spiked linear protocol.
- The paper's iGCV theorem, general-covariance experiments, and ResNet-50
  experiment remain open reproduction work.
- `outputs/PUBLICATION_GATE_PASSED.json` is retained only as a historical
  pre-audit marker; it is not the current gate.
