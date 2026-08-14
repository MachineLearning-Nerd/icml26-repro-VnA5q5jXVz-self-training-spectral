# Claim audit — VnA5q5jXVz

This ledger separates what the paper states from what this repository actually
produces and checks. `VERIFIED_SCOPED` means the evidence is reproducible for
the declared protocol; it does not mean every paper experiment or theorem has
been reproduced.

## Claim 1 — risk recursion and error decomposition

Paper anchor: the spiked-covariance risk recursion in Theorem
`spiked_risk`, including the systematic term `B_t*` and stochastic term `V_t*`.

Producer path:

1. `repro/src/verify_self_training.py::deterministic_curve` implements the
   scalar recursion from the pinned TeX.
2. `formula_audit()` evaluates 10 aspect ratios × 5 signal levels × 4 noise
   levels × 25 spikes × 40 iterations = 200,000 cells.
3. `closed_form_variance()` independently unrolls the recurrence.
4. The no-signal geometric law and isotropic increment-sign controls exercise
   special cases that should fail under common indexing or injection errors.

Checker path: `repro/src/cumulative_science_gate.py` checks the cell count,
error bound, zero invariant violations, controls, source hash, and result
identity. `repro/tests/test_self_training.py` repeats the recurrence and
projection checks on smaller independent fixtures.

Recorded result: maximum recurrence-vs-convolution error `1.4210854715202004e-14`;
zero bias-monotonicity, convergence-condition, and strong-to-weak ordering
violations; no-signal control error below `1e-12`; zero isotropic sign changes.

Status: `VERIFIED_SCOPED`.

## Claim 2 — denoising versus signal forgetting

Paper anchor: the U-shaped risk discussion and the paper's spiked-covariance
experimental protocol.

Producer path:

1. `deterministic_curve()` creates the theoretical bias, variance, and total
   risk trajectory.
2. `simulate_single_spike()` fits the initial minimum-norm estimator and then
   applies fresh random row-space projections for each student.
3. The producer writes the full theory, population-risk, and held-out-MSE
   trajectories to `outputs/risk_trajectories.csv` and summary statistics to
   `outputs/independent_verification.json`.

Checker path: the cumulative gate requires the paper-scale protocol (`n=500`,
`p=1000`, 10 trials, 15 transfers), exact theoretical and population argmins,
and both full-trajectory correlations above `0.999` for spikes `5`, `25`, and
`100`.

Recorded result:

| Spike | Theory stop | Population stop | Population correlation | Held-out correlation |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 1 | 1 | 0.9999237 | 0.9999156 |
| 25 | 2 | 2 | 0.9999270 | 0.9999036 |
| 100 | 3 | 3 | 0.9998267 | 0.9997785 |

Status: `VERIFIED_SCOPED` for this synthetic protocol. This is not a claim
that every admissible parameter choice must be U-shaped.

## Claim 3 — direction-dependent spectral filtering

Paper anchor: the multi-spike decomposition and the statement that repeated
self-training preserves strong eigendirections longer than weak ones.

Producer path: `spectral_simulation()` starts with four signal components at
spikes `[100, 25, 5, 1.2]`, applies 10 fresh minimum-norm row-space projections,
and compares observed retained coefficients with
`(s / (s + tau))**iterations`.

Checker path: the cumulative gate requires 40 trials, strict observed ordering,
and log-absolute-retention correlation above `0.99`.

Recorded result: strict ordering is true and the correlation is `0.9989658`.

Status: `VERIFIED_SCOPED`.

## Claim 4 — iterated GCV

Paper anchor: the iterated GCV definition and the uniform-consistency theorem
labelled `iterated_gcv_consistency`.

This repository contains no independent iGCV implementation, no regularization
sweep, and no checker for the uniform consistency statement. The source
theorem is preserved and identified in `docs/SOURCE_AUDIT.md`, but it is not
silently inferred from the three spiked simulations.

Status: `NOT_REPRODUCED`.

## Claim 5 — ResNet-50 on CIFAR-10

Paper anchor: “Real Data Experiments: ResNet-50 on CIFAR-10” and its reported
non-monotone clean-test trajectory.

The historical branch family contains pilot, architecture, optimizer, worker,
and bounded-trajectory experiments. They are useful provenance, but they do
not establish a complete faithful multi-seed reproduction: the paper leaves
important optimization and stem details unspecified, and the current main
evidence bundle contains no accepted deep-learning output. These branches are
therefore documented as exploratory rather than promoted into the gate.

Status: `NOT_REPRODUCED`.

## Gate summary

Claims 1–3 form the current scoped science gate. Claims 4–5 remain explicit
open work, so the repository's strict full-paper status is `NOT_READY`.
