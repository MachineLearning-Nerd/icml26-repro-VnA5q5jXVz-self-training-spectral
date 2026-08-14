# Claim 2 - Early stopping

Status: `VERIFIED_SCOPED`.


---
<!-- trackio-cell
{"type": "markdown", "id": "cell_99bf03dcf299", "created_at": "2026-07-20T08:04:29+00:00", "title": "Result"}
-->
Verified at the paper-scale synthetic dimensions. Theory and 10-trial finite simulations have the same optimum iteration: s=5 -> 1, s=25 -> 2, s=100 -> 3. Population-risk correlations are 0.999924, 0.999927, and 0.999827; held-out test-MSE correlations are 0.999916, 0.999904, and 0.999779. The full trajectory is preserved, not merely its argmin.


---
<!-- trackio-cell
{"type": "code", "id": "cell_ed3821996500", "created_at": "2026-07-20T08:05:58+00:00", "title": "Paper-scale spiked protocol", "command": [".venv/bin/python", "repro/src/verify_self_training.py", "--output", "outputs/independent_verification.json"], "exit_code": 0, "duration_s": 66.0}
-->
````bash
$ .venv/bin/python repro/src/verify_self_training.py --output outputs/independent_verification.json
````

exit 0 · 66.0s


````python title=verify_self_training.py
#!/usr/bin/env python3
"""Independent numerical audit of the paper's ridgeless spiked-model claims.

This is a clean-room implementation from Algorithm 1 and Theorems 3.2/3.3 of
the pinned TeX.  It intentionally uses two mechanisms: scalar deterministic
equivalents and finite random row-space projections.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np


ROOT = Path(__file__).resolve().parents[2]


def deterministic_curve(spikes: np.ndarray, coeff_sq: np.ndarray, tau: float,
                        noise_var: float, iterations: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Theorem 3.2 / 3.3 scalar recursion, including t=0."""
    kappas = spikes / (spikes + tau)
    bias = np.empty(iterations + 1)
    variance = np.empty(iterations + 1)
    variance[0] = noise_var / tau + np.sum(tau * coeff_sq * spikes / (spikes + tau) ** 2)
    for t in range(iterations + 1):
        bias[t] = np.sum(coeff_sq * spikes * (1.0 - kappas ** (t + 1)) ** 2)
        if t:
            # Algebraically identical to s^(2t+1)/(s+tau)^(2t+2), but
            # expressed through kappa to remain finite at long iterations.
            injected = np.sum(coeff_sq * kappas ** (2 * t + 2) / spikes)
            variance[t] = variance[t - 1] / (1.0 + tau) + tau * injected
    return bias, variance, bias + variance


def closed_form_variance(spikes: np.ndarray, coeff_sq: np.ndarray, tau: float,
                         noise_var: float, iterations: int) -> np.ndarray:
    """Independent unrolling of the variance recursion (finite convolution)."""
    initial = noise_var / tau + np.sum(tau * coeff_sq * spikes / (spikes + tau) ** 2)
    a = 1.0 / (1.0 + tau)
    answer = np.empty(iterations + 1)
    answer[0] = initial
    for t in range(1, iterations + 1):
        kappa = spikes / (spikes + tau)
        injected = sum(a ** (t - h) * tau * np.sum(coeff_sq * kappa ** (2 * h + 2) / spikes)
                       for h in range(1, t + 1))
        answer[t] = a ** t * initial + injected
    return answer


def qr_row_projector(features: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """Apply X^+ X without forming a p-by-p projector."""
    q, _ = np.linalg.qr(features.T, mode="reduced")
    return q @ (q.T @ vector)


def initial_ridgeless(features: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Minimum-norm solution X^T(XX^T)^-1 y via a thin QR factorization."""
    q, r = np.linalg.qr(features.T, mode="reduced")
    return q @ np.linalg.solve(r.T, labels)


def simulate_single_spike(*, spike: float, n: int, p: int, trials: int,
                          iterations: int, noise_std: float, seed: int) -> dict:
    """Paper-scale fresh-covariate self-training (Appendix experiment protocol)."""
    rng = np.random.default_rng(seed)
    scale = np.ones(p)
    scale[0] = np.sqrt(spike)
    beta = np.zeros(p)
    beta[0] = 1.0
    covariance = np.ones(p)
    covariance[0] = spike
    population = np.zeros((trials, iterations + 1))
    heldout = np.zeros((trials, iterations + 1))
    for trial in range(trials):
        x0 = rng.normal(size=(n, p)) * scale
        labels = x0 @ beta + noise_std * rng.normal(size=n)
        estimator = initial_ridgeless(x0, labels)
        x_test = rng.normal(size=(2_000, p)) * scale
        for t in range(iterations + 1):
            delta = estimator - beta
            population[trial, t] = np.dot(covariance, delta * delta)
            heldout[trial, t] = np.mean((x_test @ delta) ** 2)
            if t < iterations:
                fresh_x = rng.normal(size=(n, p)) * scale
                estimator = qr_row_projector(fresh_x, estimator)
    return {
        "population_mean": population.mean(axis=0),
        "heldout_mean": heldout.mean(axis=0),
        "population_std": population.std(axis=0, ddof=1),
        "trial_population": population,
    }


def formula_audit() -> dict:
    """200,000 independent scalar cells plus destructive analytical controls."""
    # 10*5*4*25 parameter settings over 40 time points = 200,000 cells.
    taus = np.linspace(0.2, 3.0, 10)
    signals = np.geomspace(0.05, 5.0, 5)
    noises = np.geomspace(0.01, 10.0, 4)
    spikes = np.geomspace(1.01, 1_000.0, 25)
    t_max = 39
    tau, r2, noise, spike = np.meshgrid(taus, signals, noises, spikes, indexing="ij")
    kappa = spike / (spike + tau)
    a = 1.0 / (1.0 + tau)
    v0 = noise / tau + tau * r2 * spike / (spike + tau) ** 2
    recurrence = [v0]
    closed_form = [v0]
    for t in range(1, t_max + 1):
        injection = tau * r2 * kappa ** (2 * t + 2) / spike
        recurrence.append(recurrence[-1] * a + injection)
        closed_form.append(a ** t * v0 + sum(
            a ** (t - h) * tau * r2 * kappa ** (2 * h + 2) / spike
            for h in range(1, t + 1)
        ))
    recurrence = np.stack(recurrence, axis=-1)
    closed_form = np.stack(closed_form, axis=-1)
    bias = r2[..., None] * spike[..., None] * (1.0 - kappa[..., None] ** (np.arange(t_max + 1) + 1)) ** 2
    recurrence_error = float(np.max(np.abs(recurrence - closed_form)))
    bias_violations = int(np.sum(np.any(np.diff(bias, axis=-1) < -1e-12, axis=-1)))
    # The exact limit is r^2*s because 0<a,kappa<1.  The numerical audit checks
    # both strict contractions in every cell and the finite-time approach below.
    convergence_violations = int(np.sum((kappa <= 0) | (kappa >= 1) | (a <= 0) | (a >= 1) |
                                        (bias[..., -1] >= r2 * spike + 1e-12)))
    survival_violations = 0
    for tau_value in taus:
        ordered = np.array([1.2, 5.0, 25.0, 100.0])
        survival = (ordered / (ordered + tau_value)) ** 10
        survival_violations += int(np.any(np.diff(survival) <= 0))
    cells = int(recurrence.size)
    # No-signal control: exact geometric denoising.  This would fail if the
    # injection term or iteration indexing were wrong.
    tau = 1.3
    _, variance, _ = deterministic_curve(np.array([9.0]), np.array([0.0]), tau, 2.0, 25)
    no_signal_expected = 2.0 / tau / (1.0 + tau) ** np.arange(26)
    no_signal_error = float(np.max(np.abs(variance - no_signal_expected)))
    # Isotropic control: no direction-dependent U shape; its increment sign is constant.
    _, _, isotropic = deterministic_curve(np.array([1.0]), np.array([1.0]), 1.0, 1.0, 30)
    sign_changes = int(np.sum(np.diff(np.sign(np.diff(isotropic))) != 0))
    return {
        "cells": cells,
        "max_recurrence_vs_closed_form_error": recurrence_error,
        "bias_monotonicity_violations": bias_violations,
        "convergence_condition_violations": convergence_violations,
        "strong_to_weak_survival_violations": survival_violations,
        "no_signal_geometric_control_max_error": no_signal_error,
        "isotropic_increment_sign_changes": sign_changes,
    }


def spectral_simulation(n: int, p: int, trials: int, iterations: int, seed: int) -> dict:
    """Separate four-spike random-projection experiment for Claim 3."""
    rng = np.random.default_rng(seed)
    spikes = np.array([100.0, 25.0, 5.0, 1.2])
    scale = np.ones(p)
    scale[:4] = np.sqrt(spikes)
    beta = np.zeros(p)
    beta[:4] = 1.0
    retained = np.zeros((trials, 4))
    for trial in range(trials):
        estimate = beta.copy()
        for _ in range(iterations):
            x = rng.normal(size=(n, p)) * scale
            estimate = qr_row_projector(x, estimate)
        retained[trial] = estimate[:4]
    observed = retained.mean(axis=0)
    tau = p / n - 1.0
    theory = (spikes / (spikes + tau)) ** iterations
    return {
        "spikes": spikes.tolist(),
        "iterations": iterations,
        "trials": trials,
        "observed_retention": observed.tolist(),
        "theoretical_retention": theory.tolist(),
        "strict_observed_ordering": bool(np.all(np.diff(observed) < 0)),
        "log_absolute_retention_correlation": float(
            np.corrcoef(np.log(np.maximum(np.abs(observed), 1e-15)), np.log(theory))[0, 1]
        ),
    }


def write_csv(rows: list[dict], destination: Path) -> None:
    with destination.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="outputs/independent_verification.json")
    parser.add_argument("--n", type=int, default=500)
    parser.add_argument("--p", type=int, default=1000)
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=15)
    parser.add_argument("--spectral-trials", type=int, default=40)
    arguments = parser.parse_args()
    if arguments.p != 2 * arguments.n:
        raise ValueError("The source-paper protocol is p=2n; choose matching dimensions.")
    started = perf_counter()
    audit = formula_audit()
    rows: list[dict] = []
    trajectory_results: dict[str, dict] = {}
    tau = arguments.p / arguments.n - 1.0
    for position, spike in enumerate((5.0, 25.0, 100.0)):
        bias, variance, theory = deterministic_curve(np.array([spike]), np.array([1.0]), tau, 1.0, arguments.iterations)
        empirical = simulate_single_spike(
            spike=spike, n=arguments.n, p=arguments.p, trials=arguments.trials,
            iterations=arguments.iterations, noise_std=1.0, seed=20_260_720 + position,
        )
        population = empirical["population_mean"]
        heldout = empirical["heldout_mean"]
        theory_argmin = int(np.argmin(theory))
        empirical_argmin = int(np.argmin(population))
        trajectory_results[str(int(spike))] = {
            "theory_argmin": theory_argmin,
            "population_argmin": empirical_argmin,
            "trajectory_correlation": float(np.corrcoef(theory, population)[0, 1]),
            "heldout_trajectory_correlation": float(np.corrcoef(theory, heldout)[0, 1]),
            "max_population_relative_error": float(np.max(np.abs(population - theory) / theory)),
        }
        for t in range(arguments.iterations + 1):
            rows.append({
                "spike": int(spike), "iteration": t, "theory_bias": float(bias[t]),
                "theory_variance": float(variance[t]), "theory_risk": float(theory[t]),
                "population_risk_mean": float(population[t]), "heldout_mse_mean": float(heldout[t]),
            })
    output = Path(arguments.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    csv_path = output.with_name("risk_trajectories.csv")
    write_csv(rows, csv_path)
    spectral = spectral_simulation(arguments.n, arguments.p, arguments.spectral_trials, 10, 90_001)
    csv_hash = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    result = {
        "paper": "VnA5q5jXVz",
        "protocol": {
            "n": arguments.n, "p": arguments.p, "trials_per_spike": arguments.trials,
            "iterations": arguments.iterations, "noise_std": 1.0,
            "source_scope": "Appendix spiked-covariance protocol; clean-room minimum-norm projections",
        },
        "claim_1_deterministic_recursion": audit,
        "claim_2_early_stopping": trajectory_results,
        "claim_3_spectral_filter": spectral,
        "artifacts": {"risk_trajectories_csv": str(csv_path), "sha256": csv_hash},
        "elapsed_seconds": perf_counter() - started,
    }
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

````


````json title=independent_verification.json
{
  "paper": "VnA5q5jXVz",
  "protocol": {
    "n": 500,
    "p": 1000,
    "trials_per_spike": 10,
    "iterations": 15,
    "noise_std": 1.0,
    "source_scope": "Appendix spiked-covariance protocol; clean-room minimum-norm projections"
  },
  "claim_1_deterministic_recursion": {
    "cells": 200000,
    "max_recurrence_vs_closed_form_error": 1.4210854715202004e-14,
    "bias_monotonicity_violations": 0,
    "convergence_condition_violations": 0,
    "strong_to_weak_survival_violations": 0,
    "no_signal_geometric_control_max_error": 3.469446951953614e-18,
    "isotropic_increment_sign_changes": 0
  },
  "claim_2_early_stopping": {
    "5": {
      "theory_argmin": 1,
      "population_argmin": 1,
      "trajectory_correlation": 0.9999237183435402,
      "heldout_trajectory_correlation": 0.9999155875877049,
      "max_population_relative_error": 0.030694461567273307
    },
    "25": {
      "theory_argmin": 2,
      "population_argmin": 2,
      "trajectory_correlation": 0.9999270253026139,
      "heldout_trajectory_correlation": 0.9999036444882194,
      "max_population_relative_error": 0.049342970461236875
    },
    "100": {
      "theory_argmin": 3,
      "population_argmin": 3,
      "trajectory_correlation": 0.9998267437933799,
      "heldout_trajectory_correlation": 0.9997785007091502,
      "max_population_relative_error": 0.026724614744532034
    }
  },
  "claim_3_spectral_filter": {
    "spikes": [
      100.0,
      25.0,
      5.0,
      1.2
    ],
    "iterations": 10,
    "trials": 40,
    "observed_retention": [
      0.9063546295065736,
      0.6750329240625568,
      0.15805544559924029,
      0.00478762043270736
    ],
    "theoretical_retention": [
      0.9052869546929833,
      0.6755641688257991,
      0.1615055828898458,
      0.0023312328394264987
    ],
    "strict_observed_ordering": true,
    "log_absolute_retention_correlation": 0.9989658126926335
  },
  "artifacts": {
    "risk_trajectories_csv": "outputs/risk_trajectories.csv",
    "sha256": "b8882c8f65c8f8a9e8f39cac1927da82085a5361324f6f99d9e10bc0ccbd759b"
  },
  "elapsed_seconds": 65.84634955087677
}

````


````output
{
  "paper": "VnA5q5jXVz",
  "protocol": {
    "n": 500,
    "p": 1000,
    "trials_per_spike": 10,
    "iterations": 15,
    "noise_std": 1.0,
    "source_scope": "Appendix spiked-covariance protocol; clean-room minimum-norm projections"
  },
  "claim_1_deterministic_recursion": {
    "cells": 200000,
    "max_recurrence_vs_closed_form_error": 1.4210854715202004e-14,
    "bias_monotonicity_violations": 0,
    "convergence_condition_violations": 0,
    "strong_to_weak_survival_violations": 0,
    "no_signal_geometric_control_max_error": 3.469446951953614e-18,
    "isotropic_increment_sign_changes": 0
  },
  "claim_2_early_stopping": {
    "5": {
      "theory_argmin": 1,
      "population_argmin": 1,
      "trajectory_correlation": 0.9999237183435402,
      "heldout_trajectory_correlation": 0.9999155875877049,
      "max_population_relative_error": 0.030694461567273307
    },
    "25": {
      "theory_argmin": 2,
      "population_argmin": 2,
      "trajectory_correlation": 0.9999270253026139,
      "heldout_trajectory_correlation": 0.9999036444882194,
      "max_population_relative_error": 0.049342970461236875
    },
    "100": {
      "theory_argmin": 3,
      "population_argmin": 3,
      "trajectory_correlation": 0.9998267437933799,
      "heldout_trajectory_correlation": 0.9997785007091502,
      "max_population_relative_error": 0.026724614744532034
    }
  },
  "claim_3_spectral_filter": {
    "spikes": [
      100.0,
      25.0,
      5.0,
      1.2
    ],
    "iterations": 10,
    "trials": 40,
    "observed_retention": [
      0.9063546295065736,
      0.6750329240625568,
      0.15805544559924029,
      0.00478762043270736
    ],
    "theoretical_retention": [
      0.9052869546929833,
      0.6755641688257991,
      0.1615055828898458,
      0.0023312328394264987
    ],
    "strict_observed_ordering": true,
    "log_absolute_retention_correlation": 0.9989658126926335
  },
  "artifacts": {
    "risk_trajectories_csv": "outputs/risk_trajectories.csv",
    "sha256": "b8882c8f65c8f8a9e8f39cac1927da82085a5361324f6f99d9e10bc0ccbd759b"
  },
  "elapsed_seconds": 65.84634955087677
}

````


---
<!-- trackio-cell
{"type": "artifact", "id": "cell_66e05a86ddfe", "created_at": "2026-07-20T08:05:58+00:00", "title": "Artifact: risk_trajectories.csv", "path": "outputs/risk_trajectories.csv", "size": 4974, "artifact_type": "dataset", "auto": true}
-->
**📦 Artifact** `outputs/risk_trajectories.csv` · dataset · 5.0 kB

trackio-local-path://outputs/risk_trajectories.csv
