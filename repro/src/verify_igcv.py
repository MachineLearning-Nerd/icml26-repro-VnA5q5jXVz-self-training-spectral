#!/usr/bin/env python3
"""Training-only iGCV regression check for Claim 4."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "4"

import numpy as np


ROOT = Path(__file__).resolve().parents[2]


def draw_xy(n: int, p: int, spike: float, signal: float, noise_var: float,
            rng: np.random.Generator) -> tuple[np.ndarray, ...]:
    scales = np.ones(p)
    scales[0] = np.sqrt(spike)
    features = rng.standard_normal((n, p)) * scales
    beta = np.zeros(p)
    beta[0] = signal
    labels = features @ beta + np.sqrt(noise_var) * rng.standard_normal(n)
    return features, labels, beta, scales**2


def prepare(features: np.ndarray) -> tuple[int, np.ndarray, np.ndarray]:
    n = features.shape[0]
    eigenvalues, eigenvectors = np.linalg.eigh(features.T @ features / n)
    return n, eigenvalues, eigenvectors


def igcv_trajectory(features: np.ndarray, labels: np.ndarray, ridge: float,
                    iterations: int, prepared: tuple[int, np.ndarray, np.ndarray]) -> tuple[np.ndarray, list[np.ndarray]]:
    n, eigenvalues, eigenvectors = prepared
    shrinkage = eigenvalues / (eigenvalues + ridge)
    coefficients = (eigenvectors.T @ (features.T @ labels / n)) / (eigenvalues + ridge)
    estimates: list[np.ndarray] = []
    scores = []
    for iteration in range(iterations + 1):
        estimate = eigenvectors @ (shrinkage**iteration * coefficients)
        fitted = features @ estimate
        degrees_freedom = float(np.sum(shrinkage ** (iteration + 1)))
        leverage = 1.0 - degrees_freedom / n
        scores.append(float(np.mean((labels - fitted) ** 2)) / leverage**2)
        estimates.append(estimate)
    return np.asarray(scores), estimates


def risk(estimate: np.ndarray, beta: np.ndarray, covariance_diagonal: np.ndarray) -> float:
    error = estimate - beta
    return float(np.sum(covariance_diagonal * error**2))


def stop_recovery() -> tuple[bool, list[dict]]:
    rows = []
    for spike in (5, 25, 100):
        scores = []
        risks = []
        for draw in range(60):
            rng = np.random.default_rng(400 + draw)
            features, labels, beta, covariance = draw_xy(300, 600, spike, 0.5, 0.3, rng)
            igcv, estimates = igcv_trajectory(features, labels, 0.4, 8, prepare(features))
            scores.append(igcv)
            risks.append([risk(estimate, beta, covariance) for estimate in estimates])
        mean_score = np.mean(scores, axis=0)
        mean_risk = np.mean(risks, axis=0)
        score_stop = int(np.argmin(mean_score))
        oracle_stop = int(np.argmin(mean_risk))
        tracking_mae = float(np.mean(np.abs(mean_score - (mean_risk + 0.3))))
        correlation = float(np.corrcoef(mean_score, mean_risk + 0.3)[0, 1])
        rows.append({
            "spike": spike,
            "igcv_stop": score_stop,
            "oracle_stop": oracle_stop,
            "stop_distance": abs(score_stop - oracle_stop),
            "tracking_mae": tracking_mae,
            "correlation": correlation,
        })
    passed = all(
        row["stop_distance"] <= 2 and row["tracking_mae"] < 0.05 and row["correlation"] > 0.85
        for row in rows
    )
    return passed, rows


def consistency_sweep() -> tuple[bool, list[dict]]:
    rows = []
    ridge_grid = np.linspace(0.1, 1.2, 8)
    for n in (150, 300, 500):
        correlations = []
        relative_errors = []
        igcv_regrets = []
        training_regrets = []
        for draw in range(40):
            rng = np.random.default_rng(900 + draw)
            features, labels, beta, covariance = draw_xy(n, 2 * n, 25, 0.5, 0.3, rng)
            prepared = prepare(features)
            score_surface = np.zeros((len(ridge_grid), 9))
            risk_surface = np.zeros_like(score_surface)
            training_surface = np.zeros_like(score_surface)
            for ridge_index, ridge in enumerate(ridge_grid):
                scores, estimates = igcv_trajectory(features, labels, float(ridge), 8, prepared)
                score_surface[ridge_index] = scores
                for iteration, estimate in enumerate(estimates):
                    risk_surface[ridge_index, iteration] = risk(estimate, beta, covariance)
                    training_surface[ridge_index, iteration] = np.mean((labels - features @ estimate) ** 2)
            target = risk_surface + 0.3
            correlations.append(float(np.corrcoef(score_surface.ravel(), target.ravel())[0, 1]))
            relative_errors.append(float(np.mean(np.abs(score_surface - target)) / np.mean(target)))
            oracle = np.unravel_index(np.argmin(risk_surface), risk_surface.shape)
            selected = np.unravel_index(np.argmin(score_surface), score_surface.shape)
            training_selected = np.unravel_index(np.argmin(training_surface), training_surface.shape)
            igcv_regrets.append(float(risk_surface[selected] - risk_surface[oracle]))
            training_regrets.append(float(risk_surface[training_selected] - risk_surface[oracle]))
        rows.append({
            "n": n,
            "p": 2 * n,
            "surface_correlation": float(np.mean(correlations)),
            "relative_tracking_error": float(np.mean(relative_errors)),
            "igcv_regret": float(np.mean(igcv_regrets)),
            "training_error_regret": float(np.mean(training_regrets)),
        })
    first, last = rows[0], rows[-1]
    passed = (
        last["surface_correlation"] > 0.95
        and last["surface_correlation"] >= first["surface_correlation"]
        and last["relative_tracking_error"] < 0.14
        and last["relative_tracking_error"] <= first["relative_tracking_error"]
        and last["igcv_regret"] < 0.02
        and last["igcv_regret"] <= first["igcv_regret"]
        and last["training_error_regret"] > 3 * max(last["igcv_regret"], 1e-4)
    )
    return passed, rows


def main() -> int:
    stop_passed, stop_rows = stop_recovery()
    consistency_passed, consistency_rows = consistency_sweep()
    result = {
        "claim": "iGCV uniformly tracks risk and selects stopping without held-out data",
        "uses_no_heldout": True,
        "stop_recovery": stop_rows,
        "consistency": consistency_rows,
        "stop_recovery_passed": stop_passed,
        "consistency_passed": consistency_passed,
        "verdict": "VERIFIED" if stop_passed and consistency_passed else "BLOCKED",
    }
    output = ROOT / "outputs/claim4_igcv.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print("CLAIM4_IGCV_JSON_BEGIN")
    print(json.dumps(result, indent=2))
    print("CLAIM4_IGCV_JSON_END")
    print("CLAIM4_IGCV_SHA256=" + hashlib.sha256(output.read_bytes()).hexdigest())
    return 0 if result["verdict"] == "VERIFIED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
