import numpy as np

from repro.src.check_claim5_output import trajectory_passes
from repro.src.verify_self_training import (
    closed_form_variance,
    deterministic_curve,
    initial_ridgeless,
    qr_row_projector,
    spectral_simulation,
)


def test_recursion_matches_independent_finite_convolution():
    spikes = np.array([5.0, 25.0, 100.0])
    coeff_sq = np.array([0.2, 0.3, 0.5])
    _, recurrence, _ = deterministic_curve(spikes, coeff_sq, 1.0, 1.7, 25)
    explicit = closed_form_variance(spikes, coeff_sq, 1.0, 1.7, 25)
    assert np.max(np.abs(recurrence - explicit)) < 1e-12


def test_signal_forgetting_is_monotone_and_reaches_null_limit():
    spikes = np.array([5.0])
    bias, _, _ = deterministic_curve(spikes, np.array([1.0]), 1.0, 1.0, 250)
    assert np.all(np.diff(bias) >= -1e-14)
    assert bias[-1] > 4.999999
    assert bias[-1] <= 5.0


def test_paper_spikes_have_expected_theoretical_early_stops():
    stops = []
    for spike in (5.0, 25.0, 100.0):
        _, _, risk = deterministic_curve(np.array([spike]), np.array([1.0]), 1.0, 1.0, 15)
        stops.append(int(np.argmin(risk)))
    assert stops == [1, 2, 3]


def test_qr_projection_is_idempotent_and_reduces_to_row_space():
    rng = np.random.default_rng(8)
    x = rng.normal(size=(20, 40))
    vector = rng.normal(size=40)
    projected = qr_row_projector(x, vector)
    assert np.linalg.norm(qr_row_projector(x, projected) - projected) < 1e-10
    assert np.linalg.norm(x @ projected - x @ vector) < 1e-10


def test_initial_minimum_norm_fit_interpolates_labels():
    rng = np.random.default_rng(9)
    x = rng.normal(size=(18, 36))
    y = rng.normal(size=18)
    estimate = initial_ridgeless(x, y)
    assert np.linalg.norm(x @ estimate - y) < 1e-10


def test_multispike_retention_is_strong_to_weak():
    result = spectral_simulation(n=40, p=80, trials=10, iterations=6, seed=10)
    assert result["strict_observed_ordering"]
    assert result["log_absolute_retention_correlation"] > 0.9


def test_claim_five_checker_accepts_only_denoising_then_forgetting():
    assert trajectory_passes([47.7, 45.5, 43.6, 44.8, 45.0])
    assert not trajectory_passes([47.7, 46.0, 45.0, 44.0, 43.0])
    assert not trajectory_passes([47.7, 47.7, 47.7, 47.7, 47.7])
