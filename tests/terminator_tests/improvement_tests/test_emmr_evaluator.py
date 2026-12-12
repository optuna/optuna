from __future__ import annotations

import math
import sys
from unittest.mock import patch

import numpy as np
import pytest
import torch

from optuna.distributions import FloatDistribution
from optuna.study import StudyDirection
from optuna.terminator import EMMREvaluator
from optuna.terminator.improvement import emmr
from optuna.terminator.improvement.emmr import MARGIN_FOR_NUMARICAL_STABILITY
from optuna.trial import create_trial
from optuna.trial import FrozenTrial


def test_emmr_evaluate() -> None:
    evaluator = EMMREvaluator(min_n_trials=3)
    trials = [
        create_trial(
            value=i,
            distributions={"a": FloatDistribution(-1.0, 10.0)},
            params={"a": float(i)},
        )
        for i in range(3)
    ]
    criterion = evaluator.evaluate(trials=trials, study_direction=StudyDirection.MAXIMIZE)
    assert np.isfinite(criterion)
    assert criterion < sys.float_info.max


def test_emmr_kl_term_uses_posterior_without_latest_observation() -> None:
    # The KL term (Eq. (4) of Ishibashi et al., 2023) needs mu_{t-1}(x_t) and sigma_{t-1}(x_t),
    # i.e., the posterior at the latest point given only the first (t-1) observations.
    rng = np.random.default_rng(0)
    xs = rng.uniform(size=(12, 2))
    trials = [
        create_trial(
            value=float(np.sin(6 * x[0]) + x[1] ** 2),
            distributions={"a": FloatDistribution(0.0, 1.0), "b": FloatDistribution(0.0, 1.0)},
            params={"a": float(x[0]), "b": float(x[1])},
        )
        for x in xs
    ]
    calls = []
    original = emmr._compute_gp_posterior

    def spy(x_params: np.ndarray, gpr: object) -> tuple[float, float]:
        result = original(x_params, gpr)  # type: ignore[arg-type]
        calls.append((x_params, gpr, result))
        return result

    with patch.object(emmr, "_compute_gp_posterior", spy):
        EMMREvaluator(seed=0).evaluate(trials=trials, study_direction=StudyDirection.MAXIMIZE)

    x_t, gpr, (mean, var) = next(c for c in calls if np.array_equal(c[0], xs[-1]))
    X_prev = torch.from_numpy(xs[:-1])
    cov = gpr.kernel(X_prev, X_prev) + gpr.noise_var * torch.eye(len(X_prev))  # type: ignore
    k_x = gpr.kernel(torch.from_numpy(x_t[None]), X_prev)[0]  # type: ignore
    y = np.array([t.value for t in trials])
    y_prev = torch.from_numpy(((y - y.mean()) / y.std())[:-1])
    expected_mean = (k_x @ torch.linalg.solve(cov, y_prev)).item()
    expected_var = (gpr.kernel_scale - k_x @ torch.linalg.solve(cov, k_x)).item()  # type: ignore
    assert math.isclose(mean, expected_mean, rel_tol=1e-6, abs_tol=1e-9)
    assert math.isclose(var, expected_var, rel_tol=1e-6, abs_tol=1e-12)


def test_emmr_evaluate_with_invalid_argument() -> None:
    with pytest.raises(ValueError):
        EMMREvaluator(min_n_trials=1)


def test_emmr_evaluate_with_insufficient_trials() -> None:
    evaluator = EMMREvaluator()
    trials: list[FrozenTrial] = []
    for _ in range(2):
        criterion = evaluator.evaluate(trials=trials, study_direction=StudyDirection.MAXIMIZE)
        assert math.isclose(criterion, sys.float_info.max * MARGIN_FOR_NUMARICAL_STABILITY)
        trials.append(create_trial(value=0, distributions={}, params={}))


def test_emmr_evaluate_with_empty_intersection_search_space() -> None:
    evaluator = EMMREvaluator()
    trials = [create_trial(value=0, distributions={}, params={}) for _ in range(3)]
    with pytest.warns(UserWarning):
        criterion = evaluator.evaluate(trials=trials, study_direction=StudyDirection.MAXIMIZE)
    assert math.isclose(criterion, sys.float_info.max * MARGIN_FOR_NUMARICAL_STABILITY)
