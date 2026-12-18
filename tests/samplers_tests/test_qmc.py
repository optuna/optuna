from __future__ import annotations

from collections import Counter
from decimal import Inexact
from decimal import localcontext
from typing import Any
from typing import TYPE_CHECKING
from unittest.mock import Mock
from unittest.mock import patch
import warnings

import numpy as np
import pytest

import optuna
from optuna.trial import Trial
from optuna.trial import TrialState


if TYPE_CHECKING:
    from optuna.distributions import BaseDistribution


_SEARCH_SPACE = {
    "x1": optuna.distributions.IntDistribution(0, 10),
    "x2": optuna.distributions.IntDistribution(1, 10, log=True),
    "x3": optuna.distributions.FloatDistribution(0, 10),
    "x4": optuna.distributions.FloatDistribution(1, 10, log=True),
    "x5": optuna.distributions.FloatDistribution(1, 10, step=3),
    "x6": optuna.distributions.CategoricalDistribution([1, 4, 7, 10]),
}


# TODO(kstoneriv3): `QMCSampler` can be initialized without this wrapper
# Remove this after the experimental warning is removed.
def _init_QMCSampler_without_exp_warning(**kwargs: Any) -> optuna.samplers.QMCSampler:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)
        sampler = optuna.samplers.QMCSampler(**kwargs)
    return sampler


def test_experimental_warning() -> None:
    with pytest.warns(optuna.exceptions.ExperimentalWarning):
        optuna.samplers.QMCSampler()


@pytest.mark.parametrize("qmc_type", ["sobol", "halton", "non-qmc"])
def test_invalid_qmc_type(qmc_type: str) -> None:
    if qmc_type == "non-qmc":
        with pytest.raises(ValueError):
            _init_QMCSampler_without_exp_warning(qmc_type=qmc_type)
    else:
        _init_QMCSampler_without_exp_warning(qmc_type=qmc_type)


def test_initial_seeding() -> None:
    with patch.object(optuna.samplers.QMCSampler, "_log_asynchronous_seeding") as mock_log_async:
        sampler = _init_QMCSampler_without_exp_warning(scramble=True)
    mock_log_async.assert_called_once()
    assert isinstance(sampler._seed, int)


def test_infer_relative_search_space() -> None:
    def objective(trial: Trial) -> float:
        ret: float = trial.suggest_int("x1", 0, 10)
        ret += trial.suggest_int("x2", 1, 10, log=True)
        ret += trial.suggest_float("x3", 0, 10)
        ret += trial.suggest_float("x4", 1, 10, log=True)
        ret += trial.suggest_float("x5", 1, 10, step=3)
        _ = trial.suggest_categorical("x6", [1, 4, 7, 10])
        return ret

    sampler = _init_QMCSampler_without_exp_warning()
    study = optuna.create_study(sampler=sampler)
    trial = Mock()
    # In case no past trials and no pending trials.
    assert sampler.infer_relative_search_space(study, trial) == {}

    # In case there are pending trials but no past trials.
    running_trial = study.ask()
    running_trial.suggest_int("x1", 0, 10)
    running_trial.suggest_categorical("x6", [1, 4, 7, 10])

    speculative_space = sampler.infer_relative_search_space(study, trial)
    assert set(speculative_space.keys()) == {"x1", "x6"}

    # In case there is a past trial.
    study.optimize(objective, n_trials=1)
    relative_search_space = sampler.infer_relative_search_space(study, trial)
    assert len(relative_search_space.keys()) == 6
    assert set(relative_search_space.keys()) == {"x1", "x2", "x3", "x4", "x5", "x6"}


def test_infer_relative_search_space_without_any() -> None:
    sampler = _init_QMCSampler_without_exp_warning()
    study = optuna.create_study(sampler=sampler)
    assert sampler.infer_relative_search_space(study, Mock()) == {}


@pytest.mark.parametrize("n_trials", [1, 2])
def test_infer_relative_search_space_with_suggested_running(n_trials: int) -> None:
    sampler = _init_QMCSampler_without_exp_warning()
    study = optuna.create_study(sampler=sampler)

    for _ in range(n_trials):
        trial = study.ask()
        trial.suggest_float("a", 1, 10)
        trial.suggest_float("b", -10, 2)

    search_space = sampler.infer_relative_search_space(study, Mock())
    assert set(search_space) == {"a", "b"}


def test_infer_relative_search_space_with_ask_fixed() -> None:
    sampler = _init_QMCSampler_without_exp_warning()
    study = optuna.create_study(sampler=sampler)
    dists: dict[str, BaseDistribution] = {
        "a": optuna.distributions.FloatDistribution(1, 10),
        "b": optuna.distributions.FloatDistribution(-10, 2),
    }
    study.ask(fixed_distributions=dists)
    search_space = sampler.infer_relative_search_space(study, Mock())
    assert "a" in search_space
    assert "b" in search_space


def test_sample_independent() -> None:
    def objective(t: Trial) -> float:
        return t.suggest_categorical("x", [1.0, 2.0])

    independent_sampler = optuna.samplers.RandomSampler()

    with patch.object(
        independent_sampler, "sample_independent", wraps=independent_sampler.sample_independent
    ) as mock_sample_indep:
        sampler = _init_QMCSampler_without_exp_warning(independent_sampler=independent_sampler)
        study = optuna.create_study(sampler=sampler)
        study.optimize(objective, n_trials=1)
        assert mock_sample_indep.call_count == 1

        # Relative sampling now covers categorical distributions, so the second trial is sampled
        # relatively and `independent_sampler.sample_independent` is not called again.
        study.optimize(objective, n_trials=1)
        assert mock_sample_indep.call_count == 1

        # Unseen parameter is sampled by independent sampler.
        def new_objective(t: Trial) -> int:
            return t.suggest_int("y", 0, 10)

        study.optimize(new_objective, n_trials=1)
        assert mock_sample_indep.call_count == 2


def test_warn_asynchronous_seeding() -> None:
    # Relative sampling of `QMCSampler` does not support categorical distribution.
    # Thus, `independent_sampler.sample_independent` is called twice.
    # '_log_independent_sampling is not called in the first trial so called once in total.
    def objective(t: Trial) -> float:
        return t.suggest_categorical("x", [1.0, 2.0])

    with patch.object(optuna.samplers.QMCSampler, "_log_asynchronous_seeding") as mock_log_async:
        sampler = _init_QMCSampler_without_exp_warning(
            scramble=True, warn_asynchronous_seeding=False
        )
        study = optuna.create_study(sampler=sampler)
        study.optimize(objective, n_trials=2)

        assert mock_log_async.call_count == 0

        sampler = _init_QMCSampler_without_exp_warning(scramble=True)
        study = optuna.create_study(sampler=sampler)
        study.optimize(objective, n_trials=2)

        assert mock_log_async.call_count == 1


def test_warn_independent_sampling() -> None:
    # A per-trial parameter name forces the dynamic-search-space fallback, which is what
    # `warn_independent_sampling` gates. `_log_independent_sampling` is not called on the first
    # trial, so it is called once in total when warning is enabled.
    def objective(t: Trial) -> float:
        return t.suggest_float(f"x{t.number}", 0, 1)

    with patch.object(optuna.samplers.QMCSampler, "_log_independent_sampling") as mock_log_indep:
        sampler = _init_QMCSampler_without_exp_warning(warn_independent_sampling=False)
        study = optuna.create_study(sampler=sampler)
        study.optimize(objective, n_trials=2)

        assert mock_log_indep.call_count == 0

        sampler = _init_QMCSampler_without_exp_warning()
        study = optuna.create_study(sampler=sampler)
        study.optimize(objective, n_trials=2)

        assert mock_log_indep.call_count == 1


def test_sample_relative() -> None:
    search_space = _SEARCH_SPACE.copy()
    sampler = _init_QMCSampler_without_exp_warning()
    study = optuna.create_study(sampler=sampler)
    trial = Mock()
    # Make sure that sample type, shape is OK.
    for _ in range(3):
        sample = sampler.sample_relative(study, trial, search_space)
        assert 0 <= sample["x1"] <= 10
        assert 1 <= sample["x2"] <= 10
        assert 0 <= sample["x3"] <= 10
        assert 1 <= sample["x4"] <= 10
        assert 1 <= sample["x5"] <= 10

        assert isinstance(sample["x1"], int)
        assert isinstance(sample["x2"], int)
        assert sample["x5"] in (1, 4, 7, 10)
        assert sample["x6"] in (1, 4, 7, 10)

    # If empty search_space, return {}.
    assert sampler.sample_relative(study, trial, {}) == {}


def test_sample_relative_categorical() -> None:
    # A categorical parameter is sampled by QMC rather than the independent fallback: every draw
    # is a valid choice, and the sequence covers more than one option. See issue #6617.
    search_space: dict[str, BaseDistribution] = {
        "c": optuna.distributions.CategoricalDistribution(["a", "b", "c", "d"]),
    }
    sampler = _init_QMCSampler_without_exp_warning(qmc_type="halton", seed=0)
    study = optuna.create_study(sampler=sampler)
    trial = Mock()
    seen = set()
    for _ in range(16):
        value = sampler.sample_relative(study, trial, search_space)["c"]
        assert value in ("a", "b", "c", "d")
        seen.add(value)
    assert len(seen) > 1


@pytest.mark.parametrize("n", [4, 16])
def test_sample_relative_categorical_balanced(n: int) -> None:
    # Unscrambled Sobol at n = 2^m must draw every choice equally often. Binning through
    # np.round broke this structurally: Sobol values are dyadic, so many coordinates land
    # exactly on the bin boundaries and round-half-to-even overdraws the even indices.
    search_space: dict[str, BaseDistribution] = {
        "c": optuna.distributions.CategoricalDistribution(["a", "b", "c", "d"]),
    }
    sampler = _init_QMCSampler_without_exp_warning(qmc_type="sobol", scramble=False)
    study = optuna.create_study(sampler=sampler)
    trial = Mock()
    counts = Counter(sampler.sample_relative(study, trial, search_space)["c"] for _ in range(n))
    assert counts == {"a": n // 4, "b": n // 4, "c": n // 4, "d": n // 4}


@pytest.mark.parametrize("n", [4, 16])
def test_sample_relative_int_balanced(n: int) -> None:
    search_space: dict[str, BaseDistribution] = {
        "x": optuna.distributions.IntDistribution(0, 3),
    }
    sampler = _init_QMCSampler_without_exp_warning(qmc_type="sobol", scramble=False)
    study = optuna.create_study(sampler=sampler)
    trial = Mock()
    counts = Counter(sampler.sample_relative(study, trial, search_space)["x"] for _ in range(n))
    assert counts == {0: n // 4, 1: n // 4, 2: n // 4, 3: n // 4}


@pytest.mark.parametrize("n", [4, 16])
def test_sample_relative_float_with_step_balanced(n: int) -> None:
    search_space: dict[str, BaseDistribution] = {
        "x": optuna.distributions.FloatDistribution(0.0, 0.75, step=0.25),
    }
    sampler = _init_QMCSampler_without_exp_warning(qmc_type="sobol", scramble=False)
    study = optuna.create_study(sampler=sampler)
    # The first trial is sampled by the independent sampler, so start counting after it.
    study.ask(fixed_distributions=search_space)
    counts = Counter(study.ask(fixed_distributions=search_space).params["x"] for _ in range(n))
    assert counts == {0.0: n // 4, 0.25: n // 4, 0.5: n // 4, 0.75: n // 4}


@pytest.mark.parametrize(
    ("low", "high", "suggest_kwargs", "expected_counts"),
    [
        (0, 3, {}, {0: 4, 1: 4, 2: 4, 3: 4}),
        (-2, 1, {}, {-2: 4, -1: 4, 0: 4, 1: 4}),
        (0, 6, {"step": 2}, {0: 4, 2: 4, 4: 4, 6: 4}),
        (-3, 3, {"step": 2}, {-3: 4, -1: 4, 1: 4, 3: 4}),
    ],
)
def test_qmc_sampler_suggest_int_balanced(
    low: int, high: int, suggest_kwargs: dict[str, Any], expected_counts: dict[int, int]
) -> None:
    sampler = _init_QMCSampler_without_exp_warning(qmc_type="sobol", scramble=False)
    study = optuna.create_study(sampler=sampler)

    def objective(trial: Trial) -> float:
        trial.suggest_int("x", low, high, **suggest_kwargs)
        return 0.0

    study.optimize(objective, n_trials=17)
    counts = Counter(t.params["x"] for t in study.trials[1:])
    assert counts == expected_counts


@pytest.mark.parametrize("suggest_kwargs", [{}, {"step": 2}, {"log": True}])
def test_qmc_sampler_suggest_int_single_value(suggest_kwargs: dict[str, Any]) -> None:
    sampler = _init_QMCSampler_without_exp_warning(qmc_type="sobol", scramble=False)
    study = optuna.create_study(sampler=sampler)

    def objective(trial: Trial) -> float:
        if suggest_kwargs == {"step": 2}:
            value = trial.suggest_int("x", 5, 5, step=2)
        elif suggest_kwargs == {"log": True}:
            value = trial.suggest_int("x", 1, 1, log=True)
        else:
            value = trial.suggest_int("x", 5, 5)
        assert value in (1, 5)
        return 0.0

    study.optimize(objective, n_trials=5)
    observed = {t.params["x"] for t in study.trials}
    assert len(observed) == 1
    assert observed in ({5}, {1})


def test_qmc_sampler_suggest_int_log_samples_valid_values() -> None:
    sampler = _init_QMCSampler_without_exp_warning(qmc_type="sobol", scramble=False)
    study = optuna.create_study(sampler=sampler)

    def objective(trial: Trial) -> float:
        trial.suggest_int("x", 1, 8, log=True)
        return 0.0

    study.optimize(objective, n_trials=129)
    counts = Counter(t.params["x"] for t in study.trials[1:])
    assert set(counts) == set(range(1, 9))
    assert all(count > 0 for count in counts.values())


@pytest.mark.parametrize(
    ("low", "high", "step", "values"),
    [
        (-0.3, 0.0, 0.1, [-0.3, -0.2, -0.1, 0.0]),
        (0.0, 0.3, 0.1, [0.0, 0.1, 0.2, 0.3]),
        (0.0, 0.75, 0.25, [0.0, 0.25, 0.5, 0.75]),
    ],
)
def test_qmc_sampler_suggest_float_balanced(
    low: float, high: float, step: float, values: list[float]
) -> None:
    sampler = _init_QMCSampler_without_exp_warning(qmc_type="sobol", scramble=False)
    study = optuna.create_study(sampler=sampler)

    def objective(trial: Trial) -> float:
        return trial.suggest_float("x", low, high, step=step)

    study.optimize(objective, n_trials=5)
    assert Counter(t.params["x"] for t in study.trials[1:]) == dict.fromkeys(values, 1)
    study.optimize(objective, n_trials=12)
    assert Counter(t.params["x"] for t in study.trials[1:]) == dict.fromkeys(values, 4)


@pytest.mark.parametrize("trap_inexact", [False, True])
def test_qmc_stepped_float_ignores_ambient_decimal_context(trap_inexact: bool) -> None:
    sampler = _init_QMCSampler_without_exp_warning(qmc_type="sobol", scramble=False)
    study = optuna.create_study(sampler=sampler)
    distribution = optuna.distributions.FloatDistribution(1.2345, 1.2348, step=0.0001)
    study.add_trial(
        optuna.trial.create_trial(params={"x": 1.2345}, distributions={"x": distribution}, value=0)
    )

    samples = []
    with localcontext() as context:
        context.prec = 3
        context.traps[Inexact] = trap_inexact
        for _ in range(4):
            trial = study.ask({"x": distribution})
            samples.append(trial.params["x"])
            study.tell(trial, 0)

    assert sorted(samples) == [1.2345, 1.2346, 1.2347, 1.2348]


def test_sample_relative_categorical_single_choice() -> None:
    search_space: dict[str, BaseDistribution] = {
        "c": optuna.distributions.CategoricalDistribution(["only"]),
    }
    sampler = _init_QMCSampler_without_exp_warning(qmc_type="sobol", scramble=False)
    study = optuna.create_study(sampler=sampler)
    assert sampler.sample_relative(study, Mock(), search_space)["c"] == "only"


def test_sample_relative_halton() -> None:
    n, d = 8, 5
    search_space: dict[str, BaseDistribution] = {
        f"x{i}": optuna.distributions.FloatDistribution(0, 1) for i in range(d)
    }
    sampler = _init_QMCSampler_without_exp_warning(scramble=False, qmc_type="halton")
    study = optuna.create_study(sampler=sampler)
    trial = Mock()
    # Make sure that sample type, shape is OK.
    samples = np.zeros((n, d))
    for i in range(n):
        sample = sampler.sample_relative(study, trial, search_space)
        for j in range(d):
            samples[i, j] = sample[f"x{j}"]
    ref_samples = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [0.5, 0.33333333, 0.2, 0.14285714, 0.09090909],
            [0.25, 0.66666667, 0.4, 0.28571429, 0.18181818],
            [0.75, 0.11111111, 0.6, 0.42857143, 0.27272727],
            [0.125, 0.44444444, 0.8, 0.57142857, 0.36363636],
            [0.625, 0.77777778, 0.04, 0.71428571, 0.45454545],
            [0.375, 0.22222222, 0.24, 0.85714286, 0.54545455],
            [0.875, 0.55555556, 0.44, 0.02040816, 0.63636364],
        ]
    )
    # If empty search_space, return {}.
    np.testing.assert_allclose(samples, ref_samples, rtol=1e-6)


def test_sample_relative_sobol() -> None:
    n, d = 8, 5
    search_space: dict[str, BaseDistribution] = {
        f"x{i}": optuna.distributions.FloatDistribution(0, 1) for i in range(d)
    }
    sampler = _init_QMCSampler_without_exp_warning(scramble=False, qmc_type="sobol")
    study = optuna.create_study(sampler=sampler)
    trial = Mock()
    # Make sure that sample type, shape is OK.
    samples = np.zeros((n, d))
    for i in range(n):
        sample = sampler.sample_relative(study, trial, search_space)
        for j in range(d):
            samples[i, j] = sample[f"x{j}"]
    ref_samples = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [0.5, 0.5, 0.5, 0.5, 0.5],
            [0.75, 0.25, 0.25, 0.25, 0.75],
            [0.25, 0.75, 0.75, 0.75, 0.25],
            [0.375, 0.375, 0.625, 0.875, 0.375],
            [0.875, 0.875, 0.125, 0.375, 0.875],
            [0.625, 0.125, 0.875, 0.625, 0.625],
            [0.125, 0.625, 0.375, 0.125, 0.125],
        ]
    )

    # If empty search_space, return {}.
    np.testing.assert_allclose(samples, ref_samples, rtol=1e-6)


@pytest.mark.parametrize("scramble", [True, False])
@pytest.mark.parametrize("qmc_type", ["sobol", "halton"])
@pytest.mark.parametrize("seed", [0, 12345])
def test_sample_relative_seeding(scramble: bool, qmc_type: str, seed: int) -> None:
    def objective(t: Trial) -> float:
        return t.suggest_float("x", 0, 1)

    # Base case.
    sampler = _init_QMCSampler_without_exp_warning(scramble=scramble, qmc_type=qmc_type, seed=seed)
    study = optuna.create_study(sampler=sampler)
    study.optimize(objective, n_trials=10, n_jobs=1)
    past_trials = study._storage.get_all_trials(study._study_id, states=(TrialState.COMPLETE,))
    past_trials = [t for t in past_trials if t.number > 0]
    values = [t.params["x"] for t in past_trials]

    # Sequential case.
    sampler = _init_QMCSampler_without_exp_warning(scramble=scramble, qmc_type=qmc_type, seed=seed)
    study = optuna.create_study(sampler=sampler)
    study.optimize(objective, n_trials=10, n_jobs=1)
    past_trials_sequential = study._storage.get_all_trials(
        study._study_id, states=(TrialState.COMPLETE,)
    )
    past_trials_sequential = [t for t in past_trials_sequential if t.number > 0]
    values_sequential = [t.params["x"] for t in past_trials_sequential]
    np.testing.assert_allclose(values, values_sequential, rtol=1e-6)

    # Parallel case (n_jobs=3):
    # Same parameters might be evaluated multiple times.
    sampler = _init_QMCSampler_without_exp_warning(scramble=scramble, qmc_type=qmc_type, seed=seed)
    study = optuna.create_study(sampler=sampler)
    study.optimize(objective, n_trials=30, n_jobs=3)
    past_trials_parallel = study._storage.get_all_trials(
        study._study_id, states=(TrialState.COMPLETE,)
    )
    past_trials_parallel = [t for t in past_trials_parallel if t.number > 0]
    values_parallel = [t.params["x"] for t in past_trials_parallel]
    for v in values:
        assert np.any(np.isclose(v, values_parallel, rtol=1e-6)), (
            f"v: {v} of values: {values} is not included in values_parallel: {values_parallel}."
        )


def test_call_after_trial() -> None:
    sampler = _init_QMCSampler_without_exp_warning()
    study = optuna.create_study(sampler=sampler)
    with patch.object(
        sampler._independent_sampler, "after_trial", wraps=sampler._independent_sampler.after_trial
    ) as mock_object:
        study.optimize(lambda _: 1.0, n_trials=1)
        assert mock_object.call_count == 1


@pytest.mark.parametrize("qmc_type", ["sobol", "halton"])
def test_sample_qmc(qmc_type: str) -> None:
    sampler = _init_QMCSampler_without_exp_warning(qmc_type=qmc_type)
    study = Mock()
    search_space = _SEARCH_SPACE.copy()

    with patch.object(sampler, "_find_sample_id", side_effect=[0, 1, 2, 4, 9]) as _:
        # Make sure that the shape of sample is correct. A categorical parameter contributes a
        # single dimension, so the six-parameter space yields a width-six sample.
        sample = sampler._sample_qmc(study, search_space)
        assert sample.shape == (1, 6)


def test_find_sample_id() -> None:
    sampler = _init_QMCSampler_without_exp_warning(qmc_type="halton", seed=0)
    study = optuna.create_study()
    for i in range(5):
        assert sampler._find_sample_id(study, {}) == i

    # Change seed but without scramble. The hash should remain the same.
    with patch.object(sampler, "_seed", 1) as _:
        assert sampler._find_sample_id(study, {}) == 5

        # Seed is considered only when scrambling is enabled.
        with patch.object(sampler, "_scramble", True) as _:
            assert sampler._find_sample_id(study, {}) == 0

    # Change qmc_type.
    with patch.object(sampler, "_qmc_type", "sobol") as _:
        assert sampler._find_sample_id(study, {}) == 0


def test_infer_relative_search_space_dynamic_warning() -> None:
    sampler = _init_QMCSampler_without_exp_warning()
    study = optuna.create_study(sampler=sampler)

    # Simulating distributed setup with a dynamic search space (partial intersection).
    trial1 = study.ask()
    trial1.suggest_float("x", 0, 1)
    trial1.suggest_float("y", 0, 1)

    trial2 = study.ask()
    trial2.suggest_float("x", 0, 1)
    trial2.suggest_float("z", 0, 1)

    trial_mock = Mock()

    with patch("optuna.samplers._qmc._logger.warning") as mock_warning:
        sampler.infer_relative_search_space(study, trial_mock)
        assert mock_warning.call_count == 1


def test_find_sample_id_partial_fix() -> None:
    def _objective(trial: optuna.Trial) -> float:
        x = trial.suggest_float("x", -5, 5)
        y = trial.suggest_float("y", -5, 5)
        return (x - 2) ** 2 + (y - 2) ** 2

    study = optuna.create_study()
    base_sampler = optuna.samplers.QMCSampler()
    study.sampler = base_sampler
    study.optimize(_objective, n_trials=8)
    # The first trial is used to identify the search space, so it's not counted for QMC.
    assert base_sampler._find_sample_id(study, search_space=study.trials[-1].distributions) == 7
    study.sampler = optuna.samplers.PartialFixedSampler(
        fixed_params={"x": study.best_params["x"]}, base_sampler=base_sampler
    )
    study.optimize(_objective, n_trials=8)
    partial_search_space = {"y": study.trials[-1].distributions["y"]}
    assert base_sampler._find_sample_id(study, search_space=partial_search_space) == 8
