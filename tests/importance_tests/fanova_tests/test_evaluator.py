from __future__ import annotations

import itertools
import math

import pytest

import optuna
from optuna.distributions import BaseDistribution
from optuna.distributions import CategoricalDistribution
from optuna.importance import FanovaImportanceEvaluator
from optuna.trial import create_trial


@pytest.mark.parametrize("n_choices", [2, 10])
def test_categorical_and_float_importance(n_choices: int) -> None:
    p = 1 / n_choices
    scale = math.sqrt(12 * p * (1 - p))

    def objective(trial: optuna.Trial) -> float:
        category = trial.suggest_categorical("category", list(range(n_choices)))
        x = trial.suggest_float("x", 0, 1)
        return float(category == 0) + scale * x

    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    study.optimize(objective, n_trials=400)

    importances = FanovaImportanceEvaluator(n_trees=8, seed=0).evaluate(study)
    assert importances == pytest.approx({"category": 0.5, "x": 0.5}, abs=0.01)


@pytest.mark.parametrize("n_choices", [2, 4, 8])
def test_two_categorical_importances(n_choices: int) -> None:
    study = optuna.create_study()
    distributions: dict[str, BaseDistribution] = {
        "a": CategoricalDistribution(list(range(n_choices))),
        "b": CategoricalDistribution([0, 1]),
    }
    for a, b in itertools.product(range(n_choices), range(2)):
        for _ in range(16):
            study.add_trial(
                create_trial(params={"a": a, "b": b}, distributions=distributions, value=a % 2 + b)
            )

    importances = FanovaImportanceEvaluator(n_trees=8, seed=0).evaluate(study)
    assert importances == pytest.approx({"a": 0.5, "b": 0.5})
