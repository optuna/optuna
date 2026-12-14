from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
import pytest

from optuna.samplers import NSGAIISampler
from optuna.study import create_study
from optuna.trial import Trial
from optuna.visualization import plot_hypervolume_history
from optuna.visualization._hypervolume_history import _get_hypervolume_history_info
from optuna.visualization._hypervolume_history import _HypervolumeHistoryInfo


@pytest.mark.parametrize(
    "directions",
    [
        ["minimize", "minimize"],
        ["minimize", "maximize"],
        ["maximize", "minimize"],
        ["maximize", "maximize"],
    ],
)
def test_get_optimization_history_info(
    directions: Sequence[Literal["minimize", "maximize"]],
) -> None:
    signs = [1 if d == "minimize" else -1 for d in directions]

    def objective(trial: Trial) -> Sequence[float]:
        def impl(trial: Trial) -> Sequence[float]:
            if trial.number == 0:
                return 1.5, 1.5  # dominated by the reference_point
            elif trial.number == 1:
                return 0.75, 0.75
            elif trial.number == 2:
                return 0.5, 0.5  # dominates Trial #1
            elif trial.number == 3:
                return 0.5, 0.5  # dominates Trial #1
            elif trial.number == 4:
                return 0.75, 0.25  # incomparable
            return 0.0, 0.0  # dominates all

        values = impl(trial)
        # Set constraint: trial 2 is infeasible
        if trial.number == 2:
            trial.set_constraint("constraint", 1.0)
        else:
            trial.set_constraint("constraint", 0.0)

        return signs[0] * values[0], signs[1] * values[1]

    sampler = NSGAIISampler()
    study = create_study(directions=directions, sampler=sampler)
    study.optimize(objective, n_trials=6)

    reference_point = np.asarray(signs)
    info = _get_hypervolume_history_info(study, reference_point)
    assert info == _HypervolumeHistoryInfo(
        trial_numbers=[0, 1, 2, 3, 4, 5], values=[0.0, 0.0625, 0.0625, 0.25, 0.3125, 1.0]
    )


@pytest.mark.parametrize("direction", ["minimize", "maximize"])
def test_plot_hypervolume_history_with_infinite_objective(
    direction: Literal["minimize", "maximize"],
) -> None:
    sign = 1 if direction == "minimize" else -1
    study = create_study(directions=[direction, "minimize"])
    for first, second in [(-np.inf, 1.0), (0.5, 0.5), (-np.inf, 0.6), (-np.inf, 0.4)]:
        study.tell(study.ask(), [sign * first, second])

    with np.errstate(invalid="raise"):
        figure = plot_hypervolume_history(study, [sign, 1.0])

    assert list(figure.data[0].x) == [0, 1, 2, 3]
    assert list(figure.data[0].y) == [0.0, 0.25, np.inf, np.inf]


@pytest.mark.parametrize("n_objectives", [2, 4])
def test_plot_hypervolume_history_with_large_overlapping_boxes(n_objectives: int) -> None:
    study = create_study(directions=["minimize"] * n_objectives)
    extra = [0.0] * (n_objectives - 2)
    study.tell(study.ask(), [0.0, 0.05, *extra])
    study.tell(study.ask(), [5e306, 0.0, *extra])
    # The third box contains both earlier boxes, so their union is the overlap.
    study.tell(study.ask(), [0.0] * n_objectives)

    with np.errstate(over="raise"):
        figure = plot_hypervolume_history(study, [1e308] + [1.0] * (n_objectives - 1))

    assert list(figure.data[0].y) == pytest.approx([9.5e307, 9.975e307, 1e308])
