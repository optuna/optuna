from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from optuna.distributions import BaseDistribution
from optuna.distributions import CategoricalDistribution
from optuna.distributions import FloatDistribution
from optuna.study import create_study
from optuna.trial import create_trial
from optuna.visualization._contour import _AxisInfo
from optuna.visualization._contour import _get_contour_info
from optuna.visualization._contour import _PlotValues
from optuna.visualization._contour import _SubContourInfo
from optuna.visualization.matplotlib import plot_contour
from optuna.visualization.matplotlib._contour import _calculate_griddata
from optuna.visualization.matplotlib._contour import _create_zmap
from optuna.visualization.matplotlib._contour import _interpolate_zmap
from optuna.visualization.matplotlib._matplotlib_imports import plt


def test_create_zmap() -> None:
    x_values = np.arange(10)
    y_values = np.arange(10)
    z_values = list(np.random.rand(10))

    # we are testing for exact placement of z_values
    # so also passing x_values and y_values as xi and yi
    zmap = _create_zmap(x_values.tolist(), y_values.tolist(), z_values, x_values, y_values)

    assert len(zmap) == len(z_values)
    for coord, value in zmap.items():
        # test if value under coordinate
        # still refers to original trial value
        xidx = coord[0]
        yidx = coord[1]
        assert xidx == yidx
        assert z_values[xidx] == value


def test_interpolate_zmap() -> None:
    contour_point_num = 2
    zmap = {(0, 0): 1.0, (1, 1): 4.0}
    expected = np.array([[1.0, 2.5], [2.5, 4.0]])

    actual = _interpolate_zmap(zmap, contour_point_num)

    assert np.allclose(expected, actual)


@pytest.mark.parametrize(
    "distributions,trial_specs,params,expected_subplots",
    [
        (
            {"x": FloatDistribution(0.0, 2.0), "y": FloatDistribution(0.0, 2.0)},
            [
                ({"x": 0.2}, 1.0, 1.0),
                ({"x": 0.5, "y": 0.5}, 0.5, -1.0),
                ({"x": 1.5, "y": 1.5}, 1.5, 1.0),
            ],
            ["x", "y"],
            [(0, 0, _PlotValues([0.5], [0.5]), _PlotValues([1.5], [1.5]))],
        ),
        (
            {"x": FloatDistribution(0.0, 2.0), "y": FloatDistribution(0.0, 2.0)},
            [
                ({"x": 0.5, "y": 0.5}, 0.5, -1.0),
                ({"x": 1.0}, 1.0, 1.0),
                ({"x": 1.5, "y": 1.5}, 1.5, -1.0),
            ],
            ["x", "y"],
            [(0, 0, _PlotValues([0.5, 1.5], [0.5, 1.5]), _PlotValues([], []))],
        ),
        (
            {
                "a": FloatDistribution(0.0, 3.0),
                "b": FloatDistribution(0.0, 3.0),
                "c": FloatDistribution(0.0, 3.0),
            },
            [
                ({"a": 0.2, "b": 0.3}, 1.0, 1.0),
                ({"a": 1.0, "b": 1.0, "c": 1.0}, 0.2, -1.0),
                ({"a": 2.0, "b": 2.0, "c": 2.0}, 2.0, -1.0),
                ({"a": 2.5, "b": 2.5, "c": 2.5}, 2.5, 1.0),
            ],
            ["a", "b", "c"],
            [
                (1, 0, _PlotValues([1.0, 2.0], [1.0, 2.0]), _PlotValues([0.2, 2.5], [0.3, 2.5])),
                (2, 0, _PlotValues([1.0, 2.0], [1.0, 2.0]), _PlotValues([2.5], [2.5])),
                (0, 2, _PlotValues([1.0, 2.0], [1.0, 2.0]), _PlotValues([2.5], [2.5])),
            ],
        ),
        (
            {
                "cat": CategoricalDistribution(["alpha", "beta", None]),
                "x": FloatDistribution(0.0, 10.0),
            },
            [
                ({"cat": None}, 2.0, 1.0),
                ({"cat": "alpha", "x": 2.0}, 0.5, -1.0),
                ({"cat": None, "x": 8.0}, 0.8, -1.0),
                ({"cat": "beta", "x": 5.0}, 1.5, 1.0),
            ],
            ["cat", "x"],
            [(0, 0, _PlotValues([1, 0], [2.0, 8.0]), _PlotValues([2], [5.0]))],
        ),
        (
            {"x": FloatDistribution(1e-2, 1.0, log=True), "y": FloatDistribution(0.0, 10.0)},
            [({"x": 0.05, "y": 1.0}, 0.2, -0.5), ({"x": 0.5, "y": 8.0}, 1.2, 0.5)],
            ["x", "y"],
            [(0, 0, _PlotValues([0.05], [1.0]), _PlotValues([0.5], [8.0]))],
        ),
    ],
)
def test_calculate_griddata_constraints(
    distributions: dict[str, BaseDistribution],
    trial_specs: list[tuple[dict[str, Any], float, float]],
    params: list[str],
    expected_subplots: list[tuple[int, int, _PlotValues, _PlotValues]],
) -> None:
    study = create_study()
    for trial_params, value, constraint in trial_specs:
        study.add_trial(
            create_trial(
                params=trial_params,
                distributions={name: distributions[name] for name in trial_params},
                value=value,
                constraints={"c": constraint},
            )
        )

    info = _get_contour_info(study, params=params)
    for row, col, expected_feasible, expected_infeasible in expected_subplots:
        _, feasible, infeasible = _calculate_griddata(info.sub_plot_infos[row][col])
        assert feasible == expected_feasible
        assert infeasible == expected_infeasible

    plot_contour(study, params=params)
    plt.close()


def test_calculate_griddata_without_constraints() -> None:
    info = _SubContourInfo(
        xaxis=_AxisInfo("x", (-0.1, 2.1), False, False, [-0.1, 0.0, 2.0, 2.1], [0.0, None, 2.0]),
        yaxis=_AxisInfo("y", (-0.1, 2.1), False, False, [-0.1, 0.0, 2.0, 2.1], [0.0, 1.0, 2.0]),
        z_values={(1, 1): 0.0, (2, 2): 1.0},
    )
    zi, feasible, infeasible = _calculate_griddata(info)
    assert len(zi) > 0
    assert feasible == _PlotValues([], [])
    assert infeasible == _PlotValues([], [])
