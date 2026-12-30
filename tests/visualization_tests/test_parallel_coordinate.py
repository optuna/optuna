from __future__ import annotations

from collections.abc import Callable
from io import BytesIO
import math
from typing import Any
from typing import cast
from typing import Literal

import numpy as np
import pytest

from optuna.distributions import BaseDistribution
from optuna.distributions import CategoricalDistribution
from optuna.distributions import FloatDistribution
from optuna.study import create_study
from optuna.study import Study
from optuna.study._constrained_optimization import _CONSTRAINTS_KEY
from optuna.testing.objectives import fail_objective
from optuna.testing.visualization import prepare_study_with_trials
from optuna.trial import create_trial
from optuna.visualization import matplotlib
from optuna.visualization import plot_parallel_coordinate as plotly_plot_parallel_coordinate
from optuna.visualization._parallel_coordinate import _DimensionInfo
from optuna.visualization._parallel_coordinate import _get_parallel_coordinate_info
from optuna.visualization._parallel_coordinate import _ParallelCoordinateInfo
from optuna.visualization._plotly_imports import go
from optuna.visualization._utils import COLOR_SCALE
from optuna.visualization.matplotlib._matplotlib_imports import Figure
from optuna.visualization.matplotlib._matplotlib_imports import LineCollection
from optuna.visualization.matplotlib._matplotlib_imports import plt


parametrize_plot_parallel_coordinate = pytest.mark.parametrize(
    "plot_parallel_coordinate",
    [plotly_plot_parallel_coordinate, matplotlib.plot_parallel_coordinate],
)


def _create_study_with_failed_trial() -> Study:
    study = create_study()
    study.optimize(fail_objective, n_trials=1, catch=(ValueError,))

    return study


def _create_study_with_categorical_params() -> Study:
    study_categorical_params = create_study()
    distributions: dict[str, BaseDistribution] = {
        "category_a": CategoricalDistribution(("preferred", "opt")),
        "category_b": CategoricalDistribution(("net", "una")),
    }
    study_categorical_params.add_trial(
        create_trial(
            value=0.0,
            params={"category_a": "preferred", "category_b": "net"},
            distributions=distributions,
        )
    )
    study_categorical_params.add_trial(
        create_trial(
            value=2.0,
            params={"category_a": "opt", "category_b": "una"},
            distributions=distributions,
        )
    )
    return study_categorical_params


def _create_study_with_numeric_categorical_params() -> Study:
    study_categorical_params = create_study()
    distributions: dict[str, BaseDistribution] = {
        "category_a": CategoricalDistribution((1, 2)),
        "category_b": CategoricalDistribution((10, 20, 30)),
    }
    study_categorical_params.add_trial(
        create_trial(
            value=0.0,
            params={"category_a": 2, "category_b": 20},
            distributions=distributions,
        )
    )
    study_categorical_params.add_trial(
        create_trial(
            value=1.0,
            params={"category_a": 1, "category_b": 30},
            distributions=distributions,
        )
    )
    study_categorical_params.add_trial(
        create_trial(
            value=2.0,
            params={"category_a": 2, "category_b": 10},
            distributions=distributions,
        )
    )
    return study_categorical_params


def _create_study_with_log_params() -> Study:
    study_log_params = create_study()
    distributions: dict[str, BaseDistribution] = {
        "param_a": FloatDistribution(1e-7, 1e-2, log=True),
        "param_b": FloatDistribution(1, 1000, log=True),
    }
    study_log_params.add_trial(
        create_trial(
            value=0.0,
            params={"param_a": 1e-6, "param_b": 10},
            distributions=distributions,
        )
    )
    study_log_params.add_trial(
        create_trial(
            value=1.0,
            params={"param_a": 2e-5, "param_b": 200},
            distributions=distributions,
        )
    )
    study_log_params.add_trial(
        create_trial(
            value=0.1,
            params={"param_a": 1e-4, "param_b": 30},
            distributions=distributions,
        )
    )
    return study_log_params


def _create_study_with_log_scale_and_str_and_numeric_category() -> Study:
    study_multi_distro_params = create_study()
    distributions: dict[str, BaseDistribution] = {
        "param_a": CategoricalDistribution(("preferred", "opt")),
        "param_b": CategoricalDistribution((1, 2, 10)),
        "param_c": FloatDistribution(1, 1000, log=True),
        "param_d": CategoricalDistribution((1, -1, 2)),
    }
    study_multi_distro_params.add_trial(
        create_trial(
            value=0.0,
            params={"param_a": "preferred", "param_b": 2, "param_c": 30, "param_d": 2},
            distributions=distributions,
        )
    )

    study_multi_distro_params.add_trial(
        create_trial(
            value=1.0,
            params={"param_a": "opt", "param_b": 1, "param_c": 200, "param_d": 2},
            distributions=distributions,
        )
    )

    study_multi_distro_params.add_trial(
        create_trial(
            value=2.0,
            params={"param_a": "preferred", "param_b": 10, "param_c": 10, "param_d": 1},
            distributions=distributions,
        )
    )

    study_multi_distro_params.add_trial(
        create_trial(
            value=3.0,
            params={"param_a": "opt", "param_b": 2, "param_c": 10, "param_d": -1},
            distributions=distributions,
        )
    )
    return study_multi_distro_params


def test_target_is_none_and_study_is_multi_obj() -> None:
    study = create_study(directions=["minimize", "minimize"])
    info = _get_parallel_coordinate_info(study)
    assert info.is_rank_color
    assert info.colorbar_title == "Pareto Rank"


def test_plot_parallel_coordinate_customized_target_name() -> None:
    study = prepare_study_with_trials()
    figure = plotly_plot_parallel_coordinate(study, target_name="Target Name")
    assert figure.layout.xaxis.ticktext[0] == "Target Name"

    figure = matplotlib.plot_parallel_coordinate(study, target_name="Target Name").get_figure()
    assert figure is not None
    assert figure.axes[1].get_ylabel() == "Target Name"


@parametrize_plot_parallel_coordinate
@pytest.mark.parametrize(
    "specific_create_study, params",
    [
        [create_study, None],
        [prepare_study_with_trials, ["param_a", "param_b"]],
        [prepare_study_with_trials, ["param_a", "param_b", "param_c"]],
        [prepare_study_with_trials, ["param_a", "param_b", "param_c", "param_d"]],
        [_create_study_with_failed_trial, None],
        [_create_study_with_categorical_params, None],
        [_create_study_with_numeric_categorical_params, None],
        [_create_study_with_log_params, None],
        [_create_study_with_log_scale_and_str_and_numeric_category, None],
    ],
)
def test_plot_parallel_coordinate(
    plot_parallel_coordinate: Callable[..., Any],
    specific_create_study: Callable[[], Study],
    params: list[str] | None,
) -> None:
    study = specific_create_study()
    figure = plot_parallel_coordinate(study, params=params)
    if isinstance(figure, go.Figure):
        assert figure.to_json()
    else:
        plt.savefig(BytesIO())
        plt.close()


def test_get_parallel_coordinate_info() -> None:
    # Test with no trial.
    study = create_study()
    info = _get_parallel_coordinate_info(study)
    assert info == _ParallelCoordinateInfo(
        dims_objectives=[
            _DimensionInfo(
                label="Objective Value",
                values=(),
                range=(0, 0),
                is_log=False,
                is_cat=False,
                tickvals=[],
                ticktext=[],
            )
        ],
        dims_params=[],
        reverse_scale=True,
        colorbar_title="Objective Value",
        color_values=(),
        draw_order=(),
    )

    study = prepare_study_with_trials()

    # Test with no parameters.
    info = _get_parallel_coordinate_info(study, params=[])
    assert info == _ParallelCoordinateInfo(
        dims_objectives=[
            _DimensionInfo(
                label="Objective Value",
                values=(0.0, 2.0, 1.0),
                range=(0.0, 2.0),
                is_log=False,
                is_cat=False,
                tickvals=[],
                ticktext=[],
            )
        ],
        dims_params=[],
        reverse_scale=True,
        colorbar_title="Objective Value",
        color_values=(0.0, 2.0, 1.0),
        draw_order=(0, 1, 2),
    )

    study_without_missing_params = create_study()
    study_without_missing_params.add_trials([study.trials[0], study.trials[2]])
    study = study_without_missing_params

    # Test with a trial.
    info = _get_parallel_coordinate_info(study, params=["param_a", "param_b"])
    assert info == _ParallelCoordinateInfo(
        dims_objectives=[
            _DimensionInfo(
                label="Objective Value",
                values=(0.0, 1.0),
                range=(0.0, 1.0),
                is_log=False,
                is_cat=False,
                tickvals=[],
                ticktext=[],
            )
        ],
        dims_params=[
            _DimensionInfo(
                label="param_a",
                values=(1.0, 2.5),
                range=(1.0, 2.5),
                is_log=False,
                is_cat=False,
                tickvals=[],
                ticktext=[],
            ),
            _DimensionInfo(
                label="param_b",
                values=(2.0, 1.0),
                range=(1.0, 2.0),
                is_log=False,
                is_cat=False,
                tickvals=[],
                ticktext=[],
            ),
        ],
        reverse_scale=True,
        colorbar_title="Objective Value",
        color_values=(0.0, 1.0),
        draw_order=(0, 1),
    )

    # Test with a trial to select parameter.
    info = _get_parallel_coordinate_info(study, params=["param_a"])
    assert info == _ParallelCoordinateInfo(
        dims_objectives=[
            _DimensionInfo(
                label="Objective Value",
                values=(0.0, 1.0),
                range=(0.0, 1.0),
                is_log=False,
                is_cat=False,
                tickvals=[],
                ticktext=[],
            )
        ],
        dims_params=[
            _DimensionInfo(
                label="param_a",
                values=(1.0, 2.5),
                range=(1.0, 2.5),
                is_log=False,
                is_cat=False,
                tickvals=[],
                ticktext=[],
            ),
        ],
        reverse_scale=True,
        colorbar_title="Objective Value",
        color_values=(0.0, 1.0),
        draw_order=(0, 1),
    )

    # Test with a customized target value.
    with pytest.warns(UserWarning):
        info = _get_parallel_coordinate_info(
            study, params=["param_a"], target=lambda t: t.params["param_b"]
        )
    assert info == _ParallelCoordinateInfo(
        dims_objectives=[
            _DimensionInfo(
                label="Objective Value",
                values=(2.0, 1.0),
                range=(1.0, 2.0),
                is_log=False,
                is_cat=False,
                tickvals=[],
                ticktext=[],
            )
        ],
        dims_params=[
            _DimensionInfo(
                label="param_a",
                values=(1.0, 2.5),
                range=(1.0, 2.5),
                is_log=False,
                is_cat=False,
                tickvals=[],
                ticktext=[],
            ),
        ],
        reverse_scale=True,
        colorbar_title="Objective Value",
        color_values=(2.0, 1.0),
        draw_order=(0, 1),
    )

    # Test with a customized target name.
    info = _get_parallel_coordinate_info(
        study, params=["param_a", "param_b"], target_name="Target Name"
    )
    assert info == _ParallelCoordinateInfo(
        dims_objectives=[
            _DimensionInfo(
                label="Target Name",
                values=(0.0, 1.0),
                range=(0.0, 1.0),
                is_log=False,
                is_cat=False,
                tickvals=[],
                ticktext=[],
            )
        ],
        dims_params=[
            _DimensionInfo(
                label="param_a",
                values=(1.0, 2.5),
                range=(1.0, 2.5),
                is_log=False,
                is_cat=False,
                tickvals=[],
                ticktext=[],
            ),
            _DimensionInfo(
                label="param_b",
                values=(2.0, 1.0),
                range=(1.0, 2.0),
                is_log=False,
                is_cat=False,
                tickvals=[],
                ticktext=[],
            ),
        ],
        reverse_scale=True,
        colorbar_title="Target Name",
        color_values=(0.0, 1.0),
        draw_order=(0, 1),
    )

    # Test with wrong params that do not exist in trials.
    with pytest.raises(ValueError, match="Parameter optuna does not exist in your study."):
        _get_parallel_coordinate_info(study, params=["optuna", "optuna"])

    # Ignore failed trials.
    study = _create_study_with_failed_trial()
    info = _get_parallel_coordinate_info(study)
    assert info == _ParallelCoordinateInfo(
        dims_objectives=[
            _DimensionInfo(
                label="Objective Value",
                values=(),
                range=(0, 0),
                is_log=False,
                is_cat=False,
                tickvals=[],
                ticktext=[],
            )
        ],
        dims_params=[],
        reverse_scale=True,
        colorbar_title="Objective Value",
        color_values=(),
        draw_order=(),
    )


def test_get_parallel_coordinate_info_categorical_params() -> None:
    # Test with categorical params that cannot be converted to numeral.
    study = _create_study_with_categorical_params()
    info = _get_parallel_coordinate_info(study)
    assert info == _ParallelCoordinateInfo(
        dims_objectives=[
            _DimensionInfo(
                label="Objective Value",
                values=(0.0, 2.0),
                range=(0.0, 2.0),
                is_log=False,
                is_cat=False,
                tickvals=[],
                ticktext=[],
            )
        ],
        dims_params=[
            _DimensionInfo(
                label="category_a",
                values=(0, 1),
                range=(0, 1),
                is_log=False,
                is_cat=True,
                tickvals=[0, 1],
                ticktext=["preferred", "opt"],
            ),
            _DimensionInfo(
                label="category_b",
                values=(0, 1),
                range=(0, 1),
                is_log=False,
                is_cat=True,
                tickvals=[0, 1],
                ticktext=["net", "una"],
            ),
        ],
        reverse_scale=True,
        colorbar_title="Objective Value",
        color_values=(0.0, 2.0),
        draw_order=(0, 1),
    )


def test_get_parallel_coordinate_info_categorical_numeric_params() -> None:
    # Test with categorical params that can be interpreted as numeric params.
    study = _create_study_with_numeric_categorical_params()

    # Trials are sorted by using param_a and param_b, i.e., trial#1, trial#2, and trial#0.
    info = _get_parallel_coordinate_info(study)
    assert info == _ParallelCoordinateInfo(
        dims_objectives=[
            _DimensionInfo(
                label="Objective Value",
                values=(1.0, 2.0, 0.0),
                range=(0.0, 2.0),
                is_log=False,
                is_cat=False,
                tickvals=[],
                ticktext=[],
            )
        ],
        dims_params=[
            _DimensionInfo(
                label="category_a",
                values=(0, 1, 1),
                range=(0, 1),
                is_log=False,
                is_cat=True,
                tickvals=[0, 1],
                ticktext=["1", "2"],
            ),
            _DimensionInfo(
                label="category_b",
                values=(2, 0, 1),
                range=(0, 2),
                is_log=False,
                is_cat=True,
                tickvals=[0, 1, 2],
                ticktext=["10", "20", "30"],
            ),
        ],
        reverse_scale=True,
        colorbar_title="Objective Value",
        color_values=(1.0, 2.0, 0.0),
        draw_order=(0, 1, 2),
    )


def test_get_parallel_coordinate_info_log_params() -> None:
    # Test with log params.
    study = _create_study_with_log_params()
    info = _get_parallel_coordinate_info(study)
    assert info == _ParallelCoordinateInfo(
        dims_objectives=[
            _DimensionInfo(
                label="Objective Value",
                values=(0.0, 1.0, 0.1),
                range=(0.0, 1.0),
                is_log=False,
                is_cat=False,
                tickvals=[],
                ticktext=[],
            )
        ],
        dims_params=[
            _DimensionInfo(
                label="param_a",
                values=(-6, math.log10(2e-5), -4),
                range=(-6.0, -4.0),
                is_log=True,
                is_cat=False,
                tickvals=[-6, -5, -4.0],
                ticktext=["1e-06", "1e-05", "0.0001"],
            ),
            _DimensionInfo(
                label="param_b",
                values=(1.0, math.log10(200), math.log10(30)),
                range=(1.0, math.log10(200)),
                is_log=True,
                is_cat=False,
                tickvals=[1.0, 2.0, math.log10(200)],
                ticktext=["10", "100", "200"],
            ),
        ],
        reverse_scale=True,
        colorbar_title="Objective Value",
        color_values=(0.0, 1.0, 0.1),
        draw_order=(0, 1, 2),
    )


def test_get_parallel_coordinate_info_unique_param() -> None:
    # Test case when one unique value is suggested during the optimization.

    study_categorical_params = create_study()
    distributions: dict[str, BaseDistribution] = {
        "category_a": CategoricalDistribution(("preferred", "opt")),
        "param_b": FloatDistribution(1, 1000, log=True),
    }
    study_categorical_params.add_trial(
        create_trial(
            value=0.0,
            params={"category_a": "preferred", "param_b": 30},
            distributions=distributions,
        )
    )

    # Both parameters contain unique values.
    info = _get_parallel_coordinate_info(study_categorical_params)
    assert info == _ParallelCoordinateInfo(
        dims_objectives=[
            _DimensionInfo(
                label="Objective Value",
                values=(0.0,),
                range=(0.0, 0.0),
                is_log=False,
                is_cat=False,
                tickvals=[],
                ticktext=[],
            )
        ],
        dims_params=[
            _DimensionInfo(
                label="category_a",
                values=(0.0,),
                range=(0, 0),
                is_log=False,
                is_cat=True,
                tickvals=[0],
                ticktext=["preferred"],
            ),
            _DimensionInfo(
                label="param_b",
                values=(math.log10(30),),
                range=(math.log10(30), math.log10(30)),
                is_log=True,
                is_cat=False,
                tickvals=[math.log10(30)],
                ticktext=["30"],
            ),
        ],
        reverse_scale=True,
        colorbar_title="Objective Value",
        color_values=(0.0,),
        draw_order=(0,),
    )

    study_categorical_params.add_trial(
        create_trial(
            value=2.0,
            params={"category_a": "preferred", "param_b": 20},
            distributions=distributions,
        )
    )

    # Still "category_a" contains unique suggested value during the optimization.
    info = _get_parallel_coordinate_info(study_categorical_params)
    assert info == _ParallelCoordinateInfo(
        dims_objectives=[
            _DimensionInfo(
                label="Objective Value",
                values=(0.0, 2.0),
                range=(0.0, 2.0),
                is_log=False,
                is_cat=False,
                tickvals=[],
                ticktext=[],
            )
        ],
        dims_params=[
            _DimensionInfo(
                label="category_a",
                values=(0, 0),
                range=(0, 0),
                is_log=False,
                is_cat=True,
                tickvals=[0],
                ticktext=["preferred"],
            ),
            _DimensionInfo(
                label="param_b",
                values=(math.log10(30), math.log10(20)),
                range=(math.log10(20), math.log10(30)),
                is_log=True,
                is_cat=False,
                tickvals=[math.log10(20), math.log10(30)],
                ticktext=["20", "30"],
            ),
        ],
        reverse_scale=True,
        colorbar_title="Objective Value",
        color_values=(0.0, 2.0),
        draw_order=(0, 1),
    )


def test_get_parallel_coordinate_info_with_log_scale_and_str_and_numeric_category() -> None:
    # Test with sample from multiple distributions including categorical params
    # that can be interpreted as numeric params.
    study = _create_study_with_log_scale_and_str_and_numeric_category()
    info = _get_parallel_coordinate_info(study)
    assert info == _ParallelCoordinateInfo(
        dims_objectives=[
            _DimensionInfo(
                label="Objective Value",
                values=(1.0, 3.0, 0.0, 2.0),
                range=(0.0, 3.0),
                is_log=False,
                is_cat=False,
                tickvals=[],
                ticktext=[],
            )
        ],
        dims_params=[
            _DimensionInfo(
                label="param_a",
                values=(1, 1, 0, 0),
                range=(0, 1),
                is_log=False,
                is_cat=True,
                tickvals=[0, 1],
                ticktext=["preferred", "opt"],
            ),
            _DimensionInfo(
                label="param_b",
                values=(0, 1, 1, 2),
                range=(0, 2),
                is_log=False,
                is_cat=True,
                tickvals=[0, 1, 2],
                ticktext=["1", "2", "10"],
            ),
            _DimensionInfo(
                label="param_c",
                values=(math.log10(200), 1.0, math.log10(30), 1.0),
                range=(1.0, math.log10(200)),
                is_log=True,
                is_cat=False,
                tickvals=[1, 2, math.log10(200)],
                ticktext=["10", "100", "200"],
            ),
            _DimensionInfo(
                label="param_d",
                values=(2, 0, 2, 1),
                range=(0, 2),
                is_log=False,
                is_cat=True,
                tickvals=[0, 1, 2],
                ticktext=["-1", "1", "2"],
            ),
        ],
        reverse_scale=True,
        colorbar_title="Objective Value",
        color_values=(1.0, 3.0, 0.0, 2.0),
        draw_order=(0, 1, 2, 3),
    )


@pytest.mark.parametrize("direction", ["minimize", "maximize"])
def test_color_map(direction: Literal["minimize", "maximize"]) -> None:
    study = create_study(direction=direction)
    for i in range(3):
        study.add_trial(
            create_trial(
                value=float(i),
                params={"param_a": float(i), "param_b": float(i)},
                distributions={
                    "param_a": FloatDistribution(0.0, 3.0),
                    "param_b": FloatDistribution(0.0, 3.0),
                },
            )
        )

    # `target` is `None`.
    marker = plotly_plot_parallel_coordinate(study).data[-1]["marker"]
    assert COLOR_SCALE == [v[1] for v in marker["colorscale"]]
    if direction == "minimize":
        assert marker["reversescale"]
    else:
        assert not marker["reversescale"]

    # When `target` is not `None`, `reversescale` is always `True`.
    marker = plotly_plot_parallel_coordinate(
        study, target=lambda t: t.number, target_name="Target Name"
    ).data[-1]["marker"]
    assert COLOR_SCALE == [v[1] for v in marker["colorscale"]]
    assert marker["reversescale"]

    # Multi-objective optimization.
    study = create_study(directions=[direction, direction])
    for i in range(3):
        study.add_trial(
            create_trial(
                values=[float(i), float(i)],
                params={"param_a": float(i), "param_b": float(i)},
                distributions={
                    "param_a": FloatDistribution(0.0, 3.0),
                    "param_b": FloatDistribution(0.0, 3.0),
                },
            )
        )
    marker = plotly_plot_parallel_coordinate(
        study, target=lambda t: t.number, target_name="Target Name"
    ).data[-1]["marker"]
    assert COLOR_SCALE == [v[1] for v in marker["colorscale"]]
    assert marker["reversescale"]


def test_get_parallel_coordinate_info_only_missing_params() -> None:
    # Trials with conditional parameters are connected to a special "None" tick.
    study = create_study()
    study.add_trial(
        create_trial(
            value=0.0,
            params={"param_a": 1e-6},
            distributions={
                "param_a": FloatDistribution(1e-7, 1e-2, log=True),
            },
        )
    )
    study.add_trial(
        create_trial(
            value=1.0,
            params={"param_b": 200},
            distributions={
                "param_b": FloatDistribution(1, 1000, log=True),
            },
        )
    )

    info = _get_parallel_coordinate_info(study)
    parameter_dimensions = info.dims_params
    assert info.dims_objectives[0].values == (0.0, 1.0)
    assert len(parameter_dimensions) == 2
    assert all(dim.ticktext[0] == "None" for dim in parameter_dimensions)
    assert all(len(dim.values) == 2 for dim in parameter_dimensions)
    assert all(dim.has_missing for dim in parameter_dimensions)


@pytest.mark.parametrize(
    "value, include_missing, expected_ticktext, expected_has_missing",
    [
        ("None", True, ["None", "None (value)"], True),
        (None, True, ["None", "None (value)"], True),
        (None, False, ["None"], False),
    ],
)
def test_get_parallel_coordinate_info_missing_categorical_value_label_collision(
    value: str | None,
    include_missing: bool,
    expected_ticktext: list[str],
    expected_has_missing: bool,
) -> None:
    study = create_study()
    distribution = CategoricalDistribution((value, "value"))
    if include_missing:
        study.add_trial(create_trial(value=0.0))
    study.add_trial(
        create_trial(
            value=1.0,
            params={"param": value},
            distributions={"param": distribution},
        )
    )

    info = _get_parallel_coordinate_info(study)
    parameter_dimension = info.dims_params[0]
    assert parameter_dimension.ticktext == expected_ticktext
    assert parameter_dimension.values == ((0, 1) if include_missing else (0,))
    assert parameter_dimension.has_missing == expected_has_missing


def test_plot_parallel_coordinate_with_constant_objective() -> None:
    study = create_study()
    distribution = FloatDistribution(0.0, 1.0)
    study.add_trial(
        create_trial(
            value=1.0,
            params={"param": 0.0},
            distributions={"param": distribution},
        )
    )
    study.add_trial(
        create_trial(
            value=1.0,
            params={"param": 1.0},
            distributions={"param": distribution},
        )
    )

    figure = plotly_plot_parallel_coordinate(study)
    assert figure.data[-1]["marker"]["cmin"] < figure.data[-1]["marker"]["cmax"]

    ax = matplotlib.plot_parallel_coordinate(study)
    segments = cast(LineCollection, ax.collections[0]).get_segments()
    assert segments[0][-1, 1] != segments[1][-1, 1]
    plt.close(cast(Figure, ax.get_figure()))


@pytest.mark.filterwarnings("ignore::optuna.exceptions.ExperimentalWarning")
def test_get_parallel_coordinate_info_multi_objective() -> None:
    study = create_study(directions=["minimize", "maximize"])
    study.set_metric_names(["loss", "score"])
    distribution = FloatDistribution(0.0, 10.0)
    study.add_trial(
        create_trial(
            values=[1.0, 1.0],
            params={"param": 1.0},
            distributions={"param": distribution},
        )
    )
    study.add_trial(
        create_trial(
            values=[2.0, 0.0],
            params={"param": 2.0},
            distributions={"param": distribution},
        )
    )

    info = _get_parallel_coordinate_info(study)
    assert [dim.label for dim in info.dims_objectives] == ["loss", "score"]
    assert info.color_values == (0.0, 1.0)
    assert info.colorbar_title == "Pareto Rank"
    assert info.is_rank_color

    figure = plotly_plot_parallel_coordinate(study)
    assert all(trace.type == "scatter" for trace in figure.data)
    assert figure.layout.plot_bgcolor == "white"
    assert figure.layout.xaxis.ticktext == ("loss", "score", "param")
    assert figure.data[-1]["marker"]["colorbar"]["title"]["text"] == "Pareto Rank"
    assert figure.data[-1]["marker"]["colorbar"]["tickvals"] == (0, 1)

    ax = matplotlib.plot_parallel_coordinate(study)
    assert [label.get_text() for label in ax.get_xticklabels()] == ["loss", "score", "param"]
    figure = cast(Figure, ax.get_figure())
    assert figure.axes[1].get_ylabel() == "Pareto Rank"
    plt.close(figure)


def test_get_parallel_coordinate_info_multi_objective_with_numeric_category_and_constraints() -> (
    None
):
    study = create_study(directions=["minimize", "minimize"])
    distribution = CategoricalDistribution((1, 2, 3))
    study.add_trial(
        create_trial(
            values=[0.0, 0.0],
            params={"param": 2},
            distributions={"param": distribution},
            system_attrs={_CONSTRAINTS_KEY: [-1.0]},
        )
    )
    study.add_trial(
        create_trial(
            values=[1.0, 1.0],
            params={"param": 1},
            distributions={"param": distribution},
            system_attrs={_CONSTRAINTS_KEY: [1.0]},
        )
    )
    study.add_trial(
        create_trial(
            values=[2.0, 2.0],
            params={"param": 3},
            distributions={"param": distribution},
        )
    )

    info = _get_parallel_coordinate_info(study)

    assert info.color_values == (1.0, 0.0, 2.0)
    assert info.feasibility == (False, True, False)
    assert info.draw_order == (2, 0, 1)

    figure = plotly_plot_parallel_coordinate(study)
    assert [trace["line"]["dash"] for trace in figure.data[:3]] == ["dot", "dot", "solid"]


def test_get_parallel_coordinate_info_with_constraints() -> None:
    study = create_study()
    distribution = FloatDistribution(0.0, 10.0)
    study.add_trial(
        create_trial(
            value=0.0,
            params={"param": 1.0},
            distributions={"param": distribution},
            system_attrs={_CONSTRAINTS_KEY: [-1.0, 0.0]},
        )
    )
    study.add_trial(
        create_trial(
            value=1.0,
            params={"param": 2.0},
            distributions={"param": distribution},
            system_attrs={_CONSTRAINTS_KEY: [0.1]},
        )
    )
    study.add_trial(
        create_trial(
            value=2.0,
            params={"param": 3.0},
            distributions={"param": distribution},
        )
    )

    info = _get_parallel_coordinate_info(study)

    assert info.feasibility == (True, False, False)
    assert info.dims_params[0].label == "param"

    figure = plotly_plot_parallel_coordinate(study)
    assert all(trace.type == "scatter" for trace in figure.data)
    assert figure.layout.xaxis.ticktext == ("Objective Value", "param")
    assert [trace["line"]["dash"] for trace in figure.data[:3]] == [
        "solid",
        "dot",
        "dot",
    ]
    assert [trace["mode"] for trace in figure.data[:3]] == ["lines"] * 3
    assert [trace["opacity"] for trace in figure.data[:3]] == [0.5] * 3
    assert [trace["name"] for trace in figure.data[3:5]] == ["Feasible", "Infeasible"]
    assert figure.to_json()

    ax = matplotlib.plot_parallel_coordinate(study)
    assert [label.get_text() for label in ax.get_xticklabels()] == ["Objective Value", "param"]
    legend = ax.get_legend()
    assert legend is not None
    assert [text.get_text() for text in legend.get_texts()] == ["Feasible", "Infeasible"]
    plt.savefig(BytesIO())
    plt.close(cast(Figure, ax.get_figure()))


@pytest.mark.parametrize("value", [float("inf"), -float("inf")])
def test_nonfinite_removed(value: float) -> None:
    study = prepare_study_with_trials(value_for_first_trial=value)
    info = _get_parallel_coordinate_info(study)
    assert all(np.isfinite(info.dims_objectives[0].values))


@pytest.mark.parametrize("objective", (0, 1))
@pytest.mark.parametrize("value", (float("inf"), -float("inf")))
def test_nonfinite_multiobjective(objective: int, value: float) -> None:
    study = prepare_study_with_trials(n_objectives=2, value_for_first_trial=value)
    info = _get_parallel_coordinate_info(
        study, target=lambda t: t.values[objective], target_name="Target Name"
    )
    assert all(np.isfinite(info.dims_objectives[0].values))


@pytest.mark.filterwarnings("ignore::optuna.exceptions.ExperimentalWarning")
def test_plot_parallel_coordinate_with_many_pareto_ranks() -> None:
    # Each trial dominates the next one, so there are 257 Pareto ranks,
    # which is more than the 256 colors in the default colormap.
    study = create_study(directions=["minimize", "minimize"])
    distribution = FloatDistribution(0.0, 257.0)
    for i in range(257):
        study.add_trial(
            create_trial(
                values=[float(i), float(i)],
                params={"x": float(i)},
                distributions={"x": distribution},
            )
        )

    ax = matplotlib.plot_parallel_coordinate(study)
    figure = cast(Figure, ax.get_figure())
    assert figure.axes[1].get_ylabel() == "Pareto Rank"
    plt.close(figure)
