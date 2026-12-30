import math

import numpy as np

from optuna._transform import _SearchSpaceTransform
from optuna.distributions import FloatDistribution
from optuna.distributions import IntDistribution


def _untransform(
    distribution: FloatDistribution | IntDistribution,
    value: float,
    *,
    transform_log: bool = True,
    transform_step: bool = True,
) -> int | float:
    transform = _SearchSpaceTransform(
        {"x": distribution}, transform_log=transform_log, transform_step=transform_step
    )
    return transform.untransform(np.array([value]))["x"]


def test_numerical_untransform_boundaries() -> None:
    assert _untransform(IntDistribution(0, 3), math.nextafter(0.5, 0)) == 0
    assert _untransform(IntDistribution(0, 6, step=2), math.nextafter(1.0, 0)) == 0
    int_distribution = IntDistribution(1, 10, log=True)
    assert int_distribution._contains(
        _untransform(int_distribution, 0.6, transform_log=False, transform_step=True)
    )
    float_distribution = FloatDistribution(0.0, 1e16)
    assert _untransform(float_distribution, 1e16) < float_distribution.high
    single_distribution = FloatDistribution(3.0, 3.0, log=True)
    assert single_distribution._contains(_untransform(single_distribution, math.log(3)))
