import math

import numpy as np

from optuna._transform import _SearchSpaceTransform
from optuna.distributions import FloatDistribution
from optuna.distributions import IntDistribution


def _untransform(distribution, value, **kwargs):
    transform = _SearchSpaceTransform({"x": distribution}, **kwargs)
    return transform.untransform(np.array([value]))["x"]


def test_numerical_untransform_boundaries():
    assert _untransform(IntDistribution(0, 3), math.nextafter(0.5, 0)) == 0
    assert _untransform(IntDistribution(0, 6, step=2), math.nextafter(1.0, 0)) == 0
    distribution = IntDistribution(1, 10, log=True)
    assert distribution._contains(
        _untransform(distribution, 0.6, transform_log=False, transform_step=True)
    )
    distribution = FloatDistribution(0.0, 1e16)
    assert _untransform(distribution, 1e16) < distribution.high
    distribution = FloatDistribution(3.0, 3.0, log=True)
    assert distribution._contains(_untransform(distribution, math.log(3)))
