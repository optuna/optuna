import pytest

import optuna


def test_threshold_pruner_with_ub() -> None:
    pruner = optuna.pruners.ThresholdPruner(upper=2.0, n_warmup_steps=0, interval_steps=1)
    study = optuna.study.create_study(pruner=pruner)
    trial = study.ask()

    trial.report(1.0, 1)
    assert not trial.should_prune()

    trial.report(3.0, 2)
    assert trial.should_prune()


def test_threshold_pruner_with_lt() -> None:
    pruner = optuna.pruners.ThresholdPruner(lower=2.0, n_warmup_steps=0, interval_steps=1)
    study = optuna.study.create_study(pruner=pruner)
    trial = study.ask()

    trial.report(3.0, 1)
    assert not trial.should_prune()

    trial.report(1.0, 2)
    assert trial.should_prune()


def test_threshold_pruner_with_two_side() -> None:
    pruner = optuna.pruners.ThresholdPruner(
        lower=0.0, upper=1.0, n_warmup_steps=0, interval_steps=1
    )
    study = optuna.study.create_study(pruner=pruner)
    trial = study.ask()

    trial.report(-0.1, 1)
    assert trial.should_prune()

    trial.report(0.0, 2)
    assert not trial.should_prune()

    trial.report(0.4, 3)
    assert not trial.should_prune()

    trial.report(1.0, 4)
    assert not trial.should_prune()

    trial.report(1.1, 5)
    assert trial.should_prune()


def test_threshold_pruner_with_invalid_inputs() -> None:
    with pytest.raises(TypeError):
        optuna.pruners.ThresholdPruner(lower="val", upper=1.0)  # type: ignore

    with pytest.raises(TypeError):
        optuna.pruners.ThresholdPruner(lower=0.0, upper="val")  # type: ignore

    with pytest.raises(TypeError):
        optuna.pruners.ThresholdPruner(lower=None, upper=None)


@pytest.mark.parametrize(
    "lower,upper,match",
    [
        (float("nan"), None, "lower cannot be NaN."),
        (None, float("nan"), "upper cannot be NaN."),
        (float("nan"), 1.0, "lower cannot be NaN."),
        (0.0, float("nan"), "upper cannot be NaN."),
        (float("nan"), float("nan"), "lower cannot be NaN."),
    ],
)
def test_threshold_pruner_with_nan_bounds(
    lower: float | None, upper: float | None, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        optuna.pruners.ThresholdPruner(lower=lower, upper=upper)


@pytest.mark.parametrize(
    "lower,upper,value,expected_prune",
    [
        (float("-inf"), None, -1e10, False),
        (None, float("inf"), 1e10, False),
        (float("-inf"), float("inf"), 0.0, False),
        (float("-inf"), 1.0, 2.0, True),
        (0.0, float("inf"), -1.0, True),
    ],
)
def test_threshold_pruner_with_inf_bounds(
    lower: float | None, upper: float | None, value: float, expected_prune: bool
) -> None:
    pruner = optuna.pruners.ThresholdPruner(lower=lower, upper=upper)
    study = optuna.study.create_study(pruner=pruner)
    trial = study.ask()
    trial.report(value, 0)
    assert trial.should_prune() is expected_prune


@pytest.mark.parametrize(
    "lower,upper",
    [
        (float("inf"), 1.0),
        (0.0, float("-inf")),
        (float("inf"), float("-inf")),
    ],
)
def test_threshold_pruner_with_invalid_inf_order(lower: float, upper: float) -> None:
    with pytest.raises(ValueError, match="lower should be smaller than upper."):
        optuna.pruners.ThresholdPruner(lower=lower, upper=upper)


def test_threshold_pruner_with_nan() -> None:
    pruner = optuna.pruners.ThresholdPruner(
        lower=0.0, upper=1.0, n_warmup_steps=0, interval_steps=1
    )
    study = optuna.study.create_study(pruner=pruner)
    trial = study.ask()

    trial.report(float("nan"), 1)
    assert trial.should_prune()


def test_threshold_pruner_n_warmup_steps() -> None:
    pruner = optuna.pruners.ThresholdPruner(lower=0.0, upper=1.0, n_warmup_steps=2)
    study = optuna.study.create_study(pruner=pruner)
    trial = study.ask()

    trial.report(-10.0, 0)
    assert not trial.should_prune()

    trial.report(100.0, 1)
    assert not trial.should_prune()

    trial.report(-100.0, 3)
    assert trial.should_prune()

    trial.report(1.0, 4)
    assert not trial.should_prune()

    trial.report(1000.0, 5)
    assert trial.should_prune()


def test_threshold_pruner_interval_steps() -> None:
    pruner = optuna.pruners.ThresholdPruner(lower=0.0, upper=1.0, interval_steps=2)
    study = optuna.study.create_study(pruner=pruner)
    trial = study.ask()

    trial.report(-10.0, 0)
    assert trial.should_prune()

    trial.report(100.0, 1)
    assert not trial.should_prune()

    trial.report(-100.0, 2)
    assert trial.should_prune()

    trial.report(10.0, 3)
    assert not trial.should_prune()

    trial.report(1000.0, 4)
    assert trial.should_prune()
