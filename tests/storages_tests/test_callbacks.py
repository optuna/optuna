import optuna
from optuna.storages import RetryHeartbeatStaleTrialCallback
from optuna.testing.storages import StorageSupplier
from optuna.trial import TrialState


def test_retry_history_with_success() -> None:
    # Trial that is not a retry should return empty list.
    with StorageSupplier("sqlite") as storage:
        study = optuna.create_study(storage=storage)
        trial = study.ask()
        study.tell(trial, 1.0)  # Complete the trial to get FrozenTrial.
        assert RetryHeartbeatStaleTrialCallback.retry_history(study.trials[0]) == []


def test_retry_history_with_failures() -> None:
    max_retry = 3
    callback = RetryHeartbeatStaleTrialCallback(max_retry=max_retry)
    with StorageSupplier(
        "sqlite", heartbeat_interval=1, grace_period=2, heartbeat_stale_trial_callback=callback
    ) as storage:
        study = optuna.create_study(storage=storage)
        for n_retries in range(1, max_retry + 1):
            # Create a trial and manually set it as failed.
            trial = study.ask({"x": optuna.distributions.FloatDistribution(-1, 1)})
            storage.set_trial_state_values(trial._trial_id, state=TrialState.FAIL)
            callback(study, study.trials[trial.number])  # Manually call callback.

            # Get all trials after another trial for retry is enqueued.
            trials = study.trials
            # Original failed trial + retried trials.
            assert len(trials) == n_retries + 1
            # The last trial before the retried trial must be failed.
            assert trials[trial.number].state == TrialState.FAIL
            # Retry should show the full history of the previous trials.
            assert RetryHeartbeatStaleTrialCallback.retry_history(
                trials[trial.number + 1]
            ) == list(range(n_retries))


def test_retry_history_with_more_than_max_retry() -> None:
    max_retry = 3
    callback = RetryHeartbeatStaleTrialCallback(max_retry=max_retry)
    with StorageSupplier(
        "sqlite", heartbeat_interval=1, grace_period=2, heartbeat_stale_trial_callback=callback
    ) as storage:
        study = optuna.create_study(storage=storage)
        for n_retries in range(max_retry + 2):
            trial = study.ask({"x": optuna.distributions.FloatDistribution(-1, 1)})
            storage.set_trial_state_values(trial._trial_id, state=TrialState.FAIL)
            callback(study, study.trials[trial.number])  # Manually call callback.

        # After max_retry retries, the parameter should be different from the original.
        assert study.trials[0].params["x"] != study.trials[-1].params["x"]


def test_retry_info_in_objective() -> None:
    callback = RetryHeartbeatStaleTrialCallback()
    study = optuna.create_study()
    retried_trial_numbers = []
    retry_histories = []

    def objective(trial: optuna.Trial) -> float:
        retried_trial_numbers.append(RetryHeartbeatStaleTrialCallback.retried_trial_number(trial))
        retry_histories.append(RetryHeartbeatStaleTrialCallback.retry_history(trial))
        if trial.number < 2:
            raise ValueError
        return 0.0

    for _ in range(2):
        study.optimize(objective, n_trials=1, catch=ValueError)
        callback(study, study.trials[-1])  # Manually call callback.
    study.optimize(objective, n_trials=2)

    # Trials 1 and 2 retry trial 0, and trial 3 is a new trial.
    assert retried_trial_numbers == [None, 0, 0, None]
    assert retry_histories == [[], [0], [0, 1], []]
