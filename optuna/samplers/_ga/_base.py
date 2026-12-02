from __future__ import annotations

import abc
import threading
from typing import Any
from typing import TYPE_CHECKING
import weakref

from optuna.samplers._base import BaseSampler
from optuna.trial._state import TrialState


if TYPE_CHECKING:
    from optuna.storages import BaseStorage
    from optuna.study import Study
    from optuna.trial._frozen import FrozenTrial


# TODO(gen740): Add the experimental decorator?
class BaseGASampler(BaseSampler, abc.ABC):
    """Base class for Genetic Algorithm (GA) samplers.

    Genetic Algorithm samplers generate new trials by mimicking natural selection, using
    generations and populations to iteratively improve solutions. This base class defines the
    interface for GA samplers in Optuna and provides utility methods for managing generations and
    populations.

    The selection process is handled by :meth:`~BaseGASampler.select_parent`, which must be
    implemented by subclasses to define the parent selection strategy.

    Generation and population management is facilitated by methods like
    :meth:`~BaseGASampler.get_generation` and :meth:`~BaseGASampler.get_population`, ensuring
    consistent tracking and selection.

    Note:
        This class should be extended by subclasses that define specific GA sampling strategies,
        including parent selection and crossover operations.
    """

    _GENERATION_KEY = "BaseGASampler:generation"
    _PARENT_CACHE_KEY_PREFIX = "BaseGASampler:parent:"

    def __init_subclass__(cls, **kwargs: Any):
        super().__init_subclass__(**kwargs)
        cls._GENERATION_KEY = f"{cls.__name__}:generation"
        cls._PARENT_CACHE_KEY_PREFIX = f"{cls.__name__}:parent:"

    @classmethod
    def _get_generation_key(cls) -> str:
        return cls._GENERATION_KEY

    @classmethod
    def _get_parent_cache_key_prefix(cls) -> str:
        return cls._PARENT_CACHE_KEY_PREFIX

    def __init__(self, population_size: int | None):
        self._population_size = population_size
        self._cached_storage: weakref.ReferenceType[BaseStorage] | None = None
        self._cached_study_id: int | None = None
        self._cached_generation = 0
        self._cached_generation_numbers: list[int] = []
        self._cached_unfinished_numbers: list[int] = []
        self._cached_unseen_trial_start = 0
        self._thread_lock = threading.Lock()

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        del state["_thread_lock"]
        del state["_cached_storage"]
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._cached_storage = None
        self._thread_lock = threading.Lock()

    @property
    def population_size(self) -> int | None:
        return self._population_size

    @population_size.setter
    def population_size(self, value: int) -> None:
        self._population_size = value

    @abc.abstractmethod
    def select_parent(self, study: Study, generation: int) -> list[FrozenTrial]:
        """Select parent trials from the population for the given generation.

        This method is called once per generation to select parents from
        the population of the current generation.

        Output of this function is cached in the study system attributes.

        This method must be implemented in a subclass to define the specific selection strategy.

        Args:
            study:
                Target study object.
            generation:
                Target generation number.

        Returns:
            List of parent frozen trials.
        """
        raise NotImplementedError

    def _sync_generation_cache(self, study: Study) -> list[FrozenTrial]:
        # The caller holds _thread_lock through synchronization and the subsequent cache read.
        trials = study._get_trials(deepcopy=False, use_cache=True)
        if (
            self._cached_storage is None
            or self._cached_storage() is not study._storage
            or self._cached_study_id != study._study_id
            or len(trials) < self._cached_unseen_trial_start
        ):
            self._cached_storage = weakref.ref(study._storage)
            self._cached_study_id = study._study_id
            self._cached_generation = 0
            self._cached_generation_numbers = []
            self._cached_unfinished_numbers = []
            self._cached_unseen_trial_start = 0

        next_unfinished_numbers = []
        trial_numbers = [
            *self._cached_unfinished_numbers,
            *range(self._cached_unseen_trial_start, len(trials)),
        ]

        for trial_number in trial_numbers:
            trial = trials[trial_number]

            if trial.state == TrialState.COMPLETE:
                generation = trial.system_attrs.get(self._get_generation_key())
                if generation is not None:
                    self._cache_completed_trial(generation, trial.number)
            elif not trial.state.is_finished():
                next_unfinished_numbers.append(trial.number)

        self._cached_unfinished_numbers = next_unfinished_numbers
        self._cached_unseen_trial_start = len(trials)
        return trials

    def _cache_completed_trial(self, generation: int, trial_number: int) -> None:
        if generation > self._cached_generation:
            self._cached_generation = generation
            self._cached_generation_numbers = [trial_number]
        elif generation == self._cached_generation:
            self._cached_generation_numbers.append(trial_number)

    def get_trial_generation(self, study: Study, trial: FrozenTrial) -> int:
        """Get the generation number of the given trial.

        This method returns the generation number of the specified trial. If the generation number
        is not set in the trial's system attributes, it will calculate and set the generation
        number.

        The current generation number depends on the maximum generation number of all completed
        trials.

        Args:
            study:
                Study object which trial belongs to.
            trial:
                Trial object to get the generation number.

        Returns:
            Generation number of the given trial.
        """
        generation = trial.system_attrs.get(self._get_generation_key(), None)
        if generation is not None:
            return generation

        assert self._population_size is not None, "Population size must be set."
        with self._thread_lock:
            self._sync_generation_cache(study)
            generation = self._cached_generation
            if len(self._cached_generation_numbers) >= self._population_size:
                generation += 1
        study._storage.set_trial_system_attr(
            trial._trial_id, self._get_generation_key(), generation
        )
        return generation

    def get_population(self, study: Study, generation: int) -> list[FrozenTrial]:
        """Get the population of the given generation.

        Args:
            study:
                Target study object.
            generation:
                Target generation number.

        Returns:
            List of frozen trials in the given generation.
        """
        with self._thread_lock:
            trials = self._sync_generation_cache(study)
            if generation == self._cached_generation:
                return [trials[trial_number] for trial_number in self._cached_generation_numbers]

        # Calls made by GA samplers target the latest completed generation. Preserve the public
        # method's behavior for an explicitly requested historical generation without retaining
        # every generation in the sampler-side cache.
        return [
            trial
            for trial in trials
            if trial.state == TrialState.COMPLETE
            and trial.system_attrs.get(self._get_generation_key()) == generation
        ]

    def get_parent_population(self, study: Study, generation: int) -> list[FrozenTrial]:
        """Get the parent population of the given generation.

        This method caches the parent population in the study's system attributes.

        Args:
            study:
                Target study object.
            generation:
                Target generation number.

        Returns:
            List of parent frozen trials. If `generation == 0`, returns an empty list.
        """
        if generation == 0:
            return []

        study_system_attrs = study._storage.get_study_system_attrs(study._study_id)
        cached_parent_population_ids = study_system_attrs.get(
            self._get_parent_cache_key_prefix() + str(generation), None
        )

        if cached_parent_population_ids is not None:
            trials = study._get_trials(deepcopy=False)
            parent_population_ids = set(cached_parent_population_ids)
            return [trial for trial in trials if trial._trial_id in parent_population_ids]
        else:
            parent_population = self.select_parent(study, generation)
            study._storage.set_study_system_attr(
                study._study_id,
                self._get_parent_cache_key_prefix() + str(generation),
                [trial._trial_id for trial in parent_population],
            )
            return parent_population
