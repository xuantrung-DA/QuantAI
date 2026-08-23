"""Thread-safe lazy expert registry.

Factories are registered with cheap ExpertSpec metadata. A model factory is not
called until the routing decision selects that exact expert.
"""

from __future__ import annotations

from collections.abc import Callable
from threading import RLock

from core.experts.base import PredictionExpert
from core.experts.specs import ExpertSpec


ExpertFactory = Callable[[], PredictionExpert]


class ExpertRegistry:
    def __init__(self) -> None:
        self._specs: dict[str, ExpertSpec] = {}
        self._factories: dict[str, ExpertFactory] = {}
        self._instances: dict[str, PredictionExpert] = {}
        self._lock = RLock()

    def register(self, spec: ExpertSpec, factory: ExpertFactory) -> None:
        with self._lock:
            if spec.model_id in self._specs:
                raise KeyError(f"Expert is already registered: {spec.model_id}")
            self._specs[spec.model_id] = spec
            self._factories[spec.model_id] = factory

    def register_instance(self, expert: PredictionExpert) -> None:
        spec = expert.spec
        self.register(spec, lambda expert=expert: expert)

    def get_spec(self, model_id: str) -> ExpertSpec:
        try:
            return self._specs[model_id]
        except KeyError as exc:
            raise KeyError(f"Unknown expert: {model_id}") from exc

    def specs(self) -> tuple[ExpertSpec, ...]:
        return tuple(self._specs[key] for key in sorted(self._specs))

    def load(self, model_id: str) -> PredictionExpert:
        with self._lock:
            spec = self.get_spec(model_id)
            if model_id not in self._instances:
                expert = self._factories[model_id]()
                if not isinstance(expert, PredictionExpert):
                    raise TypeError(f"Factory for {model_id} did not return a PredictionExpert")
                if expert.spec != spec:
                    raise ValueError(f"Loaded expert spec differs from registered spec: {model_id}")
                self._instances[model_id] = expert
            return self._instances[model_id]

    def is_loaded(self, model_id: str) -> bool:
        with self._lock:
            return model_id in self._instances

    def loaded_model_ids(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._instances))

    def unload(self, model_id: str) -> bool:
        with self._lock:
            return self._instances.pop(model_id, None) is not None

    def __contains__(self, model_id: object) -> bool:
        return model_id in self._specs

    def __len__(self) -> int:
        return len(self._specs)
