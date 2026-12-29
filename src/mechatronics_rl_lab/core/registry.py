"""Plugin registry for modular experiments in mechatronics-rl-lab."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ExperimentSpec:
    """Metadata and factory callables for a registered RL experiment."""

    name: str
    description: str
    env_factory: Callable[..., Any]
    config_factory: Callable[..., Any]
    default_config_path: str


_REGISTRY: dict[str, ExperimentSpec] = {}


def register_experiment(
    name: str,
    description: str,
    config_factory: Callable[..., Any],
    default_config_path: str,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator to register an experiment environment factory by name."""

    def _decorator(env_factory: Callable[..., Any]) -> Callable[..., Any]:
        _REGISTRY[name] = ExperimentSpec(
            name=name,
            description=description,
            env_factory=env_factory,
            config_factory=config_factory,
            default_config_path=default_config_path,
        )
        return env_factory

    return _decorator


def get_experiment(name: str) -> ExperimentSpec:
    """Retrieve a registered experiment specification by name."""
    if name not in _REGISTRY:
        available = ", ".join(sorted(_REGISTRY.keys())) or "<none>"
        raise KeyError(f"Unknown experiment '{name}'. Available: {available}")
    return _REGISTRY[name]


def list_experiments() -> list[ExperimentSpec]:
    """Return all registered experiments sorted by name."""
    return [_REGISTRY[k] for k in sorted(_REGISTRY.keys())]
