"""Multi-phase curriculum manager for staged nonlinear control learning."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CurriculumConfig:
    """Defines step-based phase transitions for multi-phase control."""

    initial_phase: int = 0
    phase_thresholds: tuple[int, ...] = (0, 15_000_000, 45_000_000)


@dataclass(frozen=True)
class CurriculumState:
    """Serializable curriculum snapshot."""

    phase: int
    total_steps: int


def resolve_phase(total_steps: int, cfg: CurriculumConfig) -> int:
    """Resolve the active curriculum phase from cumulative environment steps."""
    phase = cfg.initial_phase
    for idx, threshold in enumerate(cfg.phase_thresholds):
        if total_steps >= threshold:
            phase = max(phase, idx)
    return phase
