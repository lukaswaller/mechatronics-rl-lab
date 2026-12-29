"""Shared MJX/Brax-compatible base environment for GPU-accelerated physics experiments."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class EnvStepResult:
    """Lightweight fallback state container when Brax is not installed."""

    pipeline_state: Any
    obs: Any
    reward: Any
    done: Any
    metrics: dict[str, Any]
    info: dict[str, Any]


try:
    from brax.envs.base import Env as _BraxEnvBase
except ImportError:
    _BraxEnvBase = object  # type: ignore[assignment,misc]


class MJXEnvBase(_BraxEnvBase):  # type: ignore[valid-type,misc]
    """Base class for MuJoCo MJX environments compatible with Brax PPO training.

    Subclasses load an MJCF model, put it onto the accelerator via `mujoco.mjx.put_model`,
    and implement pure-JAX `reset(rng)` and `step(state, action)` methods so thousands of
    environments can be vmapped and JIT-compiled on a GPU.
    """

    def __init__(self, xml_path: str | Path, sim_dt: float, ctrl_dt: float) -> None:
        import mujoco
        from mujoco import mjx

        self._xml_path = Path(xml_path)
        self._mj_model = mujoco.MjModel.from_xml_path(str(self._xml_path))
        self._mj_model.opt.timestep = sim_dt
        self._mjx_model = mjx.put_model(self._mj_model)
        self._sim_dt = sim_dt
        self._ctrl_dt = ctrl_dt
        self._n_substeps = max(1, round(ctrl_dt / sim_dt))

    @property
    def mj_model(self) -> Any:
        return self._mj_model

    @property
    def mjx_model(self) -> Any:
        return self._mjx_model

    @property
    def dt(self) -> float:
        return self._ctrl_dt

    @property
    def n_substeps(self) -> int:
        return self._n_substeps

    @property
    def backend(self) -> str:
        return "mjx"

    @property
    def observation_size(self) -> int:
        raise NotImplementedError

    @property
    def action_size(self) -> int:
        raise NotImplementedError

    def reset(self, rng: Any) -> Any:
        raise NotImplementedError

    def step(self, state: Any, action: Any) -> Any:
        raise NotImplementedError
