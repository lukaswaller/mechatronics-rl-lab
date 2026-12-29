"""Massively parallel GPU PPO training runner powered by JAX + Brax + MuJoCo MJX."""

from __future__ import annotations

import functools
import pickle
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mechatronics_rl_lab.training.benchmarks import BenchmarkReport, BenchmarkTracker


@dataclass(frozen=True)
class PPOConfig:
    """Hyperparameters for GPU-batched Brax PPO training."""

    num_envs: int = 2048
    total_timesteps: int = 80_000_000
    num_evals: int = 20
    episode_length: int = 1000
    unroll_length: int = 20
    batch_size: int = 1024
    num_minibatches: int = 32
    num_updates_per_batch: int = 4
    learning_rate: float = 3.0e-4
    discounting: float = 0.99
    entropy_cost: float = 0.005
    clipping_epsilon: float = 0.2
    policy_hidden_layers: tuple[int, ...] = (256, 256, 128)
    value_hidden_layers: tuple[int, ...] = (256, 256, 128)
    seed: int = 42
    checkpoint_milestones: tuple[int, ...] = (0, 5_000_000, 25_000_000, 80_000_000)


def save_policy_checkpoint(
    path: str | Path,
    params: Any,
    metadata: dict[str, Any],
) -> Path:
    """Serialize JAX/Flax policy parameters (converted to NumPy) + metadata to disk."""
    import jax
    import numpy as np

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    host_params = jax.tree_util.tree_map(lambda x: np.asarray(x), params)
    payload = {"params": host_params, "metadata": metadata}
    with out.open("wb") as f:
        pickle.dump(payload, f)
    return out


def load_policy_checkpoint(path: str | Path) -> tuple[Any, dict[str, Any]]:
    """Load serialized policy parameters and metadata from disk."""
    with Path(path).open("rb") as f:
        payload = pickle.load(f)
    return payload["params"], payload.get("metadata", {})


def _ensure_jax_flax_compat() -> None:
    """Bridge JAX >=0.11 deprecations for older Flax/Brax releases."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import Mesh, NamedSharding, PartitionSpec

    if hasattr(jax, "extend") and hasattr(jax.extend, "core"):
        ext_core = jax.extend.core
        if hasattr(ext_core, "get_opaque_trace_state") and not hasattr(
            jax.core, "get_opaque_trace_state"
        ):
            jax.core.get_opaque_trace_state = ext_core.get_opaque_trace_state  # type: ignore[attr-defined]

    if not hasattr(jax, "device_put_replicated"):
        def _device_put_replicated(x: Any, devices: Any) -> Any:
            dev_list = list(devices)
            mesh = Mesh(np.array(dev_list), ("x",))
            sharding = NamedSharding(mesh, PartitionSpec("x"))
            return jax.tree_util.tree_map(
                lambda leaf: jax.device_put(jnp.stack([jnp.asarray(leaf) for _ in dev_list]), sharding),
                x,
            )

        jax.device_put_replicated = _device_put_replicated  # type: ignore[attr-defined]

    if not hasattr(jax, "device_put_sharded"):
        def _device_put_sharded(shards: Any, devices: Any) -> Any:
            dev_list = list(devices)
            mesh = Mesh(np.array(dev_list), ("x",))
            sharding = NamedSharding(mesh, PartitionSpec("x"))
            return jax.tree_util.tree_map(
                lambda *xs: jax.device_put(jnp.stack([jnp.asarray(a) for a in xs]), sharding),
                *shards,
            )

        jax.device_put_sharded = _device_put_sharded  # type: ignore[attr-defined]


def build_inference_fn(
    obs_size: int,
    action_size: int,
    params: Any,
    policy_hidden_layers: Sequence[int] = (256, 256, 128),
    value_hidden_layers: Sequence[int] = (256, 256, 128),
    deterministic: bool = True,
    normalize_observations: bool = True,
) -> Callable[[Any, Any], tuple[Any, dict[str, Any]]]:
    """Reconstruct a Brax PPO inference function from saved parameters."""
    _ensure_jax_flax_compat()
    from brax.training.acme import running_statistics
    from brax.training.agents.ppo import networks as ppo_networks

    preprocess_fn = running_statistics.normalize if normalize_observations else (lambda x, y: x)
    network_factory = functools.partial(
        ppo_networks.make_ppo_networks,
        policy_hidden_layer_sizes=tuple(policy_hidden_layers),
        value_hidden_layer_sizes=tuple(value_hidden_layers),
    )
    ppo_net = network_factory(
        obs_size,
        action_size,
        preprocess_observations_fn=preprocess_fn,
    )
    make_policy = ppo_networks.make_inference_fn(ppo_net)
    return make_policy(params, deterministic=deterministic)


def train_ppo(
    env: Any,
    eval_env: Any,
    ppo_cfg: PPOConfig,
    output_dir: str | Path,
    experiment_name: str,
    progress_callback: Callable[[int, dict[str, Any]], None] | None = None,
) -> tuple[Any, Any, BenchmarkReport]:
    """Run JIT-compiled GPU PPO via Brax, saving milestone checkpoints and benchmarks.

    Args:
        env: Training MJX/Brax environment.
        eval_env: Evaluation MJX/Brax environment.
        ppo_cfg: PPO hyperparameters.
        output_dir: Directory where checkpoints and benchmark reports are saved.
        experiment_name: Experiment identifier for logging.
        progress_callback: Optional extra callback invoked at each eval step.

    Returns:
        (make_inference_fn, trained_params, benchmark_report)
    """
    _ensure_jax_flax_compat()
    from brax.training.agents.ppo import networks as ppo_networks
    from brax.training.agents.ppo import train as brax_ppo

    out_dir = Path(output_dir)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    tracker = BenchmarkTracker(experiment_name=experiment_name, num_envs=ppo_cfg.num_envs)
    tracker.start()

    milestones = sorted(set(ppo_cfg.checkpoint_milestones))
    saved_milestones: set[int] = set()

    def _policy_params_fn(current_step: int, make_policy: Any, params: Any) -> None:
        del make_policy
        for m in milestones:
            if m not in saved_milestones and current_step >= m:
                saved_milestones.add(m)
                ckpt_path = ckpt_dir / f"step_{current_step:09d}.pkl"
                save_policy_checkpoint(
                    ckpt_path,
                    params,
                    metadata={
                        "experiment": experiment_name,
                        "timestep": int(current_step),
                        "obs_size": int(env.observation_size),
                        "action_size": int(env.action_size),
                        "policy_hidden_layers": list(ppo_cfg.policy_hidden_layers),
                        "value_hidden_layers": list(ppo_cfg.value_hidden_layers),
                    },
                )

    def _progress_fn(num_steps: int, metrics: dict[str, Any]) -> None:
        eval_reward = float(metrics.get("eval/episode_reward", 0.0))
        snap = tracker.record(timestep=num_steps, eval_reward=eval_reward, metrics=metrics)
        print(
            f"[{experiment_name}] step={snap.timestep:>10,d} | "
            f"reward={snap.eval_reward:>8.2f} | "
            f"SPS={snap.instant_sps:>9,.0f} (avg {snap.avg_sps:,.0f}) | "
            f"wall={snap.wall_time_s:>6.1f}s"
        )
        if progress_callback is not None:
            progress_callback(num_steps, metrics)

    network_factory = functools.partial(
        ppo_networks.make_ppo_networks,
        policy_hidden_layer_sizes=ppo_cfg.policy_hidden_layers,
        value_hidden_layer_sizes=ppo_cfg.value_hidden_layers,
    )

    make_inference_fn, params, _ = brax_ppo.train(
        environment=env,
        eval_env=eval_env,
        num_timesteps=ppo_cfg.total_timesteps,
        num_evals=ppo_cfg.num_evals,
        reward_scaling=0.1,
        episode_length=ppo_cfg.episode_length,
        normalize_observations=True,
        action_repeat=1,
        unroll_length=ppo_cfg.unroll_length,
        num_minibatches=ppo_cfg.num_minibatches,
        num_updates_per_batch=ppo_cfg.num_updates_per_batch,
        discounting=ppo_cfg.discounting,
        learning_rate=ppo_cfg.learning_rate,
        entropy_cost=ppo_cfg.entropy_cost,
        num_envs=ppo_cfg.num_envs,
        batch_size=ppo_cfg.batch_size,
        clipping_epsilon=ppo_cfg.clipping_epsilon,
        max_grad_norm=0.5,
        seed=ppo_cfg.seed,
        network_factory=network_factory,
        progress_fn=_progress_fn,
        policy_params_fn=_policy_params_fn,
    )

    final_ckpt = ckpt_dir / "final_policy.pkl"
    save_policy_checkpoint(
        final_ckpt,
        params,
        metadata={
            "experiment": experiment_name,
            "timestep": int(ppo_cfg.total_timesteps),
            "obs_size": int(env.observation_size),
            "action_size": int(env.action_size),
            "policy_hidden_layers": list(ppo_cfg.policy_hidden_layers),
            "value_hidden_layers": list(ppo_cfg.value_hidden_layers),
        },
    )

    report = tracker.finalize()
    report.save(out_dir)
    return make_inference_fn, params, report
