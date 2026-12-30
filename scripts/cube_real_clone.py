"""Teach the network to copy the hand-written guide, as a starting point for training.

    python scripts/cube_real_clone.py      writes scripts/cube_real_start.pkl
"""

from __future__ import annotations

import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from cube_real import ACT, NET, OBS, rollout
from cube_real_guide import Guide

START = Path(__file__).with_name("cube_real_start.pkl")
LESSONS = 600
SNAPSHOTS = (0, 100, 200, 400, 700, 1000, 1500, 2200, 3000)  # updates, for the learning replay


def lesson(seed):
    guide, rng, seen, said = Guide(4030, 2650), np.random.default_rng(seed), [], []
    wobble = rng.uniform(0, 0.25)

    def policy(obs):
        a = guide(obs)
        seen.append(obs)
        said.append(a)
        out = a.copy()  # act slightly wrong, but record the right answer: teaches recovery
        out[:3] += rng.normal(0, wobble, 3)
        return out

    _, log = rollout(policy, 12.0, seed, dt=0.001)
    ok = (log["corner"][-200:] < 5).all() and (log["edge"][400:500] < 5).all()
    return ok, np.array(seen, np.float32), np.array(said, np.float32)


def main():
    import jax
    import jax.numpy as jnp
    import optax
    from brax.training.acme import running_statistics, specs
    from brax.training.agents.ppo import networks

    from mechatronics_rl_lab.training.ppo_trainer import _ensure_jax_flax_compat

    _ensure_jax_flax_compat()
    rng = np.random.default_rng(1)
    shots = Path("runs/cube_real_clone")
    shots.mkdir(parents=True, exist_ok=True)

    with ProcessPoolExecutor(6) as pool:
        good = [r for r in pool.map(lesson, range(LESSONS), chunksize=8) if r[0]]
    x, y = np.concatenate([g[1] for g in good]), np.concatenate([g[2] for g in good])
    print(f"{len(good)} of {LESSONS} lessons usable, {len(x)} steps", flush=True)

    norm = running_statistics.init_state(specs.Array((OBS,), jnp.float32))
    norm = running_statistics.update(norm, jnp.asarray(x))
    net = networks.make_ppo_networks(OBS, ACT, preprocess_observations_fn=running_statistics.normalize,
                                     policy_hidden_layer_sizes=NET, value_hidden_layer_sizes=NET)
    key = jax.random.PRNGKey(0)
    params, value = net.policy_network.init(key), net.value_network.init(key)
    batch = 2048

    def loss(p, a, b, w):
        out = net.policy_network.apply(norm, p, a)
        return (w[:, None] * (jnp.tanh(out[:, :ACT]) - jnp.clip(b, -0.98, 0.98)) ** 2).mean() + 0.01 * ((out[:, ACT:] + 1.8) ** 2).mean()

    def fit(params, x, y, steps, rate, done):
        # brakes and jumps are rare but matter most
        weight = 1 + 25.0 * (y[:, 3:].max(1) > 0) + 5.0 * (np.linalg.norm(x[:, 3:6] * 5, axis=1) > 0.5)
        opt = optax.adam(optax.cosine_decay_schedule(rate, steps))
        state = opt.init(params)

        @jax.jit
        def update(p, s, a, b, w):
            now, g = jax.value_and_grad(loss)(p, a, b, w)
            d, s = opt.update(g, s)
            return optax.apply_updates(p, d), s, now

        for n in range(steps):
            if done + n in SNAPSHOTS:
                save(params, done + n)
            j = rng.integers(0, len(x), batch)
            params, state, now = update(params, state, x[j], y[j], weight[j])
        print(f"{len(x)} examples, error {float(now):.4f}", flush=True)
        return params

    def save(params, i):
        host = jax.tree_util.tree_map(np.asarray, (norm, params, value))
        with START.open("wb") as f:
            pickle.dump(host, f)
        path = shots / f"policy_{i:010d}.pkl"
        with path.open("wb") as f:
            pickle.dump({"params": host[:2], "step": i}, f)

    for i in range(5):
        params = fit(params, x, y, 4000, 1e-3 / (i + 1), 4000 * i)
        save(params, 4000 * (i + 1))


if __name__ == "__main__":
    main()
