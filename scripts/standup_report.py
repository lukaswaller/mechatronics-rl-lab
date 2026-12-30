"""Show what the cube learned: score every saved policy, then replay 10 stages of training.

    python scripts/standup_report.py --run runs/standup

Reads policy_*.pkl and log.json. Writes to <run>/report:
    best_policy.pkl / best.json   the best snapshot, re-tested on fresh starts
    scores.json / progress.png    every snapshot tested from flat, over many random starts
    replays.json / replay.html    recorded motion of 10 stages (open the HTML, works offline)
    grid.mp4 / story.mp4          10 stages side by side / one after another
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import shutil
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
from train_standup import STAND_DEG, load_exp01_config, rollout

ROOT = Path(__file__).resolve().parents[1]
CFG_PATH = ROOT / "configs/exp01_reaction_wheel_cube.yaml"
STEPS = 1000


def numpy_policy(path):
    """The trained network as plain NumPy (swish layers, tanh output): fast and easy to port."""
    with Path(path).open("rb") as f:
        blob = pickle.load(f)
    norm, net = blob["params"]
    mean, std = np.asarray(norm.mean), np.asarray(norm.std)
    layers = [net["params"][k] for k in sorted(net["params"], key=lambda k: int(k.split("_")[1]))]
    weights = [(np.asarray(x["kernel"]), np.asarray(x["bias"])) for x in layers]

    def policy(obs):
        x = (obs - mean) / std
        for i, (w, b) in enumerate(weights):
            x = x @ w + b
            if i < len(weights) - 1:
                x = x / (1.0 + np.exp(-np.clip(x, -60, 60)))
        return np.tanh(x[: len(x) // 2])

    return policy, int(blob["step"])


def simulate(job):
    path, seed = job
    cfg = replace(load_exp01_config(CFG_PATH)[0], phase=1)
    policy, step = numpy_policy(path)
    label = "Untrained" if step == 0 else f"{step / 1e6:.0f}M steps"
    model, traj = rollout(cfg, policy, label, STEPS, seed)
    tilt = np.array([f.tilt_deg for _, _, f, _ in traj])
    rpm = np.array([f.wheel_rpm for _, _, f, _ in traj])
    up = tilt < STAND_DEG
    fell = np.flatnonzero(~up)
    settled = 0 if len(fell) == 0 else fell[-1] + 1
    stats = {
        "stands": bool(up[-100:].all()),
        "stand_time_s": float(settled * 0.02) if settled < len(up) - 100 else None,
        "reached_corner": bool(up.any()),
        "left_floor": bool(tilt.min() < 45),
        "end_tilt": float(tilt[-100:].mean()),
        "best_tilt": float(tilt.min()),
        "peak_rpm": float(np.abs(rpm).max()),
        "hold_rpm": float(np.abs(rpm[-100:]).max()),
    }
    return step, stats, model, traj


def score(job):
    return simulate(job)[:2]


def record(job):
    step, stats, _, traj = simulate(job)
    return step, stats, [
        [round(float(v), 4) for v in q[:7]]
        + [round(float(a) % (2 * math.pi), 3) for a in q[7:10]]
        + [round(r) for r in f.wheel_rpm]
        + [round(f.tilt_deg, 1)]
        for q, _, f, _ in traj
    ]


def overlay(rgb, info):
    from PIL import Image, ImageDraw

    from mechatronics_rl_lab.visualization.progression import _load_font

    img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(img)
    up = info.tilt_deg < STAND_DEG
    draw.text((24, 18), info.stage_label, fill=(248, 250, 252), font=_load_font(30))
    draw.text((24, 60), "STANDING" if up else f"{info.tilt_deg:.0f} degrees off",
              fill=(110, 220, 150) if up else (245, 180, 90), font=_load_font(24))
    draw.text((24, 684), f"{info.sim_time_s:.1f} s", fill=(200, 210, 222), font=_load_font(20))
    colors = ((239, 100, 100), (76, 194, 122), (77, 180, 230))
    for i, (rpm, brake) in enumerate(zip(info.wheel_rpm, info.brake_engagement, strict=True)):
        y = 24 + i * 30
        draw.rectangle([740, y, 740 + 200 * min(abs(rpm) / 4000, 1), y + 16], fill=colors[i])
        note = " brake" if brake > 0.35 else ""
        draw.text((726, y - 2), f"{rpm:+.0f} RPM{note}", fill=(225, 231, 238), font=_load_font(17), anchor="ra")
    return np.asarray(img)


def frames(job):
    """Render one stage to MP4, one frame at a time so memory use stays small."""
    import imageio.v2 as imageio
    import mujoco

    path, seed, out, seconds = job
    step, _, model, traj = simulate((path, seed))
    target = Path(out) / f"stage_{step:010d}.mp4"
    model.site_rgba[:, 3] = 0  # hide the waypoint marker, unused here
    model.mat("frame_mat").rgba[:] = [0.55, 0.66, 0.80, 0.38]
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=720, width=960)
    with imageio.get_writer(str(target), fps=50, codec="libx264", quality=7) as w:
        for qpos, qvel, info, _ in traj[: int(seconds * 50)]:
            data.qpos[:], data.qvel[:] = qpos, qvel
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera="track_cube")
            w.append_data(overlay(renderer.render(), info))
    renderer.close()
    return str(target)


def describe(s):
    if s["step"] == 0:
        return "Random signals, goes nowhere"
    if s["stands"] >= 0.95:
        return f"Jumps up and stays standing ({s['stands']:.0%} of tries)"
    if s["stands"] >= 0.05:
        return f"Sometimes stays standing ({s['stands']:.0%} of tries)"
    if s["reached_corner"] >= 0.3:
        end = "back flat" if s["end_tilt"] > 45 else "onto an edge" if s["end_tilt"] > 30 else "and keeps retrying"
        return f"Touches the corner, falls {end}"
    if s["left_floor"] >= 0.3:
        return "Hops off the floor, misses the corner"
    if s["peak_rpm"] >= 1000:
        return "Spins its wheels, no jump yet"
    return "Twitches, no real plan"


def pick_stages(scores, n):
    """First, last, and the points in between where behaviour changed most."""
    if len(scores) <= n:
        return list(range(len(scores)))
    sig = np.array([
        [s["stands"] * 3, s["reached_corner"] * 2, s["left_floor"] * 2, s["end_tilt"] / 30] for s in scores
    ])
    move = np.abs(np.diff(sig, axis=0)).sum(1)
    arc = np.r_[0, np.cumsum(0.5 * move / max(move.sum(), 1e-6) + 0.5 / len(move))]
    chosen = {0, len(scores) - 1}
    for t in np.linspace(0, arc[-1], n):
        order = np.argsort(np.abs(arc - t))
        chosen.add(int(next((i for i in order if int(i) not in chosen), order[0])))
        if len(chosen) == n:
            break
    return sorted(chosen)


def chart(scores, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = [s["step"] / 1e6 for s in scores]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), constrained_layout=True)
    ax[0].plot(x, [100 * s["left_floor"] for s in scores], color="#9aa5b1", label="gets off the floor")
    ax[0].plot(x, [100 * s["reached_corner"] for s in scores], color="#e8a33d", label="touches the corner")
    ax[0].plot(x, [100 * s["stands"] for s in scores], color="#2563eb", lw=2.5, label="stays standing")
    ax[0].set(title="How often it succeeds, from flat", xlabel="training steps (millions)", ylabel="% of tries",
              ylim=(-3, 103))
    ax[0].legend(frameon=False)
    ax[1].plot(x, [s["end_tilt"] for s in scores], color="#2563eb", lw=2.5)
    for y, name in ((54.7, "flat"), (35.3, "on an edge"), (0, "perfect corner")):
        ax[1].axhline(y, color="#c5ccd3", lw=1, zorder=0)
        ax[1].text(x[-1], y + 1, name, ha="right", color="#6b7580", fontsize=9)
    ax[1].set(title="Average tilt in the last 2 seconds", xlabel="training steps (millions)", ylabel="degrees")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=150)


def videos(clips, stages, out):
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw

    from mechatronics_rl_lab.visualization.progression import _load_font, _make_title_card

    cols, tw, th, bar = 5, 384, 288, 48
    rows = math.ceil(len(clips) / cols)
    font, small = _load_font(17), _load_font(12)
    readers = [imageio.get_reader(c) for c in clips]
    with imageio.get_writer(str(out / "grid.mp4"), fps=50, codec="libx264", quality=7) as w:
        for tiles in zip(*readers, strict=False):
            canvas = Image.new("RGB", (cols * tw, rows * (th + bar)), (12, 16, 24))
            draw = ImageDraw.Draw(canvas)
            for i, tile in enumerate(tiles):
                x, y = (i % cols) * tw, (i // cols) * (th + bar)
                img = Image.fromarray(tile).crop((160, 160, 800, 640)).resize((tw, th))
                canvas.paste(img, (x, y + bar))
                draw.text((x + 10, y + 4), stages[i]["label"], fill=(248, 250, 252), font=font)
                draw.text((x + 10, y + 26), stages[i]["learned"], fill=(148, 190, 220), font=small)
            w.append_data(np.asarray(canvas))
    with imageio.get_writer(str(out / "story.mp4"), fps=50, codec="libx264", quality=7) as w:
        for i, clip in enumerate(clips):
            title = _make_title_card(960, 720, f"{i + 1}. {stages[i]['label']}", stages[i]["learned"])
            for _ in range(60):
                w.append_data(title)
            for frame in imageio.get_reader(clip):
                w.append_data(frame)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", default=str(ROOT / "runs/standup"))
    p.add_argument("--tries", type=int, default=20)
    p.add_argument("--final-tries", type=int, default=200)
    p.add_argument("--stages", type=int, default=10)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    p.add_argument("--seconds", type=float, default=6.0)
    p.add_argument("--no-video", action="store_true")
    a = p.parse_args()
    run = Path(a.run)
    out = run / "report"
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(run.glob("policy_*.pkl"))

    with ProcessPoolExecutor(a.workers) as pool:
        jobs = [(str(f), 1000 + s) for f in files for s in range(a.tries)]
        results = list(pool.map(score, jobs, chunksize=4))
        scores = []
        for i in range(len(files)):
            rows = [r[1] for r in results[i * a.tries : (i + 1) * a.tries]]
            times = [r["stand_time_s"] for r in rows if r["stand_time_s"] is not None]
            entry = {"step": results[i * a.tries][0], "tries": a.tries}
            entry |= {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "stand_time_s"}
            entry["median_stand_time_s"] = float(np.median(times)) if times else None
            entry["learned"] = describe(entry)
            entry["label"] = "Untrained" if entry["step"] == 0 else f"{entry['step'] / 1e6:.0f}M steps"
            scores.append(entry)
            print(f"{entry['label']:>12} | stands {entry['stands']:4.0%} | corner "
                  f"{entry['reached_corner']:4.0%} | end tilt {entry['end_tilt']:4.1f} | {entry['learned']}")
        (out / "scores.json").write_text(json.dumps(scores, indent=1))
        chart(scores, out / "progress.png")

        # Training wobbles, so finish on the best policy and re-test it on starts it was not picked on.
        best = max(range(len(scores)), key=lambda i: (scores[i]["stands"], -scores[i]["end_tilt"]))
        rows = [r[1] for r in pool.map(score, [(str(files[best]), 50_000 + s) for s in range(a.final_tries)])]
        times = [r["stand_time_s"] for r in rows if r["stand_time_s"] is not None]
        final = {
            "policy": files[best].name, "tries": len(rows), "stood": sum(r["stands"] for r in rows),
            "median_end_tilt": float(np.median([r["end_tilt"] for r in rows])),
            "median_stand_time_s": float(np.median(times)) if times else None,
            "median_hold_rpm": float(np.median([r["hold_rpm"] for r in rows])),
        }
        (out / "best.json").write_text(json.dumps(final, indent=1))
        shutil.copy(files[best], out / "best_policy.pkl")
        print("BEST", final)

        idx = pick_stages(scores[: best + 1], a.stages)
        stages = [scores[i] for i in idx]
        recs = list(pool.map(record, [(str(files[i]), 1000) for i in idx]))
        data = [{"label": s["label"], "learned": s["learned"], "stands": s["stands"], "frames": r[2]}
                for s, r in zip(stages, recs, strict=True)]
        payload = json.dumps({"fps": 50, "half": 0.075, "stages": data}, separators=(",", ":"))
        (out / "replays.json").write_text(payload)
        html = (ROOT / "scripts/standup_replay_template.html").read_text(encoding="utf-8")
        (out / "replay.html").write_text(html.replace("/*DATA*/null", payload), encoding="utf-8")
    if not a.no_video:
        with ProcessPoolExecutor(min(2, a.workers)) as pool:
            clips = list(pool.map(frames, [(str(files[i]), 1000, str(out), a.seconds) for i in idx]))
        videos(clips, stages, out)
    print("wrote", out)


if __name__ == "__main__":
    main()
