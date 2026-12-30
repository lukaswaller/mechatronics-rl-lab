"""Test every saved realistic-cube policy, then make the chart, videos and replay page.

    python scripts/cube_real_report.py --run runs/cube_real

A try passes only if the motion is believable as well as successful:
    stands on an edge through the last second before the 5 s mark, then on a corner for the last 2 s,
    lowest corner never more than 5 mm off the floor, body never faster than 12 rad/s,
    and no more than 200 degrees of total turning (flat -> edge -> corner needs about 80).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from cube_real import CTRL_DT, ROOT, SWITCH_TIME, rollout
from standup_report import numpy_policy

TITLE = "How the realistic cube learned to stand up"


def judge(log):
    t, rate = log["t"], np.linalg.norm(log["gyro"], axis=1)
    before = (t > SWITCH_TIME - 1) & (t <= SWITCH_TIME)
    s = {
        "edge": bool((log["edge"][before] < 8).all()),
        "corner": bool((log["corner"][-round(2 / CTRL_DT):] < 5).all()),
        "touched_edge": bool(log["edge"].min() < 8), "touched_corner": bool(log["corner"].min() < 5),
        "airborne_mm": float(1000 * log["low"].max()), "max_rate": float(rate.max()),
        "turned_deg": float(np.degrees(rate[rate > 0.3].sum() * CTRL_DT)),
        "peak_rpm": float(np.abs(log["wheel"]).max()), "hold_rpm": float(np.abs(log["wheel"][-100:]).max()),
        "end_tilt": float(log["corner"][-200:].mean()),
    }
    s["clean"] = s["airborne_mm"] < 5 and s["max_rate"] < 12 and s["turned_deg"] < 200
    s["pass"] = s["edge"] and s["corner"] and s["clean"]
    return s


def score(job):
    path, seed, seconds = job
    policy, step = numpy_policy(path)
    _, log = rollout(policy, seconds, seed, dt=0.001)
    return step, judge(log)


def record(job):
    path, seed = job
    policy, _ = numpy_policy(path)
    _, log = rollout(policy, seed=seed)
    rows = []
    for i in range(0, len(log["t"]), 2):
        state = 2 if log["corner"][i] < 5 else 1 if log["edge"][i] < 5 else 0
        rows.append([round(float(v), 4) for v in log["qpos"][i][:7]]
                    + [round(float(v) % (2 * math.pi), 3) for v in log["qpos"][i][7:10]]
                    + [round(float(v)) for v in log["wheel"][i]] + [round(float(log["corner"][i]), 1), state])
    return rows


def overlay(rgb, label, log, i):
    from PIL import Image, ImageDraw

    from mechatronics_rl_lab.visualization.progression import _load_font

    img = Image.fromarray(rgb)
    d = ImageDraw.Draw(img)
    text = "ON ITS CORNER" if log["corner"][i] < 5 else "on its edge" if log["edge"][i] < 5 else "flat" if log["corner"][i] > 50 else "moving"
    d.text((24, 18), label, fill=(25, 32, 42), font=_load_font(30))
    d.text((24, 60), text, fill=(20, 120, 60) if log["corner"][i] < 5 else (60, 70, 84), font=_load_font(24))
    goal = "goal: corner" if log["t"][i] >= SWITCH_TIME else "goal: edge"
    d.text((24, 680), f"{log['t'][i]:.1f} s   {goal}", fill=(60, 70, 84), font=_load_font(20))
    for k, color in enumerate(((214, 60, 60), (30, 150, 75), (35, 125, 200))):
        y, rpm = 24 + 30 * k, log["wheel"][i][k]
        d.rectangle([740, y, 740 + 200 * min(abs(rpm) / 4500, 1), y + 16], fill=color)
        note = "BRAKE " if log["brake"][i][k] > 0.35 and abs(rpm) > 60 else ""
        d.text((728, y - 2), f"{note}{rpm:+.0f} RPM", fill=(25, 32, 42), font=_load_font(17), anchor="ra")
    return np.asarray(img)


def film(job):
    import imageio.v2 as imageio
    import mujoco

    path, seed, target, label = job
    policy, _ = numpy_policy(path)
    model, log = rollout(policy, seed=seed)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=720, width=960)
    with imageio.get_writer(target, fps=50, codec="libx264", quality=7) as w:
        for i in range(0, len(log["t"]), 2):
            data.qpos[:] = log["qpos"][i]
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera="track_cube")
            w.append_data(overlay(renderer.render(), label, log, i))
    renderer.close()
    return target


def describe(s):
    if s["pass"] >= 0.95:
        return f"Edge, then corner, cleanly ({s['pass']:.0%})"
    if s["pass"] >= 0.05:
        return f"Clean stand-up in {s['pass']:.0%} of tries"
    if s["corner"] >= 0.3:
        return "Gets to the corner, but not cleanly"
    if s["touched_corner"] >= 0.3 and s["edge"] >= 0.3:
        return "Holds the edge, touches the corner"
    if s["edge"] >= 0.3:
        return f"Balances on an edge ({s['edge']:.0%})"
    if s["touched_edge"] >= 0.3:
        return "Reaches an edge, then falls"
    return "Spins its wheels, stays flat" if s["peak_rpm"] > 1000 else "Random signals, stays flat"


def pick(scores, n):
    sig = np.array([[2 * s["edge"], 2 * s["corner"], s["touched_edge"], s["touched_corner"], s["pass"]] for s in scores])
    move = np.abs(np.diff(sig, axis=0)).sum(1)
    arc = np.r_[0, np.cumsum(0.5 * move / max(move.sum(), 1e-6) + 0.5 / max(len(move), 1))]
    chosen = {0, len(scores) - 1}
    for t in np.linspace(0, arc[-1], n):
        for i in np.argsort(np.abs(arc - t)):
            if len(chosen) < min(n, len(scores)) and int(i) not in chosen:
                chosen.add(int(i))
                break
    return sorted(chosen)


def chart(scores, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = list(range(len(scores)))
    fig, ax = plt.subplots(figsize=(9, 4.2), constrained_layout=True)
    for key, color, lw, name in (("edge", "#e8a33d", 2, "holds the edge"), ("corner", "#9aa5b1", 2, "holds the corner"),
                                 ("pass", "#2563eb", 3, "does both cleanly")):
        ax.plot(x, [100 * s[key] for s in scores], color=color, lw=lw, label=name)
    ax.set(title="Realistic cube: success from flat", xlabel="saved stage", ylabel="% of tries", ylim=(-3, 103))
    ax.set_xticks(x[::2], [s["label"].split(": ")[-1].replace(" updates", "").replace(" steps", "") for s in scores][::2], rotation=30, fontsize=8)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=150)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", default=str(ROOT / "runs/cube_real"))
    p.add_argument("--tries", type=int, default=16)
    p.add_argument("--final-tries", type=int, default=200)
    p.add_argument("--stages", type=int, default=10)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    p.add_argument("--no-video", action="store_true")
    a = p.parse_args()
    run, out = Path(a.run), Path(a.run) / "report"
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(run.glob("policy_*.pkl"))
    with ProcessPoolExecutor(a.workers) as pool:
        res = list(pool.map(score, [(str(f), 1000 + s, 12.0) for f in files for s in range(a.tries)], chunksize=2))
        scores = []
        for i in range(len(files)):
            rows = [r[1] for r in res[i * a.tries:(i + 1) * a.tries]]
            s = {"step": res[i * a.tries][0], **{k: float(np.mean([r[k] for r in rows])) for k in rows[0]}}
            s["learned"] = describe(s)
            # small numbers are copying updates (cube_real_clone.py), large ones are practice steps (cube_real.py)
            s["label"] = ("Untrained" if s["step"] == 0 else f"Copying: {s['step']:,} updates" if s["step"] < 1e5
                          else f"Practice: {s['step'] / 1e6:.0f}M steps")
            scores.append(s)
            print(f"{s['label']:>24} | pass {s['pass']:4.0%} | edge {s['edge']:4.0%} | corner {s['corner']:4.0%} | off floor "
                  f"{s['airborne_mm']:4.1f} mm | rate {s['max_rate']:4.1f} | end {s['hold_rpm']:4.0f} RPM | {s['learned']}", flush=True)
        (out / "scores.json").write_text(json.dumps(scores, indent=1))
        if len(scores) > 1:
            chart(scores, out / "progress.png")
        # many stages tie on the short test, so the top ten get a longer one
        top = sorted(range(len(scores)), key=lambda i: (-scores[i]["pass"], scores[i]["hold_rpm"]))[:10]
        jobs = [(str(files[i]), 20_000 + s, 12.0) for i in top for s in range(4 * a.tries)]
        more = [r[1]["pass"] for r in pool.map(score, jobs, chunksize=4)]
        rate = {i: float(np.mean(more[k * 4 * a.tries:(k + 1) * 4 * a.tries])) for k, i in enumerate(top)}
        best = max(top, key=lambda i: (rate[i], -scores[i]["hold_rpm"]))
        print("finalists", {scores[i]["label"]: round(rate[i], 3) for i in top})
        shutil.copy(files[best], out / "best_policy.pkl")
        rows = [r[1] for r in pool.map(score, [(str(files[best]), 50_000 + s, 12.0) for s in range(a.final_tries)], chunksize=2)]
        long = [r[1] for r in pool.map(score, [(str(files[best]), 70_000 + s, 60.0) for s in range(16)])]
        final = {"policy": files[best].name, "tries": len(rows), "passed": sum(r["pass"] for r in rows),
                 "edge": sum(r["edge"] for r in rows), "corner": sum(r["corner"] for r in rows),
                 "minute_long_passed": f"{sum(r['corner'] for r in long)}/16",
                 **{f"{k}_{n}": float(f([r[k] for r in rows])) for k in ("airborne_mm", "max_rate", "turned_deg", "peak_rpm", "end_tilt")
                    for n, f in (("median", np.median), ("worst", np.max))},
                 "rpm_after_a_minute": float(np.median([r["hold_rpm"] for r in long]))}
        (out / "best.json").write_text(json.dumps(final, indent=1))
        print("BEST", json.dumps(final, indent=1))
        idx = pick(scores[: best + 1], a.stages)
        stages = [scores[i] for i in idx]
        frames = list(pool.map(record, [(str(files[i]), 1000) for i in idx]))
    data = [{"label": s["label"], "learned": s["learned"], "frames": f} for s, f in zip(stages, frames, strict=True)]
    payload = json.dumps({"fps": 50, "half": 0.075, "stages": data}, separators=(",", ":"))
    (out / "replays.json").write_text(payload)
    html = (ROOT / "scripts/standup_replay_template.html").read_text(encoding="utf-8")
    html = html.replace("How the cube learned to stand up", TITLE).replace("c[k]=.048", "c[k]=.06")
    html = html.replace("const up=f[13]<8;", "const up=f[14]==2;").replace("(up?'Standing, ':'')+", "(up?'On its corner, ':f[14]==1?'On its edge, ':'')+")
    (out / "replay.html").write_text(html.replace("/*DATA*/null", payload), encoding="utf-8")
    if not a.no_video:
        from standup_report import videos

        with ProcessPoolExecutor(2) as pool:
            clips = list(pool.map(film, [(str(files[i]), 1000, str(out / f"stage_{scores[i]['step']:010d}.mp4"), scores[i]["label"]) for i in idx]))
        videos(clips, stages, out)
    print("wrote", out)


if __name__ == "__main__":
    main()
