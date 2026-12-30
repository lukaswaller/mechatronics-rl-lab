"""Charts, videos and re-animation data from a tested drone run.

    python larc_quadcopter/media.py --run runs/larc
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(Path(__file__).parent), str(ROOT / "src")]
import sim
from evaluate import NetPolicy, PidPolicy, best_policy, fly

W, H, FAIL = 640, 480, 4.0


def film(job):
    """Fly once and write a clip. Returns the flight path for the replay data."""
    import imageio.v2 as imageio
    import mujoco
    from PIL import Image, ImageDraw

    from mechatronics_rl_lab.visualization.progression import _load_font

    label, kind, path, target, kw = job
    p = sim.load()
    state = {}
    writer = imageio.get_writer(target, fps=50, codec="libx264", quality=7)

    def draw(m, d, row, dead):
        if not state:
            state["r"] = mujoco.Renderer(m, height=H, width=W)
            state["cam"] = mujoco.MjvCamera()
            state["at"] = np.array([0.0, 0, 5])
        cam, at = state["cam"], state["at"]
        m.site_pos[0] = row[23:26]
        at += 0.08 * (d.qpos[:3] - at)
        cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = at, 2.6, 40, -14
        if dead is not None:
            m.geom_rgba[m.geom(f"disc{dead}").id] = [0.9, 0.1, 0.1, 0.35]
        state["r"].update_scene(d, camera=cam)
        img = Image.fromarray(state["r"].render())
        g = ImageDraw.Draw(img)
        g.text((16, 12), label, fill=(20, 28, 38), font=_load_font(24))
        off = math.sqrt(row[1] ** 2 + row[2] ** 2 + row[3] ** 2)
        g.text((16, 44), "ONE MOTOR DEAD" if dead is not None else "all motors ok",
               fill=(190, 30, 30) if dead is not None else (30, 110, 60), font=_load_font(18))
        g.text((16, H - 58), f"{off:.1f} m from target", fill=(20, 28, 38), font=_load_font(18))
        g.text((16, H - 32), f"{row[0]:.1f} s   height {row[3] + row[25]:.1f} m   wind {np.linalg.norm(row[16:19]):.0f} m/s   spin {abs(row[10]):.0f} rad/s",
               fill=(60, 70, 84), font=_load_font(15))
        out = np.asarray(img)
        state["last"] = out
        if d.qpos[2] > 0:
            writer.append_data(out)
            state["n"] = state.get("n", 0) + 1

    policy = PidPolicy(p) if kind == "pid" else NetPolicy(path)
    result, a, _ = fly(policy, p, renderer=draw, **kw)
    frames = round(kw["seconds"] * 50)
    for _ in range(frames - state.get("n", 0)):  # after a crash, hold the last picture
        writer.append_data(state["last"])
    writer.close()
    state["r"].close()
    return label, result, a[::2].round(4).tolist()


def tile(clips, target, cols, scale=1.0):
    import imageio.v2 as imageio
    from PIL import Image

    tw, th = int(W * scale) // 16 * 16, int(H * scale) // 16 * 16
    readers = [imageio.get_reader(c) for c in clips]
    rows = math.ceil(len(clips) / cols)
    with imageio.get_writer(target, fps=50, codec="libx264", quality=7) as w:
        for tiles in zip(*readers, strict=False):
            canvas = Image.new("RGB", (cols * tw, rows * th))
            for i, t in enumerate(tiles):
                canvas.paste(Image.fromarray(t).resize((tw, th)), ((i % cols) * tw, (i // cols) * th))
            w.append_data(np.asarray(canvas))


def charts(run, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = json.loads((out / "results.json").read_text())["rows"]
    get = lambda name, key: zip(*[(r["x"], r[key]) for r in rows if r["case"] == name], strict=True)
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2), constrained_layout=True)
    for name, color, style, label in (("net healthy", "#2563eb", "--", "learned, 4 motors"), ("pid healthy", "#9aa5b1", "--", "standard autopilot, 4 motors"),
                                      ("net one dead", "#2563eb", "-", "learned, 1 motor dead"), ("pid one dead", "#9aa5b1", "-", "standard autopilot, 1 motor dead")):
        x, y = get(name, "pass_pct")
        ax[0].plot(x, y, color=color, ls=style, lw=2.5, label=label)
    ax[0].set(title="Flights that pass", xlabel="average wind (m/s)", ylabel="% of flights", ylim=(-4, 104))
    ax[0].legend(frameon=False, fontsize=9)
    x, y = get("net one dead", "height_lost")
    ax[1].plot(x, y, color="#2563eb", lw=2.5)
    ax[1].set(title="Height lost when a motor dies", xlabel="average wind (m/s)", ylabel="metres (median)")
    ax[1].set_ylim(0)
    p = sim.load()
    x, y = get("net thrust", "pass_pct")
    ax[2].plot([4 * p["max_thrust_n"] * v / p["mass_kg"] / sim.G for v in x], y, color="#2563eb", lw=2.5)
    ax[2].set(title="How much motor power it needs (1 dead)", xlabel="thrust-to-weight ratio, all 4 motors", ylabel="% of flights", ylim=(-4, 104))
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(out / "results.png", dpi=150)

    log = json.loads((Path(run) / "log.json").read_text())
    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    x = [r["step"] / 1e6 for r in log]
    ax.plot(x, [r["survive_pct"] for r in log], color="#9aa5b1", lw=2, label="survives a dead motor for 15 s")
    ax.plot(x, [r["one_dead_within_1m_pct"] for r in log], color="#2563eb", lw=2.5, label="time within 1 m of target, 1 motor dead")
    ax.set(title="Learning progress (8 m/s test wind or less)", xlabel="training steps (millions)", ylabel="%", ylim=(-3, 103))
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out / "learning.png", dpi=150)


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--run", default="runs/larc")
    a.add_argument("--wind", type=float, default=6.0)
    a.add_argument("--seed", type=int, default=7)
    a = a.parse_args()
    out = Path(a.run) / "report"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "results.json").exists():
        charts(a.run, out)
    best = best_policy(a.run)
    kw = {"seconds": 12.0, "wind": a.wind, "dead": 3, "fail_at": FAIL, "seed": a.seed}
    files = sorted(Path(a.run).glob("policy_*.npz"))
    upto = NetPolicy(best).step
    files = [f for f in files if int(np.load(f)["step"]) <= upto]
    # stages closer together early on, where most of the learning happens
    idx = sorted({round(v) for v in (len(files) - 1) * np.linspace(0, 1, 10) ** 1.5}) if len(files) > 10 else range(len(files))
    jobs = [("Standard autopilot", "pid", "", str(out / "standard.mp4"), kw), ("Learned policy", "net", best, str(out / "learned.mp4"), kw)]
    for i in idx:
        step = int(np.load(files[i])["step"])
        name = "Untrained" if step == 0 else f"{step / 1e6:.0f}M steps"
        jobs.append((name, "net", str(files[i]), str(out / f"stage_{step:010d}.mp4"), kw))
    with ProcessPoolExecutor(2) as pool:
        done = list(pool.map(film, jobs))
    tile([j[3] for j in jobs[:2]], str(out / "comparison.mp4"), 2)
    tile([j[3] for j in jobs[2:]], str(out / "stages.mp4"), 5, 0.6)
    columns = "t,err_x,err_y,err_z,qw,qx,qy,qz,roll_rate,pitch_rate,yaw_rate,m0,m1,m2,m3,up_z,wind_x,wind_y,wind_z,cmd0,cmd1,cmd2,cmd3,goal_x,goal_y,goal_z"
    (out / "replays.json").write_text(json.dumps({"columns": columns.split(","), "fps": 50, "flights": [{"label": n, "result": r, "rows": x} for n, r, x in done]}))
    for name, r, _ in done:
        print(f"{name:20s} pass {r['pass']} | height lost {r['height_lost']:.1f} m | rms {r['rms_dist']:.1f} m")


if __name__ == "__main__":
    main()
