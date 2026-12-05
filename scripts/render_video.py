#!/usr/bin/env python3
"""
Render quadrotor recovery videos from ``rollout_data.pkl`` files written by
``scripts/compare.py`` (one pickle per scenario, all controllers inside).

Each video shows one 3D panel per controller (same initial state, same
disturbance seed) above live time-series of tilt, altitude and distance to the
goal. Positions are linearly interpolated and attitudes slerped between the
logged controller steps, so slow motion stays smooth.

Usage:
  python scripts/render_video.py video/rollouts/nominal/*/rollout_data.pkl \
      --out_dir video/out --scenarios_config video/scenarios_video.yaml \
      --duration 5 --speed 0.5 --concat all_scenarios.mp4
"""
from __future__ import annotations

import argparse
import math
import os
import pickle
import re
import subprocess
from concurrent.futures import ProcessPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection  # noqa: E402

# ---------------------------------------------------------------------------
# Style (reference categorical palette, slots 1-3: validated all-pairs, light)
# ---------------------------------------------------------------------------
CTRL = {
    "RL":      {"label": "RL (PPO)",       "color": "#f47230"},
    "RL+CBF":  {"label": "RL + CBF",       "color": "#257de0"},
    "MPC":     {"label": "NMPC",           "color": "#00b894"},
    "MPC+Con": {"label": "C-NMPC",         "color": "#f2a600"},
}
SURFACE = "#ffffff"
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"
BARRIER = "#ec4647"
CRITICAL = "#c62828"
W, H, DPI = 1920, 1080, 100

ARM_L = 0.125          # m, from quadrotor_model.yaml
VIS_SCALE = 4.0        # drawn quad size multiplier (stated in the footer)


# ---------------------------------------------------------------------------
# Math helpers
# ---------------------------------------------------------------------------
def quat_to_R(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def slerp(q0, q1, a):
    q0 = q0 / np.linalg.norm(q0)
    q1 = q1 / np.linalg.norm(q1)
    d = float(np.dot(q0, q1))
    if d < 0.0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + a * (q1 - q0)
        return q / np.linalg.norm(q)
    th = np.arccos(d)
    return (np.sin((1 - a) * th) * q0 + np.sin(a * th) * q1) / np.sin(th)


def tilt_deg(quats):
    qx, qy = quats[:, 1], quats[:, 2]
    return np.degrees(np.arccos(np.clip(1.0 - 2.0 * (qx * qx + qy * qy), -1.0, 1.0)))


class Track:
    """One controller's rollout, sampled at arbitrary sim time."""

    def __init__(self, name, d, dt, goal):
        self.name = name
        self.pos = np.asarray(d["positions"], dtype=np.float64)
        self.quat = np.asarray(d["obs"], dtype=np.float64)[:, 3:7]
        acts = np.asarray(d["actions"], dtype=np.float64)
        # Early termination (crash / out of bounds): the VecEnv auto-resets, so the
        # last logged sample is the *reset* state, not the crash state. Drop it.
        self.crashed = int(d.get("steps", len(self.pos) - 1)) < int(d.get("_max_steps", 10**9))
        if self.crashed and len(self.pos) > 2:
            self.pos, self.quat = self.pos[:-1], self.quat[:-1]
            acts = acts[: len(self.pos) - 1]
        self.thrust = np.vstack([acts, acts[-1:]]) if len(acts) else np.zeros((len(self.pos), 4))
        self.dt = dt
        self.n = len(self.pos)
        self.t = np.arange(self.n) * dt
        self.tilt = tilt_deg(self.quat)
        self.dist = np.linalg.norm(self.pos - goal, axis=1)
        self.t_end = (self.n - 1) * dt
        self.t_crash = int(d.get("steps", self.n - 1)) * dt
        self.prop_angle = np.zeros(4)

    def sample(self, t):
        k = t / self.dt
        i0 = int(np.floor(k))
        if i0 >= self.n - 1:
            return self.pos[-1], self.quat[-1], self.thrust[-1], True
        a = k - i0
        p = (1 - a) * self.pos[i0] + a * self.pos[i0 + 1]
        q = slerp(self.quat[i0], self.quat[i0 + 1], a)
        return p, q, self.thrust[i0], False


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------
def _circle(n=24):
    a = np.linspace(0, 2 * np.pi, n)
    return np.stack([np.cos(a), np.sin(a), np.zeros_like(a)], axis=1)


CIRCLE = _circle()


class QuadArtist:
    def __init__(self, ax, color):
        L = ARM_L * VIS_SCALE
        s = L / np.sqrt(2.0)
        # X-configuration, body x = front. Motors: FR, FL, RL, RR.
        self.motors = np.array([[s, -s, 0], [s, s, 0], [-s, s, 0], [-s, -s, 0]])
        self.r_rotor = 0.42 * L
        self.color = color
        dark = "#333333"
        self.arms = [ax.plot([], [], [], color=dark, lw=3.2, solid_capstyle="round", zorder=5)[0]
                     for _ in range(2)]
        # front rotors in controller colour, rear rotors in grey -> heading is readable
        self.rings = [ax.plot([], [], [], color=(color if i < 2 else "#8a8a8a"), lw=2.0, zorder=6)[0]
                      for i in range(4)]
        self.blades = [ax.plot([], [], [], color=dark, lw=1.6, alpha=0.8, zorder=6)[0] for _ in range(4)]
        self.thrust = ax.plot([], [], [], color=color, lw=2.6, zorder=7)[0]
        self.thrust_tip = ax.plot([], [], [], marker="^", ms=7, color=color, zorder=7, ls="none")[0]
        self.body = ax.plot([], [], [], marker="o", ms=7, color=dark, mec=SURFACE, mew=1.5,
                            ls="none", zorder=8)[0]
        self.prop = np.zeros(4)

    def update(self, p, q, thrust, frame_dt):
        R = quat_to_R(q)
        m = (R @ self.motors.T).T + p
        for arm, (a, b) in zip(self.arms, [(0, 2), (1, 3)]):
            arm.set_data_3d([m[a, 0], m[b, 0]], [m[a, 1], m[b, 1]], [m[a, 2], m[b, 2]])
        ring = CIRCLE * self.r_rotor
        for i in range(4):
            c = (R @ ring.T).T + m[i]
            self.rings[i].set_data_3d(c[:, 0], c[:, 1], c[:, 2])
            # spinning blade: angle rate ~ sqrt(thrust); alternate spin direction
            self.prop[i] += (1 if i % 2 == 0 else -1) * (6.0 + 9.0 * np.sqrt(max(thrust[i], 0.0))) * frame_dt * 10
            ca, sa = np.cos(self.prop[i]), np.sin(self.prop[i])
            bl = np.array([[ca, sa, 0.0], [-ca, -sa, 0.0]]) * self.r_rotor * 0.95
            bl = (R @ bl.T).T + m[i]
            self.blades[i].set_data_3d(bl[:, 0], bl[:, 1], bl[:, 2])
        # thrust vector along body z, length ~ total thrust / hover thrust
        T = float(np.sum(np.maximum(thrust, 0.0)))
        hover = 0.774 * 9.81
        length = 0.9 * (T / hover)
        tip = p + R[:, 2] * length
        self.thrust.set_data_3d([p[0], tip[0]], [p[1], tip[1]], [p[2], tip[2]])
        self.thrust_tip.set_data_3d([tip[0]], [tip[1]], [tip[2]])
        self.body.set_data_3d([p[0]], [p[1]], [p[2]])


def _plane(z, xl, yl):
    return [[(xl[0], yl[0], z), (xl[1], yl[0], z), (xl[1], yl[1], z), (xl[0], yl[1], z)]]


def _fmt_vec(v):
    return "[" + ", ".join(f"{x:g}" for x in v) + "]"


def describe_initial(sc):
    """Plain-words initial state: (attitude, motion, height above ground)."""
    q = np.asarray(sc.get("quaternion", [1, 0, 0, 0]), dtype=float)
    tilt = float(tilt_deg(q[None, :] / np.linalg.norm(q))[0])
    vel = np.asarray(sc.get("velocity", [0, 0, 0]), dtype=float)
    v = float(np.linalg.norm(vel))
    w = float(np.linalg.norm(sc.get("angular_velocity", [0, 0, 0])))
    att = ("UPSIDE-DOWN (tilt 180°)" if tilt >= 170 else
           f"ON ITS SIDE (tilt {tilt:.0f}°)" if tilt >= 80 else
           f"TILTED {tilt:.0f}°" if tilt >= 5 else "UPRIGHT")
    mot = []
    if v >= 0.05:
        verb = "falling" if vel[2] < -0.7 * v else "rising" if vel[2] > 0.7 * v else "moving"
        mot.append(f"{verb} at {v:.1f} m/s")
    if w >= 0.05:
        mot.append(f"spinning {w:.1f} rad/s")
    return att, (", ".join(mot) or "at rest"), float(sc.get("position", [0, 0, 0])[2])


def describe_conditions(cfg, extras):
    """(row label, text) lines summarising the simulated physics, read from the scenario config."""
    rows = []
    qd = cfg.get("quadrotor") or {}
    phys = extras.get("physics_hz") or (1.0 / cfg["sim_dt"] if cfg.get("sim_dt") else None)
    ctl = extras.get("rl_hz")
    p = []
    if "mass" in qd:
        p.append(f"{qd['mass']:g} kg quadrotor")
    if "motor_tau" in qd:
        p.append(f"motor lag τ = {1000 * qd['motor_tau']:.0f} ms")
    if phys:
        p.append(f"physics {phys:.0f} Hz")
    if ctl:
        p.append(f"control {ctl:.0f} Hz")
    if p:
        rows.append(("Vehicle", "  ·  ".join(p)))
    d = cfg.get("disturbances") or {}
    noise = []
    if d.get("enable", False):
        air = []
        wm = float(np.linalg.norm(d.get("wind_mean", [0, 0, 0])))
        if wm > 0:
            air.append(f"wind ≈ {wm:.1f} m/s" + (" (randomized)" if np.any(d.get("wind_var", [0])) else ""))
        if d.get("ou_theta", 0) > 0 and np.any(d.get("ou_sigma", [0])):
            air[-1:] = [(air[-1] + " + " if air else "") + "turbulent gusts"]
        if np.any(d.get("drag_coeff", [0])):
            air.append("aerodynamic drag")
        if air:
            rows.append(("Air", "  ·  ".join(air)))
        if np.any(d.get("force_noise_std", [0])) or np.any(d.get("torque_noise_std", [0])):
            noise.append("random force & torque kicks")
    on = cfg.get("observation_noise") or {}
    if on.get("position") or on.get("velocity"):
        noise.append(f"noisy state estimate (σ = {100 * on.get('position', 0):g} cm, {on.get('velocity', 0):g} m/s)")
    if noise:
        rows.append(("Noise", "  ·  ".join(noise)))
    return rows


def _rich_line(fig, x, y, parts, out=None, **common):
    """Draw [(text, style, gap_after)] left to right on one line; returns the right edge (figure fraction)."""
    r = fig.canvas.get_renderer()
    for s, kw, gap in parts:
        t = fig.text(x, y, s, **{**common, **kw})
        if out is not None:
            out.append(t)
        x += t.get_window_extent(renderer=r).width / fig.bbox.width + gap
    return x


def render_one(job):
    pkl_path, out_path, opts = job
    b = pickle.load(open(pkl_path, "rb"))
    dt = float(b["sim_dt"])
    goal = np.asarray(b["goal_pos"], dtype=float)
    max_steps = int(b.get("max_episode_steps", 2000))
    ro = b["rollouts_by_seed"][0]
    names = [c for c in b["controllers"] if c in ro]
    if opts.get("controllers"):
        names = [c for c in names if c in opts["controllers"]]
    tracks = []
    for c in names:
        d = dict(ro[c])
        d["_max_steps"] = max_steps
        tracks.append(Track(c, d, dt, goal))

    sc = opts.get("scenarios", {}).get(b["scenario_name"])
    barriers = b.get("barriers") or []
    z_lo = [-(br["q"]) for br in barriers if br["n"][2] > 0.5]   # n'p + q >= 0, n = +z
    z_hi = [br["q"] for br in barriers if br["n"][2] < -0.5]     # -z + q >= 0

    T_sim = float(opts["duration"])
    speed = float(opts["speed"])
    fps = int(opts["fps"])
    hold = float(opts["hold"])
    # variable playback (identical mapping in render_blender.py): first slow_t s at slow_speed, then speed
    slow_t = float(opts.get("slow_t", 0.0))
    slow_speed = float(opts.get("slow_speed", 0.25))
    n_slow = int(round(slow_t / slow_speed * fps)) if slow_t > 0 else 0

    def sim_time(i):
        if i < n_slow:
            return i * slow_speed / fps
        return min(slow_t, T_sim) + (i - n_slow) * speed / fps

    n_frames = n_slow + int(round(max(T_sim - slow_t, 0.0) / speed * fps)) + 1
    n_hold = int(round(hold * fps))
    n_intro = int(round(float(opts.get("intro", hold)) * fps))
    frame_dt = speed / fps

    # ---- scene bounds (shared by all panels) ----
    k_end = int(T_sim / dt) + 1
    allp = np.vstack([t.pos[:k_end] for t in tracks] + [goal[None, :]])
    cx, cy = (allp[:, 0].max() + allp[:, 0].min()) / 2, (allp[:, 1].max() + allp[:, 1].min()) / 2
    half = max(2.5, 0.5 * max(np.ptp(allp[:, 0]), np.ptp(allp[:, 1])) + 1.0)
    xl, yl = (cx - half, cx + half), (cy - half, cy + half)
    zmax = max(z_hi + [allp[:, 2].max() + 1.0])
    zl = (0.0, zmax + 0.3)

    # ---- figure ----
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 13, "text.color": TEXT,
        "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
        "axes.edgecolor": "#bdbdbd", "axes.linewidth": 0.8,
    })
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=SURFACE)
    nC = len(tracks)
    top, mid = 0.862, 0.335
    ax3 = []
    pw = 0.98 / nC
    panels_root = opts.get("panels_root")
    panel_files, ims, crash_txt_img = [], [], []
    if panels_root:
        slug = _slug(b["scenario_name"])
        for i, tr in enumerate(tracks):
            d = os.path.join(panels_root, slug, tr.name.replace("+", "_"))
            files = sorted(f for f in os.listdir(d) if f.endswith(".png"))
            panel_files.append([os.path.join(d, f) for f in files])
            img = plt.imread(panel_files[-1][0])
            h_img, w_img = img.shape[:2]
            ph = top - 0.05 - (mid + 0.005)
            pwid = min(pw - 0.008, ph * H / W * w_img / h_img)
            x0 = 0.01 + i * pw + (pw - pwid) / 2
            ax = fig.add_axes([x0, mid + 0.005, pwid, ph])
            ax.set_axis_off()
            ims.append(ax.imshow(img, aspect="auto", interpolation="lanczos"))
            crash_txt_img.append(ax.text(0.965, 0.955, "", transform=ax.transAxes, ha="right", va="top",
                                         linespacing=1.3,
                                         fontsize=17, fontweight="bold", color=CRITICAL,
                                         bbox=dict(boxstyle="round,pad=0.35", fc=(1, 1, 1, 0.85), ec="none")))
            ax3.append(ax)
    for i in ([] if panels_root else range(nC)):
        ax = fig.add_axes([0.01 + i * pw, mid + 0.02, pw, top - mid - 0.04], projection="3d")
        ax.set_facecolor(SURFACE)
        ax.set_xlim(*xl); ax.set_ylim(*yl); ax.set_zlim(*zl)
        ax.set_box_aspect((xl[1] - xl[0], yl[1] - yl[0], zl[1] - zl[0]), zoom=1.05)
        ax.set_xlabel("x [m]", labelpad=-6, fontsize=11)
        ax.set_ylabel("y [m]", labelpad=-6, fontsize=11)
        ax.set_zlabel("z [m]", labelpad=-6, fontsize=11)
        ax.tick_params(labelsize=9, pad=-3)
        for a in (ax.xaxis, ax.yaxis, ax.zaxis):
            a.pane.set_facecolor((0.97, 0.97, 0.97, 1.0))
            a.pane.set_edgecolor("#dddddd")
            a._axinfo["grid"]["color"] = GRID
            a._axinfo["grid"]["linewidth"] = 0.6
        ax.add_collection3d(Poly3DCollection(_plane(0.0, xl, yl), facecolor="#d9d9d9", alpha=0.35,
                                             edgecolor="none"), autolim=False)
        for z in z_lo + z_hi:
            ax.add_collection3d(Poly3DCollection(_plane(z, xl, yl), facecolor=BARRIER, alpha=0.07,
                                                 edgecolor=to_rgba(BARRIER, 0.35), lw=0.8), autolim=False)
        # goal
        ax.plot([goal[0]], [goal[1]], [goal[2]], marker="o", ms=22, mfc="none", mec="#f2a600",
                mew=2.2, ls="none", zorder=4)
        ax.plot([goal[0], goal[0]], [goal[1], goal[1]], [0, goal[2]], color="#bbbbbb", lw=0.8, ls=":")
        ax3.append(ax)

    # panel titles (text inks; colour chip carries identity)
    titles, status = [], []
    for i, tr in enumerate(tracks):
        x0 = 0.01 + i * pw + pw / 2
        fig.patches.append(plt.Rectangle((x0 - 0.075, top - 0.012), 0.012, 0.02, color=CTRL[tr.name]["color"],
                                         transform=fig.transFigure, figure=fig))
        titles.append(fig.text(x0 - 0.058, top - 0.002, CTRL[tr.name]["label"], fontsize=17,
                               fontweight="bold", va="center", ha="left"))
        status.append(fig.text(x0, top - 0.03 if panels_root else top - 0.04, "",
                               fontsize=12 if nC > 3 else 13, va="center", ha="center", color=TEXT2,
                               family="DejaVu Sans Mono" if panels_root else None))

    quads = [] if panels_root else [QuadArtist(ax, CTRL[tr.name]["color"]) for ax, tr in zip(ax3, tracks)]
    trails = []
    for ax, tr in ([] if panels_root else zip(ax3, tracks)):
        lc = Line3DCollection([[goal, goal]], linewidths=2.0)
        ax.add_collection3d(lc, autolim=False)
        trails.append(lc)
    shadows = [] if panels_root else [ax.plot([], [], [], marker="o", ms=6, color="#9e9e9e", alpha=0.6,
                                              ls="none")[0] for ax in ax3]
    crash_txt = crash_txt_img if panels_root else [ax.text2D(0.5, 0.74, "", transform=ax.transAxes, ha="center", va="center", fontsize=20,
                           fontweight="bold", color=CRITICAL) for ax in ax3]
    if panels_root:
        zl = (0.0, max(z_hi + [float(allp[:, 2].max()) + 1.0]) + 0.3)

    # ---- time series ----
    pw2 = 0.285
    defs = [("Tilt from upright [deg]", lambda tr: tr.tilt, (0, 185)),
            ("Altitude z [m]", lambda tr: tr.pos[:, 2], zl),
            ("Distance to goal [m]", lambda tr: tr.dist, None)]
    axes2, lines2, dots2, cursors = [], [], [], []
    for j, (lab, fn, yl2) in enumerate(defs):
        ax = fig.add_axes([0.05 + j * (pw2 + 0.045), 0.085, pw2, mid - 0.13])
        ax.set_facecolor(SURFACE)
        ax.set_xlim(0, T_sim)
        if yl2 is None:
            ymax = max(float(np.max(fn(tr)[:k_end])) for tr in tracks)
            yl2 = (0, ymax * 1.08 + 0.05)
        ax.set_ylim(*yl2)
        ax.set_title(lab, fontsize=13, color=TEXT, loc="left", pad=6)
        ax.set_xlabel("time [s]", fontsize=11)
        ax.grid(True, color=GRID, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=10)
        if j == 0:
            ax.set_yticks([0, 45, 90, 135, 180])
        if j == 1:
            for z in z_lo + z_hi:
                ax.axhline(z, color=BARRIER, lw=1.0, ls="--", alpha=0.7)
            if z_lo:
                ax.axhspan(0, z_lo[0], color=BARRIER, alpha=0.06, lw=0)
            ax.axhline(goal[2], color="#9e9e9e", lw=1.0, ls=":")
        ls, ds = [], []
        for tr in tracks:
            ls.append(ax.plot([], [], color=CTRL[tr.name]["color"], lw=2.0, label=CTRL[tr.name]["label"])[0])
            ds.append(ax.plot([], [], marker="o", ms=7, color=CTRL[tr.name]["color"], mec=SURFACE, mew=1.5)[0])
        cursors.append(ax.axvline(0, color="#9e9e9e", lw=0.8))
        axes2.append(ax); lines2.append(ls); dots2.append(ds)
    axes2[0].legend(loc="upper right", frameon=False, fontsize=11)
    if z_lo or z_hi:
        axes2[1].text(T_sim * 0.99, (z_lo or z_hi)[0] + 0.12, "CBF safe-set boundary", color=BARRIER,
                      fontsize=10, ha="right", va="bottom", alpha=0.9)

    # ---- header / footer ----
    # Header, constant for the whole clip: title + initial state + task (left), simulation conditions (middle),
    # clock + playback speed (right). Nothing is drawn over the panels.
    y1, y2, y3 = 0.968, 0.932, 0.902
    fig.text(0.015, y1, b["scenario_name"], fontsize=24, fontweight="bold", va="center")
    left_end = 0.3
    right_limit = 0.985 - 215 / W          # keep the conditions block clear of the clock / playback speed
    if sc is not None:
        att, mot, z0 = describe_initial(sc)
        lab = dict(color=TEXT2)
        gap = 6 / W
        task = sc.get("task")
        if not task:
            if z_hi and goal[2] > min(z_hi):
                task = (f"reach the goal {_fmt_vec(goal)} m, placed ABOVE the z = {min(z_hi):g} m "
                        "safety ceiling (CBF barrier)")
            elif z_lo and goal[2] < max(z_lo):
                task = (f"reach the goal {_fmt_vec(goal)} m, placed BELOW the z = {max(z_lo):g} m "
                        "safety floor (CBF barrier)")
            else:
                task = f"recover and hover at the goal {_fmt_vec(goal)} m"
        size = 14.0
        while True:  # long initial-state lines shrink so the conditions block still fits beside them
            arts = []
            left_end = max(
                _rich_line(fig, 0.015, y2, [("Initial state", lab, 2.5 * gap),
                                            (att, dict(fontweight="bold"), 2.5 * gap),
                                            (f"·  {mot}  ·  motors off  ·  {z0:g} m above ground", {}, 0.0)],
                           out=arts, fontsize=size, va="center", color=TEXT),
                _rich_line(fig, 0.015, y3, [("Task", lab, 2.5 * gap), (task, {}, 0.0)],
                           out=arts, fontsize=size, va="center", color=TEXT))
            if left_end <= 0.50 or size <= 11.5:
                break
            for a_ in arts:
                a_.remove()
            size -= 0.5
    cond = describe_conditions(opts.get("cfg") or {}, b.get("extras") or {})
    if cond:
        cx0 = max(0.445, left_end + 0.03)
        fig.add_artist(plt.Line2D([cx0 - 0.013] * 2, [0.885, 0.985], transform=fig.transFigure,
                                  color="#d9d9d9", lw=1.0))
        same = "same random seed for all controllers"
        _rich_line(fig, cx0, 0.972, [("SIMULATION CONDITIONS", dict(fontweight="bold"), 8 / W),
                                     (f"·  {same}", {}, 0.0)], fontsize=10.5, va="center", color=TEXT2)
        vals = []
        for j, (k, v) in enumerate(cond):
            yy = 0.944 - j * 0.0235
            fig.text(cx0, yy, k, fontsize=11.5, va="center", color=TEXT2)
            tv = fig.text(cx0 + 0.042, yy, v, fontsize=11.5, va="center", color=TEXT)
            while (cx0 + 0.042 + tv.get_window_extent(renderer=fig.canvas.get_renderer()).width / W > right_limit
                   and tv.get_fontsize() > 9.0):
                tv.set_fontsize(tv.get_fontsize() - 0.5)
            vals.append(tv)
        fs = min(tv.get_fontsize() for tv in vals)      # one size for all rows
        for tv in vals:
            tv.set_fontsize(fs)
    clock = fig.text(0.985, y1, "", fontsize=22, ha="right", va="center", family="DejaVu Sans Mono")
    speed_txt = fig.text(0.985, y2, "", fontsize=13, ha="right", va="center", color=TEXT2)
    # attitude icons (side-view drone vs. horizon, as seen from the chase camera)
    glyphs = []
    if panels_root:
        from matplotlib.patches import Circle, FancyArrow, Rectangle
        from matplotlib.transforms import Affine2D
        azr = math.radians(float(opts.get("cam_azim", -55.0)))
        cam_right = np.array([-math.sin(azr), math.cos(azr), 0.0])
        for ax, tr in zip(ax3, tracks):
            bb = ax.get_position()
            wf = 0.30
            hf = wf * (bb.width * W) / (bb.height * H)
            ia = ax.inset_axes([0.03, 0.97 - hf, wf, hf])
            ia.set_xlim(-1, 1); ia.set_ylim(-1, 1); ia.set_aspect("equal"); ia.set_axis_off()
            ia.add_patch(Circle((0, 0), 0.97, fc=(1, 1, 1, 0.85), ec="#bdbdbd", lw=1.0))
            ia.plot([-0.88, 0.88], [0, 0], color="#9e9e9e", lw=1.0, ls=(0, (3, 2)))
            ia.text(0, -0.8, "attitude", ha="center", va="center", fontsize=9, color=TEXT2)
            col = CTRL[tr.name]["color"]
            arts = [ia.plot([-0.58, 0.58], [0, 0], color="#333333", lw=3.2, solid_capstyle="round")[0],
                    ia.add_patch(Rectangle((-0.16, -0.07), 0.32, 0.15, fc="#333333", ec="none")),
                    ia.plot([-0.58, -0.58], [0, 0.11], color="#333333", lw=2.2)[0],
                    ia.plot([0.58, 0.58], [0, 0.11], color="#333333", lw=2.2)[0],
                    ia.plot([-0.82, -0.34], [0.13, 0.13], color=col, lw=3.0, solid_capstyle="round")[0],
                    ia.plot([0.34, 0.82], [0.13, 0.13], color=col, lw=3.0, solid_capstyle="round")[0],
                    ia.add_patch(FancyArrow(0, 0.1, 0, 0.5, width=0.05, head_width=0.2, head_length=0.16,
                                            length_includes_head=True, fc=col, ec="none"))]
            glyphs.append((ia, arts))
    if panels_root:
        zb = sorted(z_lo + z_hi)
        foot = ("Flightmare physics simulation, replayed in Blender at true scale  ·  "
                f"ring = goal {_fmt_vec(goal)} m  ·  "
                + (f"red grid = CBF barriers (z = {', '.join(f'{z:g}' for z in zb)} m)  ·  " if zb else "")
                + "arrow = drone's up axis (thrust direction)")
    else:
        foot = (f"Same initial state and disturbance seed for all controllers  ·  goal ◯ (yellow ring) = {_fmt_vec(goal)} m  ·  "
                f"translucent red planes = CBF position barriers  ·  quadrotor drawn {VIS_SCALE:g}× scale, "
                "coloured rotors = front, arrow = collective thrust")
    fig.text(0.015, 0.02, foot, fontsize=10.5, color=TEXT2, va="center")

    # ---- encoder ----
    import imageio_ffmpeg
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    proc = subprocess.Popen(
        [ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{W}x{H}",
         "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
         "-preset", "medium", "-movflags", "+faststart", out_path],
        stdin=subprocess.PIPE)

    azim0, elev = opts["azim"], opts["elev"]
    trail_len = 1.2  # s of trail
    total = n_intro + n_frames + n_hold
    for f in range(total):
        fi = min(max(f - n_intro, 0), n_frames - 1)
        t = min(sim_time(fi), T_sim)
        frame_dt = (slow_speed if fi < n_slow else speed) / fps
        speed_txt.set_text("initial state (paused)" if f < n_intro else
                           (f"slow motion {slow_speed:g}×" if fi < n_slow else f"playback {speed:g}×"))
        for i, (tr, ax) in enumerate(zip(tracks, ax3)):
            p, q, th, ended = tr.sample(t)
            if panels_root:
                fl = panel_files[i]
                ims[i].set_data(plt.imread(fl[min(fi, len(fl) - 1)]))
                R = quat_to_R(q)
                ang = math.degrees(math.atan2(float(R[:, 2] @ cam_right), float(R[2, 2])))
                ia, arts = glyphs[i]
                tf = Affine2D().rotate_deg(-ang) + ia.transData
                for art in arts:
                    art.set_transform(tf)
            else:
                quads[i].update(p, q, th, frame_dt if 0 < f - n_intro <= n_frames else 0.0)
                ax.view_init(elev=elev, azim=azim0 + opts["orbit"] * t / T_sim)
            # trail with alpha fade
            k1 = min(int(t / dt), tr.n - 1)
            k0 = max(0, k1 - int(trail_len / dt))
            seg_p = tr.pos[k0:k1 + 1]
            if panels_root:
                pass
            elif len(seg_p) >= 2:
                segs = np.stack([seg_p[:-1], seg_p[1:]], axis=1)
                al = np.linspace(0.05, 0.9, len(segs))
                trails[i].set_segments(segs)
                trails[i].set_color([to_rgba(CTRL[tr.name]["color"], a) for a in al])
            else:
                trails[i].set_segments([[p, p]])
            if not panels_root:
                shadows[i].set_data_3d([p[0]], [p[1]], [0.0])
            crashed = ended and tr.crashed and tr.t_end < T_sim
            if crashed:
                crash_txt[i].set_text(f"✕ crashed\nat t = {tr.t_crash:.2f} s" if panels_root
                                     else f"✕ crashed at t = {tr.t_crash:.2f} s")
                status[i].set_text("episode terminated")
                status[i].set_color(CRITICAL)
            else:
                k = min(int(round(t / dt)), tr.n - 1)
                if panels_root:
                    status[i].set_text(f"tilt {tr.tilt[k]:5.1f}°  z {tr.pos[k, 2]:4.2f} m")
                else:
                    status[i].set_text(f"tilt {tr.tilt[k]:5.1f}°   z {tr.pos[k, 2]:4.2f} m   "
                                       f"goal dist {tr.dist[k]:4.2f} m")
            # time series (progressive)
            kk = min(int(t / dt) + 1, tr.n)
            for j, (_, fn, _) in enumerate(defs):
                y = fn(tr)
                lines2[j][i].set_data(tr.t[:kk], y[:kk])
                dots2[j][i].set_data([tr.t[kk - 1]], [y[kk - 1]])
        for c in cursors:
            c.set_xdata([t, t])
        clock.set_text(f"t = {t:4.2f} s")
        fig.canvas.draw()
        proc.stdin.write(np.asarray(fig.canvas.buffer_rgba()).tobytes())
    proc.stdin.close()
    proc.wait()
    plt.close(fig)
    return out_path


def _slug(s):
    s = s.replace("°", "deg").replace("—", "-")
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_").lower()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pkls", nargs="+", help="rollout_data.pkl files")
    ap.add_argument("--out_dir", default="video/out")
    ap.add_argument("--scenarios_config", default=None, help="scenario YAML (for the initial-state subtitle)")
    ap.add_argument("--controllers", nargs="+", default=None)
    ap.add_argument("--duration", type=float, default=5.0, help="sim seconds to show")
    ap.add_argument("--speed", type=float, default=0.5, help="playback speed (0.5 = half speed)")
    ap.add_argument("--fps", type=int, default=50)
    ap.add_argument("--hold", type=float, default=0.8, help="seconds to hold the last frame")
    ap.add_argument("--intro", type=float, default=0.8, help="seconds to hold the first frame (initial state, paused)")
    ap.add_argument("--slow_t", type=float, default=0.0, help="first slow_t sim-seconds play at --slow_speed")
    ap.add_argument("--slow_speed", type=float, default=0.25)
    ap.add_argument("--cam_azim", type=float, default=-55.0, help="Blender chase-camera azimuth (attitude icon)")
    ap.add_argument("--azim", type=float, default=-60.0)
    ap.add_argument("--elev", type=float, default=24.0)
    ap.add_argument("--orbit", type=float, default=25.0, help="camera azimuth sweep over the clip [deg]")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--panels_root", default=None, help="Blender panel frames root (<root>/<slug>/<ctrl>/####.png)")
    ap.add_argument("--concat", default=None, help="also write all clips joined into this file (in --out_dir)")
    a = ap.parse_args()

    scen, cfg = {}, {}
    if a.scenarios_config:
        y = yaml.safe_load(open(a.scenarios_config)) or {}
        for s in y.get("scenarios", []):
            scen[s["name"]] = s
        cfg = {k: v for k, v in y.items() if k != "scenarios"}
    opts = dict(duration=a.duration, speed=a.speed, fps=a.fps, hold=a.hold, azim=a.azim, elev=a.elev,
                intro=a.intro, slow_t=a.slow_t, slow_speed=a.slow_speed, cam_azim=a.cam_azim,
                orbit=a.orbit, controllers=a.controllers, scenarios=scen, cfg=cfg, panels_root=a.panels_root)
    order = {n: i for i, n in enumerate(scen)}
    jobs = []
    for p in a.pkls:
        name = pickle.load(open(p, "rb"))["scenario_name"]
        jobs.append((order.get(name, 999), p, os.path.join(a.out_dir, _slug(name) + ".mp4")))
    jobs.sort()
    with ProcessPoolExecutor(max_workers=min(a.workers, len(jobs))) as ex:
        outs = list(ex.map(render_one, [(p, o, opts) for _, p, o in jobs]))
    for o in outs:
        print("wrote", o)
    if a.concat:
        import imageio_ffmpeg
        lst = os.path.join(a.out_dir, "_concat.txt")
        with open(lst, "w") as f:
            for o in outs:
                f.write(f"file '{os.path.abspath(o)}'\n")
        dst = os.path.join(a.out_dir, a.concat)
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                        "-i", lst, "-c", "copy", dst], check=True)
        os.remove(lst)
        print("wrote", dst)


if __name__ == "__main__":
    main()
