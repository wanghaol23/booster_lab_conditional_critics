"""Headless MuJoCo omnidirectional benchmark & offscreen MP4 renderer for Booster K1 AMP policies.

Evaluates exported TorchScript K1 policies (690 -> 20) using the exact physics,
PD gains, armature, torque limits, and actor observation layout from `sim2sim.py`:
1. Omnidirectional 34-point diagnostic grid:
   - Zero-velocity stand (10s): stepping frequency, double-support ratio, XY & yaw drift, foot lift.
   - Forward walk & high-speed run: velocity RMSE, cadence (Hz), flight-phase ratio.
   - Backward walk/run, Left vs Right sidestep (including +0.15 deadzone check), In-place L/R turns.
   - Mild & strong/OOD omnidirectional composite commands.
2. 20s dynamic command-switching stress test (Stand -> Walk -> Run -> E-Stop -> Back -> Left -> Right -> Turn),
   optionally rendered offscreen to an H.264 MP4 video via Mesa EGL + imageio_ffmpeg.

Usage:
    MUJOCO_GL=egl PYOPENGL_PLATFORM=egl EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1 \
    __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json \
    PYTHONPATH=/home/whl/booster-t1-course/video-libs \
    /home/whl/boosterlab-sim2sim/.venv/bin/python \
        legged_lab/scripts/eval_k1_mujoco.py \
        --policy_path logs/k1_walk_amp/<run>/exported/exported_policy_k1_step4000.pt \
        --label exp1_step4000 \
        --out_dir logs/k1_walk_amp/<run>/eval_step4000 \
        --render_video
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import mujoco
import numpy as np
import torch


def _load_sim2sim_module():
    sim2sim_path = Path(__file__).resolve().parent / "sim2sim.py"
    spec = importlib.util.spec_from_file_location("k1_sim2sim_helpers", sim2sim_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_diagnostic_grid() -> list[dict]:
    """34-point diagnostic omnidirectional command grid covering all 6 modes + OOD combos."""
    grid = []
    # 1. Zero-speed stand (10s for strict stepping-in-place & drift audit)
    grid.append({"group": "stand", "cmd": [0.0, 0.0, 0.0], "duration": 10.0, "settle": 2.0})
    # 2. Forward walk
    for vx in [0.3, 0.5, 0.7, 0.9]:
        grid.append({"group": "walk_fwd", "cmd": [vx, 0.0, 0.0], "duration": 8.0, "settle": 2.0})
    # 3. Forward run
    for vx in [1.2, 1.5, 1.8, 2.0]:
        grid.append({"group": "run_fwd", "cmd": [vx, 0.0, 0.0], "duration": 8.0, "settle": 2.0})
    # 4. Backward
    for vx in [-0.3, -0.6, -1.0, -1.4]:
        grid.append({"group": "backward", "cmd": [vx, 0.0, 0.0], "duration": 8.0, "settle": 2.0})
    # 5. Left sidestep (+vy) including +0.15 deadzone probe
    for vy in [0.15, 0.30, 0.45, 0.60]:
        grid.append({"group": "sidestep_L", "cmd": [0.0, vy, 0.0], "duration": 8.0, "settle": 2.0})
    # 6. Right sidestep (-vy) for exact left-right symmetry check
    for vy in [-0.15, -0.30, -0.45, -0.60]:
        grid.append({"group": "sidestep_R", "cmd": [0.0, vy, 0.0], "duration": 8.0, "settle": 2.0})
    # 7. In-place turn Left (+wz) & Right (-wz)
    for wz in [0.5, 1.0, 1.5, 2.0]:
        grid.append({"group": "turn_L", "cmd": [0.0, 0.0, wz], "duration": 8.0, "settle": 2.0})
    for wz in [-0.5, -1.0, -1.5, -2.0]:
        grid.append({"group": "turn_R", "cmd": [0.0, 0.0, wz], "duration": 8.0, "settle": 2.0})
    # 8. Composite omnidirectional & OOD combinations
    combos = [
        [0.6, 0.3, 0.6],
        [0.6, -0.3, -0.6],
        [1.0, 0.5, 1.2],
        [-0.8, 0.5, 1.5],
        [-1.0, -0.6, 2.0],
    ]
    for c in combos:
        grid.append({"group": "combo_ood", "cmd": c, "duration": 8.0, "settle": 2.0})
    return grid


DYNAMIC_SWITCH_SCHEDULE = [
    (0.0, 3.0, [0.0, 0.0, 0.0], "Stand"),
    (3.0, 6.0, [0.7, 0.0, 0.0], "Walk +0.7"),
    (6.0, 9.0, [1.6, 0.0, 0.0], "Run +1.6"),
    (9.0, 11.5, [0.0, 0.0, 0.0], "E-Stop"),
    (11.5, 13.5, [-0.6, 0.0, 0.0], "Back -0.6"),
    (13.5, 15.5, [0.0, 0.4, 0.0], "Left +0.4"),
    (15.5, 17.5, [0.0, -0.4, 0.0], "Right -0.4"),
    (17.5, 20.0, [0.0, 0.0, 1.2], "Turn +1.2"),
]


def _quat_xyzw_to_rpy(quat: np.ndarray) -> tuple[float, float, float]:
    x, y, z, w = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
    norm = math.sqrt(w * w + x * x + y * y + z * z) + 1e-12
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    sinp = max(-1.0, min(1.0, 2.0 * (w * y - x * z)))
    pitch = math.asin(sinp)
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


def _get_foot_contacts(mj_model, mj_data, left_foot_bid: int, right_foot_bid: int) -> tuple[bool, bool]:
    left_c = False
    right_c = False
    for idx in range(mj_data.ncon):
        c = mj_data.contact[idx]
        b1 = mj_model.geom_bodyid[c.geom1]
        b2 = mj_model.geom_bodyid[c.geom2]
        # Contact with world (body 0)
        if b1 == 0 or b2 == 0:
            other = b2 if b1 == 0 else b1
            if other == left_foot_bid:
                left_c = True
            elif other == right_foot_bid:
                right_c = True
    return left_c, right_c


def _cmd_from_schedule(t: float, schedule) -> list[float]:
    for t0, t1, cmd, _ in schedule:
        if t0 <= t < t1:
            return cmd
    return schedule[-1][2]


def run_episode(
    mj_model,
    robot_preset: dict,
    default_dof_pos: np.ndarray,
    dof_stiffness: np.ndarray,
    dof_damping: np.ndarray,
    policy,
    sim_helpers,
    cmd_fn,
    duration: float,
    settle: float = 2.0,
    dt: float = 0.005,
    decimation: int = 4,
    action_scale: float = 0.25,
    record_fps: int | None = None,
) -> dict:
    """Run one deterministic MuJoCo episode and compute physical & gait metrics."""
    mj_data = mujoco.MjData(mj_model)
    mujoco.mj_resetData(mj_model, mj_data)
    mj_data.qpos[:] = np.concatenate(
        [
            np.array(robot_preset["init_pos"], dtype=np.float32),
            np.array(robot_preset["init_rot"], dtype=np.float32),
            default_dof_pos,
        ]
    )
    mujoco.mj_forward(mj_model, mj_data)

    num_action = robot_preset["num_action"]
    num_obs = robot_preset["num_obs_per_step"]
    hist_len = robot_preset["actor_obs_history_length"]
    isaac_to_mj = robot_preset["isaac_to_mujoco_idx"]
    ctrl_lo = mj_model.actuator_ctrlrange[:, 0]
    ctrl_hi = mj_model.actuator_ctrlrange[:, 1]

    left_foot_bid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "left_foot_link")
    right_foot_bid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "right_foot_link")

    actions = np.zeros(num_action, dtype=np.float32)
    prev_actions = np.zeros(num_action, dtype=np.float32)
    obs_history = np.zeros(num_obs * hist_len, dtype=np.float32)

    total_steps = int(round(duration / dt))
    record_every = int(round(1.0 / (record_fps * dt))) if record_fps else None
    recorded_qpos = []

    # Steady-state accumulators (t >= settle)
    vx_err_sq, vy_err_sq, wz_err_sq = [], [], []
    vx_vals, vy_vals, wz_vals = [], [], []
    cmd_vx_vals, cmd_vy_vals, cmd_wz_vals = [], [], []
    action_diff_sq = []
    left_contacts, right_contacts = [], []
    left_foot_z, right_foot_z = [], []
    root_z_vals = []
    settle_xy = None
    settle_yaw = None
    final_xy = None
    final_yaw = None

    fell = False
    fall_time = None
    control_dt = dt * decimation

    with torch.no_grad():
        for it in range(total_steps):
            t = it * dt
            cmd = cmd_fn(t)

            dof_pos = mj_data.qpos.astype(np.float32)[7:]
            dof_vel = mj_data.qvel.astype(np.float32)[6:]
            base_quat = mj_data.sensor("orientation").data[[1, 2, 3, 0]].astype(np.float32)
            base_ang_vel = mj_data.sensor("angular-velocity").data.astype(np.float32)
            projected_gravity = sim_helpers.quat_rotate_inverse(base_quat, np.array([0.0, 0.0, -1.0], dtype=np.float32))

            if it % decimation == 0:
                obs = sim_helpers.make_actor_observation(
                    robot_preset,
                    dof_pos,
                    dof_vel,
                    default_dof_pos,
                    base_ang_vel,
                    projected_gravity,
                    cmd,
                    actions,
                )
                obs_history = np.roll(obs_history, shift=-num_obs)
                obs_history[-num_obs:] = obs
                obs_history = np.clip(obs_history, -100.0, 100.0)

                prev_actions = actions.copy()
                actions = policy(torch.tensor(obs_history, dtype=torch.float32)).detach().numpy().squeeze(0)
                actions = np.clip(actions, -100.0, 100.0)

                # Ground-truth body-frame velocity (noiseless, from qvel + true quat)
                true_quat_xyzw = mj_data.qpos[3:7][[1, 2, 3, 0]].astype(np.float64)
                body_lin_vel = sim_helpers.quat_rotate_inverse(true_quat_xyzw, mj_data.qvel[:3].astype(np.float64))
                body_ang_vel = mj_data.qvel[3:6].astype(np.float64)
                roll, pitch, yaw = _quat_xyzw_to_rpy(true_quat_xyzw)
                root_z = float(mj_data.qpos[2])

                if not np.isfinite(mj_data.qpos).all() or root_z < 0.25 or abs(roll) > 1.05 or abs(pitch) > 1.05:
                    if not fell:
                        fell = True
                        fall_time = round(t, 3)

                if t >= settle and not fell:
                    if settle_xy is None:
                        settle_xy = mj_data.qpos[:2].copy()
                        settle_yaw = float(yaw)
                    final_xy = mj_data.qpos[:2].copy()
                    final_yaw = float(yaw)

                    vx_vals.append(float(body_lin_vel[0]))
                    vy_vals.append(float(body_lin_vel[1]))
                    wz_vals.append(float(body_ang_vel[2]))
                    cmd_vx_vals.append(float(cmd[0]))
                    cmd_vy_vals.append(float(cmd[1]))
                    cmd_wz_vals.append(float(cmd[2]))
                    vx_err_sq.append((float(body_lin_vel[0]) - cmd[0]) ** 2)
                    vy_err_sq.append((float(body_lin_vel[1]) - cmd[1]) ** 2)
                    wz_err_sq.append((float(body_ang_vel[2]) - cmd[2]) ** 2)
                    action_diff_sq.append(float(np.mean((actions - prev_actions) ** 2)))
                    root_z_vals.append(root_z)

                    lc, rc = _get_foot_contacts(mj_model, mj_data, left_foot_bid, right_foot_bid)
                    left_contacts.append(lc)
                    right_contacts.append(rc)
                    left_foot_z.append(float(mj_data.xpos[left_foot_bid, 2]))
                    right_foot_z.append(float(mj_data.xpos[right_foot_bid, 2]))

            dof_targets = default_dof_pos + action_scale * actions[isaac_to_mj]
            mj_data.ctrl[:] = np.clip(dof_stiffness * (dof_targets - dof_pos) - dof_damping * dof_vel, ctrl_lo, ctrl_hi)
            mujoco.mj_step(mj_model, mj_data)

            if record_every is not None and it % record_every == 0:
                recorded_qpos.append(mj_data.qpos.copy())

            if fell and record_every is None:
                break

    # Compute summary metrics
    survived = not fell
    survival_s = duration if survived else float(fall_time)
    n_steady = len(vx_vals)
    if n_steady > 5:
        lc_arr = np.asarray(left_contacts, dtype=bool)
        rc_arr = np.asarray(right_contacts, dtype=bool)
        # Debounced touchdown counts (transition from air >= 2 steps to contact)
        left_td = int(np.sum((~lc_arr[:-1]) & lc_arr[1:]))
        right_td = int(np.sum((~rc_arr[:-1]) & rc_arr[1:]))
        steady_dur = n_steady * control_dt
        step_freq_hz = (left_td + right_td) / (2.0 * steady_dur)
        double_support = float(np.mean(lc_arr & rc_arr))
        flight_ratio = float(np.mean((~lc_arr) & (~rc_arr)))
        single_support = float(np.mean(lc_arr ^ rc_arr))

        mean_vx, mean_vy, mean_wz = float(np.mean(vx_vals)), float(np.mean(vy_vals)), float(np.mean(wz_vals))
        rmse_vx = float(np.sqrt(np.mean(vx_err_sq)))
        rmse_vy = float(np.sqrt(np.mean(vy_err_sq)))
        rmse_wz = float(np.sqrt(np.mean(wz_err_sq)))
        action_rate_rms = float(np.sqrt(np.mean(action_diff_sq)))
        xy_drift = float(np.linalg.norm(final_xy - settle_xy))
        dyaw = (final_yaw - settle_yaw + math.pi) % (2 * math.pi) - math.pi
        yaw_drift_deg = abs(math.degrees(dyaw))
        foot_lift_max = float(
            max(max(left_foot_z) - min(left_foot_z), max(right_foot_z) - min(right_foot_z))
        )
        min_root_z = float(min(root_z_vals))
    else:
        step_freq_hz = double_support = flight_ratio = single_support = 0.0
        mean_vx = mean_vy = mean_wz = rmse_vx = rmse_vy = rmse_wz = action_rate_rms = 0.0
        xy_drift = yaw_drift_deg = foot_lift_max = min_root_z = 0.0
        left_td = right_td = 0

    return {
        "survived": survived,
        "survival_s": round(survival_s, 3),
        "mean_vx": round(mean_vx, 4),
        "mean_vy": round(mean_vy, 4),
        "mean_wz": round(mean_wz, 4),
        "rmse_vx": round(rmse_vx, 4),
        "rmse_vy": round(rmse_vy, 4),
        "rmse_wz": round(rmse_wz, 4),
        "step_freq_hz": round(step_freq_hz, 3),
        "touchdowns_L_R": [left_td, right_td],
        "double_support_ratio": round(double_support, 4),
        "single_support_ratio": round(single_support, 4),
        "flight_ratio": round(flight_ratio, 4),
        "xy_drift_m": round(xy_drift, 4),
        "yaw_drift_deg": round(yaw_drift_deg, 2),
        "foot_lift_max_m": round(foot_lift_max, 4),
        "action_rate_rms": round(action_rate_rms, 4),
        "min_root_z": round(min_root_z, 4),
        "recorded_qpos": recorded_qpos,
    }


def check_point_pass(cmd: list[float], res: dict) -> bool:
    """Check whether a grid command point passes survival + steady-state velocity tracking."""
    if not res["survived"]:
        return False
    cx, cy, cz = cmd
    if abs(cx) < 1e-6 and abs(cy) < 1e-6 and abs(cz) < 1e-6:
        return abs(res["mean_vx"]) <= 0.10 and abs(res["mean_vy"]) <= 0.10 and abs(res["mean_wz"]) <= 0.15
    tol_x = max(0.15, 0.25 * abs(cx))
    tol_y = max(0.12, 0.25 * abs(cy))
    tol_z = max(0.25, 0.25 * abs(cz))
    return (
        abs(res["mean_vx"] - cx) <= tol_x
        and abs(res["mean_vy"] - cy) <= tol_y
        and abs(res["mean_wz"] - cz) <= tol_z
    )


def render_mp4(mj_model, qpos_list: list[np.ndarray], out_mp4: Path, fps: int = 25):
    """Render recorded MuJoCo qpos frames to an H.264 MP4 video offscreen."""
    import imageio_ffmpeg as codec

    mj_model.vis.global_.offwidth = 960
    mj_model.vis.global_.offheight = 544
    mj_model.vis.quality.offsamples = 2
    mj_model.vis.quality.shadowsize = 1024
    mj_model.vis.headlight.ambient[:] = [0.46, 0.46, 0.46]

    mj_data = mujoco.MjData(mj_model)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.distance = 2.15
    cam.elevation = -14.0
    cam.azimuth = 125.0

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    writer = codec.write_frames(
        str(out_mp4),
        (960, 544),
        fps=fps,
        quality=8,
        codec="libx264",
        output_params=["-movflags", "+faststart", "-threads", "2"],
    )
    writer.send(None)
    try:
        with mujoco.Renderer(mj_model, height=544, width=960) as renderer:
            for j, qpos in enumerate(qpos_list):
                mj_data.qpos[:] = qpos
                mujoco.mj_forward(mj_model, mj_data)
                cam.lookat[:] = [float(qpos[0]), float(qpos[1]), 0.52]
                cam.azimuth = 125.0 - 20.0 * (j / max(len(qpos_list), 1))
                renderer.update_scene(mj_data, camera=cam)
                rgb = renderer.render()
                writer.send(rgb.tobytes())
    finally:
        writer.close()


def main():
    parser = argparse.ArgumentParser(description="K1 MuJoCo omnidirectional evaluation & offscreen video.")
    parser.add_argument("--policy_path", type=Path, required=True, help="Exported TorchScript K1 policy (.pt).")
    parser.add_argument("--label", type=str, default="k1_policy", help="Label for output summary.")
    parser.add_argument("--out_dir", type=Path, required=True, help="Directory to save JSON report and MP4.")
    parser.add_argument("--render_video", action="store_true", help="Render 20s dynamic-switch MP4 offscreen.")
    args = parser.parse_args()

    # Auto-add workspace video-libs if available
    video_libs = Path(__file__).resolve().parents[3] / "video-libs"
    if video_libs.is_dir() and str(video_libs) not in sys.path:
        sys.path.insert(0, str(video_libs))

    sim_helpers = _load_sim2sim_module()
    robot_preset = sim_helpers.get_robot_preset("k1")
    model_path = str(Path(__file__).resolve().parents[2] / robot_preset["model_path"])

    policy = torch.jit.load(str(args.policy_path), map_location="cpu")
    policy.eval()
    test_out = policy(torch.zeros(1, 690))
    assert tuple(test_out.shape) == (1, 20), f"Unexpected policy output shape {test_out.shape}"

    mj_model = mujoco.MjModel.from_xml_path(model_path)
    mj_model.opt.timestep = 0.005
    default_dof_pos, dof_stiffness, dof_damping = sim_helpers.configure_robot(mj_model, robot_preset)

    grid = build_diagnostic_grid()
    grid_results = []
    group_stats = defaultdict(lambda: {"n": 0, "survived": 0, "passed": 0, "rmse_x": [], "rmse_y": [], "rmse_z": []})

    print(f"\n=== [{args.label}] Evaluating {len(grid)} omnidirectional points in MuJoCo ===")
    for item in grid:
        cmd = item["cmd"]
        res = run_episode(
            mj_model,
            robot_preset,
            default_dof_pos,
            dof_stiffness,
            dof_damping,
            policy,
            sim_helpers,
            cmd_fn=lambda _t, c=cmd: c,
            duration=item["duration"],
            settle=item["settle"],
        )
        res.pop("recorded_qpos", None)
        passed = check_point_pass(cmd, res)
        entry = {"group": item["group"], "cmd": cmd, "passed": passed, **res}
        grid_results.append(entry)

        gs = group_stats[item["group"]]
        gs["n"] += 1
        gs["survived"] += int(res["survived"])
        gs["passed"] += int(passed)
        if res["survived"]:
            gs["rmse_x"].append(res["rmse_vx"])
            gs["rmse_y"].append(res["rmse_vy"])
            gs["rmse_z"].append(res["rmse_wz"])

    # Run 20s dynamic command-switch stress test
    dyn = run_episode(
        mj_model,
        robot_preset,
        default_dof_pos,
        dof_stiffness,
        dof_damping,
        policy,
        sim_helpers,
        cmd_fn=lambda t: _cmd_from_schedule(t, DYNAMIC_SWITCH_SCHEDULE),
        duration=20.0,
        settle=0.5,
        record_fps=25 if args.render_video else None,
    )
    qpos_frames = dyn.pop("recorded_qpos", [])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    mp4_path = None
    if args.render_video and qpos_frames:
        mp4_path = args.out_dir / f"{args.label}_dynamic_switch.mp4"
        render_mp4(mj_model, qpos_frames, mp4_path, fps=25)
        print(f"[VIDEO] Saved {len(qpos_frames)} frames -> {mp4_path}")

    # Summarize per group
    group_summary = {}
    for g, st in group_stats.items():
        group_summary[g] = {
            "n": st["n"],
            "survived": st["survived"],
            "passed": st["passed"],
            "survival_rate": round(st["survived"] / st["n"], 4),
            "pass_rate": round(st["passed"] / st["n"], 4),
            "mean_rmse_vx": round(float(np.mean(st["rmse_x"])), 4) if st["rmse_x"] else None,
            "mean_rmse_vy": round(float(np.mean(st["rmse_y"])), 4) if st["rmse_y"] else None,
            "mean_rmse_wz": round(float(np.mean(st["rmse_z"])), 4) if st["rmse_z"] else None,
        }

    total_n = len(grid_results)
    total_surv = sum(int(r["survived"]) for r in grid_results)
    total_pass = sum(int(r["passed"]) for r in grid_results)

    report = {
        "label": args.label,
        "policy_path": str(args.policy_path),
        "overall": {
            "total_points": total_n,
            "survived": total_surv,
            "passed": total_pass,
            "survival_rate": round(total_surv / total_n, 4),
            "pass_rate": round(total_pass / total_n, 4),
        },
        "group_summary": group_summary,
        "stand_detail": grid_results[0],
        "dynamic_switch_20s": dyn,
        "video_path": str(mp4_path) if mp4_path else None,
        "grid_results": grid_results,
    }

    report_path = args.out_dir / f"{args.label}_eval.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))

    # Print clean summary table
    print(f"\n[{args.label}] Overall: survived {total_surv}/{total_n} ({total_surv/total_n*100:.1f}%), "
          f"passed {total_pass}/{total_n} ({total_pass/total_n*100:.1f}%)")
    print(f"{'Group':12s} {'Surv':>6s} {'Pass':>6s} {'RMSE_x':>8s} {'RMSE_y':>8s} {'RMSE_z':>8s}")
    for g, s in group_summary.items():
        rx = f"{s['mean_rmse_vx']:.3f}" if s["mean_rmse_vx"] is not None else "  FAIL"
        ry = f"{s['mean_rmse_vy']:.3f}" if s["mean_rmse_vy"] is not None else "  FAIL"
        rz = f"{s['mean_rmse_wz']:.3f}" if s["mean_rmse_wz"] is not None else "  FAIL"
        print(f"{g:12s} {s['survived']:2d}/{s['n']:<3d} {s['passed']:2d}/{s['n']:<3d} {rx:>8s} {ry:>8s} {rz:>8s}")

    sd = report["stand_detail"]
    print(f"\n[Zero-Speed Stand 10s] survived={sd['survived']}, step_freq={sd['step_freq_hz']} Hz "
          f"(touchdowns L/R={sd['touchdowns_L_R']}), double_support={sd['double_support_ratio']*100:.1f}%, "
          f"foot_lift_max={sd['foot_lift_max_m']*100:.1f} cm, xy_drift={sd['xy_drift_m']:.3f} m, "
          f"yaw_drift={sd['yaw_drift_deg']:.1f} deg")
    print(f"[Dynamic Switch 20s]   survived={dyn['survived']} ({dyn['survival_s']}s), "
          f"action_rate_rms={dyn['action_rate_rms']}")
    print(f"[OK] Saved report -> {report_path}")


if __name__ == "__main__":
    main()
