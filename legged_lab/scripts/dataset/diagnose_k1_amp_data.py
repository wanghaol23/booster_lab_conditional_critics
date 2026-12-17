"""Diagnose the 47 K1 AMP expert motion files and derive Exp 2 / Exp 3 configs.

Computes:
1. Per-file duration, frame count, MotionWeight, velocity stats (vx, vy, wz),
   and left-right mirror pair verification.
2. True 6-mode distribution under:
   - raw frames
   - current AMPLoader uniform file-weight sampling (MotionWeight=1.0)
   - k1_amp_cfg.py MultiUniformVelocityCommandCfg command sampling
3. Left-right symmetry analysis (+vy vs -vy, +wz vs -wz).
4. Command-space coverage / OOD gap analysis.
5. Recommended Exp 2 per-file MotionWeight table (mode-balanced, duration-aware).
6. Data-driven 6-mode soft-gating prototypes + OOD coverage confidence check.

Usage:
    /home/whl/boosterlab-sim2sim/.venv/bin/python \
        legged_lab/scripts/dataset/diagnose_k1_amp_data.py \
        --save_json docs/k1_amp_data_diagnosis.json
"""

from __future__ import annotations

import argparse
import glob
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

# K1 AMPLoader column layout (joint_size=20, target_end_size=12):
# 0:3 root_pos | 3:7 root_rot | 7:27 joint_pos | 27:39 tar_toe_pos_local
# 39:42 linear_vel_b | 42:45 angular_vel_b | 45:65 joint_vel | 65:77 tar_toe_vel_local
LIN_VEL_SLICE = slice(39, 42)
ANG_VEL_SLICE = slice(42, 45)
ROOT_POS_SLICE = slice(0, 3)

MODES = ["stand", "walk_fwd", "run_fwd", "backward", "sidestep", "turn"]
MODE_CN = {
    "stand": "站立",
    "walk_fwd": "前进慢走",
    "run_fwd": "前进跑步",
    "backward": "后退",
    "sidestep": "侧移",
    "turn": "原地转向",
}


def classify_velocity_frames(vx: np.ndarray, vy: np.ndarray, wz: np.ndarray) -> np.ndarray:
    """Classify each (vx, vy, wz) sample into one of the 6 semantic locomotion modes.

    Mode indices:
        0: stand     (|vx| < 0.10, |vy| < 0.10, |wz| < 0.20)
        1: walk_fwd  (0.10 <= vx < 1.05, forward-dominated)
        2: run_fwd   (vx >= 1.05, forward-dominated)
        3: backward  (vx <= -0.10, backward-dominated)
        4: sidestep  (|vy| >= 0.10 and |vy| >= max(|vx|, 0.25 * |wz|))
        5: turn      (|wz| >= 0.20 and not dominated by linear translation)
    """
    n = len(vx)
    labels = np.full(n, 0, dtype=np.int64)

    lin_speed = np.hypot(vx, vy)
    is_stand = (np.abs(vx) < 0.10) & (np.abs(vy) < 0.10) & (np.abs(wz) < 0.20)

    # Non-stand priority: check dominant motion direction.
    # For pure turning vs translating: turning dominates when linear speed is small (<0.25)
    # and |wz| >= 0.20, OR angular speed strongly outweighs linear translation.
    is_turn = (~is_stand) & (lin_speed < 0.22) & (np.abs(wz) >= 0.20)
    remaining = (~is_stand) & (~is_turn)

    is_sidestep = remaining & (np.abs(vy) > np.abs(vx)) & (np.abs(vy) >= 0.10)
    remaining = remaining & (~is_sidestep)

    is_backward = remaining & (vx <= -0.10)
    remaining = remaining & (~is_backward)

    is_run = remaining & (vx >= 1.05)
    is_walk = remaining & (~is_run)

    labels[is_stand] = 0
    labels[is_walk] = 1
    labels[is_run] = 2
    labels[is_backward] = 3
    labels[is_sidestep] = 4
    labels[is_turn] = 5
    return labels


def classify_file_family(filename: str) -> str:
    """Coarse semantic family inferred from filename prefix (for cross-check)."""
    if filename.startswith("Stand"):
        return "stand"
    if filename.startswith("JZB1"):
        return "sidestep"
    if filename.startswith("YDZQ"):
        return "turn"
    if filename.startswith("HT"):
        return "backward"
    if filename.startswith("PB_"):
        return "run_fwd"
    if filename.startswith("ZL_"):
        return "walk_fwd"
    return "other"


def sample_k1_commands(num_samples: int = 100000, seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample commands from k1_amp_cfg.py MultiUniformVelocityCommandCfg (5 equal cases)."""
    rng = np.random.default_rng(seed)
    cases = [
        ((0.0, 0.0), (0.0, 0.0), (0.0, 0.0)),      # Case 1: stand
        ((-1.5, 2.0), (-0.2, 0.2), (-0.5, 0.5)),    # Case 2: fwd/bwd
        ((-0.1, 0.1), (-0.6, 0.6), (-0.1, 0.1)),    # Case 3: sidestep
        ((-0.1, 0.1), (-0.1, 0.1), (-2.0, 2.0)),    # Case 4: turn
        ((-1.0, 1.0), (-0.6, 0.6), (-2.0, 2.0)),    # Case 5: omni combo
    ]
    per_case = num_samples // len(cases)
    vxs, vys, wzs = [], [], []
    for rx, ry, rz in cases:
        vxs.append(rng.uniform(rx[0], rx[1], size=per_case))
        vys.append(rng.uniform(ry[0], ry[1], size=per_case))
        wzs.append(rng.uniform(rz[0], rz[1], size=per_case))
    return np.concatenate(vxs), np.concatenate(vys), np.concatenate(wzs)


def compute_soft_gating(
    cmd: np.ndarray,
    prototypes: dict[str, dict],
    temperature: float = 1.0,
    ood_radius: float = 2.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute 6-mode soft-gating weights alpha(c) and OOD confidence gamma(c).

    Because sidestep/turn are symmetric in sign (+vy/-vy and +wz/-wz), prototypes
    operate in the 3D symmetric feature space: (vx, |vy|, |wz|).

    Args:
        cmd: Array of shape (N, 3) with columns (vx, vy, wz).
        prototypes: Dict mapping mode name -> {"center": [vx, |vy|, |wz|], "scale": [sx, sy, sz]}.
        temperature: Softmax temperature over negative squared Mahalanobis distances.
        ood_radius: Normalized distance threshold beyond which OOD confidence decays.

    Returns:
        alpha: (N, 6) soft-gating weights summing to 1.
        gamma: (N,) coverage confidence in (0, 1].
    """
    feat = np.stack([cmd[:, 0], np.abs(cmd[:, 1]), np.abs(cmd[:, 2])], axis=-1)  # (N, 3)
    d2 = np.zeros((len(cmd), len(MODES)), dtype=np.float64)
    for k, mode in enumerate(MODES):
        center = np.array(prototypes[mode]["center"], dtype=np.float64)
        scale = np.array(prototypes[mode]["scale"], dtype=np.float64)
        diff = (feat - center[None, :]) / scale[None, :]
        d2[:, k] = np.sum(diff ** 2, axis=-1)

    logits = -0.5 * d2 / max(temperature, 1e-6)
    logits -= logits.max(axis=-1, keepdims=True)
    exp_logits = np.exp(logits)
    alpha = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)

    # OOD confidence: 1.0 inside ood_radius of nearest mode, smooth Gaussian decay outside
    min_dist = np.sqrt(np.min(d2, axis=-1))
    excess = np.maximum(0.0, min_dist - ood_radius)
    gamma = np.exp(-0.5 * (excess / 1.5) ** 2)
    return alpha, gamma


def main():
    parser = argparse.ArgumentParser(description="Diagnose K1 47-file AMP motion dataset.")
    parser.add_argument(
        "--dataset_dir",
        type=Path,
        default=Path("legged_lab/envs/booster/datasets/k1_motion_amp"),
        help="Path to k1_motion_amp directory.",
    )
    parser.add_argument(
        "--save_json",
        type=Path,
        default=None,
        help="Optional path to save machine-readable diagnosis and configs.",
    )
    args = parser.parse_args()

    motion_files = sorted(glob.glob(str(args.dataset_dir / "*.txt")))
    if not motion_files:
        raise FileNotFoundError(f"No .txt files found in {args.dataset_dir}")

    records = []
    all_windows = []  # 5-frame mean (vx, vy, wz) per file
    per_file_vel = {}

    for path_str in motion_files:
        path = Path(path_str)
        data = json.load(open(path, "r"))
        frames = np.asarray(data["Frames"], dtype=np.float64)
        dt = float(data["FrameDuration"])
        weight = float(data["MotionWeight"])
        n_frames = len(frames)
        duration = (n_frames - 1) * dt

        v = frames[:, LIN_VEL_SLICE]
        w = frames[:, ANG_VEL_SLICE]
        vx, vy, wz = v[:, 0], v[:, 1], w[:, 2]
        z_height = frames[:, ROOT_POS_SLICE][:, 2]

        # 5-frame sliding windows matching amp_transition_steps=5
        if n_frames >= 5:
            win_vx = np.convolve(vx, np.ones(5) / 5.0, mode="valid")
            win_vy = np.convolve(vy, np.ones(5) / 5.0, mode="valid")
            win_wz = np.convolve(wz, np.ones(5) / 5.0, mode="valid")
        else:
            win_vx, win_vy, win_wz = vx, vy, wz

        win_labels = classify_velocity_frames(win_vx, win_vy, win_wz)
        mode_counts = np.bincount(win_labels, minlength=len(MODES))
        mode_fracs = mode_counts / max(len(win_labels), 1)
        dominant_mode = MODES[int(np.argmax(mode_counts))]

        rec = {
            "file": path.name,
            "family": classify_file_family(path.name),
            "dominant_mode": dominant_mode,
            "n_frames": n_frames,
            "dt": dt,
            "duration_s": round(duration, 3),
            "motion_weight": weight,
            "z_min": round(float(z_height.min()), 3),
            "z_mean": round(float(z_height.mean()), 3),
            "vx_stats": [round(float(vx.min()), 3), round(float(vx.mean()), 3), round(float(vx.max()), 3)],
            "vy_stats": [round(float(vy.min()), 3), round(float(vy.mean()), 3), round(float(vy.max()), 3)],
            "wz_stats": [round(float(wz.min()), 3), round(float(wz.mean()), 3), round(float(wz.max()), 3)],
            "mode_fracs": {MODES[i]: round(float(mode_fracs[i]), 4) for i in range(len(MODES))},
        }
        records.append(rec)
        all_windows.append((path.name, win_vx, win_vy, win_wz, win_labels))
        per_file_vel[path.name] = (vx, vy, wz)

    # 1. Exact mirror pair detection
    unpaired = []
    mirror_pairs = []
    matched = set()
    names = [r["file"] for r in records]
    for i, n1 in enumerate(names):
        if n1 in matched:
            continue
        vx1, vy1, wz1 = per_file_vel[n1]
        found_pair = None
        for j in range(i + 1, len(names)):
            n2 = names[j]
            if n2 in matched:
                continue
            vx2, vy2, wz2 = per_file_vel[n2]
            if len(vx1) == len(vx2):
                err_vx = np.max(np.abs(vx1 - vx2))
                err_vy = np.max(np.abs(vy1 + vy2))
                err_wz = np.max(np.abs(wz1 + wz2))
                if err_vx < 1e-3 and err_vy < 1e-3 and err_wz < 1e-3:
                    found_pair = n2
                    break
        if found_pair is not None:
            matched.add(n1)
            matched.add(found_pair)
            mirror_pairs.append((n1, found_pair))
        else:
            unpaired.append(n1)

    # 2. Aggregate mode distributions: raw frames vs AMPLoader file-weighted vs Command distribution
    total_windows = sum(len(x[4]) for x in all_windows)
    raw_mode_counts = np.zeros(len(MODES), dtype=np.float64)
    file_weighted_mode_probs = np.zeros(len(MODES), dtype=np.float64)
    family_file_counts = defaultdict(int)
    family_durations = defaultdict(float)

    weight_sum = sum(r["motion_weight"] for r in records)
    for rec, (_, wvx, wvy, wwz, wlab) in zip(records, all_windows):
        counts = np.bincount(wlab, minlength=len(MODES))
        raw_mode_counts += counts
        p_file = rec["motion_weight"] / weight_sum
        file_weighted_mode_probs += p_file * (counts / len(wlab))
        family_file_counts[rec["family"]] += 1
        family_durations[rec["family"]] += rec["duration_s"]

    raw_mode_probs = raw_mode_counts / total_windows

    cmd_vx, cmd_vy, cmd_wz = sample_k1_commands(100000)
    cmd_labels = classify_velocity_frames(cmd_vx, cmd_vy, cmd_wz)
    cmd_mode_probs = np.bincount(cmd_labels, minlength=len(MODES)) / len(cmd_labels)

    # 3. Left-right symmetry check (raw and file-weighted)
    sym_stats = {"vy_pos_raw": 0, "vy_neg_raw": 0, "wz_pos_raw": 0, "wz_neg_raw": 0,
                 "vy_pos_fw": 0.0, "vy_neg_fw": 0.0, "wz_pos_fw": 0.0, "wz_neg_fw": 0.0}
    for rec, (_, wvx, wvy, wwz, _) in zip(records, all_windows):
        p_file = rec["motion_weight"] / weight_sum
        sym_stats["vy_pos_raw"] += int(np.sum(wvy > 0.15))
        sym_stats["vy_neg_raw"] += int(np.sum(wvy < -0.15))
        sym_stats["wz_pos_raw"] += int(np.sum(wwz > 0.30))
        sym_stats["wz_neg_raw"] += int(np.sum(wwz < -0.30))
        sym_stats["vy_pos_fw"] += p_file * float(np.mean(wvy > 0.15))
        sym_stats["vy_neg_fw"] += p_file * float(np.mean(wvy < -0.15))
        sym_stats["wz_pos_fw"] += p_file * float(np.mean(wwz > 0.30))
        sym_stats["wz_neg_fw"] += p_file * float(np.mean(wwz < -0.30))

    # 4. Empirical 6-mode velocity prototypes from expert data (in symmetric space: vx, |vy|, |wz|)
    all_wvx = np.concatenate([x[1] for x in all_windows])
    all_wvy = np.concatenate([x[2] for x in all_windows])
    all_wwz = np.concatenate([x[3] for x in all_windows])
    all_wlab = np.concatenate([x[4] for x in all_windows])

    prototypes = {}
    for k, mode in enumerate(MODES):
        mask = all_wlab == k
        fx = all_wvx[mask]
        fy = np.abs(all_wvy[mask])
        fz = np.abs(all_wwz[mask])
        # Use median + robust IQR/std with sensible physical floors so soft gating stays smooth
        center = [round(float(np.median(fx)), 3), round(float(np.median(fy)), 3), round(float(np.median(fz)), 3)]
        std_raw = [float(np.std(fx)), float(np.std(fy)), float(np.std(fz))]
        # Floor scales to prevent singular Gaussians while keeping pure modes crisp
        if mode == "stand":
            floors = [0.15, 0.10, 0.22]
        elif mode == "sidestep":
            floors = [0.28, 0.16, 0.40]
        elif mode == "turn":
            floors = [0.28, 0.18, 0.45]
        else:
            floors = [0.35, 0.22, 0.50]
        scale = [round(max(s, fl), 3) for s, fl in zip(std_raw, floors)]
        prototypes[mode] = {
            "n_windows": int(mask.sum()),
            "center": center,
            "empirical_mean": [round(float(fx.mean()), 3), round(float(fy.mean()), 3), round(float(fz.mean()), 3)],
            "empirical_std": [round(s, 3) for s in std_raw],
            "p10_p90_vx": [round(float(np.percentile(fx, 10)), 3), round(float(np.percentile(fx, 90)), 3)],
            "p10_p90_abs_vy": [round(float(np.percentile(fy, 10)), 3), round(float(np.percentile(fy, 90)), 3)],
            "p10_p90_abs_wz": [round(float(np.percentile(fz, 10)), 3), round(float(np.percentile(fz, 90)), 3)],
            "scale": scale,
        }

    # 5. Command-space coverage / OOD analysis against expert frames (nearest normalized distance)
    # Build subsample of expert (vx, vy, wz) for fast nearest-neighbor distance check
    exp_pts = np.stack([all_wvx, all_wvy, all_wwz], axis=-1)
    # Normalize axes by typical command scales: vx=0.5, vy=0.25, wz=0.6
    norm_scale = np.array([0.5, 0.25, 0.6])
    exp_norm = exp_pts / norm_scale[None, :]
    # Deduplicate on a 0.05 grid for fast exact NN lookup
    exp_grid = np.unique(np.round(exp_norm * 10.0) / 10.0, axis=0)

    cmd_pts = np.stack([cmd_vx, cmd_vy, cmd_wz], axis=-1)
    # Evaluate on 2000 random samples per command case (10,000 total)
    rng = np.random.default_rng(123)
    case_names = ["Case1: Stand", "Case2: Fwd/Bwd", "Case3: Sidestep", "Case4: Turn", "Case5: Omni Combo"]
    per_case = len(cmd_vx) // 5
    ood_report = {}
    for ci, cname in enumerate(case_names):
        sub = cmd_pts[ci * per_case : (ci + 1) * per_case]
        idx = rng.choice(len(sub), size=2000, replace=False)
        q = sub[idx] / norm_scale[None, :]
        # Chunked pairwise distance
        min_d = np.empty(len(q))
        for start in range(0, len(q), 200):
            diff = q[start : start + 200, None, :] - exp_grid[None, :, :]
            min_d[start : start + 200] = np.sqrt(np.min(np.sum(diff ** 2, axis=-1), axis=-1))
        ood_report[cname] = {
            "median_norm_dist": round(float(np.median(min_d)), 3),
            "frac_well_covered_d_lt_0.5": round(float(np.mean(min_d < 0.5)), 4),
            "frac_ood_d_gt_1.0": round(float(np.mean(min_d > 1.0)), 4),
        }

    # 6. Derive Exp 2 balanced MotionWeight scheme (accounting for intra-file stand/transition frames)
    # Note: JZB1_002 (sidestep) contains ~28% pause/reversal frames; Stand-* already gets extra
    # stand windows from clip start/end transitions in other families.
    target_family_probs = {
        "stand": 0.11,
        "walk_fwd": 0.17,
        "run_fwd": 0.12,
        "backward": 0.16,
        "sidestep": 0.26,
        "turn": 0.18,
    }
    # Inside each family, weight each file proportional to sqrt(duration) so longer clips
    # (more diverse frames) get higher share without letting one 51s clip starve shorter clips.
    family_sqrt_dur_sum = defaultdict(float)
    for rec in records:
        family_sqrt_dur_sum[rec["family"]] += math.sqrt(rec["duration_s"])

    exp2_weights = {}
    # Scale so mean weight across all 47 files == 1.0 (clean readable numbers)
    for rec in records:
        fam = rec["family"]
        p_target = target_family_probs[fam] * (math.sqrt(rec["duration_s"]) / family_sqrt_dur_sum[fam])
        exp2_weights[rec["file"]] = round(p_target * len(records), 4)

    # Verify resulting 6-mode window distribution under Exp 2 weights
    exp2_wsum = sum(exp2_weights.values())
    exp2_mode_probs = np.zeros(len(MODES), dtype=np.float64)
    for rec, (_, wvx, wvy, wwz, wlab) in zip(records, all_windows):
        counts = np.bincount(wlab, minlength=len(MODES))
        exp2_mode_probs += (exp2_weights[rec["file"]] / exp2_wsum) * (counts / len(wlab))

    # 7. Test soft-gating + OOD confidence on canonical & composite commands
    probe_cmds = [
        ("纯站立", [0.0, 0.0, 0.0]),
        ("前向慢走", [0.6, 0.0, 0.0]),
        ("走跑过渡", [1.05, 0.0, 0.0]),
        ("前向快跑", [1.7, 0.0, 0.0]),
        ("后退走", [-0.6, 0.0, 0.0]),
        ("左侧移", [0.0, 0.4, 0.0]),
        ("右侧移", [0.0, -0.4, 0.0]),
        ("原地左转", [0.0, 0.0, 1.2]),
        ("斜走+转弯(常见)", [0.6, 0.25, 0.8]),
        ("极端OOD组合(退+侧+急转)", [-1.0, 0.6, 2.0]),
    ]
    probe_arr = np.array([x[1] for x in probe_cmds], dtype=np.float64)
    gating_temperature = 0.60
    gating_ood_radius = 2.8
    probe_alpha, probe_gamma = compute_soft_gating(
        probe_arr, prototypes, temperature=gating_temperature, ood_radius=gating_ood_radius
    )

    # Print formatted diagnostic report
    print("=" * 88)
    print(f"K1 AMP 专家数据集诊断报告  ({len(records)} 个文件, 总时长 {sum(r['duration_s'] for r in records):.2f} s, 总 5 帧窗口 {total_windows})")
    print("=" * 88)

    print("\n[1] 文件族统计与现有 AMPLoader 采样占比 (所有文件 MotionWeight=1.0)")
    print(f"{'文件族':10s} {'中文':8s} {'文件数':>6s} {'文件占比':>9s} {'总时长(s)':>10s} {'时长占比':>9s}")
    tot_dur = sum(r["duration_s"] for r in records)
    for fam in MODES:
        cnt = family_file_counts[fam]
        dur = family_durations[fam]
        print(f"{fam:10s} {MODE_CN[fam]:8s} {cnt:6d} {cnt/len(records)*100:8.2f}% {dur:10.2f} {dur/tot_dur*100:8.2f}%")

    print("\n[2] 精确左右镜像对检测 & 速度左右对称性")
    print(f"  - 检测到精确镜像对: {len(mirror_pairs)} 对 ({len(mirror_pairs)*2} 个文件)")
    print(f"  - 未配对文件 ({len(unpaired)} 个): {unpaired}")
    print(f"  - 原始帧 >0.15 m/s 侧移: +vy(左移)={sym_stats['vy_pos_raw']}, -vy(右移)={sym_stats['vy_neg_raw']} "
          f"(比值 {sym_stats['vy_pos_raw']/max(sym_stats['vy_neg_raw'],1):.3f})")
    print(f"  - 按文件等权采样侧移占比: +vy(左移)={sym_stats['vy_pos_fw']*100:.2f}%, -vy(右移)={sym_stats['vy_neg_fw']*100:.2f}%")
    print(f"  - 原始帧 >0.30 rad/s 转向: +wz(左转)={sym_stats['wz_pos_raw']}, -wz(右转)={sym_stats['wz_neg_raw']} "
          f"(比值 {sym_stats['wz_pos_raw']/max(sym_stats['wz_neg_raw'],1):.3f})")

    print("\n[3] 6 类模态真实占比对比：训练指令 vs 当前基线 AMP 采样 vs Exp 2 均衡采样")
    print(f"{'模态':10s} {'中文':8s} {'训练指令占比':>12s} {'原数据帧占比':>12s} {'基线AMP采样':>12s} {'Exp2均衡采样':>12s}")
    for k, mode in enumerate(MODES):
        print(
            f"{mode:10s} {MODE_CN[mode]:8s} "
            f"{cmd_mode_probs[k]*100:11.2f}% "
            f"{raw_mode_probs[k]*100:11.2f}% "
            f"{file_weighted_mode_probs[k]*100:11.2f}% "
            f"{exp2_mode_probs[k]*100:11.2f}%"
        )

    print("\n[4] 5 类训练指令的专家数据覆盖率 / OOD 空白区诊断 (归一化距离阈值 d<0.5 良好覆盖, d>1.0 为 OOD)")
    for cname, stats in ood_report.items():
        print(
            f"  - {cname:18s}: 中位距离={stats['median_norm_dist']:.2f}, "
            f"良好覆盖={stats['frac_well_covered_d_lt_0.5']*100:5.1f}%, "
            f"OOD空白区={stats['frac_ood_d_gt_1.0']*100:5.1f}%"
        )

    print("\n[5] 数据驱动的 6 模态软门控原型参数 (特征空间: [vx, |vy|, |wz|])")
    print(f"{'模态':10s} {'样本窗数':>8s} {'中心 [vx,|vy|,|wz|]':>24s} {'尺度 [sx,sy,sz]':>22s} {'vx P10~P90':>16s}")
    for mode in MODES:
        p = prototypes[mode]
        print(
            f"{mode:10s} {p['n_windows']:8d} "
            f"{str(p['center']):>24s} {str(p['scale']):>22s} "
            f"[{p['p10_p90_vx'][0]:+.2f}, {p['p10_p90_vx'][1]:+.2f}]"
        )

    print("\n[6] 软门控权重 alpha(c) 与 OOD 置信度 gamma(c) 抽样验证")
    hdr = "  " + f"{'测试指令':20s} {'(vx, vy, wz)':>18s} | " + " ".join(f"{m[:5]:>5s}" for m in MODES) + " | gamma"
    print(hdr)
    for i, (label, c) in enumerate(probe_cmds):
        a_str = " ".join(f"{v:5.2f}" for v in probe_alpha[i])
        print(f"  {label:20s} {str(tuple(c)):>18s} | {a_str} | {probe_gamma[i]:.2f}")

    print("\n[7] Exp 2 推荐分文件权重摘要 (按文件族展示最小~最大权重, 全体均值=1.0)")
    for fam in MODES:
        ws = [exp2_weights[r["file"]] for r in records if r["family"] == fam]
        print(f"  - {fam:10s} ({len(ws):2d} 文件): 单个文件权重 {min(ws):.3f} ~ {max(ws):.3f}  (该族总权重占比 {sum(ws)/exp2_wsum*100:.1f}%)")

    if args.save_json is not None:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        out = {
            "summary": {
                "num_files": len(records),
                "total_duration_s": round(tot_dur, 3),
                "total_5frame_windows": int(total_windows),
                "num_mirror_pairs": len(mirror_pairs),
                "unpaired_files": unpaired,
            },
            "symmetry": sym_stats,
            "mode_distributions": {
                "modes": MODES,
                "command_sampling": [round(float(x), 4) for x in cmd_mode_probs],
                "raw_windows": [round(float(x), 4) for x in raw_mode_probs],
                "baseline_file_weighted": [round(float(x), 4) for x in file_weighted_mode_probs],
                "exp2_balanced": [round(float(x), 4) for x in exp2_mode_probs],
            },
            "ood_coverage_by_command_case": ood_report,
            "soft_gating_config": {
                "temperature": gating_temperature,
                "ood_radius": gating_ood_radius,
                "feature_space": ["vx", "abs(vy)", "abs(wz)"],
                "prototypes": prototypes,
            },
            "exp2_motion_weights": exp2_weights,
            "files": records,
        }
        args.save_json.write_text(json.dumps(out, indent=2, ensure_ascii=False))
        print(f"\n[OK] 完整诊断结果与权重/原型配置已保存至: {args.save_json}")


if __name__ == "__main__":
    main()
