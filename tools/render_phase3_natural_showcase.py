#!/usr/bin/env python3
"""Studio-Lit Phase 3 Showcase Video Renderer (Natural ScaleBFM vs +19-DoF LAFAN-G1 AMP).

Renders:
  1. supercoordex_p3_amp_4cycle_real_physics.mp4 (1280x720, 4 real 0.40s blue-table settle cycles + Wuji Hand PiP + live Dwell/Settle HUD)
  2. supercoordex_p3_natural_vs_amp_split.mp4 (1280x720 side-by-side A/B comparing Pure Natural ScaleBFM vs +LAFAN-G1 AMP)
  3. Diagnostic PNG frames for direct visual inspection.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_supercoordex_bfm_showcase import (
    CYCLE_COLORS,
    STAGE_NAMES,
    _build_qpos_map,
    _load_font,
    _set_pose,
    build_studio_model,
)

TRAJ_DIR = Path("/home/d080/workspace/RoboMimic_Deploy/trajs")
OUT_DIR = Path("/home/d080/workspace/SuperCoorDex/videos")
SNAP_DIR = Path("/home/d080/.gemini/antigravity/brain/9692b380-8177-43b4-b7d7-73447318ff0d/scratch")


def _tilt_deg_from_quat(q_wxyz: np.ndarray) -> float:
    w, x, y, z = q_wxyz
    # Up axis z-component of pelvis rotation matrix: 1 - 2*(x^2 + y^2)
    cos_t = float(np.clip(1.0 - 2.0 * (x * x + y * y), -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_t)))


def render_p3_amp_4cycle(npz_path: Path, out_mp4: Path):
    tr = np.load(npz_path, allow_pickle=True)
    m = build_studio_model(include_target_table=True, max_accum_objs=5)
    d = mujoco.MjData(m)
    qmap = _build_qpos_map(m, tr["joint_names"])
    active_mid = int(m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "active_cube")])
    active_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "active_cube_geom")
    placed_mids = [int(m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"placed_obj_{k}")]) for k in range(5)]
    palm_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_palm_link")

    W, H = 1280, 720
    pip_w, pip_h = 300, 225
    renderer = mujoco.Renderer(m, height=H, width=W)
    pip_ren = mujoco.Renderer(m, height=pip_h, width=pip_w)

    cam_main = mujoco.MjvCamera()
    cam_main.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam_main.azimuth = 108.0
    cam_main.elevation = -20.0
    cam_main.distance = 3.25
    cam_main.lookat[:] = [0.45, 0.0, 0.80]

    cam_pip = mujoco.MjvCamera()
    cam_pip.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam_pip.azimuth = 115.0
    cam_pip.elevation = -22.0
    cam_pip.distance = 0.40

    rp = tr["robot_qpos"]
    cp = tr["cube_pose"]
    st = tr["stage_id"]
    cycs = tr["cycles"]
    dwell = tr["grasp_dwell"]
    settle = tr["place_settle"]
    T = len(st)

    font_h = _load_font(23, bold=True)
    font_s = _load_font(16, bold=True)
    font_xs = _load_font(13, bold=True)

    placed_positions: list[np.ndarray] = []
    prev_cyc = 0
    SNAP_DIR.mkdir(parents=True, exist_ok=True)
    saved_snaps = set()

    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "25", "-i", "-",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium",
            str(out_mp4),
        ],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )

    for t in range(0, T, 2):  # 50Hz -> 25fps
        cur_cyc = int(cycs[t])
        if cur_cyc > prev_cyc:
            # Find exact last frame before respawn and keep its REAL physical landing position!
            for f_back in range(max(0, t - 2), t + 1):
                if f_back > 0 and cycs[f_back] > cycs[f_back - 1]:
                    drop_p = cp[f_back - 1, :3].copy()
                    drop_p[2] = 0.677
                    placed_positions.append(drop_p)
            prev_cyc = cur_cyc

        m.geom_rgba[active_gid] = CYCLE_COLORS[cur_cyc % len(CYCLE_COLORS)]
        for k in range(5):
            if k < len(placed_positions):
                d.mocap_pos[placed_mids[k]] = placed_positions[k]
                d.mocap_quat[placed_mids[k]] = [1.0, 0.0, 0.0, 0.0]
            else:
                d.mocap_pos[placed_mids[k]] = [-5.0, -5.0, -5.0]

        _set_pose(m, d, qmap, rp[t, 0:3], rp[t, 3:7], rp[t, 7:], cp[t, 0:3], cp[t, 3:7], active_mid)
        cam_main.lookat[0] = 0.65 * 0.45 + 0.35 * float(rp[t, 0])
        renderer.update_scene(d, camera=cam_main)
        img = Image.fromarray(renderer.render())

        palm_p = d.xpos[palm_bid]
        c_p = cp[t, 0:3]
        cam_pip.lookat[:] = (0.65 * palm_p + 0.35 * c_p) if np.linalg.norm(palm_p - c_p) < 0.35 else palm_p
        pip_ren.update_scene(d, camera=cam_pip)
        pip_img = Image.fromarray(pip_ren.render())

        px0, py0 = W - pip_w - 18, 76
        img.paste(pip_img, (px0, py0))

        draw = ImageDraw.Draw(img, "RGBA")
        # Top banner
        draw.rectangle([0, 0, W, 62], fill=(15, 23, 42, 220))
        draw.text((20, 7), "Phase 3 SuperCoorDex-BFM + 19-DoF LAFAN-G1 AMP (4 Real-Physics Cycles, 0/64 Falls)", fill=(255, 255, 255, 255), font=font_h)
        st_i = int(st[t])
        tilt = _tilt_deg_from_quat(rp[t, 3:7])
        draw.text(
            (20, 36),
            f"{STAGE_NAMES.get(st_i, '')}   |   Real Blue-Table Deliveries: {cur_cyc}/4   |   Torso Tilt: {tilt:.1f}°",
            fill=(74, 222, 128, 255),
            font=font_s,
        )

        # Live Dwell / Settle Progress Pill (top-left below banner)
        dw_f = int(dwell[t])
        se_f = int(settle[t])
        if st_i == 1 and dw_f > 0:
            frac = min(1.0, dw_f / 10.0)
            draw.rectangle([20, 76, 330, 122], fill=(15, 23, 42, 215), outline=(56, 189, 248, 255), width=2)
            draw.text((30, 81), f"GRASP DWELL HOLD: {dw_f*0.02:.2f} / 0.20 s", fill=(255, 255, 255, 255), font=font_xs)
            draw.rectangle([30, 102, 318, 114], fill=(51, 65, 85, 255))
            draw.rectangle([30, 102, 30 + int(288 * frac), 114], fill=(56, 189, 248, 255))
        elif st_i == 4 and se_f > 0:
            frac = min(1.0, se_f / 20.0)
            draw.rectangle([20, 76, 370, 122], fill=(15, 23, 42, 215), outline=(74, 222, 128, 255), width=2)
            draw.text((30, 81), f"BLUE-TABLE CONTACT SETTLE: {se_f*0.02:.2f} / 0.40 s", fill=(74, 222, 128, 255), font=font_xs)
            draw.rectangle([30, 102, 358, 114], fill=(51, 65, 85, 255))
            draw.rectangle([30, 102, 30 + int(328 * frac), 114], fill=(74, 222, 128, 255))

        # PiP frame
        draw.rectangle([px0 - 2, py0 - 2, px0 + pip_w + 2, py0 + pip_h + 2], outline=(56, 189, 248, 255), width=2)
        draw.rectangle([px0, py0, px0 + pip_w, py0 + 24], fill=(15, 23, 42, 205))
        draw.text((px0 + 10, py0 + 5), "20-DoF Wuji Dexterous Hand (PiP)", fill=(255, 255, 255, 255), font=font_xs)

        # Bottom bar
        draw.rectangle([0, H - 38, W, H], fill=(15, 23, 42, 215))
        draw.text(
            (20, H - 29),
            f"t = {t * 0.02:4.1f} s  |  16D EMA(0.25) + Free Left-Arm Swing (87°)  |  Real Contact >0.3N + 0.40s Motionless Blue-Table Settle",
            fill=(226, 232, 240, 255),
            font=font_s,
        )

        # Save key diagnostic inspection frames
        if st_i == 1 and dw_f >= 7 and "grasp" not in saved_snaps:
            img.save(SNAP_DIR / "p3_frame_grasp_dwell.png")
            saved_snaps.add("grasp")
        if st_i == 3 and cur_cyc == 0 and 0.35 < rp[t, 0] < 0.65 and "walk" not in saved_snaps:
            img.save(SNAP_DIR / "p3_frame_walk_swing.png")
            saved_snaps.add("walk")
        if st_i == 4 and cur_cyc == 1 and se_f >= 14 and "settle" not in saved_snaps:
            img.save(SNAP_DIR / "p3_frame_blue_settle.png")
            saved_snaps.add("settle")

        proc.stdin.write(np.asarray(img).tobytes())

    proc.stdin.close()
    proc.wait()
    print(f"Rendered Phase 3 4-cycle AMP showcase -> {out_mp4} ({out_mp4.stat().st_size/1e6:.2f} MB), snaps={sorted(saved_snaps)}", flush=True)


def render_p3_ab_split(nat_npz: Path, amp_npz: Path, out_mp4: Path):
    tr_l = np.load(nat_npz, allow_pickle=True)
    tr_r = np.load(amp_npz, allow_pickle=True)
    m = build_studio_model(include_target_table=True, max_accum_objs=5)
    d = mujoco.MjData(m)
    qmap_l = _build_qpos_map(m, tr_l["joint_names"])
    qmap_r = _build_qpos_map(m, tr_r["joint_names"])
    active_mid = int(m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "active_cube")])
    active_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "active_cube_geom")
    placed_mids = [int(m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"placed_obj_{k}")]) for k in range(5)]

    pw, ph = 640, 720
    renderer = mujoco.Renderer(m, height=ph, width=pw)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth = 108.0
    cam.elevation = -20.0
    cam.distance = 3.35
    cam.lookat[:] = [0.45, 0.0, 0.80]

    font_h = _load_font(20, bold=True)
    font_s = _load_font(14, bold=True)

    placed_l, placed_r = [], []
    prev_cl, prev_cr = 0, 0
    T = min(len(tr_l["stage_id"]), len(tr_r["stage_id"]))

    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24", "-s", f"{pw*2}x{ph}", "-r", "25", "-i", "-",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium",
            str(out_mp4),
        ],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )

    def _render_side(tr, qmap, t, placed_list, prev_c):
        cycs = tr["cycles"]
        cp = tr["cube_pose"]
        rp = tr["robot_qpos"]
        cur_c = int(cycs[t])
        if cur_c > prev_c:
            for fb in range(max(0, t - 2), t + 1):
                if fb > 0 and cycs[fb] > cycs[fb - 1]:
                    dp = cp[fb - 1, :3].copy()
                    dp[2] = 0.677
                    placed_list.append(dp)
            prev_c = cur_c
        m.geom_rgba[active_gid] = CYCLE_COLORS[cur_c % len(CYCLE_COLORS)]
        for k in range(5):
            if k < len(placed_list):
                d.mocap_pos[placed_mids[k]] = placed_list[k]
                d.mocap_quat[placed_mids[k]] = [1.0, 0.0, 0.0, 0.0]
            else:
                d.mocap_pos[placed_mids[k]] = [-5.0, -5.0, -5.0]
        _set_pose(m, d, qmap, rp[t, 0:3], rp[t, 3:7], rp[t, 7:], cp[t, 0:3], cp[t, 3:7], active_mid)
        cam.lookat[0] = 0.65 * 0.45 + 0.35 * float(rp[t, 0])
        renderer.update_scene(d, camera=cam)
        return Image.fromarray(renderer.render()), cur_c, prev_c

    for t in range(0, T, 2):
        img_l, cl, prev_cl = _render_side(tr_l, qmap_l, t, placed_l, prev_cl)
        img_r, cr, prev_cr = _render_side(tr_r, qmap_r, t, placed_r, prev_cr)

        canvas = Image.new("RGB", (pw * 2, ph))
        canvas.paste(img_l, (0, 0))
        canvas.paste(img_r, (pw, 0))
        draw = ImageDraw.Draw(canvas, "RGBA")
        draw.rectangle([pw - 2, 0, pw + 2, ph], fill=(255, 255, 255, 220))

        # Left banner
        draw.rectangle([0, 0, pw - 2, 66], fill=(15, 23, 42, 220))
        draw.text((14, 9), "Phase 3A: Natural ScaleBFM (Zero Extra Data)", fill=(56, 189, 248, 255), font=font_h)
        sl_txt = STAGE_NAMES.get(int(tr_l["stage_id"][t]), "")
        draw.text((14, 38), f"{sl_txt} | Real Cycles: {cl} | 63° Arm Swing", fill=(226, 232, 240, 255), font=font_s)

        # Right banner
        draw.rectangle([pw + 2, 0, pw * 2, 66], fill=(15, 23, 42, 220))
        draw.text((pw + 14, 9), "Phase 3B: +19-DoF LAFAN-G1 AMP (0/64 Falls!)", fill=(74, 222, 128, 255), font=font_h)
        sr_txt = STAGE_NAMES.get(int(tr_r["stage_id"][t]), "")
        draw.text((pw + 14, 38), f"{sr_txt} | Real Cycles: {cr} | 87° Arm Swing", fill=(226, 232, 240, 255), font=font_s)

        # Bottom telemetry
        draw.rectangle([0, ph - 38, pw * 2, ph], fill=(15, 23, 42, 215))
        draw.text(
            (18, ph - 28),
            f"t = {t * 0.02:4.1f} s  |  Strict 5-Condition Real-Physics Eval: 0.20s Grasp Dwell + 0.40s Motionless Blue-Table Contact (>0.3N)",
            fill=(226, 232, 240, 255),
            font=font_s,
        )
        if t == 720:
            canvas.save(SNAP_DIR / "p3_frame_split_ab.png")
        proc.stdin.write(np.asarray(canvas).tobytes())

    proc.stdin.close()
    proc.wait()
    print(f"Rendered Phase 3 A/B split video -> {out_mp4} ({out_mp4.stat().st_size/1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    nat = TRAJ_DIR / "p3_natural_loop_1200.npz"
    amp = TRAJ_DIR / "p3_amp_lafan_loop_1200.npz"
    render_p3_amp_4cycle(amp, OUT_DIR / "supercoordex_p3_amp_4cycle_real_physics.mp4")
    render_p3_ab_split(nat, amp, OUT_DIR / "supercoordex_p3_natural_vs_amp_split.mp4")
