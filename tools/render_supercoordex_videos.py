#!/usr/bin/env python3
"""Render high-resolution studio-lit CPU MuJoCo MP4 videos and tight-cropped Fig. 1 keyframes for SuperCoorDex."""
from __future__ import annotations

import os
import subprocess
import sys
from collections import deque
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.validate_supercoordex_sim2sim import build_walkpickturn_cpu_model as _build_sim2sim_model
from common.ctrlcomp import PolicyOutput, StateAndCmd
from policy.supercoordex.SuperCoorDex import SuperCoorDex


def _apply_studio_sky(rgb: np.ndarray) -> np.ndarray:
    """Replace empty pure-black MuJoCo void pixels with a soft light studio sky gradient."""
    out = rgb.copy()
    h, w, _ = out.shape
    is_void = (out[:, :, 0] < 4) & (out[:, :, 1] < 4) & (out[:, :, 2] < 4)
    if np.any(is_void):
        grad_y = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        sky_r = (232.0 + 14.0 * grad_y).astype(np.uint8)
        sky_g = (238.0 + 10.0 * grad_y).astype(np.uint8)
        sky_b = (246.0 + 6.0 * grad_y).astype(np.uint8)
        sky = np.stack([np.broadcast_to(sky_r, (h, w)), np.broadcast_to(sky_g, (h, w)), np.broadcast_to(sky_b, (h, w))], axis=-1)
        out[is_void] = sky[is_void]
    return out


def _add_clean_badge(img: Image.Image, text: str, subtext: str = "", accent=(16, 128, 92)) -> Image.Image:
    out = img.copy().convert("RGBA")
    draw = ImageDraw.Draw(out)
    try:
        f_main = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
        f_sub = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
    except Exception:
        f_main = ImageFont.load_default()
        f_sub = f_main
    pad_x, pad_y = 14, 8
    bbox1 = draw.textbbox((0, 0), text, font=f_main)
    w1, h1 = bbox1[2] - bbox1[0], bbox1[3] - bbox1[1]
    if subtext:
        bbox2 = draw.textbbox((0, 0), subtext, font=f_sub)
        w2, h2 = bbox2[2] - bbox2[0], bbox2[3] - bbox2[1]
        box_w = max(w1, w2) + pad_x * 2 + 10
        box_h = h1 + h2 + pad_y * 2 + 6
    else:
        box_w = w1 + pad_x * 2 + 10
        box_h = h1 + pad_y * 2
    x0, y0 = 16, 16
    draw.rounded_rectangle([x0, y0, x0 + box_w, y0 + box_h], radius=10, fill=(18, 24, 34, 205))
    draw.rounded_rectangle([x0, y0, x0 + 6, y0 + box_h], radius=3, fill=(*accent, 255))
    draw.text((x0 + pad_x + 4, y0 + pad_y - 2), text, fill=(255, 255, 255, 255), font=f_main)
    if subtext:
        draw.text((x0 + pad_x + 4, y0 + pad_y + h1 + 4), subtext, fill=(208, 224, 240, 255), font=f_sub)
    return out.convert("RGB")


def render_regime(
    mjcf_path: str,
    onnx_path: str,
    out_mp4: Path,
    keyframe_dir: Path,
    tag: str,
    title: str,
    mass_scale: float = 1.0,
    friction_scale: float = 1.0,
    table_dz: float = 0.0,
    delay_steps: int = 0,
    steps: int = 360,
    fps: int = 30,
    width: int = 720,
    height: int = 540,
    accent=(16, 128, 92),
    capture_closeup: bool = False,
) -> dict:
    import json

    meta_path = os.path.splitext(onnx_path)[0] + ".meta.json"
    meta = json.loads(Path(meta_path).read_text())

    m = _build_sim2sim_model(mjcf_path, meta, mass_scale, friction_scale, table_dz)
    m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), width)
    m.vis.global_.offheight = max(int(m.vis.global_.offheight), height)
    # Bright clean studio visuals (light studio floor + soft daylight lighting, zero dark void!)
    floor_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    if floor_id >= 0:
        m.geom_rgba[floor_id] = [0.86, 0.89, 0.92, 1.0]
    tbl_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table_geom")
    if tbl_gid >= 0:
        m.geom_rgba[tbl_gid] = [0.76, 0.60, 0.42, 1.0]
    m.vis.headlight.ambient[:] = [0.46, 0.46, 0.48]
    m.vis.headlight.diffuse[:] = [0.62, 0.62, 0.62]
    m.vis.headlight.specular[:] = [0.22, 0.22, 0.22]
    m.vis.rgba.fog[:] = [0.92, 0.94, 0.97, 1.0]
    d = mujoco.MjData(m)

    state_cmd = StateAndCmd(29)
    policy_out = PolicyOutput(29)
    policy = SuperCoorDex(state_cmd, policy_out)
    policy._load_model(onnx_path, meta_path)
    policy.tactile_free = True
    policy.obj_init_z = 0.675 + table_dz

    body_jnames = meta["body_joint_names"]
    hand_jnames = meta["hand_joint_names"]
    body_qpos_adr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in body_jnames]
    body_qvel_adr = [m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in body_jnames]
    hand_qpos_adr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in hand_jnames]
    hand_qvel_adr = [m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in hand_jnames]

    pelvis_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    palm_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_palm_link")
    cube_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cube")
    table_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "source_table")

    mujoco.mj_resetData(m, d)
    d.qpos[2] = 0.76
    for idx, q0 in zip(body_qpos_adr, meta["default_q_body"]):
        d.qpos[idx] = q0
    for idx, q0 in zip(hand_qpos_adr, meta["default_q_rhand"]):
        d.qpos[idx] = q0
    d.ctrl[:29] = meta["default_q_body"]
    d.ctrl[29:49] = meta["default_q_rhand"]
    d.ctrl[49:69] = 0.0
    mujoco.mj_forward(m, d)

    def sync_state() -> None:
        state_cmd.q[:29] = [d.qpos[i] for i in body_qpos_adr]
        state_cmd.dq[:29] = [d.qvel[i] for i in body_qvel_adr]
        state_cmd.rhand_q[:] = [d.qpos[i] for i in hand_qpos_adr]
        state_cmd.rhand_dq[:] = [d.qvel[i] for i in hand_qvel_adr]
        state_cmd.pelvis_pos_w[:] = d.xpos[pelvis_id]
        state_cmd.pelvis_quat_w[:] = d.xquat[pelvis_id]
        R_p = d.xmat[pelvis_id].reshape(3, 3)
        state_cmd.root_lin_vel_b[:] = R_p.T @ d.qvel[0:3]
        state_cmd.ang_vel[:] = d.qvel[3:6]
        state_cmd.palm_pos_w[:] = d.xpos[palm_id]
        state_cmd.palm_quat_w[:] = d.xquat[palm_id]
        cvel_h = np.zeros(6)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, palm_id, cvel_h, 0)
        state_cmd.palm_ang_vel_w[:] = cvel_h[:3]
        state_cmd.palm_lin_vel_w[:] = cvel_h[3:6]
        state_cmd.obj_pos_w[:] = d.xpos[cube_id]
        state_cmd.obj_quat_w[:] = d.xquat[cube_id]
        state_cmd.table_pos_w[:] = d.xpos[table_id]
        state_cmd.table_quat_w[:] = d.xquat[table_id]

    sync_state()
    policy.enter()

    decim = int(meta.get("decimation", 4))
    delay_q = deque(
        [(np.array(meta["default_q_body"], dtype=np.float32), np.array(meta["default_q_rhand"], dtype=np.float32))]
        * (delay_steps + 1),
        maxlen=delay_steps + 1,
    )

    renderer = mujoco.Renderer(m, height=height, width=width)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth = 132.0
    cam.elevation = -17.0
    cam.distance = 2.05
    cam.lookat[:] = [0.65, -0.05, 0.78]

    cam_close = mujoco.MjvCamera()
    cam_close.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam_close.azimuth = 118.0
    cam_close.elevation = -12.0
    cam_close.distance = 0.52

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    keyframe_dir.mkdir(parents=True, exist_ok=True)

    ffmpeg_cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps),
        "-i", "-", "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p",
        "-crf", "20", "-preset", "fast", str(out_mp4),
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    turn_entry_yaw = None
    max_lift_cm = 0.0
    max_held_turn_deg = 0.0
    best_lift_frame = None
    best_turn_frame = None
    grasp_closeup_frame = None
    approach_frame = None
    grasp_frame = None
    done_hold_left = -1

    def _cur_yaw() -> float:
        R_p = d.xmat[pelvis_id].reshape(3, 3)
        return float(np.arctan2(R_p[1, 0], R_p[0, 0]))

    stride = max(1, int(round(60 / fps)))
    for s in range(steps):
        sync_state()
        policy.run()
        delay_q.append((policy_out.actions[:29].copy(), policy_out.rhand_actions[:20].copy()))
        cmd_b, cmd_h = delay_q[0]
        d.ctrl[:29] = cmd_b
        d.ctrl[29:49] = cmd_h
        d.ctrl[49:69] = 0.0
        for _ in range(decim):
            mujoco.mj_step(m, d)

        lift_cm = float((d.xpos[cube_id][2] - (0.675 + table_dz)) * 100.0)
        hand_cube_dist = float(np.linalg.norm(d.xpos[palm_id] - d.xpos[cube_id]))
        holding = (hand_cube_dist < 0.16) and (lift_cm > 5.0)
        turn_deg = 0.0
        if policy.stage_id >= 2:
            if turn_entry_yaw is None:
                turn_entry_yaw = _cur_yaw()
            dyaw = _cur_yaw() - turn_entry_yaw
            dyaw = float(np.arctan2(np.sin(dyaw), np.cos(dyaw)))
            turn_deg = abs(float(np.degrees(dyaw)))

        # Smooth camera lookat tracking robot pelvis + table midpoint
        px = float(d.xpos[pelvis_id][0])
        py = float(d.xpos[pelvis_id][1])
        cam.lookat[0] = 0.65 * px + 0.35 * 1.15
        cam.lookat[1] = 0.70 * py
        cam.lookat[2] = 0.78 + 0.04 * (table_dz > 0)

        if s % stride == 0:
            renderer.update_scene(d, camera=cam)
            rgb = _apply_studio_sky(renderer.render())
            pil_raw = Image.fromarray(rgb)
            if s == 20:
                approach_frame = pil_raw.copy()
            if policy.stage_id == 1 and lift_cm > 2.5 and grasp_frame is None:
                grasp_frame = pil_raw.copy()
                if capture_closeup:
                    cam_close.lookat[:] = 0.5 * d.xpos[palm_id] + 0.5 * d.xpos[cube_id]
                    renderer.update_scene(d, camera=cam_close)
                    grasp_closeup_frame = Image.fromarray(_apply_studio_sky(renderer.render()))
            if holding and lift_cm > max_lift_cm:
                max_lift_cm = lift_cm
                best_lift_frame = pil_raw.copy()
                if capture_closeup and lift_cm > 15.0:
                    cam_close.lookat[:] = 0.45 * d.xpos[palm_id] + 0.55 * d.xpos[cube_id]
                    renderer.update_scene(d, camera=cam_close)
                    grasp_closeup_frame = Image.fromarray(_apply_studio_sky(renderer.render()))
            if holding and turn_deg > max_held_turn_deg:
                max_held_turn_deg = turn_deg
                best_turn_frame = pil_raw.copy()

            status_tag = " [180° DONE]" if (holding and turn_deg >= 157.0) else ""
            sub = f"t={s/60.0:4.1f}s | Stage {policy.stage_id} | Lift {max(0.0, lift_cm):4.1f} cm | Turn {turn_deg:5.1f}°{status_tag}"
            pil_badged = _add_clean_badge(pil_raw, title, sub, accent=accent)
            assert proc.stdin is not None
            proc.stdin.write(np.asarray(pil_badged, dtype=np.uint8).tobytes())

        # End cleanly 0.5s after achieving Stage-3 (157 deg) held turn or if cube drops post-task
        if done_hold_left < 0 and holding and turn_deg >= 157.0:
            done_hold_left = 30
        elif done_hold_left > 0:
            done_hold_left -= 1
            if done_hold_left == 0:
                break
        if float(d.xpos[pelvis_id][2]) < 0.45 or policy.tilt_triggered:
            break

    assert proc.stdin is not None
    proc.stdin.close()
    proc.wait()
    renderer.close()

    # Save raw clean keyframes for Fig. 1
    if approach_frame is not None:
        approach_frame.save(keyframe_dir / f"{tag}_approach.png")
    if grasp_frame is not None:
        grasp_frame.save(keyframe_dir / f"{tag}_grasp.png")
    if best_lift_frame is not None:
        best_lift_frame.save(keyframe_dir / f"{tag}_lift.png")
    if best_turn_frame is not None:
        best_turn_frame.save(keyframe_dir / f"{tag}_turn.png")
    if grasp_closeup_frame is not None:
        grasp_closeup_frame.save(keyframe_dir / f"{tag}_closeup.png")

    print(f"[Video] {out_mp4.name:34s} | max_lift={max_lift_cm:5.1f}cm | max_held_turn={max_held_turn_deg:5.1f}deg", flush=True)
    return {"mp4": str(out_mp4), "max_lift_cm": round(max_lift_cm, 1), "max_held_turn_deg": round(max_held_turn_deg, 1)}


def main() -> None:
    mjcf = "/home/d080/workspace/mjlab-coordex/src/mjlab/asset_zoo/robots/unitree_g1_wuji/xmls/g1_wuji.xml"
    onnx = str(REPO_ROOT / "policy/supercoordex/model/supercoordex_walkpickturn_v12_250.onnx")
    out_dir = Path("/home/d080/workspace/SuperCoorDex/videos")
    kf_dir = Path("/home/d080/workspace/SuperCoorDex/figures/sim_frames_v12")
    out_dir.mkdir(parents=True, exist_ok=True)
    kf_dir.mkdir(parents=True, exist_ok=True)

    specs = [
        ("v12_delay17ms", "SuperCoorDex (17 ms Delay, Tactile-Free)", 1.0, 1.0, 0.0, 1, (16, 128, 92), True),
        ("v12_nominal", "SuperCoorDex (Nominal 1x, 0 ms)", 1.0, 1.0, 0.0, 0, (24, 98, 178), False),
        ("v12_ood_3x_slip", "Zero-Shot OOD: 3x Mass + 0.4u Slip", 3.0, 0.4, 0.0, 0, (196, 108, 16), False),
        ("v12_ood_table5cm", "Zero-Shot OOD: +5 cm Table Height", 1.0, 1.0, 0.05, 0, (142, 62, 168), False),
    ]
    mp4s = []
    for tag, title, ms, fs, dz, dl, acc, cu in specs:
        mp4 = out_dir / f"sim_{tag}.mp4"
        render_regime(mjcf, onnx, mp4, kf_dir, tag, title, ms, fs, dz, dl, steps=420, fps=30, accent=acc, capture_closeup=cu)
        mp4s.append(mp4)

    # Also render a 5x extreme heavy video!
    render_regime(
        mjcf, onnx, out_dir / "sim_v12_ood_5x_heavy.mp4", kf_dir, "v12_ood_5x",
        "Zero-Shot OOD: 5x Extreme Mass (1.0 kg)", 5.0, 1.0, 0.0, 0, steps=420, fps=30, accent=(185, 48, 48), capture_closeup=False
    )

    # Stitch 2x2 HD highlight grid video
    grid_mp4 = out_dir / "supercoordex_sim_demo_2x2.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", str(mp4s[0]), "-i", str(mp4s[1]),
            "-i", str(mp4s[2]), "-i", str(mp4s[3]),
            "-filter_complex", "[0:v][1:v]hstack=inputs=2[top];[2:v][3:v]hstack=inputs=2[bot];[top][bot]vstack=inputs=2[v]",
            "-map", "[v]", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "fast",
            str(grid_mp4),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    print(f"[Video] Stitched 2x2 highlight reel: {grid_mp4}", flush=True)


if __name__ == "__main__":
    main()
