#!/usr/bin/env python3
"""Render 2x2 studio-lit CPU MuJoCo multi-object & zero-shot unseen geometry video for SuperCoorDex v16."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from collections import deque
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.validate_supercoordex_sim2sim import build_walkpickturn_cpu_model
from tools.render_supercoordex_videos import _apply_studio_sky, _add_clean_badge
from common.ctrlcomp import PolicyOutput, StateAndCmd
from policy.supercoordex.SuperCoorDex import SuperCoorDex


def render_object(
    mjcf_path: str,
    onnx_path: str,
    out_mp4: Path,
    title: str,
    obj_shape: str,
    obj_size: tuple[float, float, float],
    obj_rgba: tuple[float, float, float, float],
    accent: tuple[int, int, int],
    dx: float = 0.0,
    dy: float = 0.0,
    steps: int = 360,
    fps: int = 30,
    width: int = 720,
    height: int = 540,
) -> dict:
    meta_path = os.path.splitext(onnx_path)[0] + ".meta.json"
    meta = json.loads(Path(meta_path).read_text())
    m = build_walkpickturn_cpu_model(
        mjcf_path, meta, obj_shape=obj_shape, obj_size=obj_size, obj_rgba=obj_rgba
    )
    m.opt.impratio = 10.0
    m.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), width)
    m.vis.global_.offheight = max(int(m.vis.global_.offheight), height)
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

    half_h = obj_size[2] if obj_shape == "box" else (obj_size[1] if obj_shape == "cylinder" else obj_size[0])
    spawn_z = 0.655 + half_h + 0.001

    state_cmd = StateAndCmd(29)
    policy_out = PolicyOutput(29)
    policy = SuperCoorDex(state_cmd, policy_out)
    policy._load_model(onnx_path, meta_path)
    policy.tactile_free = True
    policy.obj_init_z = spawn_z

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
    cj = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "cube_joint")]
    d.qpos[cj] += dx
    d.qpos[cj + 1] += dy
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

    renderer = mujoco.Renderer(m, height=height, width=width)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth = 132.0
    cam.elevation = -17.0
    cam.distance = 2.45
    cam.lookat[:] = [0.75, 0.0, 0.78]

    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "fast",
            str(out_mp4),
        ],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )

    decim = 4
    turn_entry_yaw = None
    max_lift_cm = 0.0
    max_held_turn_deg = 0.0
    done_hold_left = -1
    stride = max(1, int(round(60 / fps)))

    def _cur_yaw() -> float:
        R_p = d.xmat[pelvis_id].reshape(3, 3)
        return float(np.arctan2(R_p[1, 0], R_p[0, 0]))

    for s in range(steps):
        sync_state()
        policy.run()
        d.ctrl[:29] = policy_out.actions[:29]
        d.ctrl[29:49] = policy_out.rhand_actions[:20]
        d.ctrl[49:69] = 0.0
        for _ in range(decim):
            mujoco.mj_step(m, d)

        lift_cm = float((d.xpos[cube_id][2] - spawn_z) * 100.0)
        hand_cube_dist = float(np.linalg.norm(d.xpos[palm_id] - d.xpos[cube_id]))
        holding = (hand_cube_dist < 0.18) and (lift_cm > 5.0)
        turn_deg = 0.0
        if policy.stage_id >= 2:
            if turn_entry_yaw is None:
                turn_entry_yaw = _cur_yaw()
            dyaw = _cur_yaw() - turn_entry_yaw
            dyaw = float(np.arctan2(np.sin(dyaw), np.cos(dyaw)))
            turn_deg = abs(float(np.degrees(dyaw)))
        if holding and lift_cm > max_lift_cm:
            max_lift_cm = lift_cm
        if holding and turn_deg > max_held_turn_deg:
            max_held_turn_deg = turn_deg

        px, py = float(d.xpos[pelvis_id][0]), float(d.xpos[pelvis_id][1])
        cam.lookat[0] = 0.65 * px + 0.35 * 1.15
        cam.lookat[1] = 0.70 * py
        cam.lookat[2] = 0.78

        if s % stride == 0:
            renderer.update_scene(d, camera=cam)
            pil_raw = Image.fromarray(_apply_studio_sky(renderer.render()))
            status_tag = " [180° DONE]" if (holding and turn_deg >= 157.0) else ""
            sub = f"t={s/60.0:4.1f}s | Stage {policy.stage_id} | Lift {max(0.0, lift_cm):4.1f} cm | Turn {turn_deg:5.1f}°{status_tag}"
            pil_badged = _add_clean_badge(pil_raw, title, sub, accent=accent)
            assert proc.stdin is not None
            proc.stdin.write(np.asarray(pil_badged, dtype=np.uint8).tobytes())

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
    print(f"[MultiObj Video] {out_mp4.name:36s} | lift={max_lift_cm:5.1f}cm | turn={max_held_turn_deg:5.1f}deg", flush=True)
    return {"mp4": str(out_mp4), "lift_cm": round(max_lift_cm, 1), "turn_deg": round(max_held_turn_deg, 1)}


def main() -> None:
    mjcf = "/home/d080/workspace/mjlab-coordex/src/mjlab/asset_zoo/robots/unitree_g1_wuji/xmls/g1_wuji.xml"
    onnx = str(REPO_ROOT / "policy/supercoordex_v16_multi_object/supercoordex_v16_multi_object.onnx")
    out_dir = Path("/home/d080/workspace/SuperCoorDex/videos")
    out_dir.mkdir(parents=True, exist_ok=True)

    specs = [
        ("v16_tall_prism", "Tall Prism (3.6×3.6×8.0 cm, Tactile-Free)", "box", (0.018, 0.018, 0.040), (0.18, 0.56, 0.86, 1.0), (24, 98, 178), -0.03, 0.00),
        ("v16_small_cube", "Precision Small Cube (2.8 cm, Tactile-Free)", "box", (0.014, 0.014, 0.014), (0.86, 0.30, 0.22, 1.0), (196, 62, 48), -0.03, -0.02),
        ("v16_wide_box", "Wide Box (6.0×6.0×4.0 cm, Tactile-Free)", "box", (0.030, 0.030, 0.020), (0.85, 0.52, 0.14, 1.0), (196, 108, 16), -0.03, 0.00),
        ("v16_zero_shot_sphere", "Zero-Shot Unseen Sphere (r=2.5 cm)", "sphere", (0.025, 0.0, 0.0), (0.16, 0.72, 0.46, 1.0), (16, 128, 92), 0.03, -0.04),
    ]
    mp4s = []
    for tag, title, shape, size, rgba, acc, dx, dy in specs:
        mp4 = out_dir / f"sim_{tag}.mp4"
        render_object(mjcf, onnx, mp4, title, shape, size, rgba, acc, dx=dx, dy=dy, steps=420, fps=30)
        mp4s.append(mp4)

    grid_mp4 = out_dir / "sim_v16_multi_object_2x2.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", str(mp4s[0]), "-i", str(mp4s[1]),
            "-i", str(mp4s[2]), "-i", str(mp4s[3]),
            "-filter_complex", "[0:v][1:v]hstack=inputs=2[top];[2:v][3:v]hstack=inputs=2[bot];[top][bot]vstack=inputs=2[v]",
            "-map", "[v]", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "fast",
            str(grid_mp4),
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    print(f"[MultiObj Video] Stitched 2x2 grid: {grid_mp4}", flush=True)


if __name__ == "__main__":
    main()
