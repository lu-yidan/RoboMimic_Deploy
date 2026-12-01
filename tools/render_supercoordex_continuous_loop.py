#!/usr/bin/env python3
"""Render studio-lit 30-second Continuous Multi-Cycle WalkPickPlaceLoop CPU MuJoCo video."""
from __future__ import annotations

import argparse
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

STAGE_NAMES = {
    0: "Walk to Brown Table",
    1: "20-DoF Pick & Lift",
    2: "180° Pivot with Cube",
    3: "Carry to Blue Table",
    4: "Place & Release",
}


def build_continuous_loop_cpu_model(robot_xml: str, meta: dict) -> mujoco.MjModel:
    """Build exact CPU MuJoCo scene with brown source table (1.5,0) and blue target table (-0.45,0)."""
    m = build_walkpickturn_cpu_model(robot_xml, meta, add_target_table=True)
    m.opt.impratio = 10.0
    m.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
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
    return m


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--out", default="/home/d080/workspace/SuperCoorDex/videos/sim_v17_continuous_loop.mp4")
    parser.add_argument("--delay-steps", type=int, default=1)
    parser.add_argument("--dx", type=float, default=0.0)
    parser.add_argument("--dy", type=float, default=0.0)
    parser.add_argument("--steps", type=int, default=1200)
    args = parser.parse_args()

    mjcf = "/home/d080/workspace/mjlab-coordex/src/mjlab/asset_zoo/robots/unitree_g1_wuji/xmls/g1_wuji.xml"
    meta_path = os.path.splitext(args.onnx)[0] + ".meta.json"
    meta = json.loads(Path(meta_path).read_text())

    width, height, fps = 960, 540, 30
    m = build_continuous_loop_cpu_model(mjcf, meta)
    m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), width)
    m.vis.global_.offheight = max(int(m.vis.global_.offheight), height)
    d = mujoco.MjData(m)

    sc, po = StateAndCmd(29), PolicyOutput(29)
    policy = SuperCoorDex(sc, po)
    policy._load_model(args.onnx, meta_path)
    policy.tactile_free = True
    policy.obj_init_z = 0.675
    policy.max_tilt_deg = 65.0
    policy.target_table_pos_w = np.array([-0.45, 0.0, 0.635], dtype=np.float32)
    policy.target_region_pos_w = np.array([-0.25, 0.0, 0.675], dtype=np.float32)

    bq = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in meta["body_joint_names"]]
    bv = [m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in meta["body_joint_names"]]
    hq = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in meta["hand_joint_names"]]
    hv = [m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in meta["hand_joint_names"]]
    cj = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "cube_joint")]
    cv_adr = m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "cube_joint")]

    pid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    hid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_palm_link")
    cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cube")
    tid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "source_table")

    mujoco.mj_resetData(m, d)
    d.qpos[2] = 0.76
    for i, q0 in zip(bq, meta["default_q_body"]):
        d.qpos[i] = q0
    for i, q0 in zip(hq, meta["default_q_rhand"]):
        d.qpos[i] = q0
    d.qpos[cj] += args.dx
    d.qpos[cj + 1] += args.dy
    d.ctrl[:29] = meta["default_q_body"]
    d.ctrl[29:49] = meta["default_q_rhand"]
    d.ctrl[49:69] = 0.0
    mujoco.mj_forward(m, d)

    def sync() -> None:
        sc.q[:29] = [d.qpos[i] for i in bq]
        sc.dq[:29] = [d.qvel[i] for i in bv]
        sc.rhand_q[:] = [d.qpos[i] for i in hq]
        sc.rhand_dq[:] = [d.qvel[i] for i in hv]
        sc.pelvis_pos_w[:] = d.xpos[pid]
        sc.pelvis_quat_w[:] = d.xquat[pid]
        Rp = d.xmat[pid].reshape(3, 3)
        sc.root_lin_vel_b[:] = Rp.T @ d.qvel[0:3]
        sc.ang_vel[:] = d.qvel[3:6]
        sc.palm_pos_w[:] = d.xpos[hid]
        sc.palm_quat_w[:] = d.xquat[hid]
        cv = np.zeros(6)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, hid, cv, 0)
        sc.palm_ang_vel_w[:] = cv[:3]
        sc.palm_lin_vel_w[:] = cv[3:6]
        sc.obj_pos_w[:] = d.xpos[cid]
        sc.obj_quat_w[:] = d.xquat[cid]
        sc.table_pos_w[:] = d.xpos[tid]
        sc.table_quat_w[:] = d.xquat[tid]

    sync()
    policy.enter()

    delay_q = deque(
        [(np.array(meta["default_q_body"], dtype=np.float32), np.array(meta["default_q_rhand"], dtype=np.float32))]
        * (args.delay_steps + 1),
        maxlen=args.delay_steps + 1,
    )
    renderer = mujoco.Renderer(m, height=height, width=width)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth = 115.0
    cam.elevation = -19.0
    cam.distance = 3.10
    cam.lookat[:] = [0.55, 0.0, 0.78]

    out_mp4 = Path(args.out)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "fast",
            str(out_mp4),
        ],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )

    cycles = 0
    turn_yaw0 = None
    max_stage = 0
    stride = max(1, int(round(60 / fps)))

    def _cur_yaw() -> float:
        Rp = d.xmat[pid].reshape(3, 3)
        return float(np.arctan2(Rp[1, 0], Rp[0, 0]))

    for s in range(args.steps):
        sync()
        # Continuous loop stage transitions matching trainer.py!
        cpos = d.xpos[cid]
        hdist = float(np.linalg.norm(d.xpos[hid] - cpos))
        grasped = hdist < 0.14
        lifted = cpos[2] > 0.775
        dist_target = float(np.linalg.norm(cpos[:2] - np.array([-0.25, 0.0])))

        if policy.stage_id == 2:
            if turn_yaw0 is None:
                turn_yaw0 = _cur_yaw()
            dyaw = abs(float(np.arctan2(np.sin(_cur_yaw() - turn_yaw0), np.cos(_cur_yaw() - turn_yaw0))))
            if grasped and lifted and (np.pi - dyaw) < 0.4:
                policy.stage_id = 3
        elif policy.stage_id == 3:
            if grasped and dist_target < 0.42:
                policy.stage_id = 4
        elif policy.stage_id == 4:
            if dist_target < 0.42 and (0.60 < cpos[2] < 0.80) and (not grasped):
                cycles += 1
                d.qpos[cj : cj + 3] = [1.3, 0.0, 0.676]
                d.qpos[cj + 3 : cj + 7] = [1.0, 0.0, 0.0, 0.0]
                d.qvel[cv_adr : cv_adr + 6] = 0.0
                mujoco.mj_forward(m, d)
                policy.stage_id = 0
                turn_yaw0 = None
        max_stage = max(max_stage, policy.stage_id)

        policy.run()
        delay_q.append((po.actions[:29].copy(), po.rhand_actions[:20].copy()))
        cb, ch = delay_q[0]
        d.ctrl[:29] = cb
        d.ctrl[29:49] = ch
        d.ctrl[49:69] = 0.0
        for _ in range(4):
            mujoco.mj_step(m, d)

        px = float(d.xpos[pid][0])
        cam.lookat[0] = 0.55 * px + 0.45 * 0.50
        cam.lookat[1] = 0.40 * float(d.xpos[pid][1])
        cam.lookat[2] = 0.78

        if s % stride == 0:
            renderer.update_scene(d, camera=cam)
            pil_raw = Image.fromarray(_apply_studio_sky(renderer.render()))
            sname = STAGE_NAMES.get(policy.stage_id, f"Stage {policy.stage_id}")
            title = f"Continuous WalkPickPlaceLoop (Tactile-Free, {args.delay_steps*1000/60:.0f} ms)"
            sub = f"t={s/60.0:4.1f}s | Completed Cycles: {cycles} | Stage {policy.stage_id}: {sname}"
            pil_badged = _add_clean_badge(pil_raw, title, sub, accent=(24, 98, 178))
            assert proc.stdin is not None
            proc.stdin.write(np.asarray(pil_badged, dtype=np.uint8).tobytes())

        if float(d.xpos[pid][2]) < 0.45 or policy.tilt_triggered:
            break

    assert proc.stdin is not None
    proc.stdin.close()
    proc.wait()
    renderer.close()
    print(f"[Loop Video] {out_mp4} | steps={s+1} | max_stage={max_stage} | cycles={cycles}", flush=True)


if __name__ == "__main__":
    main()
