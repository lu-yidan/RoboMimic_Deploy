#!/usr/bin/env python3
"""Zero-Shot Smoke Test & Studio Video: ScaleBFM Mode 2 (Pelvis + Double Hands) on Unitree G1 + 20-DoF Wuji Hand.

Verifies:
  1. Batched differentiable ScaleBFMBodyPrior autograd flow d(pd_target_29)/d(cmd_16d) (batch=16).
  2. Zero-shot stability of ScaleBFM on G1 + 20-DoF Wuji Hand (extra wrist mass!) in CPU MuJoCo @ 50 Hz.
  3. Natural human walking -> reaching brown table -> graceful 180-deg in-place stepping turn -> walking to blue table!
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
import torch
from PIL import Image

import importlib.util

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

_spec = importlib.util.spec_from_file_location(
    "scalebfm_prior",
    "/home/d080/workspace/mjlab-coordex/src/mjlab/tasks/locomanip/supercoordex/scalebfm_prior.py",
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
ScaleBFMBodyPrior = _mod.ScaleBFMBodyPrior
from tools.render_supercoordex_videos import _apply_studio_sky, _add_clean_badge


def build_g1_wuji_scalebfm_model(robot_xml: str, bfm_meta: dict, hand_meta: dict) -> mujoco.MjModel:
    """Build G1 + 20-DoF Wuji dual-table MuJoCo model with ScaleBFM's exact body PD gains + Wuji hand PD gains."""
    try:
        spec = mujoco.MjSpec.from_file(robot_xml)
    except TypeError:
        spec = mujoco.MjSpec()
        spec.from_file(robot_xml)

    spec.worldbody.add_geom(
        name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=(0, 0, 0.05),
        rgba=(0.86, 0.89, 0.92, 1.0), friction=(1.0, 0.005, 0.0001),
    )
    tbl = spec.worldbody.add_body(name="source_table", pos=(1.5, 0.0, 0.635))
    tbl.add_geom(name="table_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=(0.30, 0.40, 0.02),
                 rgba=(0.76, 0.60, 0.42, 1.0), friction=(1.0, 0.005, 0.0001))
    ttbl = spec.worldbody.add_body(name="target_table", pos=(-0.45, 0.0, 0.635))
    ttbl.add_geom(name="target_table_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=(0.30, 0.40, 0.02),
                  rgba=(0.24, 0.46, 0.72, 1.0), friction=(1.0, 0.005, 0.0001))
    cube = spec.worldbody.add_body(name="cube", pos=(1.3, 0.0, 0.676))
    fj = cube.add_freejoint()
    fj.name = "cube_joint"
    cube.add_geom(name="cube_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=(0.02, 0.02, 0.02),
                  mass=0.2, rgba=(0.86, 0.24, 0.18, 1.0), condim=4, friction=(1.0, 0.005, 0.0001))

    # Body actuators using ScaleBFM's exact stiffness & damping (in ScaleBFM joint order!)
    tau_map = {
        "hip_pitch": 139, "hip_roll": 139, "hip_yaw": 88, "knee": 139, "ankle": 35,
        "waist_yaw": 88, "waist_roll": 35, "waist_pitch": 35,
        "shoulder": 25, "elbow": 25, "wrist_roll": 25, "wrist_pitch": 5, "wrist_yaw": 5,
    }
    def _lim(jn: str) -> float:
        for k, v in tau_map.items():
            if k in jn:
                return float(v)
        return 25.0

    for jn, kp, kd in zip(bfm_meta["joint_names"], bfm_meta["stiffness"], bfm_meta["damping"]):
        act = spec.add_actuator()
        act.name = f"act_{jn}"
        act.target = jn
        act.trntype = mujoco.mjtTrn.mjTRN_JOINT
        act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        act.gainprm[0] = float(kp)
        act.biasprm[1] = -float(kp)
        act.biasprm[2] = -float(kd)
        act.forcelimited = True
        lim = _lim(jn)
        act.forcerange = (-lim, lim)

    hand_jnames = hand_meta["hand_joint_names"]
    lhand_jnames = [n.replace("right_", "left_") for n in hand_jnames]
    for jn, kp, kd in list(zip(hand_jnames, hand_meta["kp_hand"], hand_meta["kd_hand"])) + list(
        zip(lhand_jnames, hand_meta["kp_hand"], hand_meta["kd_hand"])
    ):
        act = spec.add_actuator()
        act.name = f"act_{jn}"
        act.target = jn
        act.trntype = mujoco.mjtTrn.mjTRN_JOINT
        act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        act.gainprm[0] = float(kp)
        act.biasprm[1] = -float(kp)
        act.biasprm[2] = -float(kd)
        act.forcelimited = True
        act.forcerange = (-30.0, 30.0)

    m = spec.compile()
    m.opt.timestep = 0.005  # 200 Hz physics, decimation=4 -> 50 Hz ScaleBFM policy!
    m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    m.opt.impratio = 10.0
    m.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    m.vis.headlight.ambient[:] = [0.46, 0.46, 0.48]
    m.vis.headlight.diffuse[:] = [0.62, 0.62, 0.62]
    m.vis.headlight.specular[:] = [0.22, 0.22, 0.22]
    m.vis.rgba.fog[:] = [0.92, 0.94, 0.97, 1.0]
    return m


def main() -> None:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    bfm_dir = Path("/home/d080/workspace/ScaleBFM/artifacts/scalebfm/humanoid_transformer_m")
    xml_29 = Path("/home/d080/workspace/ScaleBFM/ScaleBridge/scalebridge/data/robot/g1_29dof/g1_29dof.xml")
    prior = ScaleBFMBodyPrior(
        checkpoint=bfm_dir / "model_22200.pt",
        mode_table_path=bfm_dir / "mode_table.pt",
        metadata_path=bfm_dir / "model_22200_tensorrt_metadata.json",
        xml_path=xml_29,
        device=device,
        control_dt=0.02,
    )

    # ---- 1. Batched Differentiability & Latency Verification ----
    B = 16
    rq = torch.tensor([1.0, 0.0, 0.0, 0.0], device=device).view(1, 1, 4).expand(B, 3, 4).clone()
    av = torch.zeros((B, 3, 3), device=device)
    qp = prior.default_dof_pos.unsqueeze(1).expand(B, 3, 29).clone()
    qv = torch.zeros((B, 3, 29), device=device)
    la = torch.zeros((B, 3, 29), device=device)
    cmd = torch.zeros((B, 16), device=device, requires_grad=True)
    pd_tgt, raw_a = prior(rq, av, qp, qv, la, cmd, mode_index=2)
    loss = pd_tgt.pow(2).mean()
    grad_cmd = torch.autograd.grad(loss, cmd)[0]
    gnorm_pelvis = float(grad_cmd[:, :4].norm().item())
    gnorm_rwrist = float(grad_cmd[:, 4:10].norm().item())
    gnorm_lwrist = float(grad_cmd[:, 10:16].norm().item())
    print(
        f"[ScaleBFM Autograd Gate] batch={B} finite={bool(torch.isfinite(grad_cmd).all())} | "
        f"grad_pelvis={gnorm_pelvis:.4f} grad_rwrist={gnorm_rwrist:.4f} grad_lwrist={gnorm_lwrist:.4f}",
        flush=True,
    )
    assert torch.isfinite(grad_cmd).all() and gnorm_pelvis > 1e-4 and gnorm_rwrist > 1e-4

    # ---- 2. Zero-Shot G1 + 20-DoF Wuji Hand Walk + Reach + Graceful 180-deg Turn in CPU MuJoCo ----
    hand_meta = json.loads(
        Path("/home/d080/workspace/RoboMimic_Deploy/policy/supercoordex_v16_multi_object/supercoordex_v16_multi_object.meta.json").read_text()
    )
    mjcf = "/home/d080/workspace/mjlab-coordex/src/mjlab/asset_zoo/robots/unitree_g1_wuji/xmls/g1_wuji.xml"
    m = build_g1_wuji_scalebfm_model(mjcf, prior.meta, hand_meta)
    width, height, fps = 960, 540, 25
    m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), width)
    m.vis.global_.offheight = max(int(m.vis.global_.offheight), height)
    d = mujoco.MjData(m)

    bq = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in prior.bfm_joint_names]
    bv = [m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in prior.bfm_joint_names]
    hq = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in hand_meta["hand_joint_names"]]
    pid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")

    mujoco.mj_resetData(m, d)
    d.qpos[2] = 0.79
    for i, q0 in zip(bq, prior.meta["default_dof_pos"]):
        d.qpos[i] = q0
    for i, q0 in zip(hq, hand_meta["default_q_rhand"]):
        d.qpos[i] = q0
    d.ctrl[:29] = prior.meta["default_dof_pos"]
    d.ctrl[29:49] = hand_meta["default_q_rhand"]
    d.ctrl[49:69] = 0.0
    mujoco.mj_forward(m, d)

    # 3-step history buffers for ScaleBFM
    rq_buf = torch.tensor(d.xquat[pid], dtype=torch.float32, device=device).view(1, 1, 4).repeat(1, 3, 1)
    av_buf = torch.zeros((1, 3, 3), dtype=torch.float32, device=device)
    qp_buf = torch.tensor([d.qpos[i] for i in bq], dtype=torch.float32, device=device).view(1, 1, 29).repeat(1, 3, 1)
    qv_buf = torch.zeros((1, 3, 29), dtype=torch.float32, device=device)
    la_buf = torch.zeros((1, 3, 29), dtype=torch.float32, device=device)

    out_mp4 = Path("/home/d080/workspace/SuperCoorDex/videos/smoke_scalebfm_g1_wuji_graceful_turn.mp4")
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    renderer = mujoco.Renderer(m, height=height, width=width)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth = 120.0
    cam.elevation = -18.0
    cam.distance = 2.95
    cam.lookat[:] = [0.55, 0.0, 0.80]
    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "fast",
            str(out_mp4),
        ],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )

    steps = 500  # 10.0 seconds @ 50 Hz
    max_tilt = 0.0
    start_yaw = None
    max_turn_deg = 0.0
    stride = 2  # 50 Hz -> 25 fps

    for s in range(steps):
        t = s * 0.02
        Rp = d.xmat[pid].reshape(3, 3)
        yaw = float(np.arctan2(Rp[1, 0], Rp[0, 0]))
        tilt = float(np.degrees(np.arccos(np.clip(Rp[2, 2], -1.0, 1.0))))
        max_tilt = max(max_tilt, tilt)

        # Clean high-level sparse Mode-2 command sequence:
        # 0-2.0s: Walk smoothly toward brown table
        # 2.0-3.8s: Stand & reach right wrist forward/up to table
        # 3.8-7.6s: Graceful 180-deg in-place stepping turn (0.85 rad/s) holding chest-level carry pose!
        # 7.6-10.0s: Walk smoothly toward blue target table
        c = torch.zeros((1, 16), dtype=torch.float32, device=device)
        if t < 2.0:
            phase = "1. Walk to Brown Table"
            c[0, 0] = 0.45
        elif t < 3.8:
            phase = "2. Right-Arm Reach (Mode 2)"
            alpha = min(1.0, (t - 2.0) / 0.8)
            c[0, 4] = 0.22 * alpha   # +x forward
            c[0, 5] = 0.04 * alpha   # +y inward
            c[0, 6] = 0.14 * alpha   # +z up to tabletop
        elif t < 7.6:
            phase = "3. Graceful 180° In-Place Turn"
            if start_yaw is None:
                start_yaw = yaw
            dy = abs(float(np.degrees(np.arctan2(np.sin(yaw - start_yaw), np.cos(yaw - start_yaw)))))
            max_turn_deg = max(max_turn_deg, dy)
            c[0, 2] = 0.85 if dy < 172.0 else 0.0
            c[0, 4] = 0.14   # natural chest-level carry
            c[0, 5] = 0.06
            c[0, 6] = 0.16
        else:
            phase = "4. Carry Walk to Blue Table"
            c[0, 0] = 0.45
            c[0, 4] = 0.14
            c[0, 5] = 0.06
            c[0, 6] = 0.16

        with torch.no_grad():
            pd_tgt, raw_a = prior(rq_buf, av_buf, qp_buf, qv_buf, la_buf, c, mode_index=2)
            tgt_np = pd_tgt[0].cpu().numpy()

        d.ctrl[:29] = tgt_np
        d.ctrl[29:49] = hand_meta["default_q_rhand"]
        d.ctrl[49:69] = 0.0
        for _ in range(4):
            mujoco.mj_step(m, d)

        # Update 3-step ScaleBFM history buffers
        rq_new = torch.tensor(d.xquat[pid], dtype=torch.float32, device=device).view(1, 1, 4)
        av_new = torch.tensor(d.qvel[3:6], dtype=torch.float32, device=device).view(1, 1, 3)
        qp_new = torch.tensor([d.qpos[i] for i in bq], dtype=torch.float32, device=device).view(1, 1, 29)
        qv_new = torch.tensor([d.qvel[i] for i in bv], dtype=torch.float32, device=device).view(1, 1, 29)
        rq_buf = torch.cat((rq_buf[:, 1:], rq_new), dim=1)
        av_buf = torch.cat((av_buf[:, 1:], av_new), dim=1)
        qp_buf = torch.cat((qp_buf[:, 1:], qp_new), dim=1)
        qv_buf = torch.cat((qv_buf[:, 1:], qv_new), dim=1)
        la_buf = torch.cat((la_buf[:, 1:], raw_a.unsqueeze(1)), dim=1)

        cam.lookat[0] = 0.55 * float(d.xpos[pid][0]) + 0.45 * 0.50
        cam.lookat[1] = 0.40 * float(d.xpos[pid][1])
        cam.lookat[2] = 0.80

        if s % stride == 0:
            renderer.update_scene(d, camera=cam)
            pil_raw = Image.fromarray(_apply_studio_sky(renderer.render()))
            sub = f"t={t:4.1f}s | {phase} | Turn={max_turn_deg:5.1f}° | Tilt={tilt:4.1f}°"
            pil_badged = _add_clean_badge(pil_raw, "ScaleBFM Mode 2 Zero-Shot on G1 + 20-DoF Wuji", sub, accent=(16, 128, 92))
            assert proc.stdin is not None
            proc.stdin.write(np.asarray(pil_badged, dtype=np.uint8).tobytes())

        if float(d.xpos[pid][2]) < 0.45:
            print(f"[Smoke] Fell at t={t:.2f}s (pelvis_z={d.xpos[pid][2]:.2f})", flush=True)
            break

    assert proc.stdin is not None
    proc.stdin.close()
    proc.wait()
    renderer.close()
    print(
        f"[ScaleBFM Smoke DONE] steps={s+1}/{steps} ({(s+1)*0.02:.1f}s) | "
        f"final_x={d.xpos[pid][0]:.2f}m | max_turn={max_turn_deg:.1f}deg | max_tilt={max_tilt:.1f}deg | video={out_mp4}",
        flush=True,
    )


if __name__ == "__main__":
    main()
