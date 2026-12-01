"""Standalone CPU MuJoCo Sim-to-Sim Validator for SuperCoorDex ONNX Policy (Unitree G1 + 20-DoF Wuji Hand).

Runs an independent standard CPU MuJoCo physics simulation (distinct from GPU MuJoCo Warp training)
and executes the exported ONNX SuperCoorDex FSM policy across nominal, action-delay (20–40 ms),
tactile-free, and OOD mass / table-height regimes.

Usage:
  /home/d080/miniconda3/envs/robomimic/bin/python tools/validate_supercoordex_sim2sim.py \
    --onnx policy/supercoordex/model/supercoordex_walkpickturn_v5.onnx \
    --mjcf /home/d080/workspace/mjlab-coordex/src/mjlab/asset_zoo/robots/unitree_g1_wuji/xmls/g1_wuji.xml
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import mujoco
import numpy as np

from common.ctrlcomp import PolicyOutput, StateAndCmd
from policy.supercoordex.SuperCoorDex import SuperCoorDex


def build_walkpickturn_cpu_model(
    robot_xml: str,
    meta: dict,
    mass_scale: float = 1.0,
    friction_scale: float = 1.0,
    table_dz: float = 0.0,
    obj_shape: str = "box",
    obj_size: tuple[float, float, float] = (0.02, 0.02, 0.02),
    obj_rgba: tuple[float, float, float, float] = (0.85, 0.25, 0.20, 1.0),
    add_target_table: bool = False,
) -> mujoco.MjModel:
    """Attach floor, static source table, dynamic 4cm cube, and exact implicit position actuators via MjSpec."""
    try:
        spec = mujoco.MjSpec.from_file(robot_xml)
    except TypeError:
        spec = mujoco.MjSpec()
        spec.from_file(robot_xml)

    # Add ground plane (g1_wuji.xml is robot-only)
    spec.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=(0, 0, 0.05),
        rgba=(0.22, 0.27, 0.34, 1.0),
        friction=(1.0, 0.005, 0.0001),
    )

    # Static source table matching WalkPickTurn (size 0.6 x 0.8 x 0.04 at [1.5, 0.0, 0.635 + dz])
    tbl = spec.worldbody.add_body(name="source_table", pos=(1.5, 0.0, 0.635 + table_dz))
    tbl.add_geom(
        name="table_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=(0.30, 0.40, 0.02),
        rgba=(0.65, 0.50, 0.35, 1.0),
        friction=(1.0, 0.005, 0.0001),
    )
    if add_target_table:
        ttbl = spec.worldbody.add_body(name="target_table", pos=(-0.45, 0.0, 0.635 + table_dz))
        ttbl.add_geom(
            name="target_table_geom",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(0.30, 0.40, 0.02),
            rgba=(0.24, 0.46, 0.72, 1.0),
            friction=(1.0, 0.005, 0.0001),
        )

    # Dynamic object matching WalkPickTurn (default 4cm cube, or OOD box/cylinder/sphere)
    gtype_map = {
        "box": mujoco.mjtGeom.mjGEOM_BOX,
        "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER,
        "sphere": mujoco.mjtGeom.mjGEOM_SPHERE,
    }
    gtype = gtype_map[obj_shape]
    half_h = obj_size[2] if obj_shape == "box" else (obj_size[1] if obj_shape == "cylinder" else obj_size[0])
    spawn_z = 0.655 + table_dz + half_h + 0.001
    cube = spec.worldbody.add_body(name="cube", pos=(1.3, 0.0, spawn_z))
    fj = cube.add_freejoint()
    fj.name = "cube_joint"
    cube.add_geom(
        name="cube_geom",
        type=gtype,
        size=obj_size,
        mass=0.2 * mass_scale,
        rgba=obj_rgba,
        condim=4,
        friction=(1.0 * friction_scale, 0.005, 0.0001),
    )

    # Add native implicit position actuators matching mjlab BuiltinPositionActuatorCfg 1:1
    body_jnames = meta["body_joint_names"]
    hand_jnames = meta["hand_joint_names"]
    lhand_jnames = [n.replace("right_", "left_") for n in hand_jnames]
    kp_body = meta["kp_body"]
    kd_body = meta["kd_body"]
    kp_hand = meta["kp_hand"]
    kd_hand = meta["kd_hand"]
    tau_lim_body = [
        139, 139, 88, 139, 35, 35, 139, 139, 88, 139, 35, 35, 88, 35, 35,
        25, 25, 25, 25, 25, 5, 5, 25, 25, 25, 25, 25, 5, 5,
    ]
    for jn, kp, kd, lim in zip(body_jnames, kp_body, kd_body, tau_lim_body):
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
        act.forcerange = (-float(lim), float(lim))

    for jn, kp, kd in list(zip(hand_jnames, kp_hand, kd_hand)) + list(zip(lhand_jnames, kp_hand, kd_hand)):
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
    m.opt.timestep = 1.0 / 240.0
    m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST

    # Set exact joint armatures matching Unitree G1 + Wuji Hand
    nat_freq_sq = (10.0 * 2.0 * np.pi) ** 2
    for jn, kp in zip(body_jnames, kp_body):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
        m.dof_armature[m.jnt_dofadr[jid]] = float(kp) / nat_freq_sq
    for jn in hand_jnames + lhand_jnames:
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
        m.dof_armature[m.jnt_dofadr[jid]] = 0.001
    return m


def run_episode(
    robot_xml: str,
    onnx_path: str,
    mass_scale: float = 1.0,
    friction_scale: float = 1.0,
    table_dz: float = 0.0,
    delay_steps: int = 0,
    tactile_free: bool = True,
    steps: int = 400,
    viewer: bool = False,
) -> dict:
    meta_path = str(Path(onnx_path).with_suffix(".meta.json"))
    meta = json.loads(Path(meta_path).read_text())
    m = build_walkpickturn_cpu_model(robot_xml, meta, mass_scale, friction_scale, table_dz)
    d = mujoco.MjData(m)

    state_cmd = StateAndCmd(29)
    policy_out = PolicyOutput(29)
    policy = SuperCoorDex(state_cmd, policy_out)
    policy._load_model(onnx_path, meta_path)
    policy.tactile_free = tactile_free
    policy.obj_init_z = 0.675 + table_dz

    # Resolve joint qpos/qvel indices strictly by joint name (body 29 + right hand 20 + passive left hand 20)
    body_jnames = meta["body_joint_names"]
    hand_jnames = meta["hand_joint_names"]
    lhand_jnames = [n.replace("right_", "left_") for n in hand_jnames]
    body_qpos_adr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in body_jnames]
    body_qvel_adr = [m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in body_jnames]
    hand_qpos_adr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in hand_jnames]
    hand_qvel_adr = [m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in hand_jnames]
    lhand_qpos_adr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in lhand_jnames]
    lhand_qvel_adr = [m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in lhand_jnames]

    kp_body = np.array(meta["kp_body"], dtype=np.float64)
    kd_body = np.array(meta["kd_body"], dtype=np.float64)
    kp_hand = np.array(meta["kp_hand"], dtype=np.float64)
    kd_hand = np.array(meta["kd_hand"], dtype=np.float64)
    # Unitree G1 29-DoF effort limits (Nm)
    tau_lim_body = np.array(
        [88, 139, 88, 139, 35, 35, 88, 139, 88, 139, 35, 35, 88, 35, 35,
         25, 25, 25, 25, 25, 5, 5, 25, 25, 25, 25, 25, 5, 5],
        dtype=np.float64,
    )
    tau_lim_hand = np.full(20, 3.0, dtype=np.float64)

    pelvis_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    palm_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_palm_link")
    cube_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cube")
    table_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "source_table")

    # Initialize robot at nominal standing pose (z=0.76m matching G1_WUJI_INIT_STATE)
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
        # MuJoCo freejoint qvel[0:3] = root linear vel in world frame; qvel[3:6] = root angular vel in body frame!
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

    infer_ms = []
    max_lift_cm = 0.0
    alive_steps = 0
    max_stage = 0
    max_ctrl = 0.0
    turn_entry_yaw: float | None = None
    max_turn_deg = 0.0

    def _cur_yaw() -> float:
        R_p = d.xmat[pelvis_id].reshape(3, 3)
        return float(np.arctan2(R_p[1, 0], R_p[0, 0]))

    def step_once(step_idx: int) -> bool:
        nonlocal max_lift_cm, alive_steps, max_stage, max_ctrl, turn_entry_yaw, max_turn_deg
        sync_state()
        t0 = time.perf_counter()
        policy.run()
        infer_ms.append((time.perf_counter() - t0) * 1000.0)

        delay_q.append((policy_out.actions[:29].copy(), policy_out.rhand_actions[:20].copy()))
        cmd_b, cmd_h = delay_q[0]

        d.ctrl[:29] = cmd_b
        d.ctrl[29:49] = cmd_h
        d.ctrl[49:69] = 0.0
        for _ in range(decim):
            mujoco.mj_step(m, d)
            max_ctrl = max(max_ctrl, float(np.max(np.abs(d.actuator_force[:29]))))
        lift_cm = float((d.xpos[cube_id][2] - (0.675 + table_dz)) * 100.0)
        max_lift_cm = max(max_lift_cm, lift_cm)
        max_stage = max(max_stage, int(policy.stage_id))
        if policy.stage_id >= 2:
            if turn_entry_yaw is None:
                turn_entry_yaw = _cur_yaw()
            dyaw = _cur_yaw() - turn_entry_yaw
            dyaw = float(np.arctan2(np.sin(dyaw), np.cos(dyaw)))
            max_turn_deg = max(max_turn_deg, abs(float(np.degrees(dyaw))))
        alive_steps = step_idx + 1
        pelvis_z = float(d.xpos[pelvis_id][2])
        return (pelvis_z > 0.45) and (not policy.tilt_triggered)

    if viewer:
        from mujoco import viewer as mj_viewer

        with mj_viewer.launch_passive(m, d) as v:
            for s in range(steps):
                if not v.is_running() or not step_once(s):
                    break
                v.sync()
                time.sleep(float(meta["control_dt"]))
    else:
        for s in range(steps):
            if not step_once(s):
                break

    return {
        "mass_scale": mass_scale,
        "friction_scale": friction_scale,
        "table_dz_cm": table_dz * 100.0,
        "delay_ms": delay_steps * float(meta["control_dt"]) * 1000.0,
        "tactile_free": tactile_free,
        "alive_steps": alive_steps,
        "total_steps": steps,
        "max_lift_cm": round(max_lift_cm, 1),
        "max_turn_deg": round(max_turn_deg, 1),
        "max_stage": max_stage,
        "onnx_mean_ms": round(float(np.mean(infer_ms)), 3),
        "onnx_p95_ms": round(float(np.percentile(infer_ms, 95)), 3),
        "max_torque_nm": round(max_ctrl, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="CPU MuJoCo Sim-to-Sim validation for SuperCoorDex ONNX.")
    parser.add_argument("--onnx", default="policy/supercoordex/model/supercoordex_walkpickturn_v5.onnx")
    parser.add_argument(
        "--mjcf",
        default="/home/d080/workspace/mjlab-coordex/src/mjlab/asset_zoo/robots/unitree_g1_wuji/xmls/g1_wuji.xml",
    )
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--viewer", action="store_true")
    args = parser.parse_args()

    regimes = [
        ("Nominal (1x, 0ms, tactile-free)", 1.0, 1.0, 0.0, 0, True),
        ("Delay 17ms (1x, 1-step delay)", 1.0, 1.0, 0.0, 1, True),
        ("Delay 33ms (1x, 2-step delay)", 1.0, 1.0, 0.0, 2, True),
        ("OOD Heavy 3x", 3.0, 1.0, 0.0, 0, True),
        ("OOD Extreme 5x", 5.0, 1.0, 0.0, 0, True),
        ("OOD 3x + 0.4u Slip", 3.0, 0.4, 0.0, 0, True),
        ("OOD Table +5 cm", 1.0, 1.0, 0.05, 0, True),
    ]
    if args.viewer:
        regimes = regimes[:1]

    print(f"=== CPU MuJoCo Sim-to-Sim Validation ({args.onnx}) ===")
    for name, ms, fs, dz, dl, tf in regimes:
        res = run_episode(args.mjcf, args.onnx, ms, fs, dz, dl, tf, args.steps, args.viewer)
        print(
            f"{name:32s} | alive={res['alive_steps']:3d}/{res['total_steps']} "
            f"| lift={res['max_lift_cm']:5.1f}cm | turn={res['max_turn_deg']:5.1f}deg | stage={res['max_stage']} "
            f"| ONNX={res['onnx_mean_ms']:.2f}ms (p95 {res['onnx_p95_ms']:.2f}ms) | max_tau={res['max_torque_nm']:.1f}Nm"
        )


if __name__ == "__main__":
    main()
