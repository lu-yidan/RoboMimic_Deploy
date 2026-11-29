"""SuperCoorDex FSM policy for Unitree G1 (29-DoF) + Wuji Right Dexterous Hand (20-DoF).

Runs a single self-contained ONNX model (ObsNormalizer + CoordResidualActor + Frozen Body/Hand VAE Decoders)
at 50–60 Hz on CPU or Jetson Orin (<1 ms/step) with built-in Sim-to-Real safety guards:
  - Slew-rate clamping on body joint targets
  - Automatic torso tilt guard (>35 deg -> PASSIVE damping mode)
  - Optional tactile-free mode (zeroed fingertip_forces for hands without calibrated force sensors)
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent.parent.absolute()))

import numpy as np
import onnxruntime as ort
import yaml

from FSM.FSMState import FSMState
from common.ctrlcomp import PolicyOutput, StateAndCmd
from common.utils import FSMCommand, FSMStateName


def _quat_to_mat(q: np.ndarray) -> np.ndarray:
    """Convert [w, x, y, z] quaternion to 3x3 rotation matrix."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    n = np.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-8:
        return np.eye(3, dtype=np.float32)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )


def _rot6d_cols(R: np.ndarray) -> np.ndarray:
    """First two columns flattened row-major -> (6,), matching mjlab matrix_from_quat[..., :2]."""
    return R[:, :2].reshape(6).astype(np.float32)


def _pose9_in_frame(p_w: np.ndarray, R_w: np.ndarray, p_ref: np.ndarray, R_ref: np.ndarray) -> np.ndarray:
    p_rel = R_ref.T @ (p_w - p_ref)
    R_rel = R_ref.T @ R_w
    return np.concatenate([p_rel.astype(np.float32), _rot6d_cols(R_rel)], axis=0)


class SuperCoorDex(FSMState):
    """Self-contained ONNX SuperCoorDex whole-body loco-manipulation FSM state."""

    def __init__(
        self,
        state_cmd: StateAndCmd,
        policy_output: PolicyOutput,
        config_file: str = "supercoordex.yaml",
    ):
        super().__init__()
        self.state_cmd = state_cmd
        self.policy_output = policy_output
        self.name = FSMStateName.SKILL_SUPERCOORDEX
        self.name_str = "skill_supercoordex"

        current_dir = os.path.dirname(os.path.abspath(__file__))
        cfg_path = os.path.join(current_dir, "config", config_file)
        with open(cfg_path, "r") as f:
            self.cfg = yaml.safe_load(f)

        onnx_path = self.cfg["onnx_path"]
        if not os.path.isabs(onnx_path):
            onnx_path = os.path.join(current_dir, "model", onnx_path)
        meta_path = os.path.splitext(onnx_path)[0] + ".meta.json"

        self.onnx_path = onnx_path
        self.meta_path = meta_path
        self.sess: ort.InferenceSession | None = None
        self.meta: dict = {}

        if os.path.isfile(onnx_path) and os.path.isfile(meta_path):
            self._load_model(onnx_path, meta_path)
        else:
            print(f"[SuperCoorDex] Model not found yet at {onnx_path}; call load_model() before run().")

        self.control_dt = float(self.cfg.get("control_dt", self.meta.get("control_dt", 1.0 / 60.0)))
        self.tactile_free = bool(self.cfg.get("tactile_free", self.meta.get("tactile_free", True)))
        self.max_body_slew_rad = float(self.cfg.get("max_body_slew_rad", 0.35))
        self.max_tilt_deg = float(self.cfg.get("max_tilt_deg", 38.0))
        self.stage_approach_dist = float(self.cfg.get("stage_approach_dist", 0.60))
        self.stage_lift_thresh = float(self.cfg.get("stage_lift_thresh", 0.10))
        self.stage_hand_prep_z_offset = float(self.cfg.get("stage_hand_prep_z_offset", 0.16))

        self.target_table_pos_w = np.array(self.cfg.get("target_table_pos_w", [-1.5, 0.0, 0.635]), dtype=np.float32)
        self.target_region_pos_w = np.array(self.cfg.get("target_region_pos_w", [-1.3, 0.0, 0.65]), dtype=np.float32)

        self._reset_buffers()

    def _load_model(self, onnx_path: str, meta_path: str) -> None:
        with open(meta_path, "r") as f:
            self.meta = json.load(f)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])
        self.default_q_body = np.array(self.meta["default_q_body"], dtype=np.float32)
        self.default_q_rhand = np.array(self.meta["default_q_rhand"], dtype=np.float32)
        self.kp_body = np.array(self.meta["kp_body"], dtype=np.float32)
        self.kd_body = np.array(self.meta["kd_body"], dtype=np.float32)
        self.kp_hand = np.array(self.meta["kp_hand"], dtype=np.float32)
        self.kd_hand = np.array(self.meta["kd_hand"], dtype=np.float32)
        self.body_hist_len = int(self.meta["body_hist_len"])
        self.body_include_lin_vel = bool(self.meta["body_include_lin_vel"])
        self.stage_dim = int(self.meta["stage_dim"])
        self.obj_init_z = float(self.meta["obj_init_z"])

    def _reset_buffers(self) -> None:
        self.stage_id = 0
        self.last_body_act = np.zeros(29, dtype=np.float32)
        self.last_hand_act = np.zeros(20, dtype=np.float32)
        self.last_latent = np.zeros(28, dtype=np.float32)
        self.hand_prev_targets = (
            self.default_q_rhand.copy() if hasattr(self, "default_q_rhand") else np.zeros(20, dtype=np.float32)
        )
        self.prev_body_target = (
            self.default_q_body.copy() if hasattr(self, "default_q_body") else np.zeros(29, dtype=np.float32)
        )
        self.body_hist = None
        self.tilt_triggered = False

    def _build_body_frame(self) -> np.ndarray:
        q_b = np.asarray(self.state_cmd.q[:29], dtype=np.float32) - self.default_q_body
        dq_b = np.asarray(self.state_cmd.dq[:29], dtype=np.float32)
        ang_b = np.asarray(self.state_cmd.ang_vel[:3], dtype=np.float32)
        if self.body_include_lin_vel:
            lin_b = np.asarray(self.state_cmd.root_lin_vel_b[:3], dtype=np.float32)
            return np.concatenate([lin_b, ang_b, q_b, dq_b, self.last_body_act], axis=0)
        return np.concatenate([ang_b, q_b, dq_b, self.last_body_act], axis=0)

    def _flatten_body_hist_term_major(self) -> np.ndarray:
        """Flatten [H, F] body history using exact CoorDex term-major ordering."""
        hist = self.body_hist  # [H, F]
        lin_end = 3 if self.body_include_lin_vel else 0
        ang_end = lin_end + 3
        jpos_end = ang_end + 29
        jvel_end = jpos_end + 29
        parts = []
        if self.body_include_lin_vel:
            parts.append(hist[:, :lin_end].reshape(-1))
        parts.extend(
            [
                hist[:, lin_end:ang_end].reshape(-1),
                hist[:, ang_end:jpos_end].reshape(-1),
                hist[:, jpos_end:jvel_end].reshape(-1),
                hist[:, jvel_end:].reshape(-1),
            ]
        )
        return np.concatenate(parts, axis=0)[None, :].astype(np.float32)

    def _update_stage(self) -> None:
        p_r = np.asarray(self.state_cmd.pelvis_pos_w, dtype=np.float32)
        p_o = np.asarray(self.state_cmd.obj_pos_w, dtype=np.float32)
        p_palm = np.asarray(self.state_cmd.palm_pos_w, dtype=np.float32)
        dist_xy = float(np.linalg.norm(p_r[:2] - p_o[:2]))
        lift = float(p_o[2] - self.obj_init_z)
        hand_z_ok = float(p_palm[2]) <= (self.obj_init_z + self.stage_hand_prep_z_offset)
        hand_open = float(np.mean(np.abs(np.asarray(self.state_cmd.rhand_q, dtype=np.float32) - self.default_q_rhand) < 0.5)) >= 0.5
        if self.stage_id == 0 and dist_xy < self.stage_approach_dist and hand_z_ok and hand_open:
            self.stage_id = 1
        if self.stage_id == 1 and lift > self.stage_lift_thresh:
            self.stage_id = 2

    def enter(self) -> None:
        self._reset_buffers()
        if hasattr(self, "default_q_body"):
            self.prev_body_target = np.asarray(self.state_cmd.q[:29], dtype=np.float32).copy()
            f0 = self._build_body_frame()
            self.body_hist = np.tile(f0[None, :], (self.body_hist_len, 1))
            self.policy_output.kps[:29] = self.kp_body
            self.policy_output.kds[:29] = self.kd_body
            self.policy_output.rhand_kps[:] = self.kp_hand
            self.policy_output.rhand_kds[:] = self.kd_hand

    def run(self) -> None:
        if self.sess is None:
            return
        R_r = _quat_to_mat(self.state_cmd.pelvis_quat_w)
        # Hardware safety guard: torso/pelvis tilt angle
        up_z = float(R_r[2, 2])
        tilt_deg = float(np.degrees(np.arccos(np.clip(up_z, -1.0, 1.0))))
        if tilt_deg > self.max_tilt_deg:
            self.tilt_triggered = True
            return

        self._update_stage()
        frame = self._build_body_frame()
        if self.body_hist is None:
            self.body_hist = np.tile(frame[None, :], (self.body_hist_len, 1))
        else:
            self.body_hist = np.concatenate([self.body_hist[1:], frame[None, :]], axis=0)
        body_hist_flat = self._flatten_body_hist_term_major()

        # Right hand 66D proprio
        R_palm = _quat_to_mat(self.state_cmd.palm_quat_w)
        wrist_lin_b = (R_palm.T @ np.asarray(self.state_cmd.palm_lin_vel_w, dtype=np.float32)).astype(np.float32)
        wrist_ang_b = (R_palm.T @ np.asarray(self.state_cmd.palm_ang_vel_w, dtype=np.float32)).astype(np.float32)
        q_h_rel = np.asarray(self.state_cmd.rhand_q, dtype=np.float32) - self.default_q_rhand
        dq_h = np.asarray(self.state_cmd.rhand_dq, dtype=np.float32)
        hand_proprio = np.concatenate([wrist_lin_b, wrist_ang_b, q_h_rel, dq_h, self.last_hand_act], axis=0)[None, :]

        stage_oh = np.zeros((1, self.stage_dim), dtype=np.float32)
        stage_oh[0, min(self.stage_id, self.stage_dim - 1)] = 1.0

        proj_g = (R_r.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32))[None, :]
        tip_f = (
            np.zeros((1, 15), dtype=np.float32)
            if self.tactile_free
            else np.asarray(self.state_cmd.fingertip_forces, dtype=np.float32).reshape(1, 15)
        )

        p_r = np.asarray(self.state_cmd.pelvis_pos_w, dtype=np.float32)
        p_o = np.asarray(self.state_cmd.obj_pos_w, dtype=np.float32)
        R_o = _quat_to_mat(self.state_cmd.obj_quat_w)
        p_t = np.asarray(self.state_cmd.table_pos_w, dtype=np.float32)
        R_t = _quat_to_mat(self.state_cmd.table_quat_w)
        p_palm = np.asarray(self.state_cmd.palm_pos_w, dtype=np.float32)

        cube_pose_9 = _pose9_in_frame(p_o, R_o, p_r, R_r)
        tbl_pose_9 = _pose9_in_frame(p_t, R_t, p_r, R_r)
        eye3 = np.eye(3, dtype=np.float32)
        tt_pose_9 = _pose9_in_frame(self.target_table_pos_w, eye3, p_r, R_r)
        tr_pose_9 = _pose9_in_frame(self.target_region_pos_w, eye3, p_r, R_r)
        cube_in_hand_9 = _pose9_in_frame(p_o, R_o, p_palm, R_palm)
        poses_45 = np.concatenate([cube_pose_9, tbl_pose_9, tt_pose_9, tr_pose_9, cube_in_hand_9], axis=0)[None, :]

        feeds = {
            "stage_oh": stage_oh,
            "proj_gravity": proj_g,
            "body_hist_flat": body_hist_flat,
            "hand_proprio": hand_proprio.astype(np.float32),
            "last_latent": self.last_latent[None, :].astype(np.float32),
            "fingertip_forces": tip_f,
            "obj_table_poses": poses_45.astype(np.float32),
            "hand_prev_targets": self.hand_prev_targets[None, :].astype(np.float32),
        }
        body_q, hand_q, body_act, hand_act_eff, latent_out = self.sess.run(None, feeds)

        # Slew-rate safety clamp on real G1 body joint targets
        target_b = body_q[0].astype(np.float32)
        if self.max_body_slew_rad > 0.0:
            delta = np.clip(target_b - self.prev_body_target, -self.max_body_slew_rad, self.max_body_slew_rad)
            target_b = self.prev_body_target + delta
        self.prev_body_target = target_b.copy()

        self.last_body_act = body_act[0].astype(np.float32)
        self.last_hand_act = hand_act_eff[0].astype(np.float32)
        self.last_latent = latent_out[0].astype(np.float32)
        self.hand_prev_targets = hand_q[0].astype(np.float32)

        self.policy_output.actions[:29] = target_b
        self.policy_output.kps[:29] = self.kp_body
        self.policy_output.kds[:29] = self.kd_body
        self.policy_output.rhand_actions[:] = self.hand_prev_targets
        self.policy_output.rhand_kps[:] = self.kp_hand
        self.policy_output.rhand_kds[:] = self.kd_hand

    def exit(self) -> None:
        pass

    def checkChange(self) -> FSMStateName:
        if self.tilt_triggered or self.state_cmd.skill_cmd == FSMCommand.PASSIVE:
            self.state_cmd.skill_cmd = FSMCommand.INVALID
            return FSMStateName.PASSIVE
        if self.state_cmd.skill_cmd == FSMCommand.LOCO:
            self.state_cmd.skill_cmd = FSMCommand.INVALID
            return FSMStateName.LOCOMODE
        return FSMStateName.SKILL_SUPERCOORDEX
