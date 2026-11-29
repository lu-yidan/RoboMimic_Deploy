# SuperCoorDex Real-Robot Deployment Runbook (Unitree G1 + Wuji 20-DoF Hand)

Branch: `lyd/supercoordex-deploy` (branched from `codex/table-config-balanced4`).

## 1. Architecture & Joint-Order Parity
* **Single-File ONNX Runtime**: `policy/supercoordex/model/supercoordex_walkpickturn_*.onnx` packs `ObsNormalizer + CoordResidualActor + Frozen Body VAE Decoder (16D -> 29D) + Frozen Hand VAE Decoder (12D -> 20D) + EMA` into one deterministic graph (`< 1.0 ms` per step on CPU / Jetson Orin, zero PyTorch dependency).
* **Exact 29-DoF G1 Joint Order**: `G1_WUJI_BODY_JOINT_ORDER` matches `RoboMimic_Deploy` and Unitree G1 SDK DFS order 1:1 (`l_leg[0:6]`, `r_leg[6:12]`, `waist[12:15]`, `l_arm[15:22]`, `r_arm[22:29]`) — zero permutation needed.
* **Control Rate**: 60 Hz (`control_dt = 1/60 s`, decimation 4 at 240 Hz physics). On hardware running 50 Hz, use the Sim-to-Real hardened checkpoint (`scx_v6_sim2real_hardened_1200`) trained with `0–40 ms` random action delay, tactile-free masking, and `±1.5 cm` object pose noise.

## 2. Mandatory Pre-Hardware Check: Independent CPU MuJoCo Sim-to-Sim
```bash
conda activate robomimic
python tools/validate_supercoordex_sim2sim.py \
  --onnx policy/supercoordex/model/supercoordex_walkpickturn_v5.onnx
# Add --viewer to inspect interactive 3D rollout
```
Confirm before touching hardware:
1. Survival `400/400` steps across `0 ms`, `17 ms`, and `33 ms` action delay;
2. Peak torque stays within Unitree G1 actuator limits;
3. Clean grasp & high-clearance lift under `tactile_free=True`.

## 3. Real-Robot Sensor & Interface Wiring
| Signal | Source on Real G1 + Wuji | `StateAndCmd` Field |
| :--- | :--- | :--- |
| Pelvis IMU + 29 body joints | `unitree_sdk2py` (`rt/lowstate`) | `q[:29], dq[:29], ang_vel, pelvis_quat_w` |
| 20 Wuji right-hand joints | Wuji Hand CAN/Ethernet SDK (50–60 Hz) | `rhand_q[:20], rhand_dq[:20]` |
| Object & table 6D pose | **Option A (Recommended)**: OptiTrack/Nokov mocap -> DDS `rt/target_state`<br>**Option B (Vision-only)**: Chest RGB-D + FoundationPose + G1 FK | `obj_pos_w, obj_quat_w, table_pos_w, table_quat_w` |
| Right palm pose & twist | G1 onboard FK (`pinocchio` / `mujoco`) from `q[:29]` + pelvis pose | `palm_pos_w, palm_quat_w, palm_lin_vel_w, palm_ang_vel_w` |
| Fingertip forces (15D) | Disabled when `tactile_free: true` in `supercoordex.yaml` | `fingertip_forces` (zeros) |

## 4. Staged Real-Hardware Bringup Checklist (Safety First)
1. **Gantry Suspension Check**: Suspend G1 in gantry; enter `FIXEDPOSE`, then trigger `SKILL_SUPERCOORDEX` with low PD scale (`0.5x`) and verify sign/direction of all 29 G1 joints and 20 Wuji finger joints.
2. **Tabletop Grasp Only (Stage 1)**: Stand G1 in front of the workstation (`0.45 m` from cube), lock `stage_id = 1`, verify antipodal Wuji thumb-finger closure and lift clearance without stepping.
3. **Full Walk-Pick-Turn + OOD Demo**:
   * Trial 1: Nominal 200 g cube;
   * Trial 2: OOD heavy payload (600 g – 1.0 kg) / low-friction surface / `±5 cm` table height;
   * Built-in guards in `SuperCoorDex.py`: body slew-rate clamp (`max_body_slew_rad`), auto-`PASSIVE` damping trigger if pelvis tilt exceeds `max_tilt_deg` (`40 deg`), and hardware E-stop on remote controller (`L1 + R1`).
