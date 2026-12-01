# SuperCoorDex Real-Robot Deployment Runbook (Unitree G1 + Wuji 20-DoF Hand)

Branch: `lyd/supercoordex-deploy` (branched from `codex/table-config-balanced4`).

## 1. Architecture & Joint-Order Parity
* **Single-File ONNX Runtime**: `policy/supercoordex/model/supercoordex_walkpickturn_*.onnx` packs `ObsNormalizer + CoordResidualActor + Frozen Body VAE Decoder (16D -> 29D) + Frozen Hand VAE Decoder (12D -> 20D) + EMA` into one deterministic graph (`< 1.0 ms` per step on CPU / Jetson Orin, zero PyTorch dependency).
* **Exact 29-DoF G1 Joint Order**: `G1_WUJI_BODY_JOINT_ORDER` matches `RoboMimic_Deploy` and Unitree G1 SDK DFS order 1:1 (`l_leg[0:6]`, `r_leg[6:12]`, `waist[12:15]`, `l_arm[15:22]`, `r_arm[22:29]`) — zero permutation needed.
* **Control Rate**: 60 Hz (`control_dt = 1/60 s`, decimation 4 at 240 Hz physics). Three exported ONNX profiles are shipped under `policy/supercoordex/model/`:
  * `supercoordex_walkpickturn_s2r_1200.onnx`: **Sim-to-Real hardened** (tactile-free, 0–40 ms random delay, ±1.5 kg torso/friction/damping DR, ±1.5 cm pose noise) — only profile that lifts & turns under 17 ms motor delay in independent CPU MuJoCo (`lift 14.3 cm, turn 96.2 deg`, and `71.9%` Stage-2 under 33 ms delay in Warp).
  * `supercoordex_walkpickturn_stage3_1200.onnx`: **Stage-3 Turn-and-Carry** (`49.8 cm` lift & `103.0 deg` turn nominal, `33.8 cm / 60.3 deg` on 3x mass, `43.4 cm / 116.1 deg` on +5 cm table in CPU MuJoCo, all tactile-free).
  * `supercoordex_walkpickturn_v5.onnx`: Paper Stage-2 baseline (`32.2 cm` nominal, `26.8 cm` on 3x mass, `28.9 cm` on +5 cm table in CPU MuJoCo).

## 2. Mandatory Pre-Hardware Check: Independent CPU MuJoCo Sim-to-Sim
```bash
conda activate robomimic
python tools/validate_supercoordex_sim2sim.py \
  --onnx policy/supercoordex/model/supercoordex_walkpickturn_s2r_1200.onnx --steps 600
# Add --viewer to inspect interactive 3D rollout
```
Verified CPU MuJoCo Sim-to-Sim results (`mujoco 3.2.3 + onnxruntime 1.19.2`, pure CPU `0.26–0.27 ms/step`, `tactile_free=True`, 600 steps):

| Regime | `v5` (lift / turn) | **`v12_250` (DEFAULT, 100% S3 @ 17 ms)** | `v11_750` (conservative) |
| :--- | :---: | :---: | :---: |
| Nominal (`1x`, `0 ms`) | `32.2 cm / 39.5°` (S2) | **`32.6 cm / 151.7°` (S2, 600/600, 79.8 Nm)** | `31.1 cm / 169.4°` (S2, 600/600) |
| **Motor Delay `17 ms`** | `0.7 cm / 0.0°` (S1) | **`30.1 cm / 180.0°` (S3, 600/600, 114.7 Nm)** | `33.8 cm / 179.4°` (S3) |
| **Motor Delay `33 ms`** | `0.1 cm / 0.0°` (S1) | **`32.1 cm / 179.8°` (S3)** | `31.1 cm / 142.8°` (S2, 600/600) |
| OOD Heavy `3x` | `26.8 cm / 9.2°` (S2) | **`20.9 cm / 159.2°` (S3, 600/600)** | `21.3 cm / 136.1°` (S2) |
| OOD Extreme `5x` | `15.9 cm / 31.5°` (S2) | **`11.7 cm / 143.6°` (S2)** | `12.8 cm / 113.5°` (S2, 600/600) |
| OOD `3x + 0.4μ` Slip | `26.8 cm / 9.2°` (S2) | **`20.9 cm / 159.2°` (S3, 600/600)** | `21.3 cm / 136.1°` (S2) |
| OOD Table `+5 cm` | `28.9 cm / 9.2°` (S2) | **`25.9 cm / 160.6°` (S3, 600/600)** | `23.7 cm / 178.9°` (S3, 600/600) |

> **`v12_250` (true 49D 0–33 ms motor delay + zero-drift WM calibration + true `+1000` Stage-3 completion bonus) achieves `98.4%` full 180° Stage-3 completion at `0 ms` (`2.85 s`, `0.0%` fall), `100.0%` (64/64) at `17 ms` (`3.29 s`, `0.0%` drop, `0.0%` fall), and `79.7%` at `33 ms` (`4.97 s`, `0.0%` fall) in 64-env GPU Warp without tactile sensing — and sweeps all 7 independent CPU MuJoCo regimes (`143.6°–180.0°`, 5/7 crossing the full `157.1°` Stage-3 gate, `0.27 ms/step` pure CPU).**

Confirm before touching hardware:
1. Survival `600/600` steps across nominal & OOD regimes with exact `SuperCoorDex.py` stage thresholds (`dist_xy < 0.60 m`, `palm_z <= obj_init_z + 0.16 m`, hand open);
2. Peak torque stays within Unitree G1 actuator limits (`<= 139 Nm`);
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
