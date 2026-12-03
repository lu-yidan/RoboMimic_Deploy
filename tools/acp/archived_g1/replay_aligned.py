"""Offline captured-state replay through actual ACP bundle, no DDS/motor I/O."""
import argparse
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', required=True, type=Path)
    parser.add_argument('--bundle', required=True, type=Path)
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo.resolve()))
    from bridge.python.policy_runtime import PolicyRuntime
    from common.ctrlcomp import StateAndCmd, PolicyOutput
    from common.utils import FSMStateName
    from policy.acp.ACP import ACP
    from policy.acp.robot_history import RobotHistory
    from policy.acp.state_ipc import StateSample
    from policy.acp.terrain import flat_grid
    with np.load(args.data) as data:
        timing, snapshots = data['timing'], data['state_samples']
    assert len(timing) == len(snapshots), 'Probe must have a direct snapshot for every row'
    names = yaml.safe_load((args.repo/'policy/php_parkour/config/php.yaml').read_text())['joint_names']
    config = dict(enabled=True, model_dir=str(args.bundle), max_age_s=.15,
                  max_sync_skew_s=.04, real=dict(enabled=True, frame_id='acp_odom'))
    r = PolicyRuntime.__new__(PolicyRuntime)
    r.acp_enabled, r.acp_config, r.connect = True, config, False
    r.state_cmd, r.policy_output = StateAndCmd(29), PolicyOutput(29)
    policy = ACP(r.state_cmd, r.policy_output, config, names)
    policy.warmup()
    policy.target = np.array([.1747288554906845, -.14550451934337616])
    policy.heading = -.5710006285269154
    r.FSM_controller = SimpleNamespace(acp_policy=policy, cur_policy=policy)
    r._acp_robot_history = RobotHistory()
    r._logger = r._acp_error = r._acp_goal_reader = None
    r._acp_effort_limits = policy.effort_limits
    sample = StateSample()
    r.acp_source = SimpleNamespace(latest=lambda: sample)
    failures, traces, timing_ready = [], [], []
    policy.enter()
    for row, values in zip(timing, snapshots):
        frame_start = time.perf_counter()
        now = lambda: row[0]+time.perf_counter()-frame_start
        state = SimpleNamespace(tick=int(row[2]), q=values[1:30], dq=values[30:59],
                                imu_quat_wxyz=values[59:63], imu_gyro=values[63:66],
                                remote_raw=bytes(24), _local_received_monotonic=row[3])
        sample = StateSample(values[66:69], values[69:73],
                             flat_grid(values[68], -1.1641669371335335),
                             row[6], row[6], row[6], int(row[8]), 'acp_odom', '')
        with patch('time.monotonic', side_effect=now):
            r._acp_tick_time = row[4]
            r._apply_robot_state(state)
            r._apply_acp_state(state)
            timing_ready.append(bool(r.state_cmd.acp_pose_valid))
            if not r.state_cmd.acp_pose_valid:
                failures.append(dict(time=float(row[0]), error=r._acp_error))
                continue
            policy.run()
            if policy.failed:
                failures.append(dict(time=float(row[0]), error=policy.last_error))
                args.output.mkdir(parents=True, exist_ok=True)
                np.savez(args.output/'failed_input.npz', obs=policy.last_observation)
                raise RuntimeError('First inference failure: '+str(policy.last_error))
            problem = policy.error()
            if problem:
                failures.append(dict(time=float(row[0]), error=problem))
                continue
            assert not r._guard_acp_output()
            s, out = r.state_cmd, r.policy_output
            torque = out.kps*(out.actions-s.q)-out.kds*s.dq
            assert np.all(np.abs(torque) <= policy.effort_limits+1e-3)
            traces.append(dict(obs=policy.last_observation[0].copy(), actions=policy.last_raw_action.copy(),
                               contacts=policy.contacts[0].copy(), occupancy=policy.occupancy[0].copy(),
                               q_des=out.actions.copy(), aligned_q=s.acp_joint_pos.copy(), current_q=s.q.copy(),
                               skew_ms=abs(s.acp_robot_time-s.acp_pose_time)*1000,
                               inference_ms=policy.last_inference_ms,
                               pose_age_ms=(now()-s.acp_pose_time)*1000))
    assert traces
    arrays = {k:np.asarray([frame[k] for frame in traces]) for k in traces[0]}
    assert all(np.isfinite(a).all() for a in arrays.values())
    result = dict(offline_only=True, motor_publishers_created=False, hardware_started=False,
                  policy_sha256=policy.manifest['policy_sha256'], input_frames=len(timing),
                  timing_ready_frames=int(sum(timing_ready)), successful_inference_frames=len(traces),
                  failures=failures[:10], failure_count=len(failures),
                  max_sync_skew_ms=float(arrays['skew_ms'].max()),
                  inference_ms_p50_p99_max=np.percentile(arrays['inference_ms'],[50,99,100]).tolist(),
                  pose_age_ms_p50_p99_max=np.percentile(arrays['pose_age_ms'],[50,99,100]).tolist(),
                  all_outputs_finite=True, pd_torque_bounded_using_latest_state=True,
                  observation_shape=list(arrays['obs'].shape), real_fsm_entry_tested=False,
                  physical_closed_loop_tested=False)
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output/'trace.npz', **arrays)
    (args.output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
