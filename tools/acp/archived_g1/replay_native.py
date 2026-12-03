"""Bounded native DLIO replay, restricted to loopback ROS domain 78.

No relay/IPC, sensor drivers, bridge, Unitree interfaces or motor commands.
Original acquisition stamps are preserved. This checks native estimation only.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu, PointCloud2
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data


def run(directory, native_executable):
    output = directory/'offline-native'
    output.mkdir(exist_ok=False)
    native_log = (output/'native.log').open('w')
    player_log = (output/'player.log').open('w')
    command = [str(native_executable), '--ros-args', '--params-file', str(directory/'dlio.yaml'),
               '-r', '__node:=acp_offline_native', '-r', 'pointcloud:=/acp/livox/points_checked',
               '-r', 'imu:=/acp/livox/imu_si']
    for topic in ('odom', 'pose', 'path', 'kf_pose', 'kf_cloud', 'deskewed'):
        command += ['-r', topic+':=/offline/native/'+topic]
    native = subprocess.Popen(command, stdout=native_log, stderr=subprocess.STDOUT, start_new_session=True)
    node = Node('acp_offline_observer')
    poses, counts = [], dict(cloud=0, imu=0, registered=0)
    def count(kind):
        def callback(msg):
            counts[kind] += 1
        return callback
    def pose(msg):
        p, q, v = msg.pose.pose.position, msg.pose.pose.orientation, msg.twist.twist.linear
        poses.append((msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9,
                      p.x, p.y, p.z, q.w, q.x, q.y, q.z, v.x, v.y, v.z))
    node.create_subscription(Odometry, '/offline/native/odom', pose, 100)
    node.create_subscription(PointCloud2, '/offline/native/deskewed', count('registered'), qos_profile_sensor_data)
    node.create_subscription(PointCloud2, '/acp/livox/points_checked', count('cloud'), qos_profile_sensor_data)
    node.create_subscription(Imu, '/acp/livox/imu_si', count('imu'), qos_profile_sensor_data)
    player, result = None, dict(hardware_started=False, motor_control_started=False,
                                ros_domain=78, timestamps_rewritten=False,
                                uses_acp_relay=False, input_directory=str(directory))
    try:
        then = time.monotonic()
        while time.monotonic()-then < 3:
            rclpy.spin_once(node, timeout_sec=.05)
        player = subprocess.Popen(['ros2', 'bag', 'play', str(directory/'bag'), '--rate', '1.0',
                                   '--qos-profile-overrides-path', str(directory/'record_qos.yaml'),
                                   '--topics', '/acp/livox/points_checked', '/acp/livox/imu_si'],
                                  stdout=player_log, stderr=subprocess.STDOUT, start_new_session=True)
        started = time.monotonic()
        ended = None
        while time.monotonic()-started < 125:
            rclpy.spin_once(node, timeout_sec=.005)
            if native.poll() is not None:
                raise RuntimeError('Native estimator exited unexpectedly: '+str(native.returncode))
            if player.poll() is not None:
                ended = ended or time.monotonic()
                if time.monotonic()-ended > .3:
                    break
        else:
            raise RuntimeError('Bounded replay timed out')
        if player.returncode != 0 or len(poses) < 100:
            raise RuntimeError('Insufficient replay output or player failed')
        a = np.asarray(poses)
        # PoseGate explicitly ignores repeats of the same acquisition stamp.
        distinct = np.r_[True, np.diff(a[:, 0]) != 0]
        p = a[distinct]
        dt, dp = np.diff(p[:, 0]), np.linalg.norm(np.diff(p[:, 1:4], axis=0), axis=1)
        q = p[:, 4:8]/np.linalg.norm(p[:, 4:8], axis=1)[:, None]
        angle = 2*np.arccos(np.clip(np.abs(np.sum(q[1:]*q[:-1], axis=1)), 0, 1))
        bad = (dt<0)|(dt>.5)|(dp>.03+3*dt)|(angle>.05+8*dt)
        indices = np.flatnonzero(bad)
        result.update(completed=True, input_counts=counts, odom_messages=len(a),
                      duplicate_stamps=int((~distinct).sum()),
                      pose_span_s=float(p[-1, 0]-p[0, 0]),
                      position_range_m=np.ptp(p[:, 1:4], axis=0).tolist(),
                      maximum_step_m=float(dp.max()), maximum_step_angle_rad=float(angle.max()),
                      gate_violations=int(bad.sum()),
                      first_fault=(dict(stamp=float(p[indices[0]+1, 0]), dt=float(dt[indices[0]]),
                                        translation_m=float(dp[indices[0]]), angle_rad=float(angle[indices[0]]))
                                   if len(indices) else None))
        np.savez_compressed(output/'poses.npz', poses=a)
    except Exception as error:
        result.update(completed=False, error=str(error), counts=counts, odom_messages=len(poses))
    finally:
        for process in (player, native):
            if process is not None and process.poll() is None:
                os.killpg(process.pid, signal.SIGINT)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait(timeout=5)
        node.destroy_node()
        native_log.close()
        player_log.close()
        (output/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native', required=True, type=Path)
    parser.add_argument('directories', nargs='+', type=Path)
    args = parser.parse_args()
    if os.environ.get('ROS_DOMAIN_ID') != '78' or os.environ.get('ROS_LOCALHOST_ONLY') != '1':
        parser.error('Restricted to ROS_DOMAIN_ID=78 ROS_LOCALHOST_ONLY=1')
    if len(args.directories) > 2:
        parser.error('At most two recordings per diagnostic run')
    rclpy.init()
    try:
        for directory in args.directories:
            run(directory.resolve(), args.native.resolve())
    finally:
        rclpy.shutdown()
