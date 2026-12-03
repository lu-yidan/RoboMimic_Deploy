"""Read-only floor-plane/IMU axis check from an existing Livox ROS bag."""
import json
from pathlib import Path
import sqlite3
import sys

import numpy as np
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message


def points(msg):
    fields = {f.name:f for f in msg.fields}
    dtype = np.dtype(dict(names=['x','y','z'],formats=['<f4']*3,
                          offsets=[fields[k].offset for k in ('x','y','z')],itemsize=msg.point_step))
    a = np.ndarray((msg.height,msg.width),dtype=dtype,buffer=msg.data,
                   strides=(msg.row_step,msg.point_step)).reshape(-1)
    return np.column_stack([a[k] for k in ('x','y','z')])


database, output = map(Path,sys.argv[1:])
db = sqlite3.connect(database.resolve().as_uri()+'?mode=ro',uri=True)
topics = {name:(tid,typename) for tid,name,typename in db.execute('select id,name,type from topics')}
imu_id, imu_type = topics['/livox/imu']; cloud_id, cloud_type = topics['/livox/lidar']
cls_imu,cls_cloud=get_message(imu_type),get_message(cloud_type)
accel=[]
for data, in db.execute('select data from messages where topic_id=?',(imu_id,)):
    msg=deserialize_message(data,cls_imu);a=msg.linear_acceleration;accel.append([a.x,a.y,a.z])
up=np.mean(accel,axis=0);up/=np.linalg.norm(up)
ids=[row[0] for row in db.execute('select id from messages where topic_id=? order by timestamp',(cloud_id,))]
rng=np.random.RandomState(417);results=[]
for fraction in [.2,.4,.6,.8]:
    data=db.execute('select data from messages where id=?',(ids[int(len(ids)*fraction)],)).fetchone()[0]
    xyz=points(deserialize_message(data,cls_cloud));norm=np.linalg.norm(xyz,axis=1)
    xyz=xyz[np.isfinite(xyz).all(1)&(norm>.4)&(norm<8)]
    best=None
    for _ in range(600):
        triangle=xyz[rng.choice(len(xyz),3,replace=False)];normal=np.cross(triangle[1]-triangle[0],triangle[2]-triangle[0]);n=np.linalg.norm(normal)
        if n<1e-6:continue
        normal/=n
        if np.dot(normal,up)<0:normal=-normal
        if np.dot(normal,up)<np.cos(np.pi/3):continue
        offset=np.dot(normal,triangle[0])
        if not -2.5<offset<-.5:continue
        inliers=np.abs(xyz@normal-offset)<.025
        if best is None or inliers.sum()>best.sum():best=inliers
    if best is None:raise RuntimeError('No plausible floor plane')
    for _ in range(3):
        sample=xyz[best];center=sample.mean(0);_,_,vt=np.linalg.svd(sample-center,full_matrices=False);normal=vt[-1]
        if np.dot(normal,up)<0:normal=-normal
        offset=np.dot(normal,center);best=np.abs(xyz@normal-offset)<.025
    results.append(dict(fraction=fraction,inliers=int(best.sum()),points=len(xyz),normal_sensor=normal.tolist(),
                        accel_up_sensor=up.tolist(),angle_normal_vs_imu_up_deg=float(np.rad2deg(np.arccos(np.clip(normal@up,-1,1)))),
                        plane_offset_m=float(offset)))
report=dict(offline_only=True,hardware_started=False,database=str(database),floor_fits=results)
output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
