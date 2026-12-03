# G1 上的 ACP 实验归档 · 2026-12-03

此分支以真机最后检出的 `449600f018886bfb1f184a2687511ed75a4699dc` 为基线。这里保留原机独立诊断目录中的离线工具和文件指纹，部署代码沿用该提交。完整数据保存在本地 `data/g1_retirement_20261203/`，包括原始仓库、RViz 布局及 stash、模型、工作区、录包、日志、原机环境和标定。原机标定、网络配置及世界坐标目标仅供历史复核。

## 如何找回数据

先查归档的 `metadata/runs.csv`，再按时间戳到 `home/unitree/RoboMimic_Deploy/logs/` 找同名日志。11 月 24–26 日共有 30 组策略日志，13 组有可读的 ACP 追踪。原机的 `20261126_202006` 追踪文件为空，事件记录末尾损坏。另有一份 `record-20261125_201049` 原始录包没有消息。部分长实验只保存了前 3000 帧，末段需结合二进制日志、事件和 relay 记录分析。

`artifacts.json` 给出部署文件相对原机用户目录的路径及 SHA-256。模型目录按原样保留，包括额外的 data 文件。实际模型以 manifest 和策略文件的哈希为准。原机 SDK、ARM 可执行文件和 Python 环境只作版本参考。原始数据与模型未随本分支上传。

## 离线诊断工具

| 文件 | 输入与用途 |
|---|---|
| arm_parity.py | 用归档的 arm_parity_inputs.npz 对照 ONNX 输出，参数依次是输入、模型目录、输出 JSON |
| check_raw_floor.py | 从 Livox SQLite 录包检查地面和 IMU 轴向，参数依次是 db3 文件和输出 JSON |
| replay_aligned.py | 读取含 timing 和 state_samples 的探针数据，指定 --repo、--bundle、--data 和 --output |
| replay_native.py | 回放检查后的点云和 SI 单位 IMU，使用单独的案例副本，每个目录需含 bag、dlio.yaml 和 record_qos.yaml |
| loopback.xml | 原机离线回放的 CycloneDDS 回环配置 |

回放原生节点时，原实验使用 ROS_DOMAIN_ID=78、ROS_LOCALHOST_ONLY=1、rmw_cyclonedds_cpp，CYCLONEDDS_URI 指向 loopback.xml 的绝对 file URI。保留原始采集时间。仅在工作副本上写入结果。回放完成标志只表示脚本执行结束，还需核对 native.log 的配准拒绝、输出覆盖时间和位姿连续性。

## 证据边界

原机出现过目标突变后的快速运动、配准拒绝、反馈延迟与转阻尼。最后一份 20261126_203358 事件日志记录了定位或地形过期退出。闭环稳定性和速度上限尚未验证。早期诊断见 [验证记录](../../../docs/validation/) 和 [部署说明](../../../docs/acp_dlio_zh.md)。
