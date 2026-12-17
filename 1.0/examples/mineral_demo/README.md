# 矿物样品托盘位置逆解示例

从 1.0 版本目录运行。使用相邻的 lerobot 源码仓库及其 SO-101 URDF。

```bash
PYTHONPATH=../../lerobot/src python3 -B examples/mineral_demo/tray.py
```

脚本直接调用 LeRobot 的 RobotKinematics。三个样品中心为假设坐标，每次从零位独立计算，输出同一模型正解与目标位置之间的欧氏距离。0.1 mm 仅为数值停止阈值。

Placo 在模型零位报告自碰撞。这里只验证位置求解，未验证姿态、碰撞、连续路径、夹持或实际精度。脚本不连接设备，不调用原项目的控制器。
