# 2.0 上位机 PBVS

整个目录可独立复制。适用于静止接口、眼在手上、可跟踪六维速度的机械臂。主入口 src/joint_host.py 直接连接 USB 相机和 C 板串口。请先读 [UART 联调说明](docs/UART.md)。板端提供 C 编解码示例，未包含 CAN 驱动与实机参数。仿真模型仅用于离线测试。

## 启动

在此目录用 Python 3.10+。本机已用 /usr/bin/python3 验证。新上位机可在独立虚拟环境中安装依赖。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python src/simulate.py
python src/main.py preview --camera 0
```

preview 用 OpenCV 打开摄像头，显示 ArUco 边框、轴、深度和重投影误差，按 q 退出。不会发送运动命令。工业相机若需要厂家 SDK，可在采图进程调用 PBVS.detect(gray) 得到角点。src/simulate.py 固定使用 config/simulation.json，0.5 px 角点噪声、无安装偏差，验证 10 个种子及一次 5 帧丢标。仿真时间不含设备延迟。

## 可选的 JSON 速度接口（独立于 C 板角度接口）

1. 修改 config/settings.json。camera 为实测分辨率、内参、DICT_4X4_50 编号及黑边外缘边长（米），distortion 为 OpenCV 针孔模型系数。输入原始图像，已去畸变时使用校正后内参和零畸变。
2. ee 表示装配工具中心 TCP。t_ee_cam 和 rpy_ee_cam 为光学系在 TCP 系下的位姿，t_tag_dock 和 rpy_tag_dock 为接口在标识系下的位姿。平移用米，姿态为外旋 XYZ 弧度。接口 +Z 朝外，装配时 TCP 的 +X 与接口 +X 同向，+Z 反向。核实后将 calibrated 改为 true。示例值仅供仿真。
3. 运行 python src/main.py bridge。采图进程同步读入曝光时刻 TCP 位姿及图像，通过本地管道写入标准输入，逐行读取标准输出。也可在同进程调用 PBVS.update(t, ee, uv)，此时调用方负责超时、使能和停机。preview 与 bridge 是独立模式。
4. 每行输入为一个 JSON 对象，以换行结束。下例为采图进程写入方式，proc 为 bridge 子进程（text=True），t_capture 使用同机 time.monotonic() 秒。ee 是基座到 TCP 的正运动学结果 T_base_tcp，4×4。uv 为标识解码顺序左上、右上、右下、左下四个像素点，丢标传 null。下放时仍需实时位姿和时间戳。

```python
msg = dict(t=t_capture, ee=ee.tolist(), enable=enabled,
           corners=None if uv is None else uv.tolist())
proc.stdin.write(json.dumps(msg) + "\n")
proc.stdin.flush()
cmd = json.loads(proc.stdout.readline())
```

5. 返回 t、state、twist。twist 为基座轴下 TCP 中心速度 [vx,vy,vz,wx,wy,wz]，单位 m/s、rad/s。由实际控制器完成速度逆解、关节限位和驱动。默认到悬停点 HOLD 后退出。仅在下位机已实现限位、急停、断流停止及接触保护并完成空载验证后，使用 python src/main.py bridge --descend 启用下放。DONE 仅表示到达几何目标。每次运行一个周期。断流、退出、无效输出或超时均应由接收端独立停机，不能保持上一条非零速度。

## 抑制抖动

初始连续观测 0.2 s，基座系下滤波时间常数 0.25 s。重投影误差超过 1.5 px、相邻估计偏差超过 25 mm 或 18° 时停止并重新采集。正常运动限制线速度、角速度及加速度，对准误差进入 1.5 mm、0.8° 范围后减速，稳定 0.2 s 锁定。下放锁存目标，使用最小加加速度曲线。丢标停机和故障清零优先于平滑限幅。若上位机断流超过 100 ms、时间戳重复、撤销使能或总周期超过 20 s，桥接器输出 FAULT 并结束。重启前检查故障原因。实机振动还受驱动增益、反馈时延和负载影响。
