# 2.1 · Linux C++17 上位机

USB 相机获取 ArUco 四角点，PBVS 计算末端速度，标准 DH 模型结合 C 板反馈完成速度逆解和关节角积分。UART 使用 115200 8N1，发送绝对关节角。运行主程序无需 Python。

## 构建及预览

在 2.1 目录执行。需要小端 Linux、CMake、C++17 编译器、OpenCV（含 ArUco）和 nlohmann-json。已在 OpenCV 4.6 编译验证。Ubuntu 缺少依赖时可运行 `sudo apt install build-essential cmake libopencv-dev libopencv-contrib-dev nlohmann-json3-dev`。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4
ctest --test-dir build --output-on-failure
./build/align --preview --camera 0
```

预览只画目标轮廓，不打开串口。按 q 或 Esc 退出。程序从当前工作目录读取 config。未提供实机参数，默认禁止控制。无参数运行仅查询实测角并显示单步目标。请先读 [串口与实机联调](docs/UART.md)，核实关节模型、相机标定、坐标方向及 C 板保护。串口使用 Linux termios，板端仍需独立看门狗。自研臂如少于六个转轴，需调整运动学约束后再部署。

## 文件索引

| 位置 | 用途 |
|---|---|
| src/main.cpp | 相机、模式与控制周期 |
| src/control.cpp | 角点检测、IPPE、位姿滤波、限速、悬停和下放 |
| src/arm.cpp | 正运动学、雅可比、DLS 逆解、关节限幅 |
| src/uart.cpp | 串口请求、反馈校验和目标帧 |
| include/ | 上位机接口 |
| config/ | 标定、机械参数、仿真设置 |
| firmware/cboard.h | 板端编解码示例，未包含 CAN 驱动 |
| tests/check.cpp | 离线检测、丢标、超时、运动学与伪串口测试 |

## 可选的 Python 对照

仅在同时保留相邻 2.0 源码及其依赖的开发机上运行。发布包的 CTest 不需要 2.0。

```bash
OPENBLAS_NUM_THREADS=1 python3 tests/compare.py
```

测试用相同的 372 帧末端位姿与带噪角点，包含 5 帧丢标。逐帧比较状态与速度，预热一轮后取十轮平均每帧时间的中位数。本机 Release 实测 C++ 约 9.1 µs，Python 约 109.3 µs。仅覆盖角点输入到末端速度输出，包含下放阶段。不含采图、角点检测、机械臂运动学、串口或设备响应。实际控制频率需在目标机测量。
