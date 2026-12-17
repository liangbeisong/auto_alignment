# 机械臂自动对准与装配

| 版本 | 用途 | 入口 |
| --- | --- | --- |
| [1.0](1.0/README.md) | 算法验证、MuJoCo 仿真、[方案对比](1.0/outputs/comparison/README.md) | [run_sim.py](1.0/src/run_sim.py) |
| [2.0](2.0/README.md) | Python PBVS 上位机、USB 相机、C 板串口联调 | [joint_host.py](2.0/src/joint_host.py) |
| [2.1](2.1/README.md) | C++17 上位机，USB 摄像头与 C 板 UART | [main.cpp](2.1/src/main.cpp) |

## 快速开始

以下命令从仓库根目录执行，依赖见各版本说明。

```bash
python3 1.0/src/run_sim.py --headless --mode pbvs --output-dir 1.0/outputs
python3 2.0/src/simulate.py
python3 2.0/src/main.py preview --camera 0
```

## 上位机交付

复制整个 [2.1 目录](2.1/) 或解压 [发布包](releases/2.1.zip)。源码在 src，测试在 tests。机械臂和相机参数在 [config](2.1/config/)，串口协议见 [UART 联调说明](2.1/docs/UART.md)，板端编解码示例在 [firmware](2.1/firmware/)。实机参数尚未填写，默认禁止角度下发。
