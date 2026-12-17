# RMUL 重装机器人发射机构自动对准与下放装配仿真

请在 `1.0/` 目录执行下列命令。另见 [方案对比](outputs/comparison/README.md) 和 [托盘逆解示例](examples/mineral_demo/README.md)。

针对 RoboMaster RMUL 规则中“摄像头识别发射机构上的二维码/ArUco 标识，使目标居中后自动下放机械臂装配装置”的需求，本项目提供了一套完整的**纯 Python 闭环仿真与末端解算验证系统**（无需额外安装 PyBullet/MuJoCo 或 ROS），覆盖从像素误差到末端速度解算、手眼标定补偿、以及平滑垂直下放装配的全链路算法。

---

## 1. 整体算法链路与状态机

整个自动对准与下放流程由有限状态机（`src/controller.py` 中的 `AutoAlignController`）驱动：

1. **`SEARCH`（视野搜寻）**：若初始时刻二维码不在相机视场内，机械臂在安全悬停高度附近执行平面 Lissajous 扫掠，直到连续 2 帧稳定检测到目标。
2. **`VISUAL_ALIGN`（视觉对准）**：
   - **`hybrid` 模式（推荐：IBVS 图像居中 + PnP 位姿锁存）**：
     - 直接利用四个角点的归一化像素坐标 $s = [x_1, y_1, \dots, x_4, y_4]^T$ 与期望悬停模板 $s^*$ 之间的误差，通过 Chaumette 图像雅可比矩阵 $L_s$ 求解相机空间期望速度 $v_c = -\lambda \hat{L}_s^+ (s - s^*)$。
     - 当图像偏航角较大（$|\Delta\psi| > 35^\circ$）时，自动切换为解耦居中/旋转控制律，避免传统 IBVS 的“相机回退”问题。
     - 4 自由度 SCARA 机械臂会在求伪逆前将 $L_s$ 裁剪到可控自由度列 $[0, 1, 2, 5]$（$v_x, v_y, v_z, \omega_z$）。
     - 同时利用 `cv2.solvePnPGeneric(..., SOLVEPNP_IPPE_SQUARE)` 在基坐标系 $\{B\}$ 中做 SE(3) 指数滑动平均滤波（EMA）估计发射机构靶标位姿 $T_{\text{base},\text{tag}}$。
   - **`pbvs` 模式（基于位置的视觉伺服）**：
     - 直接根据 PnP 解算出的 $T_{\text{base},\text{tag}}$ 计算悬停目标位姿 $T_{\text{pre}}$，在三维空间做闭环跟踪。
3. **`OFFSET_COMPENSATE`（手眼偏置补偿）**：
   - 视觉对准阶段是“**相机**对准二维码”，但实际装配需要“**机械臂装配机构（TCP）**对准发射机构接口”。
   - 状态机在锁存 $T_{\text{base},\text{tag}}$ 后，利用手眼外参 $T_{\text{ee},\text{cam}}$ 与靶标到装配接口的偏置 $T_{\text{tag},\text{dock}}$，通过最小加加速度（Minimum-Jerk）轨迹平滑地将装配机构移动到正上方悬停点 $T_{\text{pre}}$。
4. **`DESCEND_ASSEMBLE`（平滑垂直下放装配）**：
   - 由于接近目标时相机焦点过近且机械夹具会遮挡二维码，下放阶段基于已锁存的 3D 对接位姿，沿发射机构法向（$h_{\text{hover}} \to h_{\text{dock}}$）执行 Minimum-Jerk 前馈 + 高增益笛卡尔反馈的垂直下放，最终进入 `DONE`。

---

## 2. 坐标系定义与末端解算核心公式

### 坐标系约定（右手系，SI 单位：`m`, `rad`）
- **基座系 $\{B\}$**：机械臂底座原点，$+X$ 向前，$+Y$ 向左，$+Z$ 向上。
- **末端装配工具系 $\{E\}$ (TCP)**：装配装置中心，竖直向下对准时 $R_{\text{base},\text{ee}} = \text{diag}(1, -1, -1)$（$+Z_E$ 指向正下方）。
- **相机系 $\{C\}$**：标准 OpenCV 定义（$+X_C$ 向右，$+Y_C$ 向下，$+Z_C$ 为光轴向前），与末端固连外参为 $T_{\text{ee},\text{cam}}$。
- **二维码靶标系 $\{T\}$**：中心在二维码几何中心，$+Z_T$ 为二维码平面法向向上。
- **装配对接口系 $\{D\}$**：通过标定偏置 $T_{\text{tag},\text{dock}}$ 与 $\{T\}$ 关联。

### 关键变换公式
1. **相机速度到末端基座空间速度（刚体伴随变换）**：
   $$
   \omega_b = R_{bc}\,\omega_c, \qquad
   v_{\text{ee},b} = R_{bc}\,v_c + (R_{be}\,p_{ec}) \times \omega_b
   $$
   （对应 `src/transforms.py` 中的 `cam_twist_to_ee_base_twist`）
2. **阻尼最小二乘逆运动学（DLS Velocity IK）**：
   $$
   \dot{q} = J_{\text{task}}^T \left(J_{\text{task}} J_{\text{task}}^T + \lambda^2 I\right)^{-1} v_{\text{task}} + (I - J_{\text{task}}^+ J_{\text{task}}) \nabla H_{\text{limit}}(q)
   $$
   （对应 `src/kinematics.py` 中的 `RobotArm.velocity_ik`，在奇异区自动增大阻尼 $\lambda$，兼顾 6 轴机械臂和 4 自由度 SCARA）
3. **目标悬停与装配末端位姿**：
   $$
   T_{\text{base},\text{ee,des}}(h) = T_{\text{base},\text{tag}} \cdot T_{\text{tag},\text{dock}} \cdot
   \begin{bmatrix} 1 & 0 & 0 & 0 \\ 0 & -1 & 0 & 0 \\ 0 & 0 & -1 & h \\ 0 & 0 & 0 & 1 \end{bmatrix}
   $$

---

## 3. 文件结构

- `src/config.py`：相机内参、手眼外参、发射机构靶标真值、控制器增益与收敛阈值配置。
- `src/transforms.py`：SE(3) 变换、轴角姿态误差、测地线插值、Minimum-Jerk 曲线与刚体伴随变换。
- `src/kinematics.py`：6 轴机械臂（`SixDofArm`）与 4 轴 SCARA（`ScaraArm`）的正运动学、几何雅可比、DLS 速度逆解及 SCARA 解析逆解。
- `src/vision.py`：虚拟针孔相机、带白色静区的 ArUco 透视渲染器、真实 `cv2.aruco` 检测接口与 IPPE 平面 PnP 解算（含法向消歧）。
- `src/controller.py`：IBVS/PBVS 视觉对准、手眼补偿与垂直下放状态机。
- `src/simulator.py`：闭环仿真运行器及对接误差（XY/Z/Yaw/Tilt）真值统计。
- `src/visualizer.py`：4 合 1 分析曲线导出、3D 机械臂+模拟相机画面双栏 GIF 导出与实时窗口预览。
- `src/run_sim.py`：命令行入口。
- `tests/test_verification.py`：完整单元测试与 9 组闭环场景自动化验证。

---

## 4. 运行方法

### 运行完整自动化测试（雅可比、逆解、PnP、9 组闭环场景）
```bash
MPLCONFIGDIR=/tmp/mpl python3 tests/test_verification.py
```

### 运行不同构型仿真并导出动画/曲线
```bash
# 1. 6 轴机械臂 + 混合伺服 + 真实 OpenCV ArUco 检测
MPLCONFIGDIR=/tmp/mpl python3 src/run_sim.py --arm 6dof --mode hybrid --real-aruco --headless --save-gif outputs/demo_6dof_hybrid.gif --save-plot outputs/demo_6dof_hybrid_curves.png

# 2. 6 轴机械臂 + 非同轴相机/靶标偏置补偿
MPLCONFIGDIR=/tmp/mpl python3 src/run_sim.py --arm 6dof --mode hybrid --offset-camera --headless --save-gif outputs/demo_offset_handeye.gif --save-plot outputs/demo_offset_handeye_curves.png

# 3. 4 自由度 SCARA 机械臂仿真
MPLCONFIGDIR=/tmp/mpl python3 src/run_sim.py --arm scara --mode hybrid --headless --save-plot outputs/demo_scara_hybrid_curves.png
```

---

## 5. 如何迁移到 RMUL 实物机器人

1. **替换视觉输入（`src/vision.py`）**：
   - 将标定好的相机内参 `K` 和畸变系数 `dist_coeffs` 填入 `CameraConfig`；
   - 若直接用已有二维码识别代码输出四个角点像素 `corners_px`（按 `TL, TR, BR, BL` 顺时针顺序）和已知物理边长 `marker_size`，调用 `VirtualCamera._solve_pnp_ippe` 即可得到 `T_cam_tag`。
2. **标定手眼外参（`src/config.py`）**：
   - 根据机械臂 CAD 图纸或手眼标定结果填写 `HandEyeConfig` 中的 `t_ee_cam`、`rpy_ee_cam` 以及二维码中心到装配定位销中心的偏置 `t_tag_dock`。
3. **接入真机控制循环（`src/controller.py` & `src/kinematics.py`）**：
   - 按固定控制周期（如 50 Hz, `dt = 0.02`）读取各关节编码器角度 `q`；
   - 计算当前正运动学 `T_base_ee` 与控制器输出 `q_dot = controller.compute_control(q, T_base_ee, obs)`；
   - 将 `q_dot`（或积分后的位置目标 `q + q_dot * dt`）通过 CAN / 串口下发给电机速度环或 MIT/位置环即可。

---

## 6. MuJoCo SO-101 物理仿真接入（`src/mujoco_sim/`）

`src/mujoco_sim/` 目录直接集成了真实的 **LeRobot SO-101** 机械臂 STL 模型、物理动力学、自由移动二维码靶标与同轴夹爪相机：

- [src/mujoco_sim/so101_arm.xml](src/mujoco_sim/so101_arm.xml)：SO-101 五轴+夹爪 MJCF 模型（含 0.12m 底座垫高与位于 `gripperframe` 正中心的同轴 `gripper_cam`）。
- [src/mujoco_sim/scene_qr_align.xml](src/mujoco_sim/scene_qr_align.xml)：含可自由移动二维码靶标 `qr_target`（`mocap="true"`）的 MuJoCo 场景。
- [src/mujoco_sim/so101_controller.py](src/mujoco_sim/so101_controller.py)：`MuJoCoArucoDetector`（真实渲染图 `cv2.aruco` 检测 + IPPE PnP）、`SO101Kinematics`（`mj_jacSite` 雅可比 DLS 逆解）与 `SO101AutoAlignFSM`（搜索 → IBVS 对准 + 竖直保持 → 自动下放 → 移动后自动抬起重对准）。
- [src/mujoco_sim/run_mujoco.py](src/mujoco_sim/run_mujoco.py)：交互式 / 无头演示入口。
- [tests/test_mujoco.py](tests/test_mujoco.py)：自动化验证（UV 朝向、单目标对准下放、3 目标连续移动自动重对准）。

### 运行 MuJoCo 交互式仿真（需要 `lerobot` conda 环境）
```bash
python3 src/mujoco_sim/run_mujoco.py
```
- **鼠标移动二维码**：双击场景中的二维码底座后，按住 `Ctrl + 右键拖动` 平移二维码，按住 `Ctrl + 左键拖动` 旋转二维码；
- **键盘移动二维码**：`I/K` 前后、`J/L` 左右、`U/O` 旋转、`R` 随机换位、`Space` 手动抬起重新对准；
- 每次移动二维码后，SO-101 会自动抬起、通过同轴 `gripper_cam` 重新搜寻居中并自动下放！

### 运行 MuJoCo 自动化测试与多目标无头演示
```bash
MUJOCO_GL=egl MPLCONFIGDIR=/tmp/mpl python3 tests/test_mujoco.py
MUJOCO_GL=egl MPLCONFIGDIR=/tmp/mpl python3 src/mujoco_sim/run_mujoco.py --headless --demo-multi --save-gif outputs/mujoco_so101_demo.gif --save-plot outputs/mujoco_so101_curves.png
```


## 第三方模型

SO-101 仿真使用了适配后的 LeRobot 模型和 STL 资源。参见 [LeRobot 项目](https://github.com/huggingface/lerobot) 和 [上游许可文本](src/mujoco_sim/LICENSE-LeRobot)。
