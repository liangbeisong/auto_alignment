# 自研臂联调协议 v1（待电控组确认）

USB 免驱相机 → 上位机 ArUco、PnP、PBVS、速度逆解与角度积分 → UART → 大疆 C 板 → CAN → 达妙 4310。C 板回传各关节实际角度。CAN ID、零点、正负方向和外部传动比由电控统一换算。串口角度始终是关节输出轴角度，弧度，按基座至末端排列，连续角不自动折返。每轴按一个转动关节建模。工具坐标系为装配 TCP。

## 给机械组

请确认关节数与轴顺序、零位图、轴方向、连杆尺寸、限位、工具及相机安装位姿。当前实现支持 6 至 8 个独立转轴的全位姿控制，若最终为欠驱动或含移动副，需要修改模型。填写 config/arm.json 的 joints，每轴一项，字段如下。

|字段|定义|
|---|---|
|a, alpha, d, offset|标准 DH，米和弧度。前一系到本系为 Rz(q+offset) Tz(d) Tx(a) Rx(alpha)|
|min, max|输出轴工作角下限、上限，rad|
|vmax, amax|指令速度和加速度上限，rad/s、rad/s²|
|max_lag|目标角与实测角最大允许差，rad|

tcp_xyz_m 和 tcp_rpy_rad 表示 TCP 在最后一个 DH 坐标系中的位姿。相机光心和接口的相对位姿填在 config/settings.json。先按零位及多组实测姿态核对正解。示例相机参数不能用于真实标定。

## 给电控组

建议 115200、8N1，固定帧长 8+4N 字节，N 与 config/arm.json 和 firmware/cboard.h 的 ARM_N 一致。所有多字节字段小端。

|偏移|内容|
|---|---|
|0,1|A5 5A|
|2|类型，01 查询，02 实测反馈，03 绝对角目标，04 保持|
|3|N，六轴时一帧 32 字节|
|4..5|uint16 序号，逐周期加一，回绕|
|6..5+4N|N 个 IEEE754 float32，查询及保持填零，禁止作为目标角执行|
|6+4N..7+4N|CRC16 CCITT-FALSE，初值 FFFF，多项式 1021，不反射，末异或 0，覆盖此前所有字节|

C 板 UART 接收自行完成帧头同步、分包粘包和长度检查。firmware/cboard.h 提供完整帧编解码，ArmRequest 初始清零。arm_rx 返回 READ 后用刚读取的有效 CAN 实测角调用 arm_reply，原序号发回。反馈失效时禁止回传旧角，进入本机故障处理。同序号 TARGET 只允许一次，查询后 50 ms 内有效。只有 TARGET 且本机使能、反馈正常、关节范围及速度检查通过才能更新位置目标。HOLD 是停止推进并保持当前位置，不回零。重复 HOLD 幂等处理。READ 不得使能或刷新运动看门狗。

C 板独立实现指令超时（建议 100 ms）、坏帧停机、限位、急停、CAN 掉线保护、接触保护与故障锁存。firmware/cboard.h 不包含这些驱动和保护。严禁把无效目标作为零角写入电机。C 板本地高频控制并平滑插值，视觉角度更新频率取决于 USB 相机帧率。USB 取帧返回后立即查询实测角，存在曝光至取帧延时，需联调测量。上位机读反馈超时 25 ms，单周期从读图完成到发指令前限 50 ms。

## 上位机流程

在 2.0 目录安装 requirements.txt。先用 python src/main.py preview --camera 0 检查图像。配置两份 JSON、填写 port，确认协议、标定与保护后才将 verified 和 calibrated 设为 true。

```bash
python -m unittest discover -s tests -v
python src/joint_host.py --camera 0
python src/joint_host.py --camera 0 --enable
python src/joint_host.py --camera 0 --enable --descend
```

第一条是离线测试。第二条只查询角度，预览单步指令，不发送目标。第三条对准到悬停后保持。最后一条另启一轮并允许下放，仅在完成空载及接触保护验证后使用。丢标时发 HOLD，重新采集。下放锁定目标，无须继续见标，仍要求图像流和实测反馈正常。DONE 仅表示几何目标到达。上位机无碰撞模型。命令行退出时尝试发 HOLD，不能替代板端看门狗。
