"""USB camera to C-board absolute joint targets. See docs/UART.md for the contract."""
import argparse
import binascii
import json
from pathlib import Path
import secrets
import struct
import time

import cv2
import numpy as np
from serial import Serial

from kinematics import RobotArm
from pbvs import PBVS, load
from transforms import make_tf, rot_x, rot_z, rpy_to_rot

READ, FEEDBACK, TARGET, HOLD = 1, 2, 3, 4


def packet(kind, seq, values):
    data = struct.pack("<2sBBH" + "f"*len(values), b"\xa5\x5a", kind,
                       len(values), seq, *values)
    return data + struct.pack("<H", binascii.crc_hqx(data, 0xffff))


def send(port, kind, seq, q):
    raw = packet(kind, seq, q)
    if port.write(raw) != len(raw):
        raise IOError("short write")


def feedback(port, seq, n):
    send(port, READ, seq, np.zeros(n))
    raw = port.read(8+4*n)
    if (len(raw) != 8+4*n or raw[:6] != struct.pack("<2sBBH", b"\xa5\x5a",FEEDBACK,n,seq)
            or binascii.crc_hqx(raw[:-2],0xffff) != int.from_bytes(raw[-2:],"little")):
        raise IOError("missing, stale or corrupt feedback")
    q = np.frombuffer(raw[6:-2],dtype="<f4").astype(float)
    if not np.isfinite(q).all():
        raise ValueError("non-finite feedback")
    return q


class DHArm(RobotArm):
    def __init__(self, spec):
        self.n_dof = len(spec["joints"])
        if not 6 <= self.n_dof <= 8:
            raise ValueError("full-pose control requires 6-8 configured rotary axes")
        keys = "a alpha d offset min max vmax amax max_lag".split()
        table = np.array([[row[k] for k in keys] for row in spec["joints"]],float)
        self.dh = table[:,:4]
        self.q_min,self.q_max,self.q_dot_max,self.acc,self.lag = table[:,4:].T
        self.task_mask = np.arange(6)
        self.tcp = make_tf(rpy_to_rot(spec["tcp_rpy_rad"]),spec["tcp_xyz_m"])
        if (not np.isfinite(table).all() or not np.isfinite(self.tcp).all()
                or (self.q_min >= self.q_max).any() or (table[:,6:] <= 0).any()):
            raise ValueError("invalid geometry or joint limits")

    def fk(self, q):
        T = np.eye(4)
        origins, axes = [], []
        for angle,(a,alpha,d,offset) in zip(q,self.dh):
            origins.append(T[:3,3])
            axes.append(T[:3,2])
            R = rot_z(angle+offset)
            T = T @ make_tf(R @ rot_x(alpha), R @ [a,0,d])
        ee = T @ self.tcp
        return ee, np.array(origins+[ee[:3,3]]), origins, axes, ["R"]*self.n_dof


class JointLoop:
    def __init__(self, arm, ctl):
        self.arm, self.ctl = arm, ctl
        self.goal = None
        self.rate = np.zeros(arm.n_dof)

    def step(self, t, q, uv):
        a, c = self.arm, self.ctl
        if (q.shape != (a.n_dof,) or not np.isfinite(q).all()
                or (q<a.q_min).any() or (q>a.q_max).any()):
            raise ValueError("joint feedback outside limits")
        if self.goal is not None and (abs(self.goal-q)>a.lag).any():
            raise ValueError("excessive tracking error")
        dt = 0 if c.last is None else t-c.last
        twist = c.update(t,a.fk(q)[0],uv)
        if c.state not in ("ALIGN","DESCEND"):
            self.goal = None
            self.rate.fill(0)
            return HOLD, np.zeros_like(q)
        if self.goal is None:
            self.goal = q.copy()
        if np.linalg.svd(a.jacobian(q),compute_uv=False)[-1] < .005:
            raise ValueError("near singularity")
        rate = a.velocity_ik(twist,q,nullspace_gain=0)
        self.rate += np.clip(rate-self.rate,-a.acc*dt,a.acc*dt)
        self.goal += self.rate*dt
        if ((self.goal<a.q_min).any() or (self.goal>a.q_max).any()
                or (abs(self.goal-q)>a.lag).any() or not np.isfinite(self.goal).all()):
            raise ValueError("invalid joint command")
        return TARGET, self.goal.copy()


def run(args):
    root = Path(__file__).resolve().parents[1] / "config"
    spec = json.loads((root/"arm.json").read_text())
    cfg = load()
    if not (spec["verified"] is True and cfg["calibrated"] is True and spec["port"]):
        raise SystemExit("Configure config/arm.json and config/settings.json before live use")
    arm = DHArm(spec)
    ctl = PBVS(cfg,args.descend)
    loop = JointLoop(arm,ctl)
    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,ctl.cam.cfg.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,ctl.cam.cfg.height)
    cap.set(cv2.CAP_PROP_BUFFERSIZE,1)
    seq = secrets.randbits(16)
    try:
        with Serial(spec["port"],spec["baud"],timeout=.025,write_timeout=.02) as port:
            port.reset_input_buffer()
            try:
                while True:
                    ok, frame = cap.read()
                    t = time.monotonic()
                    if not ok:
                        raise IOError("USB camera lost")
                    seq = (seq+1)&0xffff
                    q = feedback(port,seq,arm.n_dof)
                    uv = ctl.detect(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY))
                    kind, goal = loop.step(t,q,uv)
                    if time.monotonic()-t > min(.05,cfg["max_gap_s"]):
                        raise TimeoutError("late joint target")
                    if args.enable:
                        send(port,kind,seq,goal)
                    else:
                        print(seq,ctl.state,"measured",q.round(4),"preview",goal.round(4))
                        # No simulated motion accumulation in read-only mode.
                        loop.goal = None
                        loop.rate.fill(0)
                    if ctl.state in ("HOLD","DONE","FAULT"):
                        print(ctl.state)
                        break
            finally:
                if args.enable:
                    send(port,HOLD,seq,np.zeros(arm.n_dof))
    finally:
        cap.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera",type=int,default=0)
    parser.add_argument("--enable",action="store_true")
    parser.add_argument("--descend",action="store_true")
    args = parser.parse_args()
    if args.descend and not args.enable:
        parser.error("--descend requires --enable")
    run(args)
