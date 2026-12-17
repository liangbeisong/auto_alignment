from pathlib import Path
import unittest
import os
import threading
import numpy as np
from serial import Serial
import sys

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from joint_host import DHArm, feedback, packet, READ, FEEDBACK, TARGET, JointLoop
from kinematics import SixDofArm
from transforms import inv_tf, make_tf, rot_z
from pbvs import PBVS, load


class JointTest(unittest.TestCase):
    def test_serial(self):
        master, slave = os.openpty()
        try:
            with Serial(os.ttyname(slave),115200,timeout=.5) as port:
                q = np.arange(6)/10
                def board():
                    data = os.read(master,32)
                    if data == packet(READ,321,np.zeros(6)):
                        os.write(master,packet(FEEDBACK,321,q))
                thread = threading.Thread(target=board)
                thread.start()
                np.testing.assert_allclose(feedback(port,321,6),q)
                thread.join()
                bad = bytearray(packet(FEEDBACK,322,q))
                bad[8] ^= 1
                os.write(master,bad)
                with self.assertRaises(IOError):
                    feedback(port,322,6)
        finally:
            os.close(master)
            os.close(slave)

    def test_geometry(self):
        row = dict(a=.1,alpha=.8,d=.06,offset=.2,min=-2,max=2,vmax=1,amax=2,max_lag=.05)
        arm = DHArm(dict(joints=[row]*6,tcp_xyz_m=[0,0,.02],tcp_rpy_rad=[0,0,0]))
        q = np.arange(6)*.2
        for j in range(6):
            dp = arm.fk(q+np.eye(6)[j]*1e-7)[0][:3,3]-arm.fk(q)[0][:3,3]
            np.testing.assert_allclose(dp/1e-7,arm.jacobian(q)[:3,j],atol=1e-6)

    def test_angles(self):
        ctl = PBVS(load(Path(__file__).resolve().parents[1] / "config/simulation.json"),True)
        a = SixDofArm()
        a.acc, a.lag = np.full(6,8.), np.full(6,.1)
        q = a.q_home.copy()
        loop = JointLoop(a,ctl)
        tag = make_tf(rot_z(.6), [.355,.048,.04])
        rng = np.random.default_rng(42)
        for i in range(1000):
            uv,_ = ctl.cam._project_points(ctl.cam.marker_object_points(.06),
                                          inv_tf(a.fk(q)[0] @ ctl.tool_cam) @ tag)
            kind, goal = loop.step(i*.02,q,uv+rng.normal(0,.5,(4,2)))
            if kind == TARGET:
                self.assertTrue((abs(goal-q)<=a.q_dot_max*.020001).all())
                q = goal
            if ctl.state=="DONE":
                break
        self.assertEqual(ctl.state,"DONE")
