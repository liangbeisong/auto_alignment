"""Reproducible noisy 6-DOF bench, independent of live calibration."""
from pathlib import Path
import numpy as np
from kinematics import SixDofArm
from pbvs import PBVS, load
from transforms import inv_tf, make_tf, rot_z


def run(seed=42, dropout=False):
    ctl = PBVS(load(Path(__file__).resolve().parents[1] / "config/simulation.json"), descend=True)
    arm = SixDofArm()
    q = arm.q_home.copy()
    tag = make_tf(rot_z(np.deg2rad(35)), [.355,.048,.04])
    obj = ctl.cam.marker_object_points(.06)
    rng = np.random.default_rng(seed)
    prev = np.zeros(6)
    for i in range(1001):
        ee = arm.fk(q)[0]
        uv, _ = ctl.cam._project_points(obj, inv_tf(ee @ ctl.tool_cam) @ tag)
        uv += rng.normal(0,.5,(4,2))
        lost = dropout and 40 <= i <= 44
        v = ctl.update(i*.02, ee, None if lost else uv)
        if lost:
            assert not v.any() and ctl.state == "ACQUIRE"
        elif ctl.state not in ("ACQUIRE","DONE","FAULT"):
            assert np.linalg.norm((v-prev)[:3]) <= .007001
            assert np.linalg.norm((v-prev)[3:]) <= .050001
        prev = v
        if ctl.state in ("DONE","FAULT"):
            break
        q = arm.step(q, arm.velocity_ik(v,q,nullspace_gain=0), .02)
    err = (inv_tf(tag @ ctl.tag_dock) @ ee)[:3,3]*1000
    print(seed, ctl.state, round(i*.02,2), "s, xyz mm", err.round(3))
    assert ctl.state == "DONE" and np.linalg.norm(err)<2


if __name__ == "__main__":
    for seed in range(42,52):
        run(seed)
    run(dropout=True)
