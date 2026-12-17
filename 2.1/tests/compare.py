"""Optional migration check with 2.0. Run from 2.1 after building Release."""
import sys
import subprocess
import tempfile
import time
import numpy as np
sys.path.insert(0,"../2.0/src")
from pbvs import PBVS, load
from kinematics import SixDofArm
from transforms import make_tf, rot_z, inv_tf

cfg = load("config/simulation.json")
a = SixDofArm()
q = a.q_home.copy()
tag = make_tf(rot_z(np.deg2rad(35)), [.355,.048,.04])
ctl = PBVS(cfg,True)
rng = np.random.default_rng(42)
rows = []
with tempfile.NamedTemporaryFile("w") as trace:
    for i in range(1000):
        ee = a.fk(q)[0]
        uv,_ = ctl.cam._project_points(ctl.cam.marker_object_points(.06),inv_tf(ee @ ctl.tool_cam) @ tag)
        uv += rng.normal(0,.5,(4,2))
        if 40<=i<=44:
            uv = None
        t = i*.02
        v = ctl.update(t,ee,uv)
        rows.append((t,ee,uv))
        points = uv if uv is not None else np.empty((0,2))
        print(t,*ee.ravel(),len(points),*points.ravel(),*v,ctl.state,file=trace)
        if ctl.state=="DONE":
            break
        q = a.step(q,a.velocity_ik(v,q,nullspace_gain=0),.02)
    trace.flush()
    subprocess.run(["build/check_host",trace.name],check=True)
times = []
for _ in range(11):
    ctl = PBVS(cfg,True)
    start = time.perf_counter()
    for row in rows:
        ctl.update(*row)
    times.append((time.perf_counter()-start)*1e6/len(rows))
print("Python us/frame",np.median(times[1:]))
