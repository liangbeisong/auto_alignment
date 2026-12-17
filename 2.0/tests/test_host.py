import io
import json
import time
import unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
import sys

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from main import bridge
from pbvs import PBVS, load
from vision import _generate_aruco_image
from transforms import dock_ee_tf, inv_tf


class HostTests(unittest.TestCase):
    def setUp(self):
        self.c = PBVS(load(Path(__file__).resolve().parents[1] / "config/simulation.json"))
        self.ee = self.c.tag_dock @ dock_ee_tf(.16)
        self.uv, _ = self.c.cam._project_points(self.c.cam.marker_object_points(.06),
                                               inv_tf(self.ee @ self.c.tool_cam))

    def test_aruco(self):
        image = np.full((480,640),255,np.uint8)
        image[140:340,220:420] = _generate_aruco_image(self.c.cam.aruco_dict,7,200)
        self.assertEqual(self.c.detect(image).shape,(4,2))

    def test_hold(self):
        for i in range(40):
            self.assertFalse(self.c.update(i*.02,self.ee,self.uv).any())
        self.assertEqual(self.c.state,"HOLD")
        self.assertFalse(self.c.update(.8,self.ee,self.uv+20).any())

    def test_outlier_and_gap(self):
        self.c.update(0,self.ee,self.uv)
        self.c.update(.02,self.ee,self.uv+100)
        self.assertIsNone(self.c.tag)
        self.assertFalse(self.c.update(.3,self.ee,self.uv).any())
        self.assertEqual(self.c.state,"FAULT")

    def test_bridge(self):
        msg = dict(t=time.monotonic(),ee=self.ee.tolist(),corners=self.uv.tolist(),enable=True)
        with patch("sys.stdin",io.StringIO((json.dumps(msg)+"\n")*2)), patch("sys.stdout",io.StringIO()) as out:
            bridge(self.c)
        rows = [json.loads(x) for x in out.getvalue().splitlines()]
        self.assertEqual([x["state"] for x in rows],["ACQUIRE","FAULT"])
        self.assertFalse(any(rows[-1]["twist"]))
