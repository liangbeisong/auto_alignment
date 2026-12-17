"""Camera preview and local JSON-lines bridge. No motor driver is bundled."""
import argparse
import json
import sys
import os
import queue
import threading
import time

import cv2
import numpy as np
from pbvs import PBVS, load


def preview(ctl, index):
    cap = cv2.VideoCapture(index)
    c = ctl.cam.cfg
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, c.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, c.height)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("Camera unavailable")
            uv = ctl.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
            if uv is not None:
                cv2.polylines(frame, [uv.astype(np.int32)], True, (0,255,0), 2)
                pose, err = ctl.cam._solve_pnp_ippe(uv, np.eye(4), None)
                if pose is not None:
                    cv2.drawFrameAxes(frame,ctl.cam.K,ctl.cam.dist,
                                      cv2.Rodrigues(pose[:3,:3])[0],pose[:3,3],.03)
                    cv2.putText(frame, f"preview Z={pose[2,3]:.3f}m err={err:.2f}px",
                                (10,30), cv2.FONT_HERSHEY_SIMPLEX,.6,(0,255,0),2)
            cv2.imshow("PBVS preview only", frame)
            if cv2.waitKey(1) & 255 in (27, ord("q")):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def bridge(ctl):
    # Input timestamps use the local monotonic clock, at image exposure.
    def emit(t, velocity):
        print(json.dumps(dict(state=ctl.state, t=t, twist=velocity.tolist()),
                         allow_nan=False), flush=True)

    lines = queue.SimpleQueue()

    def read_input(stream):
        try:
            if stream is sys.__stdin__ and hasattr(stream, "buffer"):
                pending = b""
                while chunk := os.read(stream.fileno(), 4096):
                    *batch, pending = (pending + chunk).split(b"\n")
                    for line in batch:
                        lines.put(line)
                    if len(pending) > 16384:
                        return
            else:
                for line in stream:
                    lines.put(line)
        finally:
            lines.put(None)

    threading.Thread(target=read_input, args=(sys.stdin,), daemon=True).start()
    try:
        while True:
            try:
                line = lines.get(timeout=ctl.cfg["max_gap_s"] if ctl.last is not None else None)
            except queue.Empty:
                break
            if line is None:
                break
            msg = json.loads(line)
            t = float(msg["t"])
            if (not np.isfinite(t) or not 0 <= time.monotonic()-t <= ctl.cfg["max_gap_s"]
                    or (ctl.last is not None and t <= ctl.last)
                    or msg.get("enable") is not True):
                break
            velocity = ctl.update(t, np.asarray(msg["ee"],float), msg["corners"])
            if time.monotonic()-t > ctl.cfg["max_gap_s"]:
                break
            emit(t,velocity)
            if ctl.state in ("FAULT","HOLD","DONE"):
                return
    finally:
        if ctl.state not in ("FAULT","HOLD","DONE"):
            emit(time.monotonic(), ctl.stop())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["preview","bridge"])
    parser.add_argument("--camera",type=int,default=0)
    parser.add_argument("--config")
    parser.add_argument("--descend",action="store_true")
    args = parser.parse_args()
    cfg = load(args.config) if args.config else load()
    if args.mode == "bridge" and cfg["calibrated"] is not True:
        parser.error("bridge requires verified settings.json calibration")
    ctl = PBVS(cfg,args.descend)
    if args.mode == "preview":
        preview(ctl,args.camera)
    else:
        bridge(ctl)
