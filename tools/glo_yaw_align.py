#!/usr/bin/env python3
"""Rigid yaw alignment for the gLO reference motion.

GVHMR hands back the dance in an arbitrary world frame: the original gLO
first frame faces +62.9 deg pelvis yaw, so the S1 splice (FixStand -> frame 0)
had to bridge that gap and baked a ~1 s, +63 deg opening turn into the
deployed reference (real-robot observation 2026-11-30).

Fix: rotate the WHOLE motion rigidly about the world z axis so the first
frame's pelvis yaw is 0. Joint angles are untouched (relative quantities);
world positions/orientations/velocities are premultiplied by Rz(-yaw0).
Choreography-relative geometry (the dance itself) is unchanged — this only
changes which compass direction the dance opens toward.

Run glo_ground_fix.py on the OUTPUT of this tool (aligned first, then ground
fix), then re-export/retrain; the current spliced checkpoint stays valid for
the motion it was trained on.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def wxyz(quat):
    """npz quats are wxyz; scipy wants xyzw."""
    return np.roll(quat, -1, axis=-1)


def yaw_of(q):  # q: (..., 4) wxyz
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--motion", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--yaw-deg", type=float, default=None,
                   help="override the rotation (degrees applied to every yaw, "
                        "i.e. new_yaw = old_yaw + yaw_deg); default rotates "
                        "frame-0 pelvis yaw to 0")
    args = p.parse_args()

    raw = dict(np.load(args.motion, allow_pickle=False))
    q = raw["body_quat_w"]
    pos = raw["body_pos_w"]
    lin = raw["body_lin_vel_w"]
    ang = raw["body_ang_vel_w"]

    yaw0 = float(yaw_of(q[:, 0, :])[0])
    theta = 0.0 if args.yaw_deg is None else np.radians(args.yaw_deg)
    theta = wrap(-yaw0) if args.yaw_deg is None else theta
    print(f"[align] frame0 pelvis yaw {np.degrees(yaw0):+.2f} deg -> rotate "
          f"by {np.degrees(theta):+.2f} deg")

    R = Rotation.from_rotvec([0.0, 0.0, theta])
    T, B = q.shape[:2]

    # positions: rotate xy, z untouched (pure z-rotation preserves z)
    pos_out = pos.copy()
    xy = pos[..., :2].reshape(-1, 2)
    c, s = np.cos(theta), np.sin(theta)
    xy = np.stack([xy[:, 0] * c - xy[:, 1] * s,
                   xy[:, 0] * s + xy[:, 1] * c], axis=-1)
    pos_out[..., :2] = xy.reshape(T, B, 2)

    # quats: world-frame premultiply R * q
    q_out = np.roll((R * Rotation.from_quat(
        wxyz(q).reshape(-1, 4))).as_quat().reshape(T, B, 4), 1, axis=-1)

    # velocities are world-frame vectors: rotate all three components
    def rot_vec(v):
        return v @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T

    lin_out, ang_out = rot_vec(lin), rot_vec(ang)

    # ---- verification ----
    dpos = np.abs(np.linalg.norm(pos_out, axis=-1) -
                  np.linalg.norm(pos, axis=-1)).max()
    yaw_new = yaw_of(q_out[:, 0, :])
    yaw_shift = wrap(yaw_new - yaw_of(q[:, 0, :]))
    ref = wrap(np.full(T, theta))
    shift_err = np.abs(wrap(yaw_shift - ref)).max()
    finite = all(np.isfinite(v[np.asarray(v.dtype.kind == "f")]).all()
                 for v in (pos_out, q_out, lin_out, ang_out))
    checks = {
        "norm_preservation_max_m": round(float(dpos), 9),
        "frame0_pelvis_yaw_after_deg": round(float(np.degrees(yaw_new[0])), 4),
        "yaw_shift_consistency_max_deg":
            round(float(np.degrees(shift_err)), 6),
        "frames": T, "bodies": B, "finite": bool(finite),
        "rotation_deg": round(float(np.degrees(theta)), 3),
    }
    print(json.dumps(checks, indent=2))
    if dpos > 1e-5 or checks["yaw_shift_consistency_max_deg"] > 1e-3 \
            or not finite or abs(checks["frame0_pelvis_yaw_after_deg"]) > 0.01:
        raise SystemExit("verification failed, not writing output")

    out = dict(raw)
    out["body_pos_w"] = pos_out.astype(np.float32)
    out["body_quat_w"] = q_out.astype(np.float32)
    out["body_lin_vel_w"] = lin_out.astype(np.float32)
    out["body_ang_vel_w"] = ang_out.astype(np.float32)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **out)
    print(f"[align] wrote {args.out}")


if __name__ == "__main__":
    main()
