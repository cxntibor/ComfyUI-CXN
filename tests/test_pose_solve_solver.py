import os

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import numpy as np
import pytest
import trimesh

pyrender = pytest.importorskip("pyrender")
pytest.importorskip("scipy")

from cxn.pose_solve import render_silhouette, solve_pose, silhouette_iou


def _egl_ok():
    try:
        r = pyrender.OffscreenRenderer(8, 8)
        r.delete()
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _egl_ok(), reason="EGL/pyrender offscreen unavailable")


def test_solver_recovers_known_pose_from_silhouette():
    # Use an asymmetric mesh so the silhouette constrains rotation.
    scene = trimesh.Scene(trimesh.creation.box(extents=(0.5, 0.2, 0.3)))
    size = 96
    truth = dict(pitch=0.0, yaw=20.0, roll=0.0, cam_x=0.0, cam_y=0.0, cam_z=2.0)
    target = render_silhouette(
        scene, truth["pitch"], truth["yaw"], truth["roll"],
        (truth["cam_x"], truth["cam_y"], truth["cam_z"]), 45.0, size, size,
    )
    init = dict(pitch=5.0, yaw=5.0, roll=0.0, cam_x=0.0, cam_y=0.0, cam_z=2.2)
    out = solve_pose(scene, target, init, iterations=300, render_size=size)
    rec = render_silhouette(
        scene, out["pitch"], out["yaw"], out["roll"],
        (out["cam_x"], out["cam_y"], out["cam_z"]), 45.0, size, size,
    )
    assert silhouette_iou(rec, target) > 0.9
