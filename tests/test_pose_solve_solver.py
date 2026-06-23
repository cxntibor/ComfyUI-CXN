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


def test_solver_respects_fov_and_aspect():
    # Regression for the fixed-fov(45)/square-aspect bug: solve_pose must fit in
    # the SAME vertical fov and aspect ratio that the output will be rendered
    # with. Starting AT the true pose, the correct fov keeps a near-perfect fit,
    # while assuming the wrong fov pulls the fit measurably away.
    scene = trimesh.Scene(trimesh.creation.box(extents=(0.5, 0.2, 0.3)))
    w, h, fov = 160, 120, 62.0  # non-square, non-45 vertical fov
    truth = dict(pitch=3.0, yaw=18.0, roll=0.0, cam_x=0.05, cam_y=0.0, cam_z=2.0)
    target = render_silhouette(
        scene, truth["pitch"], truth["yaw"], truth["roll"],
        (truth["cam_x"], truth["cam_y"], truth["cam_z"]), fov, w, h,
    )

    def fit_iou(fov_solve):
        # render_size == max image side => the solver fits at full resolution,
        # so the fit space matches the evaluation space (no resize quantization).
        out = solve_pose(scene, target, truth, fov_deg=fov_solve, iterations=120, render_size=160)
        rec = render_silhouette(
            scene, out["pitch"], out["yaw"], out["roll"],
            (out["cam_x"], out["cam_y"], out["cam_z"]), fov, w, h,
        )
        return silhouette_iou(rec, target)

    iou_correct = fit_iou(fov)
    iou_wrong = fit_iou(45.0)
    assert iou_correct > 0.95           # correct fov + aspect keeps the true pose
    assert iou_correct > iou_wrong + 0.02  # the wrong fov assumption is worse
