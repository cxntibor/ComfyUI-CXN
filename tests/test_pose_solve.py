import numpy as np
import pytest

from cxn.pose_solve import (
    gravity_to_render_up,
    mask_centroid,
    mask_principal_axis_angle,
    mask_extent,
    silhouette_iou,
    cz_from_extent,
    basis_to_matrix,
    euler_from_matrix,
    up_axis_world,
    upright_penalty,
)


def test_gravity_to_render_up_flips_and_negates():
    # GeoCalib cam frame: y-down, gravity points down => +y in cam frame.
    up = gravity_to_render_up([0.0, 1.0, 0.0])
    assert np.allclose(up, [0.0, 1.0, 0.0])  # -> +y up in render frame
    assert np.isclose(np.linalg.norm(up), 1.0)


def test_gravity_to_render_up_degenerate_defaults_to_y():
    assert np.allclose(gravity_to_render_up([0.0, 0.0, 0.0]), [0.0, 1.0, 0.0])


def test_mask_centroid_of_rectangle():
    m = np.zeros((100, 100), dtype=bool)
    m[20:40, 60:80] = True  # rows 20..39, cols 60..79
    cx, cy = mask_centroid(m)
    assert np.isclose(cx, 69.5, atol=0.5)
    assert np.isclose(cy, 29.5, atol=0.5)


def test_mask_centroid_empty_raises():
    with pytest.raises(ValueError):
        mask_centroid(np.zeros((10, 10), dtype=bool))


def test_principal_axis_angle_horizontal_rectangle():
    m = np.zeros((100, 200), dtype=bool)
    m[48:52, 20:180] = True  # long axis along x
    ang = mask_principal_axis_angle(m)
    assert abs(ang) < np.deg2rad(5)  # ~0 radians


def test_principal_axis_angle_vertical_rectangle():
    m = np.zeros((200, 100), dtype=bool)
    m[20:180, 48:52] = True  # long axis along y
    ang = mask_principal_axis_angle(m)
    assert abs(abs(ang) - np.pi / 2) < np.deg2rad(5)


def test_mask_extent_tracks_long_side():
    m = np.zeros((100, 200), dtype=bool)
    m[48:52, 20:180] = True
    assert mask_extent(m) > 150


def test_silhouette_iou_identical_is_one():
    m = np.zeros((10, 10), dtype=bool)
    m[2:8, 2:8] = True
    assert silhouette_iou(m, m) == 1.0


def test_silhouette_iou_disjoint_is_zero():
    a = np.zeros((10, 10), dtype=bool)
    a[0:3, 0:3] = True
    b = np.zeros((10, 10), dtype=bool)
    b[7:10, 7:10] = True
    assert silhouette_iou(a, b) == 0.0


def test_silhouette_iou_empty_union_is_zero():
    z = np.zeros((10, 10), dtype=bool)
    assert silhouette_iou(z, z) == 0.0


def test_cz_from_extent_is_decreasing_in_target():
    near = cz_from_extent(target_extent_px=400, model_extent_m=0.3, focal_px=800)
    far = cz_from_extent(target_extent_px=100, model_extent_m=0.3, focal_px=800)
    assert far > near  # smaller apparent size => further away


def test_basis_to_matrix_is_orthonormal_rotation():
    R = basis_to_matrix([0, 1, 0], [0, 0, 1])  # up=+Y, forward=+Z
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-9)
    assert np.isclose(np.linalg.det(R), 1.0, atol=1e-9)
    # Columns are [side, up, forward]; up=+Y and forward=+Z as given.
    assert np.allclose(R[:, 1], [0, 1, 0], atol=1e-9)
    assert np.allclose(R[:, 2], [0, 0, 1], atol=1e-9)


def test_up_axis_world_matches_euler_convention():
    from cxn.render_utils import euler_pose

    for pitch, yaw, roll in [(0, 0, 0), (0, 90, 0), (90, 0, 0), (12, -34, 8), (180, 0, 0)]:
        expected = euler_pose(0, 0, 0, pitch, yaw, roll)[:3, 1]
        assert np.allclose(up_axis_world(pitch, yaw, roll), expected, atol=1e-9)


def test_upright_penalty_zero_when_sole_down():
    # Upright (sole down): model up axis == world up -> no penalty.
    assert upright_penalty(0, 0, 0, [0, 1, 0]) < 1e-9
    assert upright_penalty(0, 45, 0, [0, 1, 0]) < 1e-9  # yaw about up doesn't tilt


def test_upright_penalty_large_for_sole_facing_and_upside_down():
    sole_facing = upright_penalty(90, 0, 0, [0, 1, 0])   # up axis -> +Z, dot 0
    upside_down = upright_penalty(180, 0, 0, [0, 1, 0])  # up axis -> -Y, dot -1
    assert abs(sole_facing - 1.0) < 1e-6
    assert abs(upside_down - 2.0) < 1e-6
    assert upside_down > sole_facing > 0.0


def test_upright_penalty_zero_for_degenerate_up():
    assert upright_penalty(90, 0, 0, [0, 0, 0]) == 0.0  # no gravity info -> no penalty


def test_solve_pose_builds_renderer_once(monkeypatch):
    # Performance regression guard: the optimizer must reuse one persistent
    # renderer across all evaluations, not rebuild the scene/GL context per eval.
    import cxn.pose_solve as ps

    target = np.zeros((40, 40), dtype=bool)
    target[10:30, 10:30] = True
    count = {"n": 0}

    class FakeRenderer:
        def __init__(self, scene, fov_deg, width, height):
            count["n"] += 1

        def render(self, pitch, yaw, roll, cam_xyz):
            return target.copy()  # constant -> objective is flat, solver stops fast

        def close(self):
            pass

    monkeypatch.setattr(ps, "_SilhouetteRenderer", FakeRenderer)
    init = dict(pitch=0.0, yaw=0.0, roll=0.0, cam_x=0.0, cam_y=0.0, cam_z=2.0)
    out = ps.solve_pose(object(), target, init, fov_deg=50.0, iterations=20, render_size=40)
    assert count["n"] == 1
    assert set(out) == {"pitch", "yaw", "roll", "cam_x", "cam_y", "cam_z"}


def test_euler_from_matrix_round_trips_with_euler_pose():
    from cxn.render_utils import euler_pose

    pitch, yaw, roll = 12.0, -34.0, 8.0
    R = euler_pose(0, 0, 0, pitch, yaw, roll)[:3, :3]
    p, y, r = euler_from_matrix(R)
    assert np.allclose([p, y, r], [pitch, yaw, roll], atol=1e-4)
