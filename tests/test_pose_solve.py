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


def test_euler_from_matrix_round_trips_with_euler_pose():
    from cxn.render_utils import euler_pose

    pitch, yaw, roll = 12.0, -34.0, 8.0
    R = euler_pose(0, 0, 0, pitch, yaw, roll)[:3, :3]
    p, y, r = euler_from_matrix(R)
    assert np.allclose([p, y, r], [pitch, yaw, roll], atol=1e-4)
