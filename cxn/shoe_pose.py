"""ShoePose node: estimate a photographed shoe's 6DoF pose for replacement.

Silhouette render-and-compare against the loaded mesh. GeoCalib provides the
vertical FOV and gravity; the pose is optimized in RenderFBX's output space so
the result is a drop-in for MatchFootPose -> RenderFBX.
"""

from typing import Tuple

import numpy as np

from .types import Model3D, MODEL_3D
from .pose_solve import (
    gravity_to_render_up,
    mask_centroid,
    mask_principal_axis_angle,
    mask_extent,
    cz_from_extent,
    euler_from_matrix,
    basis_to_matrix,
    solve_pose,
)


def _to_numpy(x):
    if x is None:
        return None
    if hasattr(x, "detach"):
        x = x.detach()
    if hasattr(x, "cpu"):
        x = x.cpu().numpy()
    return np.asarray(x)


def image_to_rgb_uint8(image) -> np.ndarray:
    """ComfyUI IMAGE (B,H,W,3) float 0..1 -> HxWx3 uint8 (batch index 0)."""
    arr = _to_numpy(image)
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise RuntimeError(f"Expected image (H,W,3); got shape {arr.shape}.")
    arr = np.clip(arr[:, :, :3], 0.0, 1.0)
    return (arr * 255.0).round().astype(np.uint8)


def mask_to_bool(mask) -> np.ndarray:
    """ComfyUI MASK (B,H,W) float 0..1 -> HxW bool (batch index 0)."""
    arr = _to_numpy(mask)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2:
        raise RuntimeError(f"Expected mask (H,W); got shape {arr.shape}.")
    return arr > 0.5


def _vfov_deg_from_result(result, image_h) -> float:
    cam = result["camera"]
    vfov = cam.vfov() if callable(getattr(cam, "vfov", None)) else cam.vfov
    vfov = _to_numpy(vfov).reshape(-1)[0]
    return float(np.degrees(vfov))


def _gravity_vec_from_result(result) -> np.ndarray:
    grav = result["gravity"]
    vec = grav.vec3d if hasattr(grav, "vec3d") else grav
    if callable(vec):
        vec = vec()
    return _to_numpy(vec).reshape(-1)[:3]


def calibrate(image_rgb, use_gravity: bool = True, fov_override: float = 0.0) -> Tuple[float, np.ndarray]:
    """Return (fov_deg, up_world). Lazily imports GeoCalib only when needed."""
    up_world = np.array([0.0, 1.0, 0.0])
    need_geocalib = (fov_override <= 0.0) or use_gravity
    if not need_geocalib:
        return float(fov_override), up_world

    try:
        import torch
        from geocalib import GeoCalib
    except Exception as exc:
        if fov_override > 0.0 and not use_gravity:
            return float(fov_override), up_world
        raise RuntimeError(
            "ShoePose needs GeoCalib for camera calibration. Install the "
            "'geocalib' package (in requirements.txt); weights download on "
            f"first use. Original error: {exc}"
        )

    model = GeoCalib()
    img_t = torch.from_numpy(image_rgb.astype(np.float32) / 255.0).permute(2, 0, 1)
    result = model.calibrate(img_t)

    fov = float(fov_override) if fov_override > 0.0 else _vfov_deg_from_result(result, image_rgb.shape[0])
    if use_gravity:
        up_world = gravity_to_render_up(_gravity_vec_from_result(result))
    return fov, up_world
