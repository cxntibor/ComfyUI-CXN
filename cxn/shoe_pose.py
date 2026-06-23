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


def _resize_to(arr2d, shape) -> np.ndarray:
    """Nearest-neighbor resize of a 2D array to (h, w), pure numpy."""
    h, w = shape
    src_h, src_w = arr2d.shape
    if (src_h, src_w) == (h, w):
        return arr2d
    ys = np.linspace(0, src_h - 1, h).round().astype(int)
    xs = np.linspace(0, src_w - 1, w).round().astype(int)
    return arr2d[np.ix_(ys, xs)]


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


def _vfov_deg_from_result(result) -> float:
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
        raise RuntimeError(
            "ShoePose needs GeoCalib for camera calibration. Install the "
            "'geocalib' package (in requirements.txt); weights download on "
            "first use."
        ) from exc

    model = GeoCalib()
    img_t = torch.from_numpy(image_rgb.astype(np.float32) / 255.0).permute(2, 0, 1)
    result = model.calibrate(img_t)

    fov = float(fov_override) if fov_override > 0.0 else _vfov_deg_from_result(result)
    if use_gravity:
        up_world = gravity_to_render_up(_gravity_vec_from_result(result))
    return fov, up_world


def _model_extent_m(scene) -> float:
    """Largest bounding-box edge of the trimesh scene, in model units (meters)."""
    try:
        extents = scene.bounding_box.extents
        return float(np.max(extents))
    except Exception:
        return 0.3  # sane shoe-scale fallback


def _initial_pose(mask_bool, up_world, fov_deg, image_wh, model_extent_m, depth_cz=None) -> dict:
    """Coarse 6DoF init for the optimizer.

    Orientation seed: model 'up' aligned to up_world, toe (forward) seeded from
    the mask principal axis lifted into the camera plane. Translation: cam_z from
    depth if given else from silhouette-extent match; (cam_x, cam_y) place the
    model's projection near the mask centroid.
    """
    w, h = image_wh
    focal_px = 0.5 * h / np.tan(np.deg2rad(fov_deg) * 0.5)

    extent_px = mask_extent(mask_bool)
    cz = float(depth_cz) if depth_cz is not None else cz_from_extent(extent_px, model_extent_m, focal_px)
    cz = max(cz, 0.2)

    cx_px, cy_px = mask_centroid(mask_bool)
    # Camera offset is opposite the object's image location (object stays at origin).
    cam_x = -(cx_px - w * 0.5) / focal_px * cz
    cam_y = (cy_px - h * 0.5) / focal_px * cz  # image y-down -> world y-up

    # Orientation seed from gravity + mask major axis.
    ang = mask_principal_axis_angle(mask_bool)
    forward = np.array([np.cos(ang), -np.sin(ang), 0.0])  # in-plane, image y-down
    R = basis_to_matrix(up_world, forward)
    pitch, yaw, roll = euler_from_matrix(R)

    return dict(
        pitch=pitch, yaw=yaw, roll=roll,
        cam_x=float(cam_x), cam_y=float(cam_y), cam_z=float(cz),
    )


class ShoePose:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_3d": (MODEL_3D,),
                "image": ("IMAGE",),
                "mask": ("MASK",),
                "left_or_right": (
                    "BOOLEAN",
                    {"default": False, "label_on": "left", "label_off": "right"},
                ),
            },
            "optional": {
                "depth": ("IMAGE", {"tooltip": "Optional METRIC depth map (meters). Its median over the mask sets the camera standoff. A 0..1 normalized depth map will give a wrong scale."}),
                "fov_override": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 170.0, "step": 1.0}),
                "use_gravity": ("BOOLEAN", {"default": True}),
                "upright_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 5.0, "step": 0.1, "tooltip": "Prior keeping the shoe sole-down (aligned to gravity). Raise if the shoe renders sole-facing or upside-down; 0 disables."}),
                "iterations": ("INT", {"default": 200, "min": 10, "max": 2000, "step": 10}),
                "render_size": ("INT", {"default": 128, "min": 32, "max": 512, "step": 8}),
            },
        }

    RETURN_TYPES = (MODEL_3D, "FLOAT", "FLOAT", "FLOAT", "FLOAT", "FLOAT", "FLOAT", "FLOAT")
    RETURN_NAMES = ("model_3d", "cam_x", "cam_y", "cam_z", "pitch", "yaw", "roll", "fov")
    FUNCTION = "estimate"
    CATEGORY = "CXN/3D"

    def estimate(self, model_3d, image, mask, left_or_right,
                 depth=None, fov_override=0.0, use_gravity=True,
                 upright_strength=1.0, iterations=200, render_size=128):
        from .match_foot_pose import _mirror_shoe

        image_rgb = image_to_rgb_uint8(image)
        mask_bool = mask_to_bool(mask)
        if not mask_bool.any():
            raise RuntimeError("ShoePose: mask has no foreground pixels.")
        h, w = mask_bool.shape

        fov_deg, up_world = calibrate(image_rgb, use_gravity=use_gravity, fov_override=fov_override)

        scene = _mirror_shoe(model_3d.scene) if left_or_right else model_3d.scene

        depth_cz = None
        if depth is not None:
            depth_np = _to_numpy(depth)
            if depth_np.ndim == 4:
                depth_np = depth_np[0]
            if depth_np.ndim == 3:
                depth_np = depth_np[..., 0]
            if depth_np.shape != mask_bool.shape:
                depth_np = _resize_to(depth_np, mask_bool.shape)
            vals = depth_np[mask_bool]
            vals = vals[vals > 0]
            if vals.size:
                depth_cz = float(np.median(vals))

        init = _initial_pose(
            mask_bool, up_world, fov_deg, (w, h), _model_extent_m(scene), depth_cz=depth_cz
        )
        pose = solve_pose(
            scene, mask_bool, init, fov_deg=fov_deg,
            up_world=up_world, upright_weight=upright_strength,
            iterations=iterations, render_size=render_size,
        )

        out_model = Model3D(
            scene=scene,
            source_path=model_3d.source_path,
            textures=list(model_3d.textures),
        )
        return (
            out_model,
            pose["cam_x"], pose["cam_y"], pose["cam_z"],
            pose["pitch"], pose["yaw"], pose["roll"],
            float(fov_deg),
        )
