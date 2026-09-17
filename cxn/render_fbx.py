import os

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

# pyrender pins PyOpenGL==3.1.0, whose EGL extension querier compares a bytes
# specifier against str prefixes and raises TypeError at import under EGL.
from OpenGL.raw.EGL import _types as _egl_types

_q = _egl_types._EGLQuerier
if isinstance(_q.prefix, str):
    _q.prefix = _q.prefix.encode()
if isinstance(_q.version_prefix, str):
    _q.version_prefix = _q.version_prefix.encode()

import numpy as np
import torch
import pyrender

from .types import MODEL_3D
from .render_utils import add_default_lights, euler_pose, trimesh_to_pyrender


class RenderFBX:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_3d": (MODEL_3D,),
                "x": ("FLOAT", {"default": 0.0, "min": -1000.0, "max": 1000.0, "step": 0.1}),
                "y": ("FLOAT", {"default": 0.0, "min": -1000.0, "max": 1000.0, "step": 0.1}),
                "z": ("FLOAT", {"default": 3.0, "min": -1000.0, "max": 1000.0, "step": 0.1}),
                "pitch": ("FLOAT", {"default": 0.0, "min": -360.0, "max": 360.0, "step": 1.0}),
                "yaw": ("FLOAT", {"default": 0.0, "min": -360.0, "max": 360.0, "step": 1.0}),
                "roll": ("FLOAT", {"default": 0.0, "min": -360.0, "max": 360.0, "step": 1.0}),
                "width": ("INT", {"default": 512, "min": 64, "max": 4096, "step": 8}),
                "height": ("INT", {"default": 512, "min": 64, "max": 4096, "step": 8}),
                "fov": ("FLOAT", {"default": 45.0, "min": 1.0, "max": 170.0, "step": 1.0}),
            },
            "optional": {
                "model_x": ("FLOAT", {"default": 0.0, "min": -1000.0, "max": 1000.0, "step": 0.01}),
                "model_y": ("FLOAT", {"default": 0.0, "min": -1000.0, "max": 1000.0, "step": 0.01}),
                "model_z": ("FLOAT", {"default": 0.0, "min": -1000.0, "max": 1000.0, "step": 0.01}),
                "model_pitch": ("FLOAT", {"default": 0.0, "min": -360.0, "max": 360.0, "step": 1.0}),
                "model_yaw": ("FLOAT", {"default": 0.0, "min": -360.0, "max": 360.0, "step": 1.0}),
                "model_roll": ("FLOAT", {"default": 0.0, "min": -360.0, "max": 360.0, "step": 1.0}),
                "light_intensity": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.1}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "render"
    CATEGORY = "CXN/3D"

    def render(
        self,
        model_3d,
        x: float,
        y: float,
        z: float,
        pitch: float,
        yaw: float,
        roll: float,
        width: int,
        height: int,
        fov: float,
        model_x: float = 0.0,
        model_y: float = 0.0,
        model_z: float = 0.0,
        model_pitch: float = 0.0,
        model_yaw: float = 0.0,
        model_roll: float = 0.0,
        light_intensity: float = 1.0,
    ):
        model_pose = euler_pose(model_x, model_y, model_z, model_pitch, model_yaw, model_roll)
        pscene = trimesh_to_pyrender(model_3d.scene, model_pose=model_pose)
        add_default_lights(pscene, light_intensity)

        camera = pyrender.PerspectiveCamera(
            yfov=np.deg2rad(fov),
            aspectRatio=float(width) / float(height),
        )
        pscene.add(camera, pose=euler_pose(x, y, z, pitch, yaw, roll))

        renderer = pyrender.OffscreenRenderer(viewport_width=width, viewport_height=height)
        try:
            color, _depth = renderer.render(pscene)
        finally:
            renderer.delete()

        img = color.astype(np.float32) / 255.0  # (H, W, 3)
        tensor = torch.from_numpy(np.ascontiguousarray(img)).unsqueeze(0)  # (1, H, W, 3)
        return (tensor,)
