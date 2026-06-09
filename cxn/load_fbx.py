from typing import List

import numpy as np
import trimesh
from PIL import Image

import folder_paths

from .fbx_loader import load_fbx_as_scene
from .loader_common import (
    AXIS_OPTIONS,
    apply_axis_remap,
    build_axis_remap,
    list_model_files,
)
from .types import Model3D, MODEL_3D

_NO_FILES_SENTINEL = "(no .fbx files in input/3d)"
_FBX_EXTENSIONS = {".fbx"}


def _list_fbx_files() -> List[str]:
    return list_model_files(_FBX_EXTENSIONS, _NO_FILES_SENTINEL)


def _image_to_pil(image_tensor) -> Image.Image:
    arr = image_tensor.cpu().numpy() if hasattr(image_tensor, "cpu") else np.asarray(image_tensor)
    if arr.ndim == 4:
        arr = arr[0]
    arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def _apply_textures_by_material(
    scene: trimesh.Scene,
    material_indices: List[int],
    images: List[Image.Image],
) -> None:
    """Apply user-supplied images to all geometries whose material index matches."""
    if not images:
        return
    mat_to_img = dict(enumerate(images))  # 0->images[0], 1->images[1], ...

    for (name, geom), mat_idx in zip(scene.geometry.items(), material_indices):
        img = mat_to_img.get(mat_idx)
        if img is None or not isinstance(geom, trimesh.Trimesh):
            continue
        uv = getattr(geom.visual, "uv", None)
        try:
            geom.visual = trimesh.visual.texture.TextureVisuals(uv=uv, image=img)
        except Exception:
            mat = getattr(geom.visual, "material", None)
            if mat is not None:
                try:
                    mat.image = img
                except Exception:
                    pass


class LoadFBX:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_file": (_list_fbx_files(),),
                "toe_axis": (AXIS_OPTIONS, {"default": "+X"}),
                "up_axis": (AXIS_OPTIONS, {"default": "+Z"}),
            },
            "optional": {
                "texture_1": ("IMAGE",),
                "texture_2": ("IMAGE",),
                "texture_3": ("IMAGE",),
                "texture_4": ("IMAGE",),
                "texture_5": ("IMAGE",),
            },
        }

    RETURN_TYPES = (MODEL_3D,)
    RETURN_NAMES = ("model_3d",)
    FUNCTION = "load"
    CATEGORY = "CXN/3D"

    def load(
        self,
        model_file: str,
        toe_axis: str = "+X",
        up_axis: str = "+Z",
        texture_1=None,
        texture_2=None,
        texture_3=None,
        texture_4=None,
        texture_5=None,
    ):
        if model_file == _NO_FILES_SENTINEL:
            raise RuntimeError(
                "No .fbx files found in ComfyUI/input/3d/. "
                "Drop an FBX file there and refresh the node."
            )

        path = folder_paths.get_annotated_filepath(model_file)
        try:
            scene, material_indices = load_fbx_as_scene(path)
        except Exception as e:
            raise RuntimeError(
                f"Failed to load FBX '{model_file}': {e}. "
                "FBX support requires libassimp (apt install libassimp-dev) "
                "and the pyassimp Python package."
            ) from e

        if not scene.geometry:
            raise RuntimeError(
                f"FBX '{model_file}' contains no valid meshes after import."
            )

        # Reorient the shoe into the canonical frame so downstream MatchFootPose
        # / RenderFBX work with any FBX axis layout.
        remap = build_axis_remap(toe_axis, up_axis)
        scene = apply_axis_remap(scene, remap)

        textures: List[Image.Image] = [
            _image_to_pil(t)
            for t in (texture_1, texture_2, texture_3, texture_4, texture_5)
            if t is not None
        ]

        _apply_textures_by_material(scene, material_indices, textures)

        return (Model3D(scene=scene, source_path=path, textures=textures),)
