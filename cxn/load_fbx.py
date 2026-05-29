import os
from pathlib import Path
from typing import List

import numpy as np
import trimesh
from PIL import Image

import folder_paths

from .fbx_loader import load_fbx_as_scene
from .types import Model3D, MODEL_3D

_NO_FILES_SENTINEL = "(no .fbx files in input/3d)"

_AXIS_OPTIONS = ["+X", "-X", "+Y", "-Y", "+Z", "-Z"]
_AXIS_VECTORS = {
    "+X": np.array([1.0, 0.0, 0.0]),
    "-X": np.array([-1.0, 0.0, 0.0]),
    "+Y": np.array([0.0, 1.0, 0.0]),
    "-Y": np.array([0.0, -1.0, 0.0]),
    "+Z": np.array([0.0, 0.0, 1.0]),
    "-Z": np.array([0.0, 0.0, -1.0]),
}


def _build_axis_remap(toe_axis_label: str, up_axis_label: str) -> np.ndarray:
    """Return the 3x3 rotation matrix that converts FBX-local coords into the
    pack's canonical shoe frame (+X = lateral, +Y = up, +Z = toe).

    Canonical frame meaning: at default render (camera (0,0,1) looking -Z,
    no model rotation) the shoe presents a FRONTAL view -- the toe (+Z)
    faces the camera, the top of the shoe (+Y) is image-up, and the lateral
    axis (+X) is image-right.

    ``toe_axis_label`` / ``up_axis_label`` name which FBX-local axis points
    in the toe and "top of shoe" directions respectively. They must be
    perpendicular (cannot share an axis).
    """
    toe = _AXIS_VECTORS[toe_axis_label]
    up = _AXIS_VECTORS[up_axis_label]
    if abs(float(np.dot(toe, up))) > 1e-6:
        raise RuntimeError(
            f"toe_axis ({toe_axis_label}) and up_axis ({up_axis_label}) "
            "must be on different XYZ axes."
        )
    lateral = np.cross(up, toe)
    # Rows of the matrix are the canonical X / Y / Z directions expressed in
    # FBX-local coords -- i.e. (lateral, up, toe). Multiplying v_fbx by this
    # matrix gives v_canonical.
    return np.stack([lateral, up, toe], axis=0)


def _apply_axis_remap(scene: trimesh.Scene, remap: np.ndarray) -> trimesh.Scene:
    """Rotate every Trimesh in the scene so its FBX-local axes align with the
    canonical shoe frame. UVs and faces are preserved.
    """
    # Identity short-circuit so we don't churn vertex buffers when not needed.
    if np.allclose(remap, np.eye(3)):
        return scene
    out = trimesh.Scene()
    remap_t = remap.T  # vertices stored as rows -> apply transpose on the right
    for name, geom in scene.geometry.items():
        if not isinstance(geom, trimesh.Trimesh):
            out.add_geometry(geom, geom_name=name)
            continue
        new_geom = geom.copy()
        new_geom.vertices = np.asarray(new_geom.vertices, dtype=np.float64) @ remap_t
        new_geom._cache.clear()  # invalidate cached normals/bounds
        out.add_geometry(new_geom, geom_name=name)
    return out


def _fbx_input_dir() -> str:
    d = os.path.join(folder_paths.get_input_directory(), "3d")
    os.makedirs(d, exist_ok=True)
    return d


def _list_fbx_files() -> List[str]:
    base = Path(folder_paths.get_input_directory())
    files = [
        str(p.relative_to(base)).replace("\\", "/")
        for p in Path(_fbx_input_dir()).rglob("*")
        if p.suffix.lower() == ".fbx"
    ]
    return sorted(files) if files else [_NO_FILES_SENTINEL]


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
                "toe_axis": (_AXIS_OPTIONS, {"default": "+X"}),
                "up_axis": (_AXIS_OPTIONS, {"default": "+Z"}),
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

        # Reorient the shoe into the canonical frame (+X = toe, +Z = up) so
        # downstream MatchFootPose / RenderFBX work with any FBX axis layout.
        remap = _build_axis_remap(toe_axis, up_axis)
        scene = _apply_axis_remap(scene, remap)

        textures: List[Image.Image] = [
            _image_to_pil(t)
            for t in (texture_1, texture_2, texture_3, texture_4, texture_5)
            if t is not None
        ]

        _apply_textures_by_material(scene, material_indices, textures)

        return (Model3D(scene=scene, source_path=path, textures=textures),)
