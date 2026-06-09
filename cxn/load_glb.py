from typing import List

from PIL import Image

import folder_paths

from .glb_loader import extract_embedded_textures, load_glb_as_scene
from .loader_common import (
    AXIS_OPTIONS,
    apply_axis_remap,
    build_axis_remap,
    list_model_files,
)
from .types import Model3D, MODEL_3D

_NO_FILES_SENTINEL = "(no .glb/.gltf files in input/3d)"
_GLB_EXTENSIONS = {".glb", ".gltf"}


def _list_glb_files() -> List[str]:
    return list_model_files(_GLB_EXTENSIONS, _NO_FILES_SENTINEL)


class LoadGLB:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_file": (_list_glb_files(),),
                "toe_axis": (AXIS_OPTIONS, {"default": "+X"}),
                "up_axis": (AXIS_OPTIONS, {"default": "+Z"}),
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
    ):
        if model_file == _NO_FILES_SENTINEL:
            raise RuntimeError(
                "No .glb/.gltf files found in ComfyUI/input/3d/. "
                "Drop a GLB or glTF file there and refresh the node."
            )

        path = folder_paths.get_annotated_filepath(model_file)
        try:
            scene = load_glb_as_scene(path)
        except Exception as e:
            raise RuntimeError(f"Failed to load GLB '{model_file}': {e}.") from e

        if not scene.geometry:
            raise RuntimeError(
                f"GLB '{model_file}' contains no valid meshes after import."
            )

        # Reorient into the canonical shoe frame so downstream MatchFootPose /
        # RenderFBX work regardless of the asset's authored axis layout.
        remap = build_axis_remap(toe_axis, up_axis)
        scene = apply_axis_remap(scene, remap)

        # GLB/glTF embed their own textures; surface them on Model3D for parity.
        textures: List[Image.Image] = extract_embedded_textures(scene)

        return (Model3D(scene=scene, source_path=path, textures=textures),)
