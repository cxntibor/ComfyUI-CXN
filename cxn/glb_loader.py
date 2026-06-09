"""Direct GLB/glTF -> trimesh.Scene loader.

trimesh loads glTF/GLB natively with embedded textures already wired as
TextureVisuals, so (unlike the FBX path) we need neither pyassimp nor manual
texture application. This module holds the pure loading logic with no ComfyUI
``folder_paths`` dependency so it can be unit-tested standalone.
"""
from typing import List

import trimesh
from PIL import Image


def load_glb_as_scene(path: str) -> trimesh.Scene:
    """Load a .glb/.gltf file into a trimesh.Scene.

    ``force='scene'`` guarantees a Scene even for single-mesh files.
    """
    scene = trimesh.load(path, force="scene")
    if not isinstance(scene, trimesh.Scene):
        raise RuntimeError(
            f"Expected a trimesh.Scene from '{path}', got {type(scene).__name__}."
        )
    return scene


def extract_embedded_textures(scene: trimesh.Scene) -> List[Image.Image]:
    """Best-effort collection of embedded PIL images from a loaded scene.

    Handles glTF PBR materials (``baseColorTexture``) and trimesh SimpleMaterial
    (``image``). De-duplicated by object identity. Tolerates geometries with no
    visual/material and returns an empty list when nothing is found. Intended for
    scenes produced by ``load_glb_as_scene`` (a valid trimesh.Scene).
    """
    images: List[Image.Image] = []
    seen = set()
    for geom in scene.geometry.values():
        material = getattr(getattr(geom, "visual", None), "material", None)
        if material is None:
            continue
        for attr in ("baseColorTexture", "image"):
            img = getattr(material, attr, None)
            if isinstance(img, Image.Image) and id(img) not in seen:
                seen.add(id(img))
                images.append(img)
    return images
