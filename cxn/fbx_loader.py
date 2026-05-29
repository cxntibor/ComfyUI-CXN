"""Direct FBX -> trimesh.Scene loader using pyassimp.

Trimesh 4.x does not natively route FBX through assimp, so we drive
pyassimp ourselves and build a trimesh.Scene from the result.
"""
from typing import List, Tuple

import numpy as np
import trimesh

import pyassimp


def load_fbx_as_scene(path: str) -> Tuple[trimesh.Scene, List[int]]:
    """Load an FBX file into a trimesh.Scene.

    Returns:
        (scene, material_indices) where material_indices[i] is the
        material index of the i-th geometry inserted into the scene.
    """
    scene = trimesh.Scene()
    material_indices: List[int] = []

    with pyassimp.load(path) as ascene:
        for i, m in enumerate(ascene.meshes):
            verts = np.asarray(m.vertices, dtype=np.float32)
            faces_raw = np.asarray(m.faces, dtype=np.int64)
            if verts.size == 0 or faces_raw.size == 0:
                continue
            # Drop any non-triangulated faces defensively.
            if faces_raw.ndim != 2 or faces_raw.shape[1] != 3:
                continue

            mesh = trimesh.Trimesh(vertices=verts, faces=faces_raw, process=False)

            normals = np.asarray(m.normals, dtype=np.float32) if len(m.normals) else None
            if normals is not None and normals.shape == verts.shape:
                mesh.vertex_normals = normals

            uv = None
            if len(m.texturecoords) and len(m.numuvcomponents) and m.numuvcomponents[0] >= 2:
                uv_raw = np.asarray(m.texturecoords[0], dtype=np.float32)
                if uv_raw.shape[0] == verts.shape[0]:
                    uv = uv_raw[:, :2].copy()
            if uv is not None:
                mesh.visual = trimesh.visual.texture.TextureVisuals(uv=uv)

            scene.add_geometry(mesh, geom_name=f"mesh_{i}")
            material_indices.append(int(m.materialindex))

    return scene, material_indices
