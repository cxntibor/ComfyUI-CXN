"""Shared helpers for the CXN 3D model loader nodes.

Holds the axis-remap math (used to reorient an imported model into the pack's
canonical shoe frame) and the input-directory / file-listing helpers shared by
the FBX and GLB loaders. ``folder_paths`` (a ComfyUI runtime module) is imported
lazily inside the file helpers so the pure axis helpers can be imported and
unit-tested outside ComfyUI.
"""
import os
from pathlib import Path
from typing import Iterable, List

import numpy as np
import trimesh

AXIS_OPTIONS = ["+X", "-X", "+Y", "-Y", "+Z", "-Z"]
AXIS_VECTORS = {
    "+X": np.array([1.0, 0.0, 0.0]),
    "-X": np.array([-1.0, 0.0, 0.0]),
    "+Y": np.array([0.0, 1.0, 0.0]),
    "-Y": np.array([0.0, -1.0, 0.0]),
    "+Z": np.array([0.0, 0.0, 1.0]),
    "-Z": np.array([0.0, 0.0, -1.0]),
}


def build_axis_remap(toe_axis_label: str, up_axis_label: str) -> np.ndarray:
    """Return the 3x3 rotation matrix converting model-local coords into the
    pack's canonical shoe frame (+X = lateral, +Y = up, +Z = toe).

    ``toe_axis_label`` / ``up_axis_label`` name which model-local axis points in
    the toe and "top of shoe" directions. They must be perpendicular.
    """
    toe = AXIS_VECTORS[toe_axis_label]
    up = AXIS_VECTORS[up_axis_label]
    if abs(float(np.dot(toe, up))) > 1e-6:
        raise RuntimeError(
            f"toe_axis ({toe_axis_label}) and up_axis ({up_axis_label}) "
            "must be on different XYZ axes."
        )
    lateral = np.cross(up, toe)
    # Rows are the canonical X/Y/Z directions in model-local coords.
    return np.stack([lateral, up, toe], axis=0)


def apply_axis_remap(scene: trimesh.Scene, remap: np.ndarray) -> trimesh.Scene:
    """Rotate every Trimesh in the scene so its model-local axes align with the
    canonical shoe frame. UVs and faces are preserved. Identity short-circuits.
    """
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


def model_input_dir() -> str:
    """The ``input/3d`` directory under ComfyUI's input dir, created if missing."""
    import folder_paths

    d = os.path.join(folder_paths.get_input_directory(), "3d")
    os.makedirs(d, exist_ok=True)
    return d


def list_model_files(extensions: Iterable[str], sentinel: str) -> List[str]:
    """List model files under ``input/3d`` whose suffix is in ``extensions``
    (lowercase, dot-prefixed, e.g. ``{".glb", ".gltf"}``), as paths relative to
    ComfyUI's input dir. Returns ``[sentinel]`` when none are found.
    """
    import folder_paths

    exts = {e.lower() for e in extensions}
    base = Path(folder_paths.get_input_directory())
    files = [
        str(p.relative_to(base)).replace("\\", "/")
        for p in Path(model_input_dir()).rglob("*")
        if p.is_file() and p.suffix.lower() in exts
    ]
    return sorted(files) if files else [sentinel]
