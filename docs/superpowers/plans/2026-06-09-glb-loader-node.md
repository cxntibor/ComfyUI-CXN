# GLB/glTF Loader Node Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a `LoadGLB` ComfyUI node that imports `.glb`/`.gltf` files (with embedded textures) and emits the same `Model3D` as the existing FBX loader, so `RenderFBX` and `MatchFootPose` consume it unchanged.

**Architecture:** Extract the axis-remap + file-listing helpers shared by both loaders into `cxn/loader_common.py`. Put pure GLB loading logic in `cxn/glb_loader.py` (mirrors the existing `fbx_loader.py` vs `load_fbx.py` split, and keeps it unit-testable). The `cxn/load_glb.py` node wires `folder_paths` + helpers together. Register the node in the top `__init__.py`.

**Tech Stack:** Python 3.10+, trimesh 4.x (native glTF/GLB loader), Pillow, NumPy, pytest.

---

## Important constraints

- **`folder_paths` is a ComfyUI runtime module** — not importable in a bare pytest run. Therefore: pure, testable logic lives in `loader_common.py` (axis math) and `glb_loader.py` (loading), neither of which imports `folder_paths` at module top. `loader_common.py` imports `folder_paths` lazily *inside* the file-listing functions. Node modules (`load_glb.py`, `load_fbx.py`) import `folder_paths` at top and are verified with `python -m py_compile` (not by importing them).
- **All commands run from the repo root** `/home/tibi/comfy/ComfyUI/custom_nodes/ComfyUI-CXN` (the current working directory).
- `cxn/__init__.py` is intentionally empty — importing `cxn.loader_common` / `cxn.glb_loader` does not trigger node imports.

## File structure

- Create: `cxn/loader_common.py` — `AXIS_OPTIONS`, `AXIS_VECTORS`, `build_axis_remap`, `apply_axis_remap`, `model_input_dir`, `list_model_files`.
- Create: `cxn/glb_loader.py` — `load_glb_as_scene`, `extract_embedded_textures`.
- Create: `cxn/load_glb.py` — `LoadGLB` node.
- Modify: `cxn/load_fbx.py` — import shared helpers from `loader_common` (behavior unchanged).
- Modify: `__init__.py` (top-level) — register `CXN_LoadGLB`; node imports are guarded on `__package__` so pytest (which imports the repo root as a Package) skips them while ComfyUI loads them normally.
- Modify: `pyproject.toml` — add `[tool.pytest.ini_options]` (`testpaths`, `pythonpath`, importlib mode) so `import cxn.*` resolves under pytest. No `conftest.py` / `tests/__init__.py` (they'd make pytest import the hyphen-named repo-root package and fail).
- Create: `tests/test_loader_common.py`, `tests/test_glb_loader.py`.

---

## Task 1: Shared helper module `loader_common.py`

**Files:**
- Create: `cxn/loader_common.py`
- Modify: `pyproject.toml` (add pytest config)
- Test: `tests/test_loader_common.py`

- [ ] **Step 1: Configure pytest in `pyproject.toml`**

Append this section to `pyproject.toml`. Do NOT add a root `conftest.py` or `tests/__init__.py`: the repo root has `__init__.py` (required by ComfyUI) with a hyphen-named, invalid package name, so any artifact that makes pytest treat the root as a package breaks collection. `pythonpath = ["."]` puts the repo root on `sys.path` so `import cxn.*` resolves; importlib mode avoids package-name derivation from the test paths.

```toml
[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["."]
addopts = "--import-mode=importlib"
```

- [ ] **Step 2: Write the failing tests**

Create `tests/test_loader_common.py`:

```python
import numpy as np
import pytest
import trimesh

from cxn.loader_common import AXIS_OPTIONS, apply_axis_remap, build_axis_remap


def test_axis_options_complete():
    assert AXIS_OPTIONS == ["+X", "-X", "+Y", "-Y", "+Z", "-Z"]


def test_build_axis_remap_is_proper_rotation():
    remap = build_axis_remap("+Y", "+Z")
    assert np.allclose(remap @ remap.T, np.eye(3))      # orthonormal
    assert np.isclose(np.linalg.det(remap), 1.0)         # proper rotation


def test_build_axis_remap_rejects_parallel_axes():
    with pytest.raises(RuntimeError):
        build_axis_remap("+X", "-X")


def test_apply_axis_remap_transforms_vertices():
    box = trimesh.creation.box()
    original = np.asarray(box.vertices, dtype=np.float64).copy()
    scene = trimesh.Scene(box)
    remap = build_axis_remap("+Y", "+Z")
    out = apply_axis_remap(scene, remap)
    geom = list(out.geometry.values())[0]
    assert np.allclose(np.asarray(geom.vertices), original @ remap.T)


def test_apply_axis_remap_identity_is_noop():
    scene = trimesh.Scene(trimesh.creation.box())
    out = apply_axis_remap(scene, np.eye(3))
    assert out is scene
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `pytest tests/test_loader_common.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'cxn.loader_common'`.

- [ ] **Step 4: Create `cxn/loader_common.py`**

```python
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
        if p.suffix.lower() in exts
    ]
    return sorted(files) if files else [sentinel]
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `pytest tests/test_loader_common.py -v`
Expected: PASS (5 passed).

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml cxn/loader_common.py tests/test_loader_common.py
git commit -m "feat: add shared loader_common helpers (axis remap, file listing)"
```

---

## Task 2: Refactor `load_fbx.py` to use `loader_common`

**Files:**
- Modify: `cxn/load_fbx.py` (replace the duplicated helpers with imports; behavior unchanged)

- [ ] **Step 1: Replace `cxn/load_fbx.py` with the refactored version**

Overwrite the whole file with the following. The axis constants/functions and the input-dir/listing logic now come from `loader_common`; the FBX-specific `_image_to_pil`, `_apply_textures_by_material`, and the texture inputs are kept verbatim.

```python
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
```

- [ ] **Step 2: Verify it compiles (cannot import — needs `folder_paths`)**

Run: `python -m py_compile cxn/load_fbx.py && echo OK`
Expected: `OK` (no syntax errors).

- [ ] **Step 3: Re-run the shared-helper tests (regression guard for the extracted logic)**

Run: `pytest tests/test_loader_common.py -v`
Expected: PASS (5 passed).

- [ ] **Step 4: Commit**

```bash
git add cxn/load_fbx.py
git commit -m "refactor: route LoadFBX through shared loader_common helpers"
```

---

## Task 3: Pure GLB loader `glb_loader.py`

**Files:**
- Create: `cxn/glb_loader.py`
- Test: `tests/test_glb_loader.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_glb_loader.py`:

```python
import numpy as np
import pytest
import trimesh
from PIL import Image

from cxn.glb_loader import extract_embedded_textures, load_glb_as_scene


def _make_textured_glb(path):
    mesh = trimesh.creation.box()
    img = Image.new("RGB", (8, 8), (200, 100, 50))
    uv = np.zeros((len(mesh.vertices), 2), dtype=np.float64)
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv, image=img)
    trimesh.Scene(mesh).export(str(path), file_type="glb")


def test_load_glb_returns_scene_with_geometry(tmp_path):
    p = tmp_path / "box.glb"
    _make_textured_glb(p)
    scene = load_glb_as_scene(str(p))
    assert isinstance(scene, trimesh.Scene)
    assert len(scene.geometry) >= 1


def test_extract_embedded_textures_finds_image(tmp_path):
    p = tmp_path / "box.glb"
    _make_textured_glb(p)
    scene = load_glb_as_scene(str(p))
    textures = extract_embedded_textures(scene)
    assert len(textures) >= 1
    assert all(isinstance(t, Image.Image) for t in textures)


def test_extract_embedded_textures_empty_when_none(tmp_path):
    p = tmp_path / "plain.glb"
    trimesh.Scene(trimesh.creation.box()).export(str(p), file_type="glb")
    scene = load_glb_as_scene(str(p))
    assert extract_embedded_textures(scene) == []


def test_load_glb_corrupt_file_raises(tmp_path):
    p = tmp_path / "bad.glb"
    p.write_bytes(b"not a real glb")
    with pytest.raises(Exception):
        load_glb_as_scene(str(p))
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_glb_loader.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'cxn.glb_loader'`.

- [ ] **Step 3: Create `cxn/glb_loader.py`**

```python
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
    (``image``). De-duplicated by object identity. Returns an empty list when
    nothing is found; never raises.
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_glb_loader.py -v`
Expected: PASS (4 passed).

NOTE — if `test_extract_embedded_textures_finds_image` fails because the reloaded material exposes the texture under a different attribute, inspect it once with
`python -c "import trimesh,numpy as np;from PIL import Image;m=trimesh.creation.box();m.visual=trimesh.visual.TextureVisuals(uv=np.zeros((len(m.vertices),2)),image=Image.new('RGB',(8,8),(200,100,50)));trimesh.Scene(m).export('/tmp/b.glb');s=trimesh.load('/tmp/b.glb',force='scene');g=list(s.geometry.values())[0];print([a for a in dir(g.visual.material) if 'image' in a.lower() or 'olor' in a.lower()])"`
and add the discovered attribute name to the `attr` tuple in `extract_embedded_textures`.

- [ ] **Step 5: Commit**

```bash
git add cxn/glb_loader.py tests/test_glb_loader.py
git commit -m "feat: add pure GLB/glTF loader (load_glb_as_scene, texture extraction)"
```

---

## Task 4: The `LoadGLB` node and registration

**Files:**
- Create: `cxn/load_glb.py`
- Modify: `__init__.py` (top-level)

- [ ] **Step 1: Create `cxn/load_glb.py`**

```python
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
```

- [ ] **Step 2: Register the node in the top-level `__init__.py`**

Add `LoadGLB` to the existing guarded `__init__.py`. The `if __package__:` guard is already present (added during Task 1's harness fix) so pytest can import the repo root without running the relative imports; keep it. Insert the `LoadGLB` import and its two mapping entries:

```python
"""ComfyUI-CXN custom nodes entry point.

ComfyUI imports this as a package, so the relative imports below resolve. When
the directory is imported outside ComfyUI (e.g. pytest collecting the repo, where
no parent package is established) the imports are skipped and empty mappings are
exposed. Import errors raised *while* loading as a real package still propagate,
so genuine node bugs surface in ComfyUI instead of being silently swallowed.
"""

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

if __package__:
    from .cxn.load_fbx import LoadFBX
    from .cxn.load_glb import LoadGLB
    from .cxn.render_fbx import RenderFBX
    from .cxn.match_foot_pose import MatchFootPose
    from .cxn.image_difference import ImageDifference

    NODE_CLASS_MAPPINGS = {
        "CXN_LoadFBX": LoadFBX,
        "CXN_LoadGLB": LoadGLB,
        "CXN_RenderFBX": RenderFBX,
        "CXN_MatchFootPose": MatchFootPose,
        "CXN_ImageDifference": ImageDifference,
    }

    NODE_DISPLAY_NAME_MAPPINGS = {
        "CXN_LoadFBX": "Load FBX Model",
        "CXN_LoadGLB": "Load GLB Model",
        "CXN_RenderFBX": "Render FBX",
        "CXN_MatchFootPose": "Match Foot Pose (SAM3D Body)",
        "CXN_ImageDifference": "CXN Image Difference",
    }

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
```

- [ ] **Step 3: Verify both node modules compile (cannot import — need `folder_paths`)**

Run: `python -m py_compile cxn/load_glb.py __init__.py && echo OK`
Expected: `OK`.

- [ ] **Step 4: Commit**

```bash
git add cxn/load_glb.py __init__.py
git commit -m "feat: add LoadGLB node and register CXN_LoadGLB"
```

---

## Task 5: Full verification

**Files:** none (verification only)

- [ ] **Step 1: Run the whole test suite**

Run: `pytest tests/ -v`
Expected: PASS (9 passed: 5 from `test_loader_common.py`, 4 from `test_glb_loader.py`).

- [ ] **Step 2: Compile-check every module that depends on `folder_paths`**

Run: `python -m py_compile cxn/load_fbx.py cxn/load_glb.py cxn/loader_common.py cxn/glb_loader.py __init__.py && echo OK`
Expected: `OK`.

- [ ] **Step 3: Confirm clean working tree**

Run: `git status --porcelain`
Expected: empty output (all changes committed).

---

## Self-review notes

- **Spec coverage:** embedded-only textures (Task 3 `extract_embedded_textures`, no IMAGE inputs in Task 4) ✓; `.glb`+`.gltf` listing (Task 4 `_GLB_EXTENSIONS`) ✓; `toe_axis`/`up_axis` retained with `+X`/`+Z` defaults (Task 4) ✓; identical `Model3D` output (Task 4 return) ✓; shared-helper extraction without changing FBX behavior (Tasks 1–2) ✓; node registration (Task 4) ✓; pytest with generated `.glb` + FBX regression guard (Tasks 1–3, 5) ✓; no new dependencies ✓.
- **Type consistency:** `build_axis_remap`/`apply_axis_remap`/`list_model_files`/`AXIS_OPTIONS` names are identical across `loader_common.py`, `load_fbx.py`, and `load_glb.py`. `load_glb_as_scene`/`extract_embedded_textures` names match between `glb_loader.py` and `load_glb.py`. `Model3D(scene, source_path, textures)` matches `cxn/types.py`.
- **Placeholders:** none — every code/command step contains full content.
