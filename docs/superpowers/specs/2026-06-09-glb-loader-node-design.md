# Design: GLB/glTF Loader Node (`LoadGLB`)

**Date:** 2026-06-09
**Status:** Approved (pre-implementation)

## Goal

Add a ComfyUI node to ComfyUI-CXN that imports `.glb` / `.gltf` 3D files,
which carry their textures embedded in the file. The node must be fully
output-compatible with the existing FBX loader (`LoadFBX`) so that downstream
nodes — `RenderFBX` and `MatchFootPose` — consume it without changes.

## Context

Relevant existing pieces:

- `cxn/types.py` — `Model3D(scene: trimesh.Scene, source_path: str,
  textures: List[PIL.Image])` and the `MODEL_3D` type string. This is the
  shared output type that flows downstream.
- `cxn/load_fbx.py` — `LoadFBX` node. Lists `.fbx` from `input/3d`, loads via
  **pyassimp** (`fbx_loader.py`), applies an axis remap (`toe_axis`/`up_axis`)
  into the canonical shoe frame (+X lateral, +Y up, +Z toe), and applies up to
  5 user-supplied texture images by material index.
- `cxn/render_fbx.py` / `cxn/match_foot_pose.py` — consume `Model3D`; they only
  read `.scene` (and `MatchFootPose` passes `.textures` through unchanged).
- Top-level `__init__.py` — registers nodes into `NODE_CLASS_MAPPINGS` /
  `NODE_DISPLAY_NAME_MAPPINGS`.

Key difference from FBX: **trimesh loads GLB/glTF natively** (no pyassimp), and
embedded textures come back already wired as `TextureVisuals` on the scene
geometry. So the GLB loader is simpler — no manual texture application.

## Decisions

- **Textures: embedded only.** Use the textures baked into the GLB/glTF. No
  optional `IMAGE` override inputs. `Model3D.textures` is best-effort populated
  from embedded images for metadata parity.
- **Extensions: `.glb` and `.gltf`.** Both handled transparently by trimesh.
- **Axis controls retained.** Keep `toe_axis`/`up_axis` with the same defaults
  as `LoadFBX` (`+X` / `+Z`) so downstream wiring and pose-matching are
  unchanged. The user selects the axes matching their asset, exactly as with
  FBX.

## Approach (chosen: A — extract shared helpers + new module)

Refactor to avoid duplicating the ~40 lines of axis logic:

1. New `cxn/loader_common.py` holding the pieces both loaders share:
   - `AXIS_OPTIONS`, `AXIS_VECTORS`
   - `build_axis_remap(toe_axis, up_axis)`
   - `apply_axis_remap(scene, remap)`
   - `model_input_dir()` (the `input/3d` dir, created if missing)
   - `list_model_files(extensions, sentinel)` — generalizes `_list_fbx_files`
   - `image_to_pil(image_tensor)` (used by `LoadFBX`; kept shared)
2. `cxn/load_fbx.py` imports these from `loader_common`; its behavior is
   unchanged (the FBX-specific texture-by-material logic stays in `load_fbx.py`).
3. New `cxn/load_glb.py` defines `LoadGLB`.
4. Register `CXN_LoadGLB` → display name "Load GLB Model" in top `__init__.py`.

Rejected alternatives:

- **B — duplicate axis helpers into `load_glb.py`.** Faster but copy-paste
  drift across two loaders.
- **C — merge both loaders into one configurable node.** Over-engineered; the
  inputs differ (FBX has texture inputs, GLB does not). YAGNI.

## The `LoadGLB` node

### Inputs

```
required:
  model_file: (sorted dropdown of *.glb / *.gltf under input/3d; sentinel if none)
  toe_axis:   ["+X","-X","+Y","-Y","+Z","-Z"]  default "+X"
  up_axis:    ["+X","-X","+Y","-Y","+Z","-Z"]  default "+Z"
```

No `optional` texture inputs (embedded-only).

### Output

```
RETURN_TYPES = (MODEL_3D,)
RETURN_NAMES = ("model_3d",)
CATEGORY     = "CXN/3D"
FUNCTION     = "load"
```

### `load()` flow

1. If `model_file` is the no-files sentinel → raise `RuntimeError` telling the
   user to drop a `.glb`/`.gltf` into `input/3d` and refresh.
2. Resolve path via `folder_paths.get_annotated_filepath(model_file)`.
3. `scene = trimesh.load(path, force='scene')`, wrapped in try/except → on
   failure raise `RuntimeError` naming the file and the trimesh error.
   `force='scene'` guarantees a `trimesh.Scene` even for single-mesh files.
4. If `not scene.geometry` → raise `RuntimeError("... contains no valid
   meshes ...")`.
5. `scene = apply_axis_remap(scene, build_axis_remap(toe_axis, up_axis))`.
6. Best-effort collect embedded `PIL.Image`s from each geometry's
   `visual.material` (baseColor texture / `.image`), de-duplicated by identity,
   into a `textures` list. Any extraction failure is swallowed (metadata only).
7. `return (Model3D(scene=scene, source_path=path, textures=textures),)`.

### File listing

`list_model_files({".glb", ".gltf"}, GLB_NO_FILES_SENTINEL)` in
`loader_common.py`; `LoadFBX` calls the same helper with `{".fbx"}` and its own
sentinel.

## Output compatibility

Returns the identical `Model3D(scene, source_path, textures)` with the same
canonical-frame remap applied. `RenderFBX` and `MatchFootPose` are unchanged
because they read `.scene` (and pass `.textures` through). `Model3D.textures`
being best-effort is safe: no downstream code renders from that list.

## Testing

Unit tests (pytest, no GPU/render):

- Generate a tiny textured box scene with trimesh, export to a tmp `.glb`.
- Assert: scene loads with non-empty geometry; axis remap is applied (vertices
  transform as expected for a non-identity axis pair); embedded texture surfaces
  in `Model3D.textures`; `source_path` is set.
- Error paths: no-files sentinel raises a clear error; a corrupt/empty file
  raises the wrapped `RuntimeError`.
- Regression: `LoadFBX` still imports and its helpers behave identically after
  extraction to `loader_common` (import-level test + an axis-remap unit test).

## Dependencies

None new — `trimesh` (already in `requirements.txt`) handles glTF/GLB.
