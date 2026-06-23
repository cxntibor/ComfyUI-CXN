# ShoePose Node — Design Spec

Date: 2026-06-23
Status: Approved (brainstorming)

## Goal

Add a ComfyUI node `CXN_ShoePose` that, given a photo, a mask of the shoe in
that photo, and a loaded 3D shoe model, estimates the **6DoF pose** of the
photographed shoe and emits it in a form that is a **drop-in replacement for
`MatchFootPose`** into the `RenderFBX` node. The downstream use case is **shoe
replacement**: render the supplied 3D model in the same position/orientation as
the (different) shoe in the photo, so it can be composited in place.

## Why not Objectron or Any6D

The ComfyUI runtime is a Docker container based on `nvcr.io/nvidia/pytorch:25.11-py3`
(Ubuntu 24.04, **CUDA 13.0**, **PyTorch 2.10.0a0**, Python 3.12, `uv` venv).
Custom-node dependencies are auto-installed at container start by `entrypoint.sh`
(`uv pip install -r` over every `custom_nodes/*/requirements.txt`). The "seamless"
requirement is therefore: deps in `requirements.txt` + weights auto-downloaded on
first use, nothing else.

- **MediaPipe Objectron**: no Python 3.12/3.13 wheel; the solution is discontinued
  and has no MediaPipe Tasks replacement. Out.
- **Any6D**: hard-requires Python 3.9 and CUDA C++ builds (FoundationPose,
  nvdiffrast, kaolin 0.16, PyTorch3D, bop_toolkit, Eigen) plus multi-GB
  checkpoints. None of this `pip install`s against torch 2.10a0 / CUDA 13; it
  would always need a separate env / sidecar. Out for in-process use.
- Every off-the-shelf novel-object 6DoF model (FoundationPose, MegaPose, SAM-6D)
  needs the same CUDA-build stack. Out.

## Engine: silhouette render-and-compare (model-based)

Because the photographed shoe is a **different instance** than the 3D model,
**texture/feature matching is unusable** (it would match two different objects).
Alignment must be **shape-based**, on the shoe **mask**, which both shoes share as
a category. We fit the *known model's* silhouette to the photo's shoe mask.

Pure-Python/torch pieces only, all installable against the container torch with
auto-downloading weights:

- **GeoCalib** (`cvg/GeoCalib`, Apache-2.0) — single-image intrinsics (vertical
  FOV) + **gravity** direction. Gravity fixes "up" (sole-down) and removes most
  silhouette ambiguity. Chosen over PerspectiveFields (detectron2-heavy, less
  maintained).
- **pyrender** (already a dep) — render the model silhouette; also used by
  `RenderFBX`.
- **opencv** (already a dep) — mask geometry, image conversion.
- **scipy** — gradient-free 6DoF optimization.

## Architecture

New files:

- `cxn/shoe_pose.py` — the `ShoePose` node (ComfyUI I/O, tensor<->numpy,
  orchestration, lazy heavy imports).
- `cxn/pose_solve.py` — small, unit-testable pose math: gravity conversion,
  mask geometry (centroid / principal axis / extent), silhouette IoU,
  initialization formulas, pose<->euler decomposition. No ComfyUI/torch deps;
  numpy + (lazy) pyrender for the render step only.

Reuses from `cxn/`:
- `render_utils.euler_pose` (the `Ry@Rx@Rz` pose convention).
- `match_foot_pose._euler_yxz_from_matrix` (decode that convention) and
  `match_foot_pose._mirror_shoe` (left-foot mirror). These may be lifted into a
  shared helper if cleaner during implementation.
- `types.Model3D`, `types.MODEL_3D`.

### Pipeline (per execution)

1. **Calibrate** — GeoCalib on the image → vertical FOV (→ intrinsics `K`) +
   gravity. Skipped/overridden by `fov_override` (>0) and `use_gravity`.
2. **Coarse pose** — from the **mask**: up from gravity (`-g_render`), toe
   direction & in-plane angle from the mask principal axis, `(cx, cy)` so the
   projected silhouette centroid matches the mask centroid, `cz` from the DEPTH
   input (median over mask, metric) if present else from silhouette-extent match.
   `left_or_right` mirrors the model.
3. **Refine** — scipy gradient-free optimization of all 6 DOF maximizing
   **silhouette IoU** between the pyrender render and the mask, coarse-to-fine at
   `render_size` resolution.
4. **Convert** — the solved values are already in RenderFBX output space (we
   optimize directly there): rotation → `(pitch,yaw,roll)` via
   `_euler_yxz_from_matrix`; camera position → `(cam_x,cam_y,cam_z)`; `fov` from
   GeoCalib/override. No OpenCV→OpenGL reprojection.

### Coordinate conventions

We optimize **directly in RenderFBX's setup** — model at origin transformed by
`euler_pose(0,0,0, pitch,yaw,roll)`, camera at `euler_pose(cx,cy,cz, 0,0,0)`
looking −Z with `yfov` from GeoCalib. Whatever 6 values win the silhouette fit
*are* the outputs, so there is no fragile reprojection step.

The only cross-convention conversion is **gravity**: GeoCalib returns it in a
camera frame (x-right, y-down, z-forward); map to pyrender (y-up, z-back) with the
same flip `match_foot_pose` uses: `g_render = [gx, -gy, -gz]`. The model up axis is
constrained to `-g_render`.

## Node I/O

```
required:
  model_3d      MODEL_3D
  image         IMAGE                # (B,H,W,3) float 0..1
  mask          MASK                 # (B,H,W) float 0..1
  left_or_right BOOLEAN  left/right  # mirror the model
optional:
  depth         IMAGE   (none)       # optional metric depth; sets cz when present
  fov_override  FLOAT   0.0          # >0 skips GeoCalib fov
  use_gravity   BOOLEAN True         # use GeoCalib gravity as up-constraint
  iterations    INT     200          # optimizer budget
  render_size   INT     128          # silhouette resolution (speed knob)

RETURN_TYPES = (MODEL_3D, FLOAT,FLOAT,FLOAT, FLOAT,FLOAT,FLOAT, FLOAT)
RETURN_NAMES = (model_3d, cam_x,cam_y,cam_z, pitch,yaw,roll, fov)   # == MatchFootPose
FUNCTION = "estimate"; CATEGORY = "CXN/3D"
```

Batch index 0 is used (RenderFBX emits a batch of 1). Tensors converted to
numpy/uint8 for GeoCalib & cv2.

Registered in `__init__.py` as `CXN_ShoePose` → display "Shoe Pose".

## Error handling

- Validate `image`/`mask` shapes and that the mask is non-empty (clear
  `RuntimeError` otherwise).
- GeoCalib import/weights failure → actionable error naming the pip package and
  that weights download on first use; honored only when calibration is actually
  needed (i.e. `fov_override<=0` or `use_gravity`).
- Empty/degenerate mask (no foreground, zero extent) → explicit error rather than
  a silent bad pose.
- EGL/pyrender unavailable → propagate (same as RenderFBX), since rendering is
  required for the fit.

## Testing (TDD, ≥80% on `pose_solve.py` + node wiring)

Harness matches the repo: `pyproject` pytest config, `__package__` guard, heavy
modules stubbed via `monkeypatch.setitem(sys.modules, ...)`.

- **Pure unit** (`pose_solve.py`): gravity→render-up flip; mask centroid /
  principal-axis angle / extent on a synthetic rotated rectangle; silhouette IoU;
  `cz`-from-extent monotonicity; `euler_pose(R)` → `_euler_yxz_from_matrix`
  round-trip.
- **Solver round-trip** (integration, skips if EGL/pyrender absent): render the
  mesh silhouette at a known pose, feed it back as `mask`, assert recovery within
  tolerance.
- **Node**: synthetic IMAGE/MASK + tiny box `Model3D`, GeoCalib stubbed, solver
  stubbed/short — assert 8-tuple shape/types and the `left_or_right` mirror path.

## Dependencies added

`requirements.txt` / `pyproject.toml`: `geocalib`, `scipy`. (`opencv-python`,
`pyrender`, `trimesh`, `numpy` already present. `kornia` NOT needed — texture
matching dropped.)

## Out of scope

- Compositing the rendered model back into the photo (separate downstream node).
- Multi-shoe detection (one mask = one shoe per call; run twice for a pair).
- Sidecar / external-process execution (explicitly rejected).
```
