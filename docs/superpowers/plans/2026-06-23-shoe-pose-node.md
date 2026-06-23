# ShoePose Node Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a ComfyUI node `CXN_ShoePose` that estimates a photographed shoe's 6DoF pose from an image + mask and emits a `RenderFBX`-compatible pose tuple, for replacing the photographed shoe with a loaded 3D model.

**Architecture:** Silhouette render-and-compare. Calibrate the image with GeoCalib (vertical FOV + gravity), then optimize the loaded mesh's 6DoF pose so its pyrender silhouette matches the shoe mask. We optimize *directly* in RenderFBX's output space (model at origin rotated by `euler_pose`, camera at `(cx,cy,cz)` looking −Z), so the winning 6 values are the outputs — no reprojection. Texture matching is intentionally not used (the photographed shoe is a different instance than the model).

**Tech Stack:** numpy, scipy (gradient-free optimization), pyrender + trimesh (silhouette render, already deps), opencv (already dep), GeoCalib (intrinsics + gravity, new dep).

## Global Constraints

- Runtime is a Docker container: `nvcr.io/nvidia/pytorch:25.11-py3` — Python 3.12, torch 2.10.0a0, CUDA 13.0. New deps MUST be pure-Python/torch wheels installable there (no CUDA C++ builds).
- Seamless install: new deps go in `requirements.txt` (auto-installed by `entrypoint.sh`); model weights auto-download on first use. No sidecar, no external shell calls.
- `pyproject.toml` requires-python `>=3.10`; keep code 3.10-compatible (no 3.12-only syntax).
- Test harness: `pyproject` pytest config already sets `testpaths=["tests"]`, `pythonpath=["."]`, `--import-mode=importlib`. Root `__init__.py` guards node imports behind `if __package__:`. Do NOT add `conftest.py` or `tests/__init__.py`. Stub heavy/optional modules with `monkeypatch.setitem(sys.modules, "<name>", fake)`.
- Output tuple MUST be byte-identical in shape/order to `MatchFootPose`: `(model_3d, cam_x, cam_y, cam_z, pitch, yaw, roll, fov)`, types `(MODEL_3D, FLOAT, FLOAT, FLOAT, FLOAT, FLOAT, FLOAT, FLOAT)`.
- Rotation convention everywhere: `euler_pose` builds `Ry(yaw) @ Rx(pitch) @ Rz(roll)` from degrees; decoders must match.
- EGL: test files that import pyrender set `os.environ.setdefault("PYOPENGL_PLATFORM", "egl")` at the top (match existing tests).

---

### Task 1: Pure pose-math primitives (`cxn/pose_solve.py`)

**Files:**
- Create: `cxn/pose_solve.py`
- Test: `tests/test_pose_solve.py`

**Interfaces:**
- Consumes: nothing (numpy only).
- Produces:
  - `gravity_to_render_up(gravity_cam) -> np.ndarray` — unit up-vector (3,) in pyrender frame.
  - `mask_centroid(mask) -> tuple[float, float]` — `(cx, cy)` pixel centroid; raises `ValueError` if empty.
  - `mask_principal_axis_angle(mask) -> float` — major-axis angle in radians, range `(-pi/2, pi/2]`, measured from +x toward +y (image coords).
  - `mask_extent(mask) -> float` — max pixel span along the principal axis.
  - `silhouette_iou(a, b) -> float` — IoU of two boolean masks of equal shape; `0.0` if union empty.
  - `cz_from_extent(target_extent_px, model_extent_m, focal_px) -> float` — pinhole standoff.
  - `basis_to_matrix(side, up, forward) -> np.ndarray` — orthonormal 3x3 with columns `[side, up, forward]`.
  - `euler_from_matrix(R) -> tuple[float, float, float]` — `(pitch, yaw, roll)` degrees for `Ry@Rx@Rz`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_pose_solve.py
import numpy as np
import pytest

from cxn.pose_solve import (
    gravity_to_render_up,
    mask_centroid,
    mask_principal_axis_angle,
    mask_extent,
    silhouette_iou,
    cz_from_extent,
    basis_to_matrix,
    euler_from_matrix,
)


def test_gravity_to_render_up_flips_and_negates():
    # GeoCalib cam frame: y-down, gravity points down => +y in cam frame.
    up = gravity_to_render_up([0.0, 1.0, 0.0])
    assert np.allclose(up, [0.0, 1.0, 0.0])  # -> +y up in render frame
    assert np.isclose(np.linalg.norm(up), 1.0)


def test_gravity_to_render_up_degenerate_defaults_to_y():
    assert np.allclose(gravity_to_render_up([0.0, 0.0, 0.0]), [0.0, 1.0, 0.0])


def test_mask_centroid_of_rectangle():
    m = np.zeros((100, 100), dtype=bool)
    m[20:40, 60:80] = True  # rows 20..39, cols 60..79
    cx, cy = mask_centroid(m)
    assert np.isclose(cx, 69.5, atol=0.5)
    assert np.isclose(cy, 29.5, atol=0.5)


def test_mask_centroid_empty_raises():
    with pytest.raises(ValueError):
        mask_centroid(np.zeros((10, 10), dtype=bool))


def test_principal_axis_angle_horizontal_rectangle():
    m = np.zeros((100, 200), dtype=bool)
    m[48:52, 20:180] = True  # long axis along x
    ang = mask_principal_axis_angle(m)
    assert abs(ang) < np.deg2rad(5)  # ~0 radians


def test_principal_axis_angle_vertical_rectangle():
    m = np.zeros((200, 100), dtype=bool)
    m[20:180, 48:52] = True  # long axis along y
    ang = mask_principal_axis_angle(m)
    assert abs(abs(ang) - np.pi / 2) < np.deg2rad(5)


def test_mask_extent_tracks_long_side():
    m = np.zeros((100, 200), dtype=bool)
    m[48:52, 20:180] = True
    assert mask_extent(m) > 150


def test_silhouette_iou_identical_is_one():
    m = np.zeros((10, 10), dtype=bool)
    m[2:8, 2:8] = True
    assert silhouette_iou(m, m) == 1.0


def test_silhouette_iou_disjoint_is_zero():
    a = np.zeros((10, 10), dtype=bool); a[0:3, 0:3] = True
    b = np.zeros((10, 10), dtype=bool); b[7:10, 7:10] = True
    assert silhouette_iou(a, b) == 0.0


def test_silhouette_iou_empty_union_is_zero():
    z = np.zeros((10, 10), dtype=bool)
    assert silhouette_iou(z, z) == 0.0


def test_cz_from_extent_is_decreasing_in_target():
    near = cz_from_extent(target_extent_px=400, model_extent_m=0.3, focal_px=800)
    far = cz_from_extent(target_extent_px=100, model_extent_m=0.3, focal_px=800)
    assert far > near  # smaller apparent size => further away


def test_basis_to_matrix_is_orthonormal_rotation():
    R = basis_to_matrix([1, 0, 0], [0, 1, 0], [0, 0, 1])
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-9)
    assert np.isclose(np.linalg.det(R), 1.0, atol=1e-9)


def test_euler_from_matrix_round_trips_with_euler_pose():
    from cxn.render_utils import euler_pose
    pitch, yaw, roll = 12.0, -34.0, 8.0
    R = euler_pose(0, 0, 0, pitch, yaw, roll)[:3, :3]
    p, y, r = euler_from_matrix(R)
    assert np.allclose([p, y, r], [pitch, yaw, roll], atol=1e-4)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /home/tibi/comfy/ComfyUI/custom_nodes/ComfyUI-CXN && python -m pytest tests/test_pose_solve.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'cxn.pose_solve'`.

- [ ] **Step 3: Write the implementation**

```python
# cxn/pose_solve.py
"""Pose-estimation math for the ShoePose node.

Pure-numpy primitives plus (in later tasks) a pyrender silhouette helper and a
silhouette-IoU optimizer. Kept ComfyUI- and torch-free so it is unit-testable in
isolation.
"""

from typing import Tuple

import numpy as np


def gravity_to_render_up(gravity_cam) -> np.ndarray:
    """Map a GeoCalib gravity vector to a pyrender-frame UP unit vector.

    GeoCalib reports gravity in a camera frame (x-right, y-down, z-forward) and
    the vector points DOWN. pyrender uses y-up, z-back, so flip y and z, then
    negate to get UP. Falls back to +Y if the input is degenerate.
    """
    g = np.asarray(gravity_cam, dtype=float).reshape(3)
    g_render = np.array([g[0], -g[1], -g[2]])
    up = -g_render
    n = np.linalg.norm(up)
    if n < 1e-9:
        return np.array([0.0, 1.0, 0.0])
    return up / n


def _as_bool(mask) -> np.ndarray:
    m = np.asarray(mask)
    if m.dtype == bool:
        return m
    return m > 0.5


def mask_centroid(mask) -> Tuple[float, float]:
    """(cx, cy) pixel centroid of a boolean/0..1 mask. Raises if empty."""
    m = _as_bool(mask)
    ys, xs = np.nonzero(m)
    if xs.size == 0:
        raise ValueError("mask_centroid: mask has no foreground pixels.")
    return float(xs.mean()), float(ys.mean())


def _principal_components(mask):
    m = _as_bool(mask)
    ys, xs = np.nonzero(m)
    if xs.size < 2:
        raise ValueError("mask has too few foreground pixels for axis estimation.")
    pts = np.stack([xs.astype(float), ys.astype(float)], axis=1)
    pts = pts - pts.mean(axis=0)
    cov = np.cov(pts.T)
    evals, evecs = np.linalg.eigh(cov)  # ascending
    major = evecs[:, -1]
    return pts, major


def mask_principal_axis_angle(mask) -> float:
    """Angle (radians) of the mask's major axis, from +x toward +y, in (-pi/2, pi/2]."""
    _pts, major = _principal_components(mask)
    ang = float(np.arctan2(major[1], major[0]))
    # Fold to (-pi/2, pi/2]: axis is undirected.
    if ang <= -np.pi / 2:
        ang += np.pi
    elif ang > np.pi / 2:
        ang -= np.pi
    return ang


def mask_extent(mask) -> float:
    """Max pixel span of the mask projected onto its principal axis."""
    pts, major = _principal_components(mask)
    proj = pts @ major
    return float(proj.max() - proj.min())


def silhouette_iou(a, b) -> float:
    """Intersection-over-union of two boolean masks of equal shape."""
    ab = _as_bool(a)
    bb = _as_bool(b)
    inter = np.logical_and(ab, bb).sum()
    union = np.logical_or(ab, bb).sum()
    if union == 0:
        return 0.0
    return float(inter) / float(union)


def cz_from_extent(target_extent_px: float, model_extent_m: float, focal_px: float) -> float:
    """Pinhole standoff so a model of metric extent projects to target_extent_px.

    pixels = focal * size / distance  ->  distance = focal * size / pixels.
    Monotonically decreasing in target_extent_px (bigger apparent => closer).
    """
    target = max(float(target_extent_px), 1e-6)
    return float(focal_px) * float(model_extent_m) / target


def basis_to_matrix(side, up, forward) -> np.ndarray:
    """Proper rotation with columns [side, up, forward], re-orthonormalized.

    Maps canonical shoe axes (X=lateral, Y=up, Z=toe) to world axes.
    """
    f = np.asarray(forward, dtype=float)
    f = f / max(np.linalg.norm(f), 1e-9)
    u = np.asarray(up, dtype=float)
    s = np.cross(u, f)
    s = s / max(np.linalg.norm(s), 1e-9)
    u = np.cross(f, s)
    u = u / max(np.linalg.norm(u), 1e-9)
    return np.column_stack([s, u, f])


def euler_from_matrix(R: np.ndarray) -> Tuple[float, float, float]:
    """(pitch, yaw, roll) degrees for R = Ry(yaw) @ Rx(pitch) @ Rz(roll).

    Same convention as render_utils.euler_pose / match_foot_pose.
    """
    sp = float(np.clip(-R[1, 2], -1.0, 1.0))
    pitch = np.arcsin(sp)
    cp = np.cos(pitch)
    if abs(cp) > 1e-6:
        yaw = np.arctan2(R[0, 2], R[2, 2])
        roll = np.arctan2(R[1, 0], R[1, 1])
    else:
        yaw = np.arctan2(-R[2, 0], R[0, 0])
        roll = 0.0
    return float(np.degrees(pitch)), float(np.degrees(yaw)), float(np.degrees(roll))
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd /home/tibi/comfy/ComfyUI/custom_nodes/ComfyUI-CXN && python -m pytest tests/test_pose_solve.py -q`
Expected: PASS (12 tests).

- [ ] **Step 5: Commit**

```bash
git add cxn/pose_solve.py tests/test_pose_solve.py
git commit -m "feat(pose_solve): pure-numpy pose-math primitives for ShoePose"
```

---

### Task 2: Silhouette render helper (`cxn/pose_solve.py`)

**Files:**
- Modify: `cxn/pose_solve.py`
- Test: `tests/test_pose_solve_render.py`

**Interfaces:**
- Consumes: `render_utils.euler_pose`, `render_utils.trimesh_to_pyrender`.
- Produces:
  - `render_silhouette(scene, pitch, yaw, roll, cam_xyz, fov_deg, width, height) -> np.ndarray` — boolean (height, width) foreground mask of the model in RenderFBX's exact camera/model setup. `scene` is a `trimesh.Scene`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_pose_solve_render.py
import os
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import numpy as np
import pytest
import trimesh

pyrender = pytest.importorskip("pyrender")

from cxn.pose_solve import render_silhouette


def _egl_ok():
    try:
        r = pyrender.OffscreenRenderer(8, 8)
        r.delete()
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _egl_ok(), reason="EGL/pyrender offscreen unavailable")


def test_render_silhouette_box_is_nonempty_and_centered():
    scene = trimesh.Scene(trimesh.creation.box(extents=(0.4, 0.4, 0.4)))
    # Camera 2m in front (looking -Z), model at origin, no rotation.
    sil = render_silhouette(scene, 0.0, 0.0, 0.0, (0.0, 0.0, 2.0), 45.0, 128, 128)
    assert sil.dtype == bool
    assert sil.shape == (128, 128)
    frac = sil.mean()
    assert 0.01 < frac < 0.9  # box visible but not filling the frame
    ys, xs = np.nonzero(sil)
    assert abs(xs.mean() - 64) < 12 and abs(ys.mean() - 64) < 12  # roughly centered


def test_render_silhouette_further_camera_is_smaller():
    scene = trimesh.Scene(trimesh.creation.box(extents=(0.4, 0.4, 0.4)))
    near = render_silhouette(scene, 0, 0, 0, (0, 0, 1.5), 45.0, 128, 128).sum()
    far = render_silhouette(scene, 0, 0, 0, (0, 0, 4.0), 45.0, 128, 128).sum()
    assert far < near
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /home/tibi/comfy/ComfyUI/custom_nodes/ComfyUI-CXN && python -m pytest tests/test_pose_solve_render.py -q`
Expected: FAIL — `ImportError: cannot import name 'render_silhouette'` (or skip if EGL truly unavailable; on this box EGL is available since RenderFBX runs).

- [ ] **Step 3: Add the implementation to `cxn/pose_solve.py`**

Append to `cxn/pose_solve.py`:

```python
def render_silhouette(scene, pitch, yaw, roll, cam_xyz, fov_deg, width, height) -> np.ndarray:
    """Boolean foreground mask of `scene` in RenderFBX's setup.

    Model sits at the origin transformed by euler_pose(0,0,0, pitch,yaw,roll);
    camera at euler_pose(*cam_xyz, 0,0,0) looking -Z with vertical fov `fov_deg`.
    Foreground is taken from the depth buffer (depth > 0).
    """
    # Local imports: pyrender pulls EGL/OpenGL; keep module import-light.
    import pyrender
    from .render_utils import euler_pose, trimesh_to_pyrender

    model_pose = euler_pose(0.0, 0.0, 0.0, pitch, yaw, roll)
    pscene = trimesh_to_pyrender(scene, model_pose=model_pose)
    camera = pyrender.PerspectiveCamera(
        yfov=np.deg2rad(fov_deg), aspectRatio=float(width) / float(height)
    )
    pscene.add(camera, pose=euler_pose(cam_xyz[0], cam_xyz[1], cam_xyz[2], 0.0, 0.0, 0.0))
    renderer = pyrender.OffscreenRenderer(viewport_width=width, viewport_height=height)
    try:
        _color, depth = renderer.render(pscene)
    finally:
        renderer.delete()
    return depth > 0.0
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /home/tibi/comfy/ComfyUI/custom_nodes/ComfyUI-CXN && python -m pytest tests/test_pose_solve_render.py -q`
Expected: PASS (2 tests), or SKIP if EGL unavailable.

- [ ] **Step 5: Commit**

```bash
git add cxn/pose_solve.py tests/test_pose_solve_render.py
git commit -m "feat(pose_solve): pyrender silhouette helper in RenderFBX frame"
```

---

### Task 3: Silhouette-IoU optimizer (`cxn/pose_solve.py`) + scipy dep

**Files:**
- Modify: `cxn/pose_solve.py`, `requirements.txt`, `pyproject.toml`
- Test: `tests/test_pose_solve_solver.py`

**Interfaces:**
- Consumes: `render_silhouette`, `silhouette_iou` (Tasks 1-2); `scipy.optimize`.
- Produces:
  - `solve_pose(scene, target_mask, init, *, iterations=200, render_size=128) -> dict` — returns `{"pitch","yaw","roll","cam_x","cam_y","cam_z"}` (floats) maximizing silhouette IoU vs `target_mask`. `init` is a dict with the same six keys. `target_mask` is any 2D mask (resized internally to `render_size`).

- [ ] **Step 1: Add deps**

Add `scipy` to `requirements.txt` (new line) and to `pyproject.toml` `dependencies` list.

`requirements.txt` after edit:

```
trimesh>=4.0
pyrender>=0.1.45
pyassimp>=4.1.4
PyOpenGL>=3.1.7
numpy
Pillow
opencv-python
scikit-image
scipy
geocalib
```

(`geocalib` is added now too so both new deps land in one dependency commit; it is used in Task 4.)

`pyproject.toml` `dependencies` after edit:

```toml
dependencies = [
    "trimesh>=4.0",
    "pyrender>=0.1.45",
    "pyassimp>=4.1.4",
    "numpy",
    "Pillow",
    "opencv-python",
    "scikit-image",
    "scipy",
    "geocalib",
]
```

- [ ] **Step 2: Write the failing test**

```python
# tests/test_pose_solve_solver.py
import os
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import numpy as np
import pytest
import trimesh

pyrender = pytest.importorskip("pyrender")
pytest.importorskip("scipy")

from cxn.pose_solve import render_silhouette, solve_pose, silhouette_iou


def _egl_ok():
    try:
        r = pyrender.OffscreenRenderer(8, 8)
        r.delete()
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _egl_ok(), reason="EGL/pyrender offscreen unavailable")


def test_solver_recovers_known_pose_from_silhouette():
    # Use an asymmetric mesh so the silhouette constrains rotation.
    scene = trimesh.Scene(trimesh.creation.box(extents=(0.5, 0.2, 0.3)))
    size = 96
    truth = dict(pitch=0.0, yaw=20.0, roll=0.0, cam_x=0.0, cam_y=0.0, cam_z=2.0)
    target = render_silhouette(scene, truth["pitch"], truth["yaw"], truth["roll"],
                               (truth["cam_x"], truth["cam_y"], truth["cam_z"]),
                               45.0, size, size)
    init = dict(pitch=5.0, yaw=5.0, roll=0.0, cam_x=0.0, cam_y=0.0, cam_z=2.2)
    out = solve_pose(scene, target, init, iterations=300, render_size=size)
    rec = render_silhouette(scene, out["pitch"], out["yaw"], out["roll"],
                            (out["cam_x"], out["cam_y"], out["cam_z"]), 45.0, size, size)
    assert silhouette_iou(rec, target) > 0.9
```

- [ ] **Step 3: Run test to verify it fails**

Run: `cd /home/tibi/comfy/ComfyUI/custom_nodes/ComfyUI-CXN && python -m pytest tests/test_pose_solve_solver.py -q`
Expected: FAIL — `ImportError: cannot import name 'solve_pose'`.

- [ ] **Step 4: Add the implementation to `cxn/pose_solve.py`**

Append to `cxn/pose_solve.py`:

```python
_PARAM_KEYS = ("pitch", "yaw", "roll", "cam_x", "cam_y", "cam_z")


def _resize_mask(mask, size):
    import cv2

    m = _as_bool(mask).astype(np.uint8)
    if m.shape == (size, size):
        return m.astype(bool)
    resized = cv2.resize(m, (size, size), interpolation=cv2.INTER_NEAREST)
    return resized.astype(bool)


def solve_pose(scene, target_mask, init, *, iterations: int = 200, render_size: int = 128) -> dict:
    """Refine a 6DoF pose to maximize silhouette IoU against target_mask.

    Gradient-free (Nelder-Mead) optimization over (pitch,yaw,roll,cam_x,cam_y,cam_z)
    rendered at render_size. The vertical fov is fixed at 45 deg during the fit
    because the silhouette is scale-ambiguous w.r.t. fov vs cam_z; cz absorbs scale.
    """
    from scipy.optimize import minimize

    fov_fit = 45.0
    target = _resize_mask(target_mask, render_size)
    x0 = np.array([float(init[k]) for k in _PARAM_KEYS], dtype=float)

    def objective(x):
        pitch, yaw, roll, cx, cy, cz = x
        if cz <= 0.05:
            return 1.0  # camera behind/through the model: worst score
        sil = render_silhouette(scene, pitch, yaw, roll, (cx, cy, cz),
                                fov_fit, render_size, render_size)
        return 1.0 - silhouette_iou(sil, target)

    res = minimize(
        objective, x0, method="Nelder-Mead",
        options={"maxiter": int(iterations), "xatol": 1e-3, "fatol": 1e-4},
    )
    return {k: float(v) for k, v in zip(_PARAM_KEYS, res.x)}
```

- [ ] **Step 5: Run test to verify it passes**

Run: `cd /home/tibi/comfy/ComfyUI/custom_nodes/ComfyUI-CXN && python -m pytest tests/test_pose_solve_solver.py -q`
Expected: PASS (1 test), or SKIP if EGL unavailable.

- [ ] **Step 6: Commit**

```bash
git add cxn/pose_solve.py tests/test_pose_solve_solver.py requirements.txt pyproject.toml
git commit -m "feat(pose_solve): silhouette-IoU 6DoF optimizer; add scipy+geocalib deps"
```

---

### Task 4: GeoCalib calibration wrapper (`cxn/shoe_pose.py`)

**Files:**
- Create: `cxn/shoe_pose.py`
- Test: `tests/test_shoe_pose_calibrate.py`

**Interfaces:**
- Consumes: nothing from earlier tasks (GeoCalib lazily; numpy/torch lazily).
- Produces:
  - `calibrate(image_rgb, use_gravity=True, fov_override=0.0) -> tuple[float, np.ndarray]` — returns `(fov_deg, up_world)`. `image_rgb` is HxWx3 uint8. When `fov_override > 0`, returns that fov without importing GeoCalib (unless gravity still needed). `up_world` is a pyrender-frame unit up-vector; defaults to `[0,1,0]` when `use_gravity` is False.

- [ ] **Step 1: Write the failing test (GeoCalib stubbed)**

```python
# tests/test_shoe_pose_calibrate.py
import sys
import types

import numpy as np


def _img():
    return np.zeros((64, 48, 3), dtype=np.uint8)


def test_fov_override_skips_geocalib_when_gravity_off(monkeypatch):
    # Ensure even if geocalib is missing, override path works.
    monkeypatch.setitem(sys.modules, "geocalib", None)
    monkeypatch.delitem(sys.modules, "cxn.shoe_pose", raising=False)
    from cxn.shoe_pose import calibrate

    fov, up = calibrate(_img(), use_gravity=False, fov_override=42.0)
    assert fov == 42.0
    assert np.allclose(up, [0.0, 1.0, 0.0])


def test_calibrate_uses_geocalib_for_fov_and_gravity(monkeypatch):
    import torch  # geocalib returns torch tensors in real use

    class FakeModel:
        def calibrate(self, img):
            return {
                "camera": types.SimpleNamespace(vfov=lambda: torch.tensor([np.deg2rad(50.0)])),
                "gravity": types.SimpleNamespace(vec3d=torch.tensor([0.0, 1.0, 0.0])),
            }

    fake = types.ModuleType("geocalib")
    fake.GeoCalib = lambda *a, **k: FakeModel()
    monkeypatch.setitem(sys.modules, "geocalib", fake)
    monkeypatch.delitem(sys.modules, "cxn.shoe_pose", raising=False)
    from cxn.shoe_pose import calibrate

    fov, up = calibrate(_img(), use_gravity=True, fov_override=0.0)
    assert abs(fov - 50.0) < 1.0
    assert np.allclose(up, [0.0, 1.0, 0.0], atol=1e-6)
```

NOTE: `torch` is present in the container/runtime env. If running unit tests in a torch-free env, this second test is expected to error on `import torch`; that is acceptable for local pure-math runs — the CI/runtime env has torch. The first test does not need torch.

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /home/tibi/comfy/ComfyUI/custom_nodes/ComfyUI-CXN && python -m pytest tests/test_shoe_pose_calibrate.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'cxn.shoe_pose'`.

- [ ] **Step 3: Create `cxn/shoe_pose.py` with `calibrate` (and tensor helpers used later)**

```python
# cxn/shoe_pose.py
"""ShoePose node: estimate a photographed shoe's 6DoF pose for replacement.

Silhouette render-and-compare against the loaded mesh. GeoCalib provides the
vertical FOV and gravity; the pose is optimized in RenderFBX's output space so
the result is a drop-in for MatchFootPose -> RenderFBX.
"""

from typing import Tuple

import numpy as np

from .types import Model3D, MODEL_3D
from .pose_solve import (
    gravity_to_render_up,
    mask_centroid,
    mask_principal_axis_angle,
    mask_extent,
    cz_from_extent,
    euler_from_matrix,
    basis_to_matrix,
    solve_pose,
)


def _to_numpy(x):
    if x is None:
        return None
    if hasattr(x, "detach"):
        x = x.detach()
    if hasattr(x, "cpu"):
        x = x.cpu().numpy()
    return np.asarray(x)


def image_to_rgb_uint8(image) -> np.ndarray:
    """ComfyUI IMAGE (B,H,W,3) float 0..1 -> HxWx3 uint8 (batch index 0)."""
    arr = _to_numpy(image)
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise RuntimeError(f"Expected image (H,W,3); got shape {arr.shape}.")
    arr = np.clip(arr[:, :, :3], 0.0, 1.0)
    return (arr * 255.0).round().astype(np.uint8)


def mask_to_bool(mask) -> np.ndarray:
    """ComfyUI MASK (B,H,W) float 0..1 -> HxW bool (batch index 0)."""
    arr = _to_numpy(mask)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2:
        raise RuntimeError(f"Expected mask (H,W); got shape {arr.shape}.")
    return arr > 0.5


def _vfov_deg_from_result(result, image_h) -> float:
    cam = result["camera"]
    vfov = cam.vfov() if callable(getattr(cam, "vfov", None)) else cam.vfov
    vfov = _to_numpy(vfov).reshape(-1)[0]
    return float(np.degrees(vfov))


def _gravity_vec_from_result(result) -> np.ndarray:
    grav = result["gravity"]
    vec = grav.vec3d if hasattr(grav, "vec3d") else grav
    if callable(vec):
        vec = vec()
    return _to_numpy(vec).reshape(-1)[:3]


def calibrate(image_rgb, use_gravity: bool = True, fov_override: float = 0.0) -> Tuple[float, np.ndarray]:
    """Return (fov_deg, up_world). Lazily imports GeoCalib only when needed."""
    up_world = np.array([0.0, 1.0, 0.0])
    need_geocalib = (fov_override <= 0.0) or use_gravity
    if not need_geocalib:
        return float(fov_override), up_world

    try:
        import torch
        from geocalib import GeoCalib
    except Exception as exc:  # pragma: no cover - exercised via stubs
        if fov_override > 0.0 and not use_gravity:
            return float(fov_override), up_world
        raise RuntimeError(
            "ShoePose needs GeoCalib for camera calibration. Install the "
            "'geocalib' package (in requirements.txt); weights download on "
            f"first use. Original error: {exc}"
        )

    model = GeoCalib()
    img_t = torch.from_numpy(image_rgb.astype(np.float32) / 255.0).permute(2, 0, 1)
    result = model.calibrate(img_t)

    fov = float(fov_override) if fov_override > 0.0 else _vfov_deg_from_result(result, image_rgb.shape[0])
    if use_gravity:
        up_world = gravity_to_render_up(_gravity_vec_from_result(result))
    return fov, up_world
```

NOTE on the GeoCalib API: real GeoCalib returns `result["camera"]` (a `Camera` with `.vfov()` in radians) and `result["gravity"]` (a `Gravity` with a 3-vector accessor). The helpers `_vfov_deg_from_result` / `_gravity_vec_from_result` tolerate attribute-or-callable forms. If the installed GeoCalib version differs, adjust these two helpers only.

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /home/tibi/comfy/ComfyUI/custom_nodes/ComfyUI-CXN && python -m pytest tests/test_shoe_pose_calibrate.py -q`
Expected: PASS (first test always; second passes when torch present).

- [ ] **Step 5: Commit**

```bash
git add cxn/shoe_pose.py tests/test_shoe_pose_calibrate.py
git commit -m "feat(shoe_pose): GeoCalib calibration wrapper + tensor helpers"
```

---

### Task 5: ShoePose node — initialization, orchestration, output (`cxn/shoe_pose.py`)

**Files:**
- Modify: `cxn/shoe_pose.py`, `__init__.py`
- Test: `tests/test_shoe_pose_node.py`

**Interfaces:**
- Consumes: `calibrate`, `solve_pose`, mask helpers, `euler_from_matrix`, `basis_to_matrix`, `gravity_to_render_up`, `match_foot_pose._mirror_shoe`.
- Produces: `ShoePose` class with `INPUT_TYPES`, `RETURN_TYPES`, `RETURN_NAMES`, `FUNCTION = "estimate"`, `CATEGORY = "CXN/3D"`, and `estimate(...) -> tuple` of length 8.
  - `_initial_pose(mask, up_world, fov_deg, image_wh, model_extent_m, depth_cz) -> dict` — module-level helper producing the six-key init dict (so it is unit-testable and so the node test can stub `solve_pose`).

- [ ] **Step 1: Write the failing node test (calibrate + solve_pose stubbed)**

```python
# tests/test_shoe_pose_node.py
import sys
import types

import numpy as np
import trimesh


def _make_inputs():
    image = np.zeros((64, 48, 3), dtype=np.float32)
    mask = np.zeros((1, 64, 48), dtype=np.float32)
    mask[0, 20:50, 10:38] = 1.0  # a blob
    scene = trimesh.Scene(trimesh.creation.box(extents=(0.3, 0.1, 0.2)))
    from cxn.types import Model3D
    model = Model3D(scene=scene, source_path="shoe.glb", textures=[])
    return model, image[None, ...], mask


def _patch_engine(monkeypatch):
    import cxn.shoe_pose as sp
    monkeypatch.setattr(sp, "calibrate", lambda img, use_gravity=True, fov_override=0.0: (47.0, np.array([0.0, 1.0, 0.0])))
    captured = {}

    def fake_solve(scene, target, init, **kw):
        captured["scene"] = scene
        captured["init"] = init
        return dict(pitch=1.0, yaw=2.0, roll=3.0, cam_x=4.0, cam_y=5.0, cam_z=6.0)

    monkeypatch.setattr(sp, "solve_pose", fake_solve)
    return captured


def test_estimate_returns_eight_tuple_and_fov(monkeypatch):
    _patch_engine(monkeypatch)
    from cxn.shoe_pose import ShoePose
    from cxn.types import Model3D

    model, image, mask = _make_inputs()
    out = ShoePose().estimate(model, image, mask, left_or_right=False)
    assert len(out) == 8
    assert isinstance(out[0], Model3D)
    # (model, cam_x, cam_y, cam_z, pitch, yaw, roll, fov)
    assert out[1:] == (4.0, 5.0, 6.0, 1.0, 2.0, 3.0, 47.0)


def test_left_foot_mirrors_scene(monkeypatch):
    captured = _patch_engine(monkeypatch)
    from cxn.shoe_pose import ShoePose

    model, image, mask = _make_inputs()
    n_before = len(model.scene.geometry)
    ShoePose().estimate(model, image, mask, left_or_right=True)
    # _mirror_shoe rebuilds geometry; the scene handed to solve_pose is a new one.
    assert captured["scene"] is not model.scene
    assert len(captured["scene"].geometry) == n_before


def test_return_signature_matches_matchfootpose():
    from cxn.shoe_pose import ShoePose
    from cxn.match_foot_pose import MatchFootPose
    assert ShoePose.RETURN_TYPES == MatchFootPose.RETURN_TYPES
    assert ShoePose.RETURN_NAMES == MatchFootPose.RETURN_NAMES


def test_empty_mask_raises(monkeypatch):
    _patch_engine(monkeypatch)
    from cxn.shoe_pose import ShoePose
    model, image, _mask = _make_inputs()
    empty = np.zeros((1, 64, 48), dtype=np.float32)
    import pytest
    with pytest.raises(RuntimeError):
        ShoePose().estimate(model, image, empty, left_or_right=False)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /home/tibi/comfy/ComfyUI/custom_nodes/ComfyUI-CXN && python -m pytest tests/test_shoe_pose_node.py -q`
Expected: FAIL — `ImportError: cannot import name 'ShoePose'`.

- [ ] **Step 3: Add `_initial_pose` and the `ShoePose` node to `cxn/shoe_pose.py`**

Append to `cxn/shoe_pose.py`:

```python
def _model_extent_m(scene) -> float:
    """Largest bounding-box edge of the trimesh scene, in model units (meters)."""
    try:
        extents = scene.bounding_box.extents
        return float(np.max(extents))
    except Exception:
        return 0.3  # sane shoe-scale fallback


def _initial_pose(mask_bool, up_world, fov_deg, image_wh, model_extent_m, depth_cz=None) -> dict:
    """Coarse 6DoF init for the optimizer.

    Orientation seed: model 'up' aligned to up_world, toe (forward) seeded from
    the mask principal axis lifted into the camera plane. Translation: cam_z from
    depth if given else from silhouette-extent match; (cam_x,cam_y) place the
    model's projection near the mask centroid.
    """
    w, h = image_wh
    focal_px = 0.5 * h / np.tan(np.deg2rad(fov_deg) * 0.5)

    extent_px = mask_extent(mask_bool)
    cz = float(depth_cz) if depth_cz is not None else cz_from_extent(extent_px, model_extent_m, focal_px)
    cz = max(cz, 0.2)

    cx_px, cy_px = mask_centroid(mask_bool)
    # Camera offset is opposite the object's image location (object stays at origin).
    cam_x = -(cx_px - w * 0.5) / focal_px * cz
    cam_y = (cy_px - h * 0.5) / focal_px * cz  # image y-down -> world y-up

    # Orientation seed from gravity + mask major axis.
    ang = mask_principal_axis_angle(mask_bool)
    forward = np.array([np.cos(ang), -np.sin(ang), 0.0])  # in-plane, image y-down
    R = basis_to_matrix(np.cross(up_world, forward), up_world, forward)
    pitch, yaw, roll = euler_from_matrix(R)

    return dict(pitch=pitch, yaw=yaw, roll=roll,
                cam_x=float(cam_x), cam_y=float(cam_y), cam_z=float(cz))


class ShoePose:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_3d": (MODEL_3D,),
                "image": ("IMAGE",),
                "mask": ("MASK",),
                "left_or_right": (
                    "BOOLEAN",
                    {"default": False, "label_on": "left", "label_off": "right"},
                ),
            },
            "optional": {
                "depth": ("IMAGE",),
                "fov_override": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 170.0, "step": 1.0}),
                "use_gravity": ("BOOLEAN", {"default": True}),
                "iterations": ("INT", {"default": 200, "min": 10, "max": 2000, "step": 10}),
                "render_size": ("INT", {"default": 128, "min": 32, "max": 512, "step": 8}),
            },
        }

    RETURN_TYPES = (MODEL_3D, "FLOAT", "FLOAT", "FLOAT", "FLOAT", "FLOAT", "FLOAT", "FLOAT")
    RETURN_NAMES = ("model_3d", "cam_x", "cam_y", "cam_z", "pitch", "yaw", "roll", "fov")
    FUNCTION = "estimate"
    CATEGORY = "CXN/3D"

    def estimate(self, model_3d, image, mask, left_or_right,
                 depth=None, fov_override=0.0, use_gravity=True,
                 iterations=200, render_size=128):
        from .match_foot_pose import _mirror_shoe

        image_rgb = image_to_rgb_uint8(image)
        mask_bool = mask_to_bool(mask)
        if not mask_bool.any():
            raise RuntimeError("ShoePose: mask has no foreground pixels.")
        h, w = mask_bool.shape

        fov_deg, up_world = calibrate(image_rgb, use_gravity=use_gravity, fov_override=fov_override)

        scene = _mirror_shoe(model_3d.scene) if left_or_right else model_3d.scene

        depth_cz = None
        if depth is not None:
            depth_np = _to_numpy(depth)
            if depth_np.ndim == 4:
                depth_np = depth_np[0]
            if depth_np.ndim == 3:
                depth_np = depth_np[..., 0]
            vals = depth_np[mask_bool] if depth_np.shape == mask_bool.shape else depth_np
            vals = vals[vals > 0]
            if vals.size:
                depth_cz = float(np.median(vals))

        init = _initial_pose(mask_bool, up_world, fov_deg, (w, h),
                             _model_extent_m(scene), depth_cz=depth_cz)
        pose = solve_pose(scene, mask_bool, init, iterations=iterations, render_size=render_size)

        out_model = Model3D(
            scene=scene,
            source_path=model_3d.source_path,
            textures=list(model_3d.textures),
        )
        return (
            out_model,
            pose["cam_x"], pose["cam_y"], pose["cam_z"],
            pose["pitch"], pose["yaw"], pose["roll"],
            float(fov_deg),
        )
```

- [ ] **Step 4: Register the node in `__init__.py`**

Add the import and both mapping entries (inside the `if __package__:` block):

```python
    from .cxn.shoe_pose import ShoePose
```

```python
        "CXN_ShoePose": ShoePose,
```

```python
        "CXN_ShoePose": "Shoe Pose",
```

Place `ShoePose` alongside `MatchFootPose` in both dicts.

- [ ] **Step 5: Run the node tests**

Run: `cd /home/tibi/comfy/ComfyUI/custom_nodes/ComfyUI-CXN && python -m pytest tests/test_shoe_pose_node.py -q`
Expected: PASS (4 tests).

- [ ] **Step 6: Run the full suite**

Run: `cd /home/tibi/comfy/ComfyUI/custom_nodes/ComfyUI-CXN && python -m pytest -q`
Expected: All pre-existing tests pass; new tests pass or skip (EGL-dependent ones skip if offscreen GL is unavailable).

- [ ] **Step 7: Commit**

```bash
git add cxn/shoe_pose.py __init__.py tests/test_shoe_pose_node.py
git commit -m "feat(shoe_pose): ShoePose node with init, orchestration, registration"
```

---

### Task 6: `_initial_pose` unit tests + README note

**Files:**
- Modify: `tests/test_shoe_pose_node.py` (add init-only tests; no GL needed), `README.md`
- Test: `tests/test_shoe_pose_node.py`

**Interfaces:**
- Consumes: `_initial_pose`, `image_to_rgb_uint8`, `mask_to_bool`.

- [ ] **Step 1: Write init-only tests**

Append to `tests/test_shoe_pose_node.py`:

```python
def test_initial_pose_centers_camera_offset_for_offcenter_mask():
    from cxn.shoe_pose import _initial_pose
    import numpy as np
    m = np.zeros((100, 100), dtype=bool)
    m[10:30, 10:30] = True  # top-left blob
    init = _initial_pose(m, np.array([0.0, 1.0, 0.0]), 45.0, (100, 100),
                         model_extent_m=0.3, depth_cz=None)
    # Object is top-left (cx<center, cy<center): cam_x>0 (offset right), cam_y<0.
    assert init["cam_x"] > 0
    assert init["cam_y"] < 0
    assert init["cam_z"] > 0


def test_initial_pose_uses_depth_cz_when_given():
    from cxn.shoe_pose import _initial_pose
    import numpy as np
    m = np.zeros((100, 100), dtype=bool)
    m[40:60, 40:60] = True
    init = _initial_pose(m, np.array([0.0, 1.0, 0.0]), 45.0, (100, 100),
                         model_extent_m=0.3, depth_cz=1.234)
    assert abs(init["cam_z"] - 1.234) < 1e-6


def test_image_and_mask_conversions():
    from cxn.shoe_pose import image_to_rgb_uint8, mask_to_bool
    import numpy as np
    img = np.ones((1, 8, 8, 3), dtype=np.float32) * 0.5
    out = image_to_rgb_uint8(img)
    assert out.shape == (8, 8, 3) and out.dtype == np.uint8 and out[0, 0, 0] == 128
    mask = np.zeros((1, 8, 8), dtype=np.float32); mask[0, 0, 0] = 1.0
    mb = mask_to_bool(mask)
    assert mb.shape == (8, 8) and mb[0, 0] and not mb[1, 1]
```

- [ ] **Step 2: Run to verify they pass**

Run: `cd /home/tibi/comfy/ComfyUI/custom_nodes/ComfyUI-CXN && python -m pytest tests/test_shoe_pose_node.py -q`
Expected: PASS (7 tests total).

- [ ] **Step 3: Add a README section**

Add a short "Shoe Pose" subsection to `README.md` documenting: purpose (replace a photographed shoe with the loaded model), inputs (image, mask, model, left/right, optional depth/fov_override), outputs (wire exactly like Match Foot Pose into Render FBX), and that GeoCalib weights download on first use.

- [ ] **Step 4: Commit**

```bash
git add tests/test_shoe_pose_node.py README.md
git commit -m "test(shoe_pose): init/conversion unit tests; document ShoePose in README"
```

---

## Self-Review Notes

- **Spec coverage:** GeoCalib intrinsics+gravity (Task 4); silhouette render-and-compare engine (Tasks 2-3); mask-based shape alignment, no texture matching (Tasks 2-3, kornia intentionally omitted); RenderFBX-compatible output (Task 5, asserted equal to MatchFootPose in `test_return_signature_matches_matchfootpose`); optional depth → cz (Task 5); left/right mirror (Task 5); seamless deps in requirements (Task 3); error handling for empty mask + GeoCalib-missing (Tasks 4-5). All spec sections map to a task.
- **Convention consistency:** `euler_from_matrix` (Task 1) decodes the exact `Ry@Rx@Rz` of `euler_pose`; round-trip asserted. `render_silhouette` (Task 2) reuses `euler_pose`/`trimesh_to_pyrender` so the optimized space *is* RenderFBX's space.
- **Naming consistency:** `solve_pose`, `calibrate`, `render_silhouette`, `_initial_pose`, `_PARAM_KEYS` six keys `(pitch,yaw,roll,cam_x,cam_y,cam_z)` used identically across Tasks 3-6.
- **Mockability:** `calibrate` and `solve_pose` are module-level in `cxn.shoe_pose`, so the node test monkeypatches them without GPU/EGL.
```
