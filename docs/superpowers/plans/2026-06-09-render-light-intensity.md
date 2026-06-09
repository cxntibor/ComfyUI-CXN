# Render Light-Intensity Control Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a `light_intensity` control to `RenderFBX` that uniformly scales all scene lighting (four directional lights + ambient), with `1.0` = unchanged and `0.0` = fully black.

**Architecture:** All light scaling lives in `add_default_lights(scene, intensity_scale=1.0)` in `cxn/render_utils.py`: it scales the scene's existing `ambient_light` in place and multiplies each directional light's intensity. `cxn/render_fbx.py` exposes one optional FLOAT input and passes it through. Default `1.0` keeps existing graphs/behavior identical.

**Tech Stack:** Python 3.10+, pyrender 0.1.45, NumPy, pytest.

---

## Constraints

- `cxn/render_fbx.py` imports `torch` and `pyrender` and `render()` builds an offscreen GL renderer, so it is **not** import/run-tested here — verify it with `python -m py_compile` only.
- `cxn/render_utils.py` imports `pyrender`/`trimesh`/`numpy` only (no `folder_paths`, no GL context needed to construct `Scene`/`DirectionalLight` objects), so `add_default_lights` **is** unit-testable. Tests run from the repo root via `pytest -q` (config already in `pyproject.toml`).
- pyrender API (verified): `scene.lights` yields the light objects, each with `.intensity`; `scene.ambient_light` is a settable NumPy array.

## File structure

- Modify: `cxn/render_utils.py` — `add_default_lights` gains an `intensity_scale` parameter that scales ambient + directional lights.
- Modify: `cxn/render_fbx.py` — add `light_intensity` optional input + passthrough.
- Create: `tests/test_render_utils.py` — unit tests for the scaling behavior.

---

## Task 1: Scale lighting in `add_default_lights`

**Files:**
- Modify: `cxn/render_utils.py`
- Test: `tests/test_render_utils.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_render_utils.py`:

```python
import os

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import numpy as np
import pyrender

from cxn.render_utils import add_default_lights

# The four directional light intensities defined in add_default_lights.
BASE_INTENSITIES = [12.0, 6.0, 8.0, 3.0]


def _make_scene(ambient=0.5):
    return pyrender.Scene(ambient_light=np.array([ambient, ambient, ambient], dtype=float))


def test_default_scale_is_unchanged():
    scene = _make_scene(ambient=0.5)
    add_default_lights(scene)  # default intensity_scale=1.0
    intensities = sorted(light.intensity for light in scene.lights)
    assert intensities == sorted(BASE_INTENSITIES)
    assert np.allclose(scene.ambient_light, [0.5, 0.5, 0.5])
    assert len(scene.lights) == 4


def test_scale_two_doubles_lights_and_ambient():
    scene = _make_scene(ambient=0.5)
    add_default_lights(scene, 2.0)
    intensities = sorted(light.intensity for light in scene.lights)
    assert intensities == sorted(v * 2.0 for v in BASE_INTENSITIES)
    assert np.allclose(scene.ambient_light, [1.0, 1.0, 1.0])


def test_scale_zero_is_fully_black():
    scene = _make_scene(ambient=0.5)
    add_default_lights(scene, 0.0)
    assert all(light.intensity == 0.0 for light in scene.lights)
    assert np.allclose(scene.ambient_light, [0.0, 0.0, 0.0])
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_render_utils.py -v`
Expected: FAIL — `add_default_lights()` takes 1 positional arg / TypeError on `add_default_lights(scene, 2.0)`, and the ambient assertions fail (ambient currently never scaled).

- [ ] **Step 3: Implement the scaling**

In `cxn/render_utils.py`, replace the existing `add_default_lights` function. The current signature is `def add_default_lights(scene: pyrender.Scene) -> None:` and it adds four directional lights with intensities `12.0 / 6.0 / 8.0 / 3.0`. Replace the whole function with:

```python
def add_default_lights(scene: pyrender.Scene, intensity_scale: float = 1.0) -> None:
    """3-point lighting so the object is visible from any camera angle.

    ``intensity_scale`` uniformly dims/brightens the scene: it scales the
    scene's ambient term and every directional light's intensity. ``1.0`` is the
    default look; ``0.0`` is fully black.

    Intensities are deliberately high (pyrender uses physical lumens and
    typical PBR materials read very dark with intensity=1).
    """
    # Scale the ambient term that trimesh_to_pyrender set on the scene, so the
    # control reaches a true black at 0.0 instead of leaving a constant fill.
    scene.ambient_light = np.asarray(scene.ambient_light, dtype=float) * intensity_scale

    # Key: warm, front-upper-right
    scene.add(
        pyrender.DirectionalLight(color=np.array([1.0, 0.95, 0.9]), intensity=12.0 * intensity_scale),
        pose=euler_pose(0, 0, 0, -30, 30, 0),
    )
    # Fill: cool, front-lower-left
    scene.add(
        pyrender.DirectionalLight(color=np.array([0.75, 0.82, 1.0]), intensity=6.0 * intensity_scale),
        pose=euler_pose(0, 0, 0, 15, -45, 0),
    )
    # Rim: back-upper, neutral
    scene.add(
        pyrender.DirectionalLight(color=np.array([1.0, 1.0, 1.0]), intensity=8.0 * intensity_scale),
        pose=euler_pose(0, 0, 0, -30, 180, 0),
    )
    # Bottom fill: keeps undersides from going pure black
    scene.add(
        pyrender.DirectionalLight(color=np.array([1.0, 1.0, 1.0]), intensity=3.0 * intensity_scale),
        pose=euler_pose(0, 0, 0, 60, 0, 0),
    )
```

(`np` is already imported at the top of `render_utils.py`.)

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_render_utils.py -v`
Expected: PASS (3 passed).

- [ ] **Step 5: Commit**

```bash
git add cxn/render_utils.py tests/test_render_utils.py
git commit -m "feat: scale scene lighting by intensity_scale in add_default_lights"
```

---

## Task 2: Expose `light_intensity` on `RenderFBX`

**Files:**
- Modify: `cxn/render_fbx.py`

- [ ] **Step 1: Add the optional input**

In `cxn/render_fbx.py`, in `RenderFBX.INPUT_TYPES`, the `optional` dict currently ends with `model_roll`. Add `light_intensity` as a new entry in the `optional` dict (after `model_roll`):

```python
                "model_roll": ("FLOAT", {"default": 0.0, "min": -360.0, "max": 360.0, "step": 1.0}),
                "light_intensity": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.1}),
```

- [ ] **Step 2: Add the parameter to `render()`**

The `render` method signature currently ends with `model_roll: float = 0.0,`. Add a `light_intensity` parameter after it:

```python
        model_roll: float = 0.0,
        light_intensity: float = 1.0,
    ):
```

- [ ] **Step 3: Pass it through to `add_default_lights`**

In `render()`, the current line is:

```python
        add_default_lights(pscene)
```

Replace it with:

```python
        add_default_lights(pscene, light_intensity)
```

- [ ] **Step 4: Verify it compiles (cannot import — needs GL/torch runtime)**

Run: `python -m py_compile cxn/render_fbx.py && echo OK`
Expected: `OK`.

- [ ] **Step 5: Run the full suite (regression)**

Run: `pytest -q`
Expected: all pass (the 12 prior tests plus the 3 new render-utils tests = 15 passed).

- [ ] **Step 6: Commit**

```bash
git add cxn/render_fbx.py
git commit -m "feat: add light_intensity input to RenderFBX"
```

---

## Self-review notes

- **Spec coverage:** single `light_intensity` input on RenderFBX (Task 2) ✓; scales both directional lights and ambient via `add_default_lights` (Task 1) ✓; default `1.0` unchanged / `0.0` black (Task 1 tests) ✓; range `0.0–10.0` step `0.1` (Task 2) ✓; `trimesh_to_pyrender` unchanged ✓; optional input preserves existing graphs ✓; unit tests CPU-only + compile-check for render_fbx ✓; HDRI explicitly out of scope (not in plan) ✓.
- **Type consistency:** `add_default_lights(scene, intensity_scale=1.0)` is defined in Task 1 and called as `add_default_lights(pscene, light_intensity)` in Task 2 — positional, matches. `light_intensity` name consistent across INPUT_TYPES, signature, and call site.
- **Placeholders:** none — all code and commands are complete.
