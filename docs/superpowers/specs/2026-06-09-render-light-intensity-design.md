# Design: Light Intensity Control on `RenderFBX`

**Date:** 2026-06-09
**Status:** Approved (pre-implementation)

## Goal

Add a single `light_intensity` control to the `RenderFBX` node that uniformly
scales the scene lighting. Default `1.0` reproduces the current render exactly;
`0.0` produces a fully black (unlit) render.

## Background / constraint

The render path uses **pyrender 0.1.45**, which has no native image-based
lighting — its `Scene` exposes only a constant `ambient_light` color plus
discrete light objects. The originally-requested HDRI / image-based lighting was
therefore **dropped** (it would require approximating an environment map as
derived directional lights, out of scope). This spec covers only the intensity
control.

Current lighting (`cxn/render_utils.py`):
- `trimesh_to_pyrender(...)` builds the `pyrender.Scene` with
  `ambient_light = [0.55, 0.55, 0.55]` and a solid `bg_color`.
- `add_default_lights(scene)` adds four `DirectionalLight`s with fixed
  intensities `12.0 / 6.0 / 8.0 / 3.0` (key / fill / rim / bottom).

`cxn/render_fbx.py` `RenderFBX.render()` calls `trimesh_to_pyrender` then
`add_default_lights(pscene)`.

## Decision

A single multiplier scales **all** lighting — both the four directional lights
and the constant ambient term — so the slider behaves as a true dimmer: `0.0` is
fully black, `1.0` is unchanged. All scaling lives in one function
(`add_default_lights`) so there is one obvious place that defines "how bright the
scene is".

## Changes

### `cxn/render_utils.py`

`add_default_lights(scene, intensity_scale: float = 1.0)`:
- Scale the scene's existing ambient term in place:
  `scene.ambient_light = np.asarray(scene.ambient_light, dtype=float) * intensity_scale`.
  (The base ambient is set by `trimesh_to_pyrender` before this is called, so the
  function scales whatever ambient is present.)
- Multiply each of the four `DirectionalLight` intensities by `intensity_scale`
  (`12.0 → 12.0 * s`, etc.).
- `intensity_scale` defaults to `1.0`, so existing callers are unaffected.

`trimesh_to_pyrender` is unchanged (still sets the base ambient `0.55`).

### `cxn/render_fbx.py`

- Add to the `optional` inputs:
  `"light_intensity": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.1})`.
- `render(...)` gains `light_intensity: float = 1.0` and passes it through:
  `add_default_lights(pscene, light_intensity)`.
- No other behavior changes. Placing it in `optional` with default `1.0` keeps
  existing graphs valid.

## Testing

`add_default_lights` is unit-testable without a GL context (constructing a
`pyrender.Scene` and `DirectionalLight`s is CPU-only). New
`tests/test_render_utils.py`:

- At `intensity_scale=1.0`: the four directional intensities equal
  `{12.0, 6.0, 8.0, 3.0}` (as a multiset) and ambient is unchanged.
- At `intensity_scale=2.0`: directional intensities are doubled and ambient is
  doubled.
- At `intensity_scale=0.0`: all directional intensities are `0.0` and ambient is
  `[0, 0, 0]` (fully black).

The test builds a `pyrender.Scene(ambient_light=[0.5, 0.5, 0.5])` directly and
inspects `scene.lights` / `scene.ambient_light`; it does not need
`trimesh_to_pyrender` or an offscreen renderer.

`render_fbx.render()` requires an offscreen GL context, so it is only
compile-checked (`python -m py_compile`); the `light_intensity` plumbing is a
trivial passthrough.

## Out of scope

- HDRI / image-based lighting (pyrender limitation).
- Using the environment as a rendered background.
- Separate ambient vs. directional controls (one unified multiplier only).

## Dependencies

None new.
