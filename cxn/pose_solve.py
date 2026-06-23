"""Pose-estimation math for the ShoePose node.

Pure-numpy primitives plus a pyrender silhouette helper and a silhouette-IoU
optimizer. The pure primitives are ComfyUI- and torch-free so they are
unit-testable in isolation; pyrender/scipy/cv2 are imported lazily inside the
functions that need them.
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
    _evals, evecs = np.linalg.eigh(cov)  # ascending eigenvalue order
    major = evecs[:, -1]
    return pts, major


def mask_principal_axis_angle(mask) -> float:
    """Angle (radians) of the mask's major axis, from +x toward +y, in (-pi/2, pi/2]."""
    _pts, major = _principal_components(mask)
    ang = float(np.arctan2(major[1], major[0]))
    # Fold to (-pi/2, pi/2]: the axis is undirected.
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


def basis_to_matrix(up, forward) -> np.ndarray:
    """Proper rotation with columns [side, up, forward], re-orthonormalized.

    ``side`` is derived as cross(up, forward); ``up`` is then re-derived as
    cross(forward, side) to guarantee orthonormality. Maps canonical shoe axes
    (X=lateral, Y=up, Z=toe) to world axes.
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


class _SilhouetteRenderer:
    """Persistent pyrender offscreen renderer for silhouette fitting.

    Builds the untextured scene and the EGL/GL context ONCE; each ``render``
    only updates the model and camera node poses via ``set_pose``. Reusing the
    context and the already-uploaded GPU geometry, instead of rebuilding per
    call, turns a multi-minute optimize into seconds (the per-call cost of
    ``Mesh.from_trimesh`` re-uploading a heavy mesh dominated otherwise).

    A silhouette needs only geometry, so meshes use a plain material and
    rendering is DEPTH_ONLY: textures/lights are skipped (also sidestepping a
    GL texture upload that fails on some OpenGL stacks). Call ``close()`` when
    done, or use as a context manager.
    """

    def __init__(self, scene, fov_deg, width, height):
        # Local imports: pyrender pulls EGL/OpenGL; keep module import-light.
        import pyrender
        import trimesh
        from .render_utils import euler_pose

        self._pyrender = pyrender
        self._euler_pose = euler_pose
        self._flags = pyrender.constants.RenderFlags.DEPTH_ONLY
        self._scene = pyrender.Scene(bg_color=[0.0, 0.0, 0.0], ambient_light=[0.0, 0.0, 0.0])
        material = pyrender.MetallicRoughnessMaterial(baseColorFactor=[1.0, 1.0, 1.0, 1.0])

        self._mesh_nodes = []
        geometries = scene.dump() if isinstance(scene, trimesh.Scene) else [scene]
        for geom in geometries:
            if not isinstance(geom, trimesh.Trimesh) or len(geom.faces) == 0:
                continue
            try:
                mesh = pyrender.Mesh.from_trimesh(geom, material=material, smooth=False)
            except Exception:
                continue
            self._mesh_nodes.append(self._scene.add(mesh, pose=np.eye(4)))

        camera = pyrender.PerspectiveCamera(
            yfov=np.deg2rad(fov_deg), aspectRatio=float(width) / float(height)
        )
        self._cam_node = self._scene.add(camera, pose=np.eye(4))
        self._renderer = pyrender.OffscreenRenderer(viewport_width=width, viewport_height=height)

    def render(self, pitch, yaw, roll, cam_xyz) -> np.ndarray:
        model_pose = self._euler_pose(0.0, 0.0, 0.0, pitch, yaw, roll)
        for node in self._mesh_nodes:
            self._scene.set_pose(node, model_pose)
        self._scene.set_pose(
            self._cam_node, self._euler_pose(cam_xyz[0], cam_xyz[1], cam_xyz[2], 0.0, 0.0, 0.0)
        )
        depth = self._renderer.render(self._scene, flags=self._flags)
        return depth > 0.0

    def close(self):
        self._renderer.delete()

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()


def up_axis_world(pitch, yaw, roll) -> np.ndarray:
    """World-space direction of the model's local +Y (sole->top) axis.

    Equals column 1 of R = Ry(yaw) @ Rx(pitch) @ Rz(roll) (the euler_pose
    convention), in closed form so it is cheap and pyrender-free.
    """
    p, y, r = np.deg2rad([pitch, yaw, roll])
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)
    cr, sr = np.cos(r), np.sin(r)
    return np.array([-cy * sr + sy * sp * cr, cp * cr, sy * sr + cy * sp * cr])


def upright_penalty(pitch, yaw, roll, up_world) -> float:
    """1 - cos(angle) between the model's up axis and world up.

    0 when the shoe is sole-down (model +Y aligned with ``up_world``); 1 when
    tilted 90 deg (sole faces sideways/camera); 2 when fully upside-down.
    Returns 0 if ``up_world`` is degenerate (no gravity info to constrain with).
    """
    u = np.asarray(up_world, dtype=float)
    n = np.linalg.norm(u)
    if n < 1e-9:
        return 0.0
    return float(1.0 - np.dot(up_axis_world(pitch, yaw, roll), u / n))


def render_silhouette(scene, pitch, yaw, roll, cam_xyz, fov_deg, width, height) -> np.ndarray:
    """Boolean foreground mask of ``scene`` in RenderFBX's setup (one-off).

    Model at the origin transformed by euler_pose(0,0,0, pitch,yaw,roll); camera
    at euler_pose(*cam_xyz, 0,0,0) looking -Z with vertical fov ``fov_deg``.
    For repeated renders (the optimizer) use ``_SilhouetteRenderer`` directly.
    """
    with _SilhouetteRenderer(scene, fov_deg, width, height) as r:
        return r.render(pitch, yaw, roll, cam_xyz)


_PARAM_KEYS = ("pitch", "yaw", "roll", "cam_x", "cam_y", "cam_z")


def _resize_mask(mask, shape):
    """Nearest-neighbor resize of a mask to (h, w), pure numpy."""
    m = _as_bool(mask)
    h, w = shape
    if m.shape == (h, w):
        return m
    src_h, src_w = m.shape
    ys = (np.linspace(0, src_h - 1, h)).round().astype(int)
    xs = (np.linspace(0, src_w - 1, w)).round().astype(int)
    return m[np.ix_(ys, xs)]


def solve_pose(scene, target_mask, init, *, fov_deg: float = 45.0,
               up_world=None, upright_weight: float = 1.0,
               iterations: int = 200, render_size: int = 128) -> dict:
    """Refine a 6DoF pose to maximize silhouette IoU against target_mask.

    Gradient-free (Nelder-Mead) optimization over
    (pitch, yaw, roll, cam_x, cam_y, cam_z). The fit renders at the SAME vertical
    fov (``fov_deg``) and the SAME aspect ratio as the target mask, so the solved
    (cam_x, cam_y, cam_z) live in the exact camera space RenderFBX will render
    with. The longer mask side is scaled to ``render_size`` for speed.

    When ``up_world`` is given (the gravity-derived world up), an upright prior
    (weight ``upright_weight``) is added to the loss so the shoe stays sole-down:
    silhouette IoU alone cannot tell a side view from a sole-facing or
    upside-down one (same outline), so without this the optimizer drifts into
    those wrong-but-similar-outline orientations.
    """
    from scipy.optimize import minimize

    src = _as_bool(target_mask)
    src_h, src_w = src.shape
    scale = render_size / float(max(src_h, src_w))
    rh = max(1, int(round(src_h * scale)))
    rw = max(1, int(round(src_w * scale)))
    target = _resize_mask(src, (rh, rw))
    x0 = np.array([float(init[k]) for k in _PARAM_KEYS], dtype=float)

    # Build the renderer ONCE and reuse it across every objective evaluation.
    renderer = _SilhouetteRenderer(scene, fov_deg, rw, rh)
    try:
        def objective(x):
            pitch, yaw, roll, cx, cy, cz = x
            if cz <= 0.05:
                return 1.0  # camera behind/through the model: worst score
            sil = renderer.render(pitch, yaw, roll, (cx, cy, cz))
            loss = 1.0 - silhouette_iou(sil, target)
            if up_world is not None:
                loss += upright_weight * upright_penalty(pitch, yaw, roll, up_world)
            return loss

        # Per-parameter exploration steps: degrees for angles, meters for camera
        # translation. Without an explicit simplex, Nelder-Mead steps zero-valued
        # params by only 2.5e-4, so roll/cam_x/cam_y (often starting at 0) never move.
        steps = np.array([10.0, 10.0, 10.0, 0.05, 0.05, 0.1])
        simplex = np.vstack([x0] + [x0 + np.eye(6)[i] * steps[i] for i in range(6)])

        res = minimize(
            objective, x0, method="Nelder-Mead",
            options={
                "maxiter": int(iterations), "xatol": 1e-3, "fatol": 1e-4,
                "initial_simplex": simplex,
            },
        )
        # Actual silhouette IoU at the solution (res.fun also includes the
        # upright prior, so recompute the bare IoU for an honest warning).
        sx = res.x
        final_iou = silhouette_iou(
            renderer.render(sx[0], sx[1], sx[2], (sx[3], sx[4], sx[5])), target
        )
    finally:
        renderer.close()

    if final_iou < 0.6:
        import warnings

        warnings.warn(
            f"ShoePose optimizer converged to a low silhouette IoU "
            f"({final_iou:.3f}). Try increasing iterations or check the mask/fov.",
            stacklevel=2,
        )
    return {k: float(v) for k, v in zip(_PARAM_KEYS, res.x)}
