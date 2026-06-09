import os

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import numpy as np
import pyrender
import trimesh


def euler_pose(
    x: float,
    y: float,
    z: float,
    pitch_deg: float,
    yaw_deg: float,
    roll_deg: float,
) -> np.ndarray:
    """4x4 pose. Rotation = Ry(yaw) @ Rx(pitch) @ Rz(roll), degrees."""
    p, ya, r = np.deg2rad([pitch_deg, yaw_deg, roll_deg])
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(ya), np.sin(ya)
    cr, sr = np.cos(r), np.sin(r)

    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])

    pose = np.eye(4)
    pose[:3, :3] = Ry @ Rx @ Rz
    pose[:3, 3] = [x, y, z]
    return pose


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


def trimesh_to_pyrender(
    tscene: trimesh.Scene,
    model_pose: np.ndarray = None,
) -> pyrender.Scene:
    """Convert a trimesh.Scene to a pyrender.Scene, baking node transforms.

    If model_pose (4x4) is given, it is applied as a world-space transform to
    every mesh in the scene.
    """
    pscene = pyrender.Scene(
        ambient_light=np.array([0.55, 0.55, 0.55]),
        bg_color=np.array([0.15, 0.15, 0.18]),
    )

    pose = np.eye(4) if model_pose is None else model_pose

    geometries = tscene.dump() if isinstance(tscene, trimesh.Scene) else [tscene]
    for geom in geometries:
        if not isinstance(geom, trimesh.Trimesh) or len(geom.faces) == 0:
            continue
        try:
            mesh = pyrender.Mesh.from_trimesh(geom, smooth=False)
            pscene.add(mesh, pose=pose)
        except Exception:
            # Skip meshes pyrender can't ingest (e.g., exotic visuals)
            continue

    return pscene
