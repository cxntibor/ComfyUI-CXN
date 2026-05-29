"""Identify a foot in a SAM-3D-Body skeleton and emit a pose for the shoe.

Input is the `skeleton` output of ComfyUI-SAM3DBody's "SAM 3D Body: Process
Image" node (custom type "SKELETON"). The dict carries:

- ``joint_positions``  (N, 3)   body-local joints (CV convention: Y-down, Z-forward)
- ``camera``           (3,)     pred_cam_t -- moves body into camera space
- ``focal_length``     scalar   pinhole focal length, pixels of the source image
- (plus joint_rotations, pose_params, ... -- not used here)

Internally we move into the renderer's graphics convention (Y up, Z back,
camera at world origin looking -Z):

    world = joint_positions + cam_t           # native CV coords, body now in camera space
    flipped[:, 0] = world[:, 0]               # X stays
    flipped[:, 1] = -world[:, 1]              # Y down -> Y up
    flipped[:, 2] = -world[:, 2]              # Z forward -> Z back

Shoe canonical pose (after Load FBX's axis remap): camera at (0,0,1) with all
angles 0 sees the shoe in a FRONTAL view -- toe pointing TOWARD the camera. In
shoe-local coordinates:

    +X = lateral axis (medial->lateral)
    +Y = up (sole->top of shoe)
    +Z = toe direction (heel->toe; +Z faces the camera at default)

The output rotation rotates the shoe in place at the world origin so its local
axes align with the foot's lateral / up / toe-forward in world. The output
`cam_x/y/z` puts the camera at the position from which that rotation produces
the same pixel projection as the original photo's camera.
"""

from typing import List, Tuple

import numpy as np
import trimesh

from .types import Model3D, MODEL_3D

SKELETON = "SKELETON"

# MHR 127-joint indices for the body's anatomical feet. Verified empirically
# against the SAM-3D-Body inference output of a known standing person (see
# README "How the foot is found" section): the actual foot keypoints live on
# the +X (body's left) and -X (body's right) sides of the lower body, at the
# lowest flipped-Y values. SMPL-X convention is preserved: +X is body's LEFT.
#
# Each foot is a 5-joint chain (heel -> ... -> toe) with the ankle living one
# chain up. The chains are:
#     left  foot:  4 (heel) -> 5 -> 6 -> 7 -> 8 (toe leaf)    ankle = 12
#     right foot: 20 (heel) -> 21 -> 22 -> 23 -> 24 (toe leaf) ankle = 28
LEFT_HEEL,  LEFT_TOE,  LEFT_ANKLE  =  4,  8, 12
RIGHT_HEEL, RIGHT_TOE, RIGHT_ANKLE = 20, 24, 28


def _to_numpy(x):
    if x is None:
        return None
    if hasattr(x, "cpu"):
        x = x.cpu().numpy()
    return np.asarray(x, dtype=np.float64)


def _scalar(x):
    if x is None:
        return None
    if hasattr(x, "item"):
        return float(x.item())
    arr = np.asarray(x).flatten()
    if arr.size == 0:
        return None
    return float(arr[0])


def _extract_joints_world(skeleton) -> np.ndarray:
    """Apply cam_t and Y/Z flip to skeleton['joint_positions']."""
    if not isinstance(skeleton, dict):
        raise RuntimeError(
            "Wire the 'skeleton' output of 'SAM 3D Body: Process Image' "
            "into this node (custom type SKELETON)."
        )
    raw = skeleton.get("joint_positions", None)
    if raw is None:
        raise RuntimeError("skeleton['joint_positions'] is missing.")
    jp = _to_numpy(raw)
    if jp.ndim == 3 and jp.shape[0] == 1:
        jp = jp[0]
    if jp.ndim != 2 or jp.shape[1] != 3:
        raise RuntimeError(f"Unexpected joint_positions shape {jp.shape}; expected (N, 3).")

    out = jp.copy()
    cam_t = _to_numpy(skeleton.get("camera", None))
    if cam_t is not None:
        cam_t = cam_t.reshape(-1)
        if cam_t.size >= 3:
            out = out + cam_t[:3]

    out[:, 1] *= -1.0
    out[:, 2] *= -1.0
    return out


def _drop_root_outlier(joints: np.ndarray) -> np.ndarray:
    """Remove joints that are spatial outliers (e.g., MHR's global root at
    joint 0 which sits ~0.6m below the rest of the skeleton).

    Anything that is more than 0.25m below the next-lowest joint in Y is
    treated as an outlier root anchor.
    """
    if joints.shape[0] < 4:
        return joints
    y_sorted = np.sort(joints[:, 1])
    # Gap between the lowest joint and the second-lowest
    if (y_sorted[1] - y_sorted[0]) > 0.25:
        keep = joints[:, 1] > y_sorted[0] + 1e-6
        return joints[keep]
    return joints


def _compute_foot_pose(
    joints: np.ndarray, heel_idx: int, toe_idx: int, ankle_idx: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute a foot's rotation matrix and center from anatomical landmarks.

    Returns (R, center) where:

    * ``R`` is a 3x3 proper rotation that maps canonical shoe axes
      (X=lateral, Y=up, Z=toe) onto the foot's actual axes in world space.
    * ``center`` is the world-space midpoint between heel and toe.

    Works for either foot: pass left-foot indices for the left foot pose,
    right-foot indices for the right. The same shoe-canonical interpretation
    of the X column ("side") applies to both -- for the right foot the
    shoe is the canonical right model, for the left foot the shoe is
    mirrored along its local X axis so the same identity rotation aligns it.

    For a natural standing pose the result is R = identity, so the decoded
    pitch / yaw / roll are all zero.
    """
    heel  = joints[heel_idx]
    toe   = joints[toe_idx]
    ankle = joints[ankle_idx]

    forward = toe - heel
    n = np.linalg.norm(forward)
    if n < 1e-6:
        # Degenerate heel == toe; use ankle as a fallback forward anchor.
        forward = -(ankle - (heel + toe) * 0.5)
        n = np.linalg.norm(forward)
    forward = forward / max(n, 1e-9)

    midfoot = (heel + toe) * 0.5
    up_raw = ankle - midfoot
    up = up_raw - float(np.dot(up_raw, forward)) * forward
    n = np.linalg.norm(up)
    if n < 1e-6:
        up = np.array([0.0, 1.0, 0.0])
        up = up - float(np.dot(up, forward)) * forward
        up = up / max(np.linalg.norm(up), 1e-9)
    else:
        up = up / n

    # "side" = cross(up, forward). In natural pose this is world +X, which is
    # the right shoe's MEDIAL direction (toward body center) and equivalently
    # the LEFT shoe's LATERAL direction (toward outside of body) after the
    # X-axis mirror that turns the canonical right shoe into a left shoe.
    side = np.cross(up, forward)
    side = side / max(np.linalg.norm(side), 1e-9)

    # Re-orthogonalize up to scrub any residual error
    up = np.cross(forward, side)
    up = up / max(np.linalg.norm(up), 1e-9)

    R = np.column_stack([side, up, forward])
    return R, midfoot


def _detect_foot_on_side(
    joints: np.ndarray, side: int, foot_y_fraction: float,
) -> np.ndarray:
    """Detect the foot on one body side.

    ``side`` = +1 for body's LEFT (X above the body's lateral centerline) or
    -1 for body's RIGHT. The centerline is the median X of the joint cloud
    (more robust than X=0 because cam_t shifts the whole body laterally).

    Within the selected side, returns the joints in the bottom-``foot_y_fraction``
    of that side's own Y range -- i.e. the lowest joints on that side, which
    correspond to that foot's keypoints (or, if SAM3D doesn't expose explicit
    foot joints on that side, the lowest available proxy).
    """
    center_x = float(np.median(joints[:, 0]))
    if side > 0:
        side_joints = joints[joints[:, 0] > center_x]
    else:
        side_joints = joints[joints[:, 0] <= center_x]
    if side_joints.shape[0] < 5:
        raise RuntimeError(
            f"Side {'left' if side>0 else 'right'} had only {side_joints.shape[0]} "
            "joints after centerline split; cannot localize foot."
        )
    y = side_joints[:, 1]
    cutoff = y.min() + (y.max() - y.min()) * float(foot_y_fraction)
    foot = side_joints[y < cutoff]
    if foot.shape[0] < 3:
        raise RuntimeError(
            f"Bottom-{foot_y_fraction*100:.0f}% on the {'left' if side>0 else 'right'} "
            f"side had {foot.shape[0]} joints; try a larger foot_y_fraction."
        )
    return foot


def _foot_axes_3d(foot: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (forward, lateral, up) for the foot via full 3D PCA.

    - Largest variance = forward (toe-heel axis). Tilted feet handled.
    - Smallest variance = up (perpendicular to sole, if the joint cluster is
      foot-shaped). Used as a starting guess; re-derived after sign work.
    - Sign of forward: toe end faces the camera, i.e. has HIGHER Z (less
      negative) in our flipped graphics frame.
    - Sign of up: positive world-Y component when possible; if forward is
      nearly vertical (Y-dominant), fall back to "up has positive Z component"
      (top of foot faces the viewer).
    """
    centered = foot - foot.mean(axis=0)
    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)        # ascending eigenvalue order
    forward = eigvecs[:, 2].copy()
    up      = eigvecs[:, 0].copy()
    # eigvecs[:, 1] is the medium axis; we'll re-derive lateral below.

    # Sign forward: toe -> higher Z (toward camera)
    proj = centered @ forward
    high_z = foot[proj > 0, 2].mean()
    low_z  = foot[proj <= 0, 2].mean()
    if high_z < low_z:
        forward = -forward

    # Sign up: depends on how vertical the forward axis is
    if abs(forward[1]) < 0.7:
        # Forward is mostly horizontal -> normal foot. Up should point roughly +Y.
        if up[1] < 0:
            up = -up
    else:
        # Forward is mostly vertical (e.g. foot on toes). World-Y is nearly
        # parallel to forward, so "up" has to live in the XZ plane. Pick the
        # XZ direction perpendicular to forward whose +Z (toward camera) is
        # positive -- the top of a toes-down foot faces the camera.
        # Build an orthonormal frame from forward + world-X.
        wx = np.array([1.0, 0.0, 0.0])
        lateral_seed = np.cross(forward, wx)
        n = np.linalg.norm(lateral_seed)
        if n < 1e-6:
            lateral_seed = np.cross(forward, np.array([0.0, 1.0, 0.0]))
            n = np.linalg.norm(lateral_seed)
        lateral_seed /= max(n, 1e-9)
        up = np.cross(lateral_seed, forward)
        up /= max(np.linalg.norm(up), 1e-9)
        # Make up's Z positive (top of foot faces camera in a toes-down stance).
        if up[2] < 0:
            up = -up

    # Right-handed orthonormal basis: lateral = up x forward, then re-orth up.
    lateral = np.cross(up, forward)
    n = np.linalg.norm(lateral)
    if n < 1e-6:
        # Truly degenerate (forward ~ up). Should be impossible after above,
        # but fall back to body-forward = -Z.
        forward = np.array([0.0, 0.0, 1.0])
        up = np.array([0.0, 1.0, 0.0])
        lateral = np.array([-1.0, 0.0, 0.0])
    else:
        lateral /= n
        up = np.cross(forward, lateral)
        up /= max(np.linalg.norm(up), 1e-9)

    return forward, lateral, up


def _euler_yxz_from_matrix(R: np.ndarray) -> Tuple[float, float, float]:
    """R = Ry(yaw) @ Rx(pitch) @ Rz(roll). Returns (pitch, yaw, roll) deg."""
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


def _mirror_shoe(scene: trimesh.Scene) -> trimesh.Scene:
    """Mirror the shoe along its local X axis (canonical lateral, medial<->lateral).

    Reverses face winding so outward-facing normals stay outward.
    """
    mirrored = trimesh.Scene()
    for name, geom in scene.geometry.items():
        if not isinstance(geom, trimesh.Trimesh):
            continue
        new_geom = geom.copy()
        new_geom.vertices = new_geom.vertices.copy()
        new_geom.vertices[:, 0] *= -1.0
        new_geom.faces = new_geom.faces[:, ::-1].copy()
        new_geom._cache.clear()
        mirrored.add_geometry(new_geom, geom_name=name)
    return mirrored


def _focal_to_fov_y_deg(focal_length, image_height) -> float:
    f = _scalar(focal_length)
    h = float(image_height)
    if f is None or f <= 0 or h <= 0:
        return 0.0
    return float(np.degrees(2.0 * np.arctan(0.5 * h / f)))


# ----- the node -----

class MatchFootPose:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_3d": (MODEL_3D,),
                "skeleton": (SKELETON,),
                "left_or_right": (
                    "BOOLEAN",
                    {"default": False, "label_on": "left", "label_off": "right"},
                ),
            },
            "optional": {
                "foot_y_fraction": (
                    "FLOAT",
                    {"default": 0.20, "min": 0.05, "max": 0.5, "step": 0.01},
                ),
                "image_height": (
                    "INT",
                    {"default": 0, "min": 0, "max": 16384, "step": 1},
                ),
                "image_width": (
                    "INT",
                    {"default": 0, "min": 0, "max": 16384, "step": 1},
                ),
            },
        }

    RETURN_TYPES = (
        MODEL_3D, "FLOAT", "FLOAT", "FLOAT", "FLOAT", "FLOAT", "FLOAT", "FLOAT",
    )
    RETURN_NAMES = (
        "model_3d", "cam_x", "cam_y", "cam_z", "pitch", "yaw", "roll", "fov",
    )
    FUNCTION = "match"
    CATEGORY = "CXN/3D"

    def match(
        self,
        model_3d: Model3D,
        skeleton,
        left_or_right: bool,
        foot_y_fraction: float = 0.20,
        image_height: int = 0,
        image_width: int = 0,
    ):
        joints = _extract_joints_world(skeleton)
        max_idx = max(LEFT_HEEL, LEFT_TOE, LEFT_ANKLE,
                      RIGHT_HEEL, RIGHT_TOE, RIGHT_ANKLE)
        if joints.shape[0] <= max_idx:
            raise RuntimeError(
                f"Skeleton has only {joints.shape[0]} joints; "
                f"expected at least {max_idx + 1} (MHR 127-joint output)."
            )

        # Each foot uses its own anatomical landmarks. Same rotation formula
        # works for both because of the shoe-mirror convention used below.
        if left_or_right:
            R, center = _compute_foot_pose(joints, LEFT_HEEL, LEFT_TOE, LEFT_ANKLE)
        else:
            R, center = _compute_foot_pose(joints, RIGHT_HEEL, RIGHT_TOE, RIGHT_ANKLE)

        pitch, yaw, roll = _euler_yxz_from_matrix(R)

        # The shoe model is right-foot canonical; mirror it when targeting the
        # left foot. Position/orientation come from the actual side's joints.
        scene = _mirror_shoe(model_3d.scene) if left_or_right else model_3d.scene

        out_model = Model3D(
            scene=scene,
            source_path=model_3d.source_path,
            textures=list(model_3d.textures),
        )

        fov_y_deg = _focal_to_fov_y_deg(skeleton.get("focal_length"), image_height)

        # New convention (per user request): emit the CAMERA position whose
        # default-orientation view of a model-at-origin is geometrically
        # equivalent to the original "model at foot, camera at origin" setup.
        # Camera = -foot_center (negate each axis). Rotation (pitch/yaw/roll)
        # is the same in either framing and is wired to Render FBX's
        # model_pitch / model_yaw / model_roll so the shoe rotates in-place at
        # the world origin.
        return (
            out_model,
            -float(center[0]),
            -float(center[1]),
            -float(center[2]),
            float(pitch),
            float(yaw),
            float(roll),
            float(fov_y_deg),
        )
