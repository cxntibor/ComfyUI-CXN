"""Ensure a PyOpenGL new enough for textured pyrender rendering.

``pyrender==0.1.45`` hard-pins ``PyOpenGL==3.1.0``, whose array handling is
broken under numpy 2.x: uploading a texture calls ``glGenTextures`` and raises
``ctypes.ArgumentError: No array-type handler ...``, crashing any textured
render in RenderFBX. pyrender runs fine with ``PyOpenGL>=3.1.9``, but the pin
cannot be relaxed in a single resolver pass (uv reports "no solution"), so the
upgrade is applied in a separate pass at startup via ``prestartup_script.py``.

This module holds the (dependency-free, unit-testable) decision + upgrade logic.
"""

import subprocess
import sys

MIN_PYOPENGL = (3, 1, 9)

_SENTINEL = object()


def version_tuple(v: str):
    """Parse a version string into a comparable int tuple (non-ints -> 0)."""
    parts = []
    for piece in str(v).split("."):
        digits = ""
        for ch in piece:
            if ch.isdigit():
                digits += ch
            else:
                break
        parts.append(int(digits) if digits else 0)
    return tuple(parts)


def needs_upgrade(current) -> bool:
    """True if PyOpenGL is absent or older than MIN_PYOPENGL."""
    if current is None:
        return True
    return version_tuple(current) < MIN_PYOPENGL


def _installed_version():
    try:
        import OpenGL

        return OpenGL.__version__
    except Exception:
        return None


def _candidate_commands():
    target = "PyOpenGL>=3.1.9"
    # uv-created venvs usually lack pip, so prefer `uv pip install`; fall back to
    # the interpreter's own pip if uv is unavailable.
    return [
        ["uv", "pip", "install", "--python", sys.executable, target],
        [sys.executable, "-m", "pip", "install", target],
    ]


def ensure_pyopengl(current=_SENTINEL, runner=None, log=None) -> str:
    """Upgrade PyOpenGL past pyrender's broken 3.1.0 pin if needed.

    Returns one of "ok" (already fine), "upgraded", or "failed". Never raises:
    a failed upgrade leaves the environment as-is (RenderFBX textured renders
    would still fail, but ComfyUI startup is unaffected).

    ``current``/``runner`` are injectable seams for testing.
    """
    if current is _SENTINEL:
        current = _installed_version()
    if not needs_upgrade(current):
        return "ok"

    run = runner if runner is not None else subprocess.check_call
    last_exc = None
    for cmd in _candidate_commands():
        try:
            run(cmd)
            if log is not None:
                log(f"upgraded PyOpenGL ({current} -> >=3.1.9) via {cmd[0]}")
            return "upgraded"
        except Exception as exc:  # try the next installer
            last_exc = exc
    if log is not None:
        log(f"could not upgrade PyOpenGL (current={current}): {last_exc}")
    return "failed"
