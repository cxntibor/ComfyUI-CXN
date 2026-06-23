"""ComfyUI prestartup hook for ComfyUI-CXN.

Upgrades PyOpenGL past pyrender 0.1.45's broken ``==3.1.0`` pin (incompatible
with numpy 2.x; crashes textured RenderFBX renders with a glGenTextures
ctypes error). The pin cannot be relaxed in pyrender's own resolver pass, so we
do it here, once, before nodes load. Idempotent and fully guarded: if anything
goes wrong it logs and lets ComfyUI start normally.

See cxn/gl_compat.py for the (unit-tested) decision + upgrade logic.
"""

import importlib.util
import logging
import os


def _run():
    helper = os.path.join(os.path.dirname(__file__), "cxn", "gl_compat.py")
    spec = importlib.util.spec_from_file_location("cxn_gl_compat_prestartup", helper)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    status = module.ensure_pyopengl(log=lambda m: logging.info("[ComfyUI-CXN] %s", m))
    if status == "failed":
        logging.warning(
            "[ComfyUI-CXN] PyOpenGL is still pyrender's broken 3.1.0 pin. Textured "
            "RenderFBX renders may crash with a glGenTextures ctypes error. Fix "
            "manually with: uv pip install 'PyOpenGL>=3.1.9'"
        )


try:
    _run()
except Exception as exc:  # never break ComfyUI startup
    logging.warning("[ComfyUI-CXN] prestartup PyOpenGL check failed: %s", exc)
