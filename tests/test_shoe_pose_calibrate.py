import sys
import types

import numpy as np
import pytest


def _img():
    return np.zeros((64, 48, 3), dtype=np.uint8)


def test_fov_override_skips_geocalib_when_gravity_off(monkeypatch):
    # Even if geocalib is unimportable, the override-only path must work.
    monkeypatch.setitem(sys.modules, "geocalib", None)
    from cxn.shoe_pose import calibrate

    fov, up = calibrate(_img(), use_gravity=False, fov_override=42.0)
    assert fov == 42.0
    assert np.allclose(up, [0.0, 1.0, 0.0])


def test_calibrate_uses_geocalib_for_fov_and_gravity(monkeypatch):
    torch = pytest.importorskip("torch")  # geocalib returns torch tensors

    class FakeModel:
        def calibrate(self, img):
            return {
                "camera": types.SimpleNamespace(
                    vfov=lambda: torch.tensor([np.deg2rad(50.0)])
                ),
                "gravity": types.SimpleNamespace(vec3d=torch.tensor([0.0, 1.0, 0.0])),
            }

    fake = types.ModuleType("geocalib")
    fake.GeoCalib = lambda *a, **k: FakeModel()
    monkeypatch.setitem(sys.modules, "geocalib", fake)
    from cxn.shoe_pose import calibrate

    fov, up = calibrate(_img(), use_gravity=True, fov_override=0.0)
    assert abs(fov - 50.0) < 1.0
    assert np.allclose(up, [0.0, 1.0, 0.0], atol=1e-6)


def test_calibrate_raises_clear_error_when_geocalib_unavailable(monkeypatch):
    # GeoCalib needed (no override) but unimportable -> actionable RuntimeError.
    monkeypatch.setitem(sys.modules, "geocalib", None)
    from cxn.shoe_pose import calibrate

    with pytest.raises(RuntimeError, match="geocalib"):
        calibrate(_img(), use_gravity=True, fov_override=0.0)
