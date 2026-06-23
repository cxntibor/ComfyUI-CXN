from cxn.gl_compat import MIN_PYOPENGL, version_tuple, needs_upgrade, ensure_pyopengl


def test_version_tuple_parses_three_components():
    assert version_tuple("3.1.10") == (3, 1, 10)
    assert version_tuple("3.1.0") == (3, 1, 0)
    assert version_tuple("3.1") == (3, 1)


def test_version_tuple_tolerates_garbage():
    assert version_tuple("3.1.0a1") == (3, 1, 0)  # trailing non-int -> 0


def test_needs_upgrade_for_broken_pin():
    assert needs_upgrade("3.1.0") is True   # pyrender's broken pin
    assert needs_upgrade(None) is True      # not installed


def test_no_upgrade_when_recent_enough():
    assert needs_upgrade("3.1.9") is False
    assert needs_upgrade("3.1.10") is False
    assert needs_upgrade("3.2.0") is False
    assert MIN_PYOPENGL == (3, 1, 9)


def test_ensure_skips_when_version_ok():
    calls = []
    status = ensure_pyopengl(current="3.1.10", runner=lambda cmd: calls.append(cmd))
    assert status == "ok"
    assert calls == []  # no install attempted


def test_ensure_upgrades_when_broken():
    calls = []
    status = ensure_pyopengl(current="3.1.0", runner=lambda cmd: calls.append(cmd))
    assert status == "upgraded"
    assert len(calls) == 1
    assert any("PyOpenGL>=3.1.9" in str(part) for part in calls[0])


def test_ensure_reports_failure_when_all_runners_raise():
    def boom(cmd):
        raise RuntimeError("no installer")

    status = ensure_pyopengl(current="3.1.0", runner=boom)
    assert status == "failed"
