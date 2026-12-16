import importlib.util
import os

import pytest

# The tests are about the rig in the repo, not whatever I've measured into configs/local.yaml
# (tests/test_settings.py looks at that one).
os.environ["ROBOTGAMMON_LOCAL"] = "0"


def has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


HAS_GNUBG = has_module("gnubg")
HAS_CV2 = has_module("cv2")
HAS_TORCH = has_module("torch")
HAS_NUMBA = has_module("numba")
HAS_SCIPY = has_module("scipy")

needs_gnubg = pytest.mark.skipif(not HAS_GNUBG, reason="gnubg bindings not installed")
needs_cv2 = pytest.mark.skipif(not HAS_CV2, reason="OpenCV not installed")
needs_torch = pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed")
needs_numba = pytest.mark.skipif(not HAS_NUMBA, reason="numba not installed")
needs_scipy = pytest.mark.skipif(not HAS_SCIPY, reason="scipy not installed")


@pytest.fixture(scope="session")
def gnubg_module():
    if not HAS_GNUBG:
        pytest.skip("gnubg bindings not installed")
    import gnubg

    gnubg.command("new session")
    return gnubg
