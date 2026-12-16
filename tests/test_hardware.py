"""The printed parts agree with the rig config, fit together, and render."""

import shutil
import subprocess
from pathlib import Path

import pytest

from robotgammon.rig.config import DEFAULT_PATH, RigConfig
from robotgammon.rig.scad import footprints, overlaps, scad_params

SCAD = Path(__file__).resolve().parent.parent / "hardware" / "scad"


def test_scad_params_match_the_rig_config():
    """If this fails, the config changed and the parts didn't: run scripts/make_parts.py.
    That goes by my own measurements too, if I've got any, so this has to as well."""
    local = DEFAULT_PATH.parent / "local.yaml"
    cfg = RigConfig.load(override=local if local.exists() else None)
    assert (SCAD / "rig_params.scad").read_text() == scad_params(cfg)


def test_parts_dont_overlap_or_hide_markers():
    assert overlaps(RigConfig.load()) == []


def test_overlap_check_catches_a_tray_on_a_marker():
    cfg = RigConfig.load()
    cfg["fixtures"]["bearoff_tray"]["origin"] = [480.0, -40.0]  # right over marker 1
    assert any("marker 1" in b for b in overlaps(cfg))


def test_dice_land_where_the_arm_can_reach_and_the_camera_reads():
    from robotgammon.rig.geometry import BoardGeometry
    from robotgammon.sim.rig import build_sim_rig

    cfg = RigConfig.load()
    fp = footprints(cfg)
    x0, y0, x1, y1 = cfg["fixtures"]["dice_tray"]
    mx, my, _ = cfg["fixtures"]["dice_tower"]["mouth"]
    # the tower's 70 mm exit opens wholly inside the tray
    assert x0 <= mx - 35 and mx + 35 <= x1
    assert fp["dice_tower"][3] == pytest.approx(fp["dice_tray"][1])
    # the arm can reach every corner of the tray, and the tower's mouth from above
    rig = build_sim_rig(seed=0, calibrate_arm=False)
    geom = BoardGeometry(cfg)
    m = geom.tower_mouth()
    for p in [(x0 + 12, y0 + 12), (x1 - 12, y0 + 12), (x0 + 12, y1 - 12), (x1 - 12, y1 - 12), (m.x, m.y)]:
        z = 30.0 if p != (m.x, m.y) else m.z + 12.0
        rig.ctl.pitch_for([p[0], p[1], z])  # raises Unreachable if not


@pytest.mark.skipif(shutil.which("openscad") is None, reason="needs OpenSCAD")
@pytest.mark.parametrize("part", ["dice_tower", "dice_tray", "bearoff_tray", "dice_cradle", "cup_mount_m5"])
def test_part_renders_to_a_closed_solid(part, tmp_path):
    out = tmp_path / f"{part}.stl"
    r = subprocess.run(["openscad", "--backend=manifold", "-o", str(out), str(SCAD / f"{part}.scad")],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0 and "ERROR" not in r.stderr and "WARNING" not in r.stderr, r.stderr
    assert "Status:     NoError" in r.stderr
    assert out.stat().st_size > 10_000


@pytest.mark.skipif(shutil.which("openscad") is None, reason="needs OpenSCAD")
def test_a_leaning_cup_mount_still_sits_flat_on_the_bed(tmp_path):
    import re

    def extent(lean):
        out = tmp_path / f"lean{lean}.stl"
        subprocess.run(["openscad", "--backend=manifold", "-D", f"lean={lean}", "-o", str(out), str(SCAD / "cup_mount_m5.scad")],
                       capture_output=True, text=True, timeout=300, check=True)
        v = [[float(x) for x in m] for m in re.findall(r"vertex (\S+) (\S+) (\S+)", out.read_text())]
        return [min(c) for c in zip(*v)], [max(c) for c in zip(*v)]

    for lean in (0, 12):
        lo, _ = extent(lean)
        assert lo[2] == pytest.approx(-2.0, abs=0.01)  # the floor, and nothing under it
        assert lo[0] > 0.5  # nothing on the side the moving jaw closes on


def test_printable_sheets_are_what_the_camera_looks_for():
    cv2 = pytest.importorskip("cv2")
    import base64
    import re

    import numpy as np

    from robotgammon.calibration.camera import aruco_detector, charuco_board, detect_markers
    from robotgammon.rig.sheets import charuco_svg, marker_cells, markers_svg

    cfg = RigConfig.load()
    svg = markers_svg(cfg)
    assert 'width="210mm"' in svg
    # every corner marker, drawn from the cells the sheet uses, is found with the right id
    tiles = []
    for mid in sorted(cfg["fiducials"]["markers"]):
        cells = marker_cells(mid)
        img = np.where(np.kron(cells, np.ones((20, 20))) > 0, 0, 255).astype(np.uint8)
        tiles.append(cv2.copyMakeBorder(img, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=255))
    found = detect_markers(cv2.cvtColor(np.hstack(tiles), cv2.COLOR_GRAY2BGR), aruco_detector())
    assert sorted(found) == sorted(cfg["fiducials"]["markers"])
    # the cells are drawn 30 mm across in all
    cell = float(re.search(r'<rect x="[\d.]+" y="[\d.]+" width="([\d.]+)" height="[\d.]+" fill="black"', svg).group(1))
    assert cell * marker_cells(0).shape[0] == pytest.approx(cfg["fiducials"]["marker_size"], abs=0.01)

    # the ChArUco image is the calibration board, at 210 x 150 mm, every corner found
    svg = charuco_svg()
    w = float(re.search(r'<image x="[\d.]+" y="[\d.]+" width="([\d.]+)"', svg).group(1))
    assert w == pytest.approx(210.0)
    png = base64.b64decode(re.search(r"base64,([A-Za-z0-9+/=]+)", svg).group(1))
    img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
    _, ids, _, _ = cv2.aruco.CharucoDetector(charuco_board()).detectBoard(img)
    assert ids is not None and len(ids) == 6 * 4
