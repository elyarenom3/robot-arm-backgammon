"""My settings: the ones in the repo, the ones I've measured (if this machine has any), and
the mistakes that are easy to make in them."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from robotgammon.rig.config import DEFAULT_PATH, ConfigError, RigConfig
from robotgammon.rig.settings import TOOL_RECORD, USED_RECORD, check_settings, snapshot

LOCAL = DEFAULT_PATH.parent / "local.yaml"


def local(tmp_path, text: str) -> RigConfig:
    f = tmp_path / "local.yaml"
    f.write_text(text)
    return RigConfig.load(override=f)


def test_the_settings_in_the_repo_are_fine():
    rep = check_settings(RigConfig.load())
    assert rep.errors == [] and rep.warnings == []
    assert any("furthest the cup has to lean" in n for n in rep.notes)
    assert any("go " in n for n in rep.notes)


@pytest.mark.skipif(not LOCAL.exists(), reason="nothing measured on this machine yet")
def test_my_own_settings_are_fine():
    rep = check_settings(RigConfig.load(override=LOCAL))
    assert rep.errors == [], "\n".join(rep.lines())


@pytest.mark.parametrize("text,says", [
    ("arm_mount: {shoulder_height: -176}", "minus sign"),
    ("tool: {down: 60}", "can't reach"),
    ("tool: {gripper_hold: 0.2}", "gripper_hold"),
    ("vacuum: {duty: 300}", "duty"),
    ("fixtures: {bar_center_gap: 10}", "doubling cube (centre)"),
    ("fixtures: {bar_slots: 5}", "doubling cube (human)"),
])
def test_impossible_settings_are_errors(tmp_path, text, says):
    assert says in " ".join(check_settings(local(tmp_path, text)).errors)


@pytest.mark.parametrize("text,says", [
    ("heights: {pick_press: 7}", "pick_press"),
    ("heights: {place_clearance: -6}", "pushed into the board"),
    ("tool: {radail: 3}", "radail"),
    ("tool: {down: 182}", "jaw tips"),
])
def test_odd_settings_are_warnings(tmp_path, text, says):
    rep = check_settings(local(tmp_path, text))
    assert rep.errors == []
    assert says in " ".join(rep.warnings)


def test_a_measurement_that_got_lost_is_noticed(tmp_path):
    """The roll I measured, gone because I pasted a new file over the old one."""
    (tmp_path / TOOL_RECORD).write_text(json.dumps({"down": 194.0, "radial": 1.0, "roll_deg": 97}))
    rep = check_settings(local(tmp_path, "tool: {down: 194.0, radial: 1.0}"), tmp_path)
    assert "roll_deg" in " ".join(rep.warnings) and "tool.down" not in " ".join(rep.warnings)
    rep = check_settings(local(tmp_path, "tool: {down: 194.0, radial: 1.0, roll_deg: 97}"), tmp_path)
    assert rep.warnings == []


def test_a_calibration_from_before_the_change_is_noticed(tmp_path):
    cfg = RigConfig.load()
    (tmp_path / USED_RECORD).write_text(json.dumps(snapshot(cfg)))
    assert check_settings(cfg, tmp_path).warnings == []
    rep = check_settings(local(tmp_path, "tool: {down: 193}"), tmp_path)
    assert "tool.down changed" in " ".join(rep.warnings)


@pytest.mark.parametrize("text,says", [
    ("tool: {down: FILL_IN}", "fill that one in"),
    ("tool: 190", "section"),
    ("arm_mount: {base_xy: [1, 2, 3]}", "list of 2"),
    ("tool: {down: 190", "YAML"),
])
def test_half_finished_settings_say_what_is_missing(tmp_path, text, says):
    with pytest.raises(ConfigError, match=says):
        local(tmp_path, text)


def test_a_camera_can_be_an_address(tmp_path):
    cfg = local(tmp_path, "cameras: {overhead: {device: 'http://phone:4747/video', exposure: null}}")
    assert cfg["cameras"]["overhead"]["device"].startswith("http")


def test_the_settings_command(tmp_path, capsys):
    from robotgammon.cli import main

    assert main(["rig", "settings", "--calib", str(tmp_path)]) == 0
    assert "degrees" in capsys.readouterr().out


def test_the_default_config_is_where_i_think():
    assert Path(DEFAULT_PATH).name == "rig.yaml" and DEFAULT_PATH.exists()


def test_a_settings_file_that_is_not_there_is_not_ignored(tmp_path, capsys):
    from robotgammon.cli import main

    with pytest.raises(ConfigError, match="no settings file"):
        RigConfig.load(override=tmp_path / "loca.yaml")
    assert main(["rig", "settings", "--config", str(tmp_path / "loca.yaml")]) == 1
    assert "no settings file" in capsys.readouterr().out
