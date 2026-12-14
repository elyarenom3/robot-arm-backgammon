import math

import numpy as np
from conftest import needs_cv2

from robotgammon.arm.controller import ArmController
from robotgammon.arm.motion import MotionLimits
from robotgammon.arm.sim import SimArm, SimArmParams
from robotgammon.arm.vacuum import SimVacuum
from robotgammon.calibration.fit import GP, ErrorModel, fit_affine, kabsch
from robotgammon.calibration.procedure import (
    calibrate,
    calibration_grid,
    check_and_refit,
    collect_heights,
    fit_gravity_from_feedback,
    verify,
)
from robotgammon.rig.config import RigConfig
from robotgammon.rig.geometry import BoardGeometry


def test_kabsch_recovers_transform():
    rng = np.random.default_rng(0)
    for dim in (2, 3):
        a = rng.normal(size=(30, dim)) * 100
        q, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
        if np.linalg.det(q) < 0:
            q[:, 0] *= -1
        t = rng.normal(size=dim) * 50
        b = 1.02 * a @ q.T + t
        r, tt, s = kabsch(a, b, scale=True)
        assert np.allclose(r, q, atol=1e-8) and np.allclose(tt, t, atol=1e-6) and abs(s - 1.02) < 1e-9


def test_affine_fit():
    rng = np.random.default_rng(1)
    a = rng.uniform(0, 400, size=(20, 2))
    m = np.array([[1.01, 0.02], [-0.015, 0.99]])
    b = a @ m.T + [3, -2]
    mm, bb = fit_affine(a, b)
    assert np.allclose(mm, m) and np.allclose(bb, [3, -2])


def test_gp_interpolates_and_knows_where_it_is_unsure():
    rng = np.random.default_rng(2)
    x = rng.uniform(0, 400, size=(40, 2))
    f = lambda p: 1.5 * np.sin(p[:, 0] / 90.0) * np.cos(p[:, 1] / 120.0)  # noqa: E731
    y = f(x) + rng.normal(0, 0.05, len(x))
    gp = GP.select(x, y)
    test = rng.uniform(40, 360, size=(50, 2))
    assert np.abs(gp.predict(test) - f(test)).max() < 0.35
    _, s_near = gp.predict(x[:5], return_std=True)
    _, s_far = gp.predict(np.array([[1500.0, 1500.0]]), return_std=True)
    assert s_near.max() < 0.2 < s_far[0]


def test_error_model_inverts_a_known_field():
    rng = np.random.default_rng(3)

    def land(c):  # where a command really goes
        x, y = c[..., 0], c[..., 1]
        dx = 2.0 + 0.004 * y + 0.8 * np.exp(-((x - 200) ** 2 + (y - 300) ** 2) / 8000)
        dy = -3.0 + 0.006 * x - 0.5 * np.sin(x / 70.0)
        return np.stack([x + dx, y + dy], -1)

    cmd = np.array([[x, y, 5.0] for x in np.linspace(20, 460, 9) for y in np.linspace(20, 370, 7)])
    obs = land(cmd) + rng.normal(0, 0.1, size=(len(cmd), 2))
    model = ErrorModel.fit(cmd, obs)
    targets = rng.uniform([40, 40], [440, 350], size=(40, 2))
    errs = [np.linalg.norm(land(model.command_for([t[0], t[1], 5.0])[None])[0] - t) for t in targets]
    assert max(errs) < 0.4
    affine_only = ErrorModel.fit(cmd, obs, use_gp=False)
    errs_aff = [np.linalg.norm(land(affine_only.command_for([t[0], t[1], 5.0])[None])[0] - t) for t in targets]
    assert max(errs) < max(errs_aff)
    again = ErrorModel.from_dict(model.to_dict())
    assert np.allclose(again.error([[100.0, 100.0, 5.0]]), model.error([[100.0, 100.0, 5.0]]))


# ---------------------------------------------------------------------- simulated arm
def _rig(seed=0):
    cfg = RigConfig.load()
    sim = SimArm(SimArmParams(seed=seed))
    ctl = ArmController.from_config(cfg, sim)
    ctl.limits = MotionLimits(v_max=400, a_max=4000, v_descend=100, rate_hz=30)
    rng = np.random.default_rng(seed + 100)

    def observe(c):
        ctl.move_to(c)
        true = ctl.mount.arm_to_board(sim.true_tip())
        ctl.lift()
        return true[:2] + rng.normal(0, 0.15, 2)  # camera noise on the puck centre

    return cfg, sim, ctl, observe


def test_calibration_cuts_placement_error_on_simulated_arm():
    cfg, sim, ctl, observe = _rig()
    geom = BoardGeometry(cfg)
    grid = calibration_grid(geom, spacing=70.0)
    rng = np.random.default_rng(7)
    x0, y0, x1, y1 = geom.field_bounds()
    held_out = np.column_stack([rng.uniform(x0 + 20, x1 - 20, 25), rng.uniform(y0 + 20, y1 - 20, 25), np.full(25, 5.0)])
    before = verify(ctl, ErrorModel(), observe, held_out)
    model, run = calibrate(ctl, observe, grid, candidates=calibration_grid(geom, spacing=35.0), extra=6)
    after = verify(ctl, model, observe, held_out)
    assert before.worst > 3.0
    assert after.worst < 1.2, after.errors  # 0.74-1.21 across seeds; the median is what matters
    assert np.median(after.errors) < 0.5
    assert len(run.commanded) == len(grid) + 6


def test_drift_triggers_refit():
    cfg, sim, ctl, observe = _rig(seed=1)
    geom = BoardGeometry(cfg)
    model, run = calibrate(ctl, observe, calibration_grid(geom, spacing=70.0), extra=0)
    checks = np.array([[60.0, 60.0, 5.0], [420.0, 60.0, 5.0], [242.0, 200.0, 5.0], [60.0, 330.0, 5.0], [420.0, 330.0, 5.0]])
    _, v, refit = check_and_refit(ctl, model, run, observe, checks)
    assert v.ok and not refit
    # Someone bumps the arm: the base encoder zero moves by half a degree.
    sim.p.encoder_offset["base"] += math.radians(0.5)
    new, v2, refit2 = check_and_refit(ctl, model, run, observe, checks)
    assert refit2 and v2.ok, v2.errors


def test_probing_finds_the_surface_and_gravity_fit_from_encoders():
    cfg, sim, ctl, _ = _rig(seed=2)
    vac = SimVacuum()

    # The sim seals the cup when the true tip reaches the board (plunger compresses).
    def holding():
        tip = ctl.mount.arm_to_board(sim.true_tip())
        vac.sealed = vac.on and tip[2] <= 0.0
        return vac.sealed

    vac.holding = holding
    pts = np.array([[100.0, 80.0, 0.0], [380.0, 80.0, 0.0], [242.0, 300.0, 0.0], [80.0, 320.0, 0.0]])
    run = collect_heights(ctl, vac, pts)
    assert len(run.z_commanded) == 4
    zc = np.array(run.z_commanded)[:, 2]
    assert np.all(zc > -8) and np.all(zc < 6)
    grav = fit_gravity_from_feedback(ctl, np.array([[x, y, 10.0] for x in (80, 240, 400) for y in (60, 200, 340)]))
    a = ctl.mount.board_to_arm([242.0, 340.0, 10.0])
    sag_far = grav.sag(ctl.kin, a[0], a[1], a[2], ctl.pitch_for([242.0, 340.0, 10.0]))
    a = ctl.mount.board_to_arm([242.0, 60.0, 10.0])
    sag_near = grav.sag(ctl.kin, a[0], a[1], a[2], ctl.pitch_for([242.0, 60.0, 10.0]))
    assert sag_far > sag_near > 0


# ---------------------------------------------------------------------- camera
@needs_cv2
def test_board_camera_from_synthetic_markers():
    import cv2

    from robotgammon.calibration.camera import (
        BoardCamera,
        Intrinsics,
        Rectifier,
        look_at,
        view_plane,
    )

    cfg = RigConfig.load()
    fid = cfg["fiducials"]
    layout = {int(k): v for k, v in fid["markers"].items()}
    size = float(fid["marker_size"])
    # A white board texture at 1 mm/px with the four markers drawn in.
    region = (-80.0, -80.0, 570.0, 460.0)
    s = 1.0
    tex = np.full((int((region[3] - region[1]) / s), int((region[2] - region[0]) / s)), 235, np.uint8)
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    for mid, (cx, cy) in layout.items():
        img = cv2.aruco.generateImageMarker(d, mid, int(size / s))
        pad = cv2.copyMakeBorder(img, 6, 6, 6, 6, cv2.BORDER_CONSTANT, value=255)
        u = int(round((cx - region[0]) / s - pad.shape[1] / 2))
        v = int(round((region[3] - cy) / s - pad.shape[0] / 2))
        tex[v:v + pad.shape[0], u:u + pad.shape[1]] = pad
    intr = Intrinsics.guess(1280, 720, 75.0)
    intr.dist = np.array([-0.05, 0.01, 0, 0, 0])
    truth = look_at(intr, [250.0, 150.0, 700.0], [242.0, 190.0, 0.0])
    img = view_plane(truth, tex, region, s, border=120)
    cam = BoardCamera.from_markers(img, intr, layout, size)
    assert cam is not None and cam.markers_used == 4 and cam.reproj_px < 1.0
    assert np.linalg.norm(cam.center_board() - truth.center_board()) < 8.0
    # Board points round-trip through pixels, at the surface and at checker-top height.
    pts = np.array([[30.0, 30.0, 0.0], [450.0, 350.0, 0.0], [242.0, 190.0, 11.0]])
    for p in pts:
        back = cam.pixel_to_board(truth.project(p[None]), p[2])[0]
        assert np.linalg.norm(back - p) < 1.0
    shift = cam.parallax_shift([480.0, 370.0], 11.0)
    assert 2.0 < np.linalg.norm(shift) < 12.0
    rect = Rectifier(cam, (0.0, 0.0, 484.0, 380.0), 0.5)
    top = rect.rectify(img)
    assert top.shape == (760, 968)
    assert np.allclose(rect.px_to_board(rect.board_to_px([[100.0, 200.0]])), [[100.0, 200.0]])


@needs_cv2
def test_charuco_intrinsics_from_synthetic_views():
    import cv2

    from robotgammon.calibration.camera import (
        Intrinsics,
        calibrate_charuco,
        charuco_board,
        look_at,
        view_plane,
    )

    board = charuco_board((7, 5), 30.0, 22.0)
    s = 0.5
    img = board.generateImage((int(7 * 30 / s), int(5 * 30 / s)), marginSize=0)
    region = (0.0, 0.0, 210.0, 150.0)  # board image top row = largest y
    truth = Intrinsics.guess(960, 540, 70.0)
    rng = np.random.default_rng(0)
    views = []
    for _ in range(12):
        eye = [105 + rng.uniform(-150, 150), 75 + rng.uniform(-120, 120), rng.uniform(300, 450)]
        cam = look_at(truth, eye, [105 + rng.uniform(-20, 20), 75 + rng.uniform(-20, 20), 0.0],
                      up=(rng.uniform(-0.3, 0.3), 1.0, 0.0))
        views.append(view_plane(cam, img, region, s, border=255))
    est = calibrate_charuco(views, board)
    assert abs(est.k[0, 0] - truth.k[0, 0]) / truth.k[0, 0] < 0.02
    assert est.rms < 1.0
    del cv2
