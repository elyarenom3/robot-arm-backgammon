"""`robotgammon rig ...`: everything that touches the real hardware.

    rig settings look my settings over without moving anything
    rig camera   calibrate the overhead camera from ChArUco photos
    rig arm      calibrate where the arm really puts checkers (needs the camera done)
    rig check    quick accuracy check; refit if it has drifted
    rig park     move the arm out of the way and stop
    rig sheets   printable corner markers and ChArUco board
    rig play     play a match against the robot
    rig record-dice, rig dice-skill   the learned dice skill (rig/skill_commands.py)
"""

from __future__ import annotations

import argparse
import functools
import json
import socket
import time
from pathlib import Path

import numpy as np

from .config import RigConfig, RigSetupError
from .live import CALIB_DIR, build_live_rig, calibration_z, puck_observer
from .settings import USED_RECORD, check_settings, snapshot

LOCAL = "configs/local.yaml"


def _cfg(args) -> RigConfig:
    over = getattr(args, "config", None)
    if over == LOCAL and not Path(over).exists():
        over = None  # nothing measured yet, which is fine. Any other file I'm told to use has to be there
    return RigConfig.load(override=over)


def _in_words(cmd):
    """Most things that go wrong at the rig are somebody's to fix (a port, a marker, a hand
    in the way), and a traceback is no way to tell them."""

    @functools.wraps(cmd)
    def run(args: argparse.Namespace) -> int:
        from ..arm.controller import SafetyPause, Unreachable
        from ..manip.primitives import ManipulationError

        try:
            return cmd(args)
        except (RigSetupError, ManipulationError, Unreachable) as e:
            print(f"stopped: {e}")
        except SafetyPause as e:
            print(f"stopped: {e}. Nothing's broken; clear the table and start it again")
        except TimeoutError as e:
            print(f"stopped: the arm went quiet ({e}). Check its supply and its cable")
        except KeyboardInterrupt:
            print("\nstopped")
            return 130
        return 1

    return run


def _check_settings(cfg: RigConfig, calib) -> None:
    """Refuse to move on settings that can't be right, and mention the ones that look odd."""
    rep = check_settings(cfg, calib)
    for line in rep.lines(notes=False):
        print(line)
    if rep.errors:
        raise RigSetupError("I'm not moving the arm on those settings. They're in configs/local.yaml")


def add_rig_parser(sub) -> None:
    rig = sub.add_parser("rig", help="the real robot: calibrate it, then play it")
    rsub = rig.add_subparsers(dest="rig_cmd", required=True)

    def common(p):
        p.add_argument("--arm", default="serial:/dev/ttyUSB0", help="serial:PORT, auto (find it), wifi:HOST or sim")
        p.add_argument("--vacuum", default="arm",
                       help="arm (its lamp socket), relay:PORT, serial:PORT (with a pressure sensor) or sim")
        p.add_argument("--config", default=LOCAL, help="overrides on top of configs/rig.yaml")
        p.add_argument("--calib", default=str(CALIB_DIR))

    st = rsub.add_parser("settings", help="check my settings without moving anything")
    st.add_argument("--config", default=LOCAL)
    st.add_argument("--calib", default=str(CALIB_DIR))
    st.set_defaults(func=_in_words(rig_settings))

    c = rsub.add_parser("camera", help="calibrate the overhead camera (ChArUco board)")
    c.add_argument("--images", help="folder of photos of the ChArUco board")
    c.add_argument("--capture", type=int, default=0, help="grab this many frames from the camera instead")
    c.add_argument("--device", default=None)
    c.add_argument("--config", default=LOCAL)
    c.add_argument("--calib", default=str(CALIB_DIR))
    c.set_defaults(func=_in_words(rig_camera))

    a = rsub.add_parser("arm", help="calibrate the arm against the camera with a checker")
    common(a)
    a.add_argument("--spacing", type=float, default=70.0)
    a.add_argument("--extra", type=int, default=8, help="extra points where the model is least sure")
    a.add_argument("--puck", default=None, help="x,y where I put the calibration checker (default: my bar)")
    a.add_argument("--probe", action="store_true",
                   help="also probe board heights (only with a pressure sensor: --vacuum serial:PORT)")
    a.add_argument("--gravity", action=argparse.BooleanOptionalAction, default=True,
                   help="measure how much the arm sags where, from its own joints, before anything else")
    a.set_defaults(func=_in_words(rig_arm))

    k = rsub.add_parser("check", help="place at a few random points and report the error")
    common(k)
    k.add_argument("--points", type=int, default=8)
    k.add_argument("--tol", type=float, default=2.5, help="mm; a game puts right anything over 3")
    k.add_argument("--puck", default=None)
    k.set_defaults(func=_in_words(rig_check))

    pk = rsub.add_parser("park", help="move the arm to its parking spot")
    common(pk)
    pk.set_defaults(func=_in_words(rig_park))

    sh = rsub.add_parser("sheets", help="printable corner markers and ChArUco board, at true size")
    sh.add_argument("--out", default="sheets")
    sh.add_argument("--config", default=LOCAL)
    sh.set_defaults(func=_in_words(rig_sheets))

    pl = rsub.add_parser("play", help="play a match against the robot")
    common(pl)
    pl.add_argument("--length", type=int, default=5, help="match length, 0 for money")
    pl.add_argument("--games", type=int, default=1, help="games to play when --length 0")
    pl.add_argument("--engine", default="gnubg:3", help="what I play with")
    pl.add_argument("--prior", default="gnubg:0", help="cheap engine for reading moves and commentary")
    pl.add_argument("--name", default="human")
    pl.add_argument("--host", default="0.0.0.0", help="side screen address (0.0.0.0 = whole network)")
    pl.add_argument("--port", type=int, default=8765)
    pl.add_argument("--tts", default="auto", help="say, espeak-ng, espeak, pyttsx3, print or none")
    pl.add_argument("--voice-model", default=None, help="vosk model folder to listen for commands")
    pl.add_argument("--llm", action="store_true", help="let Claude phrase the commentary")
    pl.add_argument("--out", default="runs/rig")
    pl.add_argument("--no-cnn", action="store_true", help="read dice with the template reader only")
    pl.add_argument("--dice-policy", default=None,
                    help="roll the dice with a trained policy (or 'scripted'), suction as the fallback")
    pl.add_argument("--record", default=None, help="keep every game as a LeRobot dataset under this folder")
    pl.set_defaults(func=_in_words(rig_play))

    from .skill_commands import add_skill_parsers

    add_skill_parsers(rsub, common, _in_words)


# ---------------------------------------------------------------------- camera
def _capture_charuco(args) -> list:
    """Photos of the ChArUco board from the camera itself, looked over as they're taken:
    better to hear that a picture is no good while you're still holding the board."""
    import cv2

    from ..calibration.camera import charuco_board
    from .camera import camera_settings, open_camera, same_size

    cs = camera_settings(_cfg(args), device=args.device)
    det = cv2.aruco.CharucoDetector(charuco_board())
    images: list = []
    cap = open_camera(**cs)
    try:
        while len(images) < args.capture:
            input(f"Hold the ChArUco board somewhere new (tilt it too) and press enter [{len(images) + 1}/{args.capture}] ")
            for _ in range(3):
                cap.grab()
            ok, img = cap.read()
            if not ok:
                print("  no picture from the camera, try again")
                continue
            if not images and not same_size(img, cs["size"]):
                print(f"  (the camera sends {img.shape[1]} x {img.shape[0]}, not the {cs['size'][0]} x {cs['size'][1]} I asked for. "
                      "Put that size in cameras.overhead.resolution)")
            _, ids, _, _ = det.detectBoard(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
            n = 0 if ids is None else len(ids)
            if n < 8:
                print(f"  I can only make out {n} of its corners: hold it flat, still, and all in the picture")
                continue
            print(f"  good, {n} corners")
            images.append(img)
    finally:
        cap.release()
    return images


def rig_camera(args: argparse.Namespace) -> int:
    import cv2

    from ..calibration.camera import calibrate_charuco, charuco_board

    images = []
    if args.images:
        for f in sorted(Path(args.images).glob("*")):
            if f.suffix.lower() in (".png", ".jpg", ".jpeg"):
                img = cv2.imread(str(f))
                if img is not None:
                    images.append(img)
    elif args.capture:
        images = _capture_charuco(args)
    if len(images) < 6:
        print("I need at least 6 photos of the ChArUco board (more is better, 15-25 is plenty).")
        return 1
    try:
        intr = calibrate_charuco(images, charuco_board())
    except ValueError as e:
        raise RigSetupError(f"{e}: is it the sheet from `robotgammon rig sheets`, flat and in focus?") from e
    out = Path(args.calib) / "intrinsics.json"
    intr.save(out)
    print(f"camera calibrated from {len(images)} images, RMS {intr.rms:.3f} px -> {out}")
    if intr.rms > 1.0:
        print("That RMS is high: check the board is flat and the photos are sharp, and that it got to every corner of the "
              "picture.")
    return 0


# ---------------------------------------------------------------------- arm
def _puck_start(args, rig) -> np.ndarray:
    if args.puck:
        x, y = (float(v) for v in args.puck.split(","))
        return np.array([x, y])
    from ..rig.geometry import Place, Slot

    return rig.geom.pose(Slot(Place.BAR, int(rig.geom.robot_color), 0, rig.geom.robot_color)).xy()


def _where_is_the_cube(rig) -> np.ndarray:
    """Where the camera sees the doubling cube, or where it's kept if it doesn't."""
    seen = rig.perception.cube(rig.table.capture())
    return rig.geom.cube_pose("centre").xy() if seen is None else np.array(seen.xy, float)


# The middle of a checker I calibrate with stays this far inside the board's edge. Any nearer
# and an arm that isn't calibrated yet could put it down on the rim.
FROM_THE_EDGE = 25.0


def _clear_of_the_cube(rig, pts: np.ndarray, cube: np.ndarray) -> np.ndarray:
    """The same points, with the ones too close to the doubling cube moved away from it. A
    checker put down against the cube ends up leaning on it, and then the cup can't pick it
    up again. An arm that isn't calibrated yet can be a centimetre off, so I keep that much
    room too. Where the edge of the board is in the way, they go to the cube's other side."""
    near = rig.geom.cd / 2 + float(rig.geom.fixtures["cube_size"]) / np.sqrt(2) + 10.0
    off = pts[:, :2] - cube
    d = np.hypot(off[:, 0], off[:, 1])
    off[d < 1e-6], d[d < 1e-6] = (1.0, 0.0), 1.0
    out = pts.copy()
    moved = d < near
    out[moved, :2] = cube + (off * (near / d)[:, None])[moved]
    x0, y0, x1, y1 = rig.geom.field_bounds()
    e = FROM_THE_EDGE
    over = moved & ((out[:, 0] < x0 + e) | (out[:, 0] > x1 - e) | (out[:, 1] < y0 + e) | (out[:, 1] > y1 - e))
    out[over, :2] = 2 * cube - out[over, :2]
    return out


def _puck_grid(rig, spacing: float, cube: np.ndarray) -> np.ndarray:
    """Calibration targets the camera can check with a checker: the field and my off
    tray. (The dice tray is read by the dice reader instead; the model extends there.)
    About `spacing` apart, and spread evenly from edge to edge: in between places I've
    measured the model is good, and beyond the last one it's guessing."""
    from ..calibration.procedure import calibration_grid

    z = calibration_z(rig.geom, rig.manip)
    x0, y0, x1, y1 = rig.geom.field_bounds()
    xs, ys = (np.linspace(a + FROM_THE_EDGE, b - FROM_THE_EDGE, max(2, round((b - a - 2 * FROM_THE_EDGE) / spacing) + 1))
              for a, b in ((x0, x1), (y0, y1)))
    field = [[x, y, z] for x in xs for y in ys]
    off = [p for p in calibration_grid(rig.geom, spacing, z=z) if rig.geom.locate(p[0], p[1])[0] == "off"]
    return _clear_of_the_cube(rig, np.array(field + off), cube)


def _find_puck(args, rig):
    """Get the checker I calibrate with onto the board, and everything else off it."""
    start = _puck_start(args, rig)
    color = rig.geom.robot_color.name.lower()
    print("Take all the checkers off the board and out of my bear-off tray, and the dice out of theirs.")
    print(f"Then put one {color} checker at ({start[0]:.0f}, {start[1]:.0f})"
          f"{'' if args.puck else ' (my spot on the bar)'}, keep your hands clear, and press enter.")
    puck = puck_observer(rig, start)
    for _ in range(3):
        input()
        puck.find()
        others = puck.others()
        if not others:
            return puck
        print(f"I can still see {len(others)} other checker(s), the first at ({others[0][0]:.0f}, {others[0][1]:.0f}). "
              "Take them off and press enter.")
    raise RigSetupError("there are still other checkers on the board, and I'd drive this one into them")


def _wait_for_hands(rig) -> None:
    """Something in the arm's way holds it. After a minute of that, ask instead of giving
    up: a calibration is a quarter of an hour's work."""

    def blocked() -> bool:
        where = ", ".join(f"({b[0]:.0f}, {b[1]:.0f})" for b in rig.ctl.blocked_by) or "somewhere"
        input(f"Something's been in my way for a minute, at {where}. If it's clear now, press enter (Ctrl+C to stop). ")
        rig.perception.hands.set_background(rig.table.capture())
        return True

    rig.ctl.pause_timeout = 60.0
    rig.ctl.on_blocked = blocked


def _random_spots(rig, n: int, cube: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng()
    x0, y0, x1, y1 = rig.geom.field_bounds()
    e = FROM_THE_EDGE
    pts = np.column_stack([rng.uniform(x0 + e, x1 - e, n), rng.uniform(y0 + e, y1 - e, n),
                           np.full(n, calibration_z(rig.geom, rig.manip))])
    return _clear_of_the_cube(rig, pts, cube)


def _fit_sag(rig, cfg):
    """How much more the arm sags in some places than in others, from its own encoders.
    None if what comes out doesn't look like sag."""
    from ..calibration.procedure import fit_gravity_from_feedback, gravity_points

    print("First I measure how the arm sags: it goes round the table holding nothing, a few centimetres up.")
    g = fit_gravity_from_feedback(rig.ctl, gravity_points(rig.geom), touch_xy=cfg.get("arm_mount.touch_xy"))
    print(f"  it sags up to {g.spread:.1f} mm more in some places than others (fits to {g.residual:.1f} mm)")
    if g.residual > 2.0 or g.spread > 20.0:
        print("  that's too much to be sag, so I'm leaving it out. Is the arm's clamp tight, and its supply 12 V?")
        return None
    return g


def rig_arm(args: argparse.Namespace) -> int:
    from ..calibration.procedure import calibrate, verify

    cfg = _cfg(args)
    _check_settings(cfg, None)
    if args.probe and not args.vacuum.startswith("serial"):
        raise RigSetupError("--probe needs the pressure sensor (--vacuum serial:PORT). Without one the cup can't feel the "
                            "board, and the touch height in arm_mount.shoulder_height does that job")
    rig = build_live_rig(cfg, args.arm, args.vacuum, Path(args.calib), need_arm_model=False, use_cnn=False)
    try:
        ctl = rig.ctl
        ctl.correction = ctl.gravity = None
        _wait_for_hands(rig)
        puck = _find_puck(args, rig)
        cube = _where_is_the_cube(rig)
        t0 = time.time()
        if args.gravity:
            ctl.gravity = _fit_sag(rig, cfg)
        grid = _puck_grid(rig, args.spacing, cube)
        cands = _puck_grid(rig, args.spacing / 2, cube)
        # In no particular order: a long swing of the base between two placements is what
        # tells an arm that's clamped down in the wrong place from a cup that's off centre.
        grid = grid[np.random.default_rng(0).permutation(len(grid))]
        print(f"Now I carry the checker to {len(grid)} places, and {args.extra} more where I know least. "
              f"That's about {(len(grid) + args.extra) * 15 / 60:.0f} minutes.")
        probe = None
        if args.probe:
            x0, y0, x1, y1 = rig.geom.field_bounds()
            probe = np.array([[x, y, 0.0] for x in np.linspace(x0 + 40, x1 - 40, 4) for y in np.linspace(y0 + 40, y1 - 40, 3)])
        model, run = calibrate(ctl, puck, grid, candidates=cands, extra=args.extra,
                               vacuum=rig.vacuum if args.probe else None, probe_points=probe, geom=rig.geom)
        out = Path(args.calib)
        out.mkdir(parents=True, exist_ok=True)
        model.save(out / "arm_model.json")
        np.savez(out / "arm_run.npz", commanded=np.array(run.commanded), observed=np.array(run.observed),
                 picked=np.array(run.picked))
        if ctl.gravity is not None:
            (out / "gravity.json").write_text(json.dumps(ctl.gravity.to_dict()))
        else:
            (out / "gravity.json").unlink(missing_ok=True)  # an old one doesn't go with this
        (out / USED_RECORD).write_text(json.dumps(snapshot(cfg), indent=1))
        print(f"fitted on {len(run.commanded)} placements in {time.time() - t0:.0f} s -> {out / 'arm_model.json'}")
        if puck.stats["empty"]:
            print(f"the cup came up empty {puck.stats['empty']} times on the way (I went back for it)")
        if run.carried_fit is not None:
            dx, dy = run.carried_fit.shift
            if np.hypot(dx, dy) > 8.0:
                print(f"the arm's base seems to be {dx:+.0f}, {dy:+.0f} mm from arm_mount.base_xy. I allow for it, but "
                      "measuring that again would be better")
        v = verify(ctl, model, puck, _random_spots(rig, 6, cube))
        print(f"check on 6 fresh points: median {np.median(v.errors):.2f} mm, worst {v.worst:.2f} mm")
        if np.median(v.errors) > 2.0 or (v.errors > 3.5).sum() > 1:  # one bad look is only a bad look
            print("That should be about 1 mm and 2 mm. Something's loose, or moved while I was at it: the arm's clamp, the "
                  "cup on its jaw, the board or the camera. Check those and run this again.")
        ctl.park()
        return 0
    finally:
        rig.close()


def rig_check(args: argparse.Namespace) -> int:
    from ..calibration.fit import ErrorModel
    from ..calibration.procedure import verify

    cfg = _cfg(args)
    _check_settings(cfg, args.calib)
    rig = build_live_rig(cfg, args.arm, args.vacuum, Path(args.calib), use_cnn=False)
    try:
        model = ErrorModel.load(Path(args.calib) / "arm_model.json")
        _wait_for_hands(rig)
        puck = _find_puck(args, rig)
        v = verify(rig.ctl, model, puck, _random_spots(rig, args.points, _where_is_the_cube(rig)), tol=args.tol)
        if not len(v.errors):
            raise RigSetupError("I didn't see the checker land once. Is the light even, and the board clear?")
        # The odd miss is friction, or the camera misjudging a checker, and in a game I'd
        # nudge that one into place. An arm that has moved is out everywhere.
        fine = np.median(v.errors) <= 1.5 and (v.errors > args.tol).sum() <= max(1, len(v.errors) // 10)
        print(f"median {np.median(v.errors):.2f} mm, worst {v.worst:.2f} mm ({'fine' if fine else 'recalibrate: rig arm'})")
        rig.ctl.park()
        return 0 if fine else 1
    finally:
        rig.close()


def rig_settings(args: argparse.Namespace) -> int:
    rep = check_settings(_cfg(args), args.calib)
    for line in rep.lines():
        print(line)
    if not rep.errors and not rep.warnings:
        print("nothing wrong that I can see")
    return 1 if rep.errors else 0


def rig_park(args: argparse.Namespace) -> int:
    cfg = _cfg(args)
    rig = build_live_rig(cfg, args.arm, args.vacuum, Path(args.calib), camera=False, need_arm_model=False)
    try:
        rig.ctl.park()
        rig.vacuum.release()
        return 0
    finally:
        rig.close()


def rig_sheets(args: argparse.Namespace) -> int:
    from .sheets import write_sheets

    for path in write_sheets(_cfg(args), args.out):
        print(f"wrote {path}")
    print("print them at 100% (no fit to page) and check the 50 mm rulers")
    return 0


# ---------------------------------------------------------------------- play
def rig_play(args: argparse.Namespace) -> int:
    from ..arm.controller import SafetyPause
    from ..engine import make_engine
    from ..manager.fsm import GameManager, ManagerConfig, NeedHelp
    from ..manager.interaction import QueueInteraction
    from ..play.players import EnginePlayer
    from ..records.log import MatchLog
    from ..ui.commentary import ClaudeCommentary, Commentator
    from ..ui.server import SideScreen
    from ..ui.speech import Speaker

    cfg = _cfg(args)
    _check_settings(cfg, args.calib)
    rig = build_live_rig(cfg, args.arm, args.vacuum, Path(args.calib), use_cnn=not args.no_cnn)
    io = QueueInteraction()
    ui = SideScreen(io, host=args.host, port=args.port).start()
    rig.ctl.paused = lambda: io.paused
    # A hand over the board holds the arm; after a minute of that I give up and ask.
    rig.ctl.pause_timeout = 60.0
    print(f"side screen: http://{socket.gethostname()}:{ui.port}/  (or http://localhost:{ui.port}/ here)")
    listeners = [ui.publish, _console]
    speaker = None
    if args.tts != "none":
        speaker = Speaker(args.tts)
        listeners.append(speaker.listener)

    def questions(event: str, payload: dict) -> None:
        # Spoken lines reach the listeners through the manager; questions only come this way.
        if event == "ask":
            for fn in listeners:
                fn(event, payload)

    io.sink = questions
    robot = EnginePlayer(make_engine(args.engine), name="robot")
    prior = _engine_or_fallback(args.prior)
    rc = rig.geom.robot_color
    log = MatchLog(length=args.length, white_name="robot" if rc.name == "WHITE" else args.name,
                   black_name=args.name if rc.name == "WHITE" else "robot")
    mgr = GameManager(rig.table, rig.perception, robot, io, ManagerConfig(robot_color=rc, frame_interval=0.15),
                      prior_engine=prior, listeners=listeners, log=log)
    llm = None
    if args.llm:
        try:
            llm = ClaudeCommentary()
        except Exception as e:  # no package or no credentials: plain commentary it is
            print(f"commentary without Claude: {e}")
    Commentator(prior, llm=llm).attach(mgr)
    if prior is not None:
        from ..ui.postgame import PostGameReport

        PostGameReport(prior).attach(mgr)
    roller = game_rec = None
    if args.dice_policy:
        from .skill_commands import make_gated_roller

        roller = make_gated_roller(rig, args.dice_policy, locate=mgr.locate_dice)
        rig.table.dice_roller = roller
    if args.record:
        from ..learning.recorder import GameRecorder, LeRobotRecorder

        rig.table.start_stream()

        def frames():
            img = rig.table.latest()
            return {"observation.images.overhead": None if img is None else img[:, :, ::-1]}  # BGR -> RGB

        rec = LeRobotRecorder(root=Path(args.record) / time.strftime("%Y%m%d-%H%M%S"),
                              repo_id="local/robotgammon-games", images={"overhead": (270, 480)})
        game_rec = GameRecorder(rec, rig.ctl, frames).attach(mgr)
    voice = None
    if args.voice_model:
        from ..ui.speech import VoiceListener

        voice = VoiceListener(io, args.voice_model).start()
    code = 0
    try:
        mgr.play_match(args.length, max_games=args.games)
    except KeyboardInterrupt:
        print("\nStopping.")
    except (NeedHelp, SafetyPause) as e:
        print(f"stopped: {e}")
        code = 1
    finally:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        stem = time.strftime("%Y%m%d-%H%M%S")
        if log.games:
            log.save(out, stem)
        mgr.save_run(out, stem)
        print(f"saved to {out}; `robotgammon report {out / stem}` for the numbers")
        if game_rec is not None:
            game_rec.close()
        if roller is not None:
            from ..learning.skill import summary_text

            print(summary_text(args.dice_policy, roller))
        try:
            rig.ctl.park()
        except Exception:
            pass
        rig.close()
        if voice:
            voice.stop()
        if speaker:
            speaker.close()
        ui.stop()
    return code


def _console(event: str, payload: dict) -> None:
    if event in ("say", "comment", "ask", "help") and payload.get("text"):
        print(f"  {'robot' if event != 'ask' else 'robot asks'}: {payload['text']}")


def _engine_or_fallback(spec: str):
    from ..engine import make_engine

    try:
        return make_engine(spec)
    except Exception as e:
        print(f"{spec} unavailable ({e}); using the heuristic engine for reading moves")
        return make_engine("heuristic")
