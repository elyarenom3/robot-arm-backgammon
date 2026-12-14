"""gnubg Position ID and Match ID strings.

I log every position as "PositionID:MatchID" so any game the robot plays can be pasted
straight into gnubg (or XG, which reads gnubg IDs) for analysis.

Position ID: walk the opponent's 25 slots then the player on roll's 25 slots (points
1..24, then bar). Each slot with n checkers writes n one-bits and a zero. The 80 bits
are packed least-significant-bit first into 10 bytes and base64 encoded (14 chars,
padding dropped).

Match ID: 67 bits packed the same way into 9 bytes (12 chars):
  cube log2 (4) | cube owner (2) | player on roll (1) | crawford (1) | game state (3) |
  turn (1) | doubled (1) | resigned (2) | die 1 (3) | die 2 (3) | match length (15) |
  score 0 (15) | score 1 (15) | jacoby off (1)
The last bit is not in the old documentation. I found it by diffing against gnubg 1.1:
it is set whenever the Jacoby rule is not in force, which is always the case in match play.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass

from .position import Position


def _set_bits(buf: bytearray, pos: int, n: int, value: int) -> None:
    for k in range(n):
        if (value >> k) & 1:
            buf[(pos + k) // 8] |= 1 << ((pos + k) % 8)


def _get_bits(buf: bytes, pos: int, n: int) -> int:
    v = 0
    for k in range(n):
        if buf[(pos + k) // 8] >> ((pos + k) % 8) & 1:
            v |= 1 << k
    return v


def _b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii").rstrip("=")


def _unb64(text: str, nbytes: int) -> bytes:
    pad = "=" * (-len(text) % 4)
    raw = base64.b64decode(text + pad)
    if len(raw) != nbytes:
        raise ValueError(f"expected {nbytes} bytes, got {len(raw)}")
    return raw


# ---------------------------------------------------------------------- Position ID
def position_id(pos: Position) -> str:
    key = bytearray(10)
    bit = 0
    for side in (pos.opp, pos.me):
        for n in side:
            _set_bits(key, bit, n, (1 << n) - 1)
            bit += n + 1
    return _b64(bytes(key))


def position_from_id(pid: str) -> Position:
    key = _unb64(pid.strip(), 10)
    sides: list[list[int]] = [[0] * 25, [0] * 25]
    side, slot, bit = 0, 0, 0
    while side < 2 and bit < 80:
        if _get_bits(key, bit, 1):
            sides[side][slot] += 1
        else:
            slot += 1
            if slot == 25:
                side, slot = side + 1, 0
        bit += 1
    pos = Position(me=tuple(sides[1]), opp=tuple(sides[0]))
    pos.validate()
    return pos


# ---------------------------------------------------------------------- Match ID
GAME_NONE, GAME_PLAYING, GAME_OVER, GAME_RESIGNED, GAME_DROP = range(5)


@dataclass(frozen=True)
class MatchIdFields:
    cube: int = 1
    cube_owner: int = -1  # -1 centred, 0 or 1 = that player owns it
    player_on_roll: int = 1  # gnubg's fMove: whose move it is (0 or 1)
    crawford: bool = False
    game_state: int = GAME_PLAYING
    turn: int = 1  # gnubg's fTurn: who has to make a decision (differs during a double)
    doubled: bool = False
    resigned: int = 0  # 0 none, 1 single, 2 gammon, 3 backgammon
    dice: tuple[int, int] = (0, 0)
    match_length: int = 0
    score: tuple[int, int] = (0, 0)
    jacoby: bool = False  # only meaningful for money sessions


def match_id(f: MatchIdFields) -> str:
    key = bytearray(9)
    cube_log = f.cube.bit_length() - 1
    if 1 << cube_log != f.cube:
        raise ValueError("cube value must be a power of two")
    fields = [
        (4, cube_log),
        (2, f.cube_owner & 0x3),
        (1, f.player_on_roll),
        (1, int(f.crawford)),
        (3, f.game_state),
        (1, f.turn),
        (1, int(f.doubled)),
        (2, f.resigned),
        (3, f.dice[0]),
        (3, f.dice[1]),
        (15, f.match_length),
        (15, f.score[0]),
        (15, f.score[1]),
        (1, 0 if (f.jacoby and f.match_length == 0) else 1),
    ]
    bit = 0
    for n, v in fields:
        _set_bits(key, bit, n, v)
        bit += n
    return _b64(bytes(key))


def parse_match_id(mid: str) -> MatchIdFields:
    key = _unb64(mid.strip(), 9)
    widths = [4, 2, 1, 1, 3, 1, 1, 2, 3, 3, 15, 15, 15, 1]
    vals = []
    bit = 0
    for n in widths:
        vals.append(_get_bits(key, bit, n))
        bit += n
    owner = vals[1]
    return MatchIdFields(
        cube=1 << vals[0],
        cube_owner=-1 if owner == 3 else owner,
        player_on_roll=vals[2],
        crawford=bool(vals[3]),
        game_state=vals[4],
        turn=vals[5],
        doubled=bool(vals[6]),
        resigned=vals[7],
        dice=(vals[8], vals[9]),
        match_length=vals[10],
        score=(vals[11], vals[12]),
        jacoby=vals[13] == 0 and vals[10] == 0,
    )


def gnubg_id(pos: Position, fields: MatchIdFields) -> str:
    return f"{position_id(pos)}:{match_id(fields)}"
