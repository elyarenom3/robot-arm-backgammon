# Wiring

Everything the robot plugs into, and how the suction side is put together.

## What goes into the computer

```
                 USB                          USB
  RoArm-M3  ----------------+       +------------------  Arduino Nano (vacuum)
  (or its Wi-Fi AP,         |       |
   192.168.4.1)             v       v
                         +-------------+    USB
                         |  computer   | <-------------  overhead camera, 1080p
                         +-------------+
                           |         |
              speaker  <---+         +--->  side screen (any browser on the same network)
```

On Linux the arm usually turns up as `/dev/ttyUSB0` and the Nano as `/dev/ttyUSB1`, but
the order depends on which one enumerates first. If they swap, `robotgammon rig arm`
will complain that the arm isn't answering. A udev rule that names them by serial
number fixes that for good. On a Mac they're `/dev/cu.usbserial-*` or
`/dev/cu.wchusbserial-*` (clone Nanos have a CH340).

The arm has its own 12 V supply (the one that came with it). I keep the pump and
valve on a separate 12 V adapter (2 A is plenty), so that a pump starting up never
browns out the servo bus in the middle of a move.

## The vacuum controller

Pins match [firmware/vacuum/vacuum.ino](firmware/vacuum/vacuum.ino).

```
                     +12 V (pump supply)
                       |            |
                   +---+---+    +---+---+
            1N5819 |  PUMP |    | VALVE | 1N5819     diodes across each coil/motor,
          (cathode | 12 V  |    | 12 V  | (cathode   cathode (band) to +12 V
          to +12 V)|  M    |    |  NC   |  to +12 V)
                   +---+---+    +---+---+
                       |            |
                     drain        drain
  D5 --[100R]--+--- gate  IRLZ44N   gate ---+--[100R]-- D6
               |     source          source |
             [10k]     |               |  [10k]
               |       |               |    |
  GND ---------+-------+------ GND ----+----+----- 12 V supply ground

  sensor (XGZP6847A, -100..0 kPa, 0.5-4.5 V out):
     Vs  -> Nano 5V
     GND -> Nano GND
     Vout -> A0
```

A few things that matter more than they look:

- **Common ground.** The 12 V supply's ground has to be tied to the Nano's GND, or the
  MOSFET gates float relative to their sources and the pump does whatever it likes.
- **Logic-level MOSFETs.** The IRLZ44N turns fully on from the Nano's 5 V. A plain
  IRFZ44N doesn't, quite, and gets warm. Any logic-level N-channel part rated well above
  1 A works.
- **The 10k pull-downs** keep the pump off while the Nano is resetting, which it does
  every time the port opens (the driver waits two seconds for it).
- **Flyback diodes** across both the pump and the valve, band towards +12 V. Without
  them the first valve click resets the Nano sooner or later.
- The firmware switches the pump off by itself if the computer goes quiet for 20 s
  with the pump running, so a crash on the computer can't leave it cooking.

## The air side

```
   cup (15 mm bellows, spring plunger)
    |
    |  soft silicone tube up the arm, slack at the base, elbow and wrist
    |
    +-----< tee >-----+--------- pump inlet        (pump outlet vents to the room)
                      |
                      +--< tee >-- sensor port
                             |
                             +---- valve (normally closed; open = line to the air)
```

- Gripping: valve closed, pump on. The sensor reads about −40 kPa once the cup seals on
  a checker and stays near zero if it missed, which is how the robot knows straight
  away whether it picked something up (anything below −20 kPa counts as sealed).
- Dropping: pump off, valve open for 150 ms, valve closed. Small diaphragm pumps have a
  check valve inside, so without the vent the checker just hangs there.
- The tee for the sensor goes as close to the cup as the tubing allows. The further away
  it is, the more a tiny leak at the cup gets hidden by the volume of the tube.
- Route the tube so the base can turn its whole range and the wrist can roll without
  pulling on it. Mine is tied to the arm every 50 mm or so with a loop left at each joint.

## The cheap version

If you don't want to build the controller: put the pump on the arm's own 12 V switched
output (the one the firmware drives with `{"T":114,"led":0..255}`) and run with
`--vacuum arm`. Check that output's current rating against your pump first. There's no
valve, so drill a 0.5 mm bleed hole in the line near the cup so checkers let go, and
there's no sensor, so the robot can only tell whether it picked something up by looking.
It works, it's just slower and a bit more hopeful.
