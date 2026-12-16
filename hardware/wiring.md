# Wiring

Everything the robot plugs into, and how the suction side is put together.

## What goes into the computer

```
                 USB
  RoArm-M3  ----------------+
  (or its Wi-Fi AP,         |
   192.168.4.1)             v
                         +-------------+    USB
                         |  computer   | <-------------  overhead camera
                         +-------------+
                           |         |
              speaker  <---+         +--->  side screen (any browser on the same network)
```

That's all of it: the pump and the valve plug into the arm. With a USB relay or the
sensor box (both further down) there's one more USB cable.

On Linux the arm usually turns up as `/dev/ttyUSB0`, on a Mac as `/dev/cu.usbserial-*`.
Its board has two USB-C sockets and only one of them talks. `--arm auto` tries them all
and takes the one that answers; `--arm serial:/dev/ttyUSB0` says which one. Only one
program at a time can have it.

## The pump and the valve

Both run off the arm's 12 V lamp socket, side by side, so one switch does both:

```
  arm's lamp socket                +--------+
  (JST PH 2.0, 12 V)      +---- +  |  PUMP  |  - ----+
                          |        +--------+        |
        +  ---------------+                          +---------------  -
                          |        +--------+        |
                          +-----   | VALVE  |   -----+
                                   +--------+  (either way round)
```

`{"T":114,"led":255}` switches it on and `{"T":114,"led":0}` off. Find out with a meter
which pin is + before you solder anything, and which of the pump's nozzles sucks before
you plumb it.

- Under 0.4 A for the pump and 0.2 A for the valve is about what a small lamp takes, but
  the socket shares the arm's supply, and a supply that sags restarts the arm in the
  middle of a move. `python scripts/suction_test.py cycles 30` switches it thirty times
  and watches for that. If it struggles, `--duty 200` is a little gentler (then set
  `vacuum.duty: 200`).
- The socket stays the way it was left, so every program of mine switches it off when it
  starts and when it stops.

**If the socket can't cope:** a USB relay with its own 12 V supply, so the arm's board
does no work at all.

```
  12 V supply +  ----- relay COM   relay NO ----+---- +  PUMP  - ----+
                                                |                    |
                                                +------  VALVE  -----+
                                                                     |
  12 V supply -  ----------------------------------------------------+
```

Put a diode across the pump and one across the valve, striped end to +, or the spark
when the relay opens will eat its contacts. Then use `--vacuum relay:PORT` with the `rig`
commands and `--relay PORT` with the scripts.

## The air side

```
   cup (10 mm bellows)
    |
    |  silicone tube up the arm, a loose loop at the wrist, elbow, shoulder and base
    |
  valve, the opening that's always connected
    |-- the opening it joins when it's ON   -------- pump, the nozzle that sucks
    +-- the opening it joins when it's OFF  -------- nothing: open to the room
```

- On: the pump pulls on the cup. It needs about 0.3 s to empty the tube before the cup
  holds (`vacuum.grip_wait`).
- Off: the valve lets the room in and the checker drops at once
  (`vacuum.release_wait`, 0.25 s). Without the valve it would hang there for a good while,
  because the pump holds its vacuum when it stops.
- Blow through the valve with it off and on to find out which opening is which. They
  aren't always labelled.
- Nothing in here can feel whether the cup has sealed. So after every checker the camera
  looks whether it arrived, and an empty pick goes again, a little deeper.

## The version with a sensor

Optional. An Arduino Nano between the computer and the pump, with a pressure sensor in the
line, knows straight away whether the cup has hold of something. It saves a second or two
on a failed pick, and it lets `rig arm --probe` find the board's height by itself. Use it
with `--vacuum serial:/dev/ttyUSB1`.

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

The air side gets a tee for the sensor, as close to the cup as the tubing allows: the
further away it is, the more a tiny leak at the cup gets hidden by the volume of the tube.
Here the valve hangs off the line on its own tee, and it works the other way round:
switched on, it opens the line to the room, for 150 ms when the arm lets go. The sensor
reads about −40 kPa once the cup seals on a checker and stays near zero if it missed;
anything below −20 kPa counts as sealed. The Nano resets every time its port opens, so the
first command takes two seconds.
