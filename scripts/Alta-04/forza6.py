"""Drive Forza Motorsport 6 using your body as a virtual racing wheel.

  Tilt your imaginary steering wheel (both hands up) -> steer left / right.
  Lift your right knee -> accelerate (RT).
  Lift your left knee -> brake (LT).
  Quickly push your right hand forward -> shift up (X).
  Quickly pull your right hand back -> shift down (B).
  Crouch -> handbrake (A).
Calibrate: hold BOTH hands as Open_Palm for 1.5 s. Quit: both hands Thumb_Down for 2 s.
"""
__author__ = "Ukiyo Sample"
__version__ = "1"

import sys
import math
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ukiyo_core import Ukiyo, press, hold, Cooldown


def steering(body, full_turn=45.0, deadzone=4.0):
    if not body.visible:
        return 0.0
    dx, dy = body.offset("right_wrist", "left_wrist")
    if abs(dx) < 1e-6:
        return 0.0
    degrees = math.degrees(math.atan2(dy, abs(dx)))
    if abs(degrees) < deadzone:
        return 0.0
    return max(-1.0, min(1.0, (degrees - math.copysign(deadzone, degrees)) / (full_turn - deadzone)))


def hands_on_wheel(body):
    if not body.visible:
        return False
    apart = 0.3 < body.distance("left_wrist", "right_wrist") < 2.0
    height = all(
        body.below(f"{side}_wrist", "nose")
        and body.above(f"{side}_wrist", "hips", margin=0.25)
        for side in ("left", "right")
    )
    return apart and height


def knee_pedal(body, side, full=0.3):
    other = "left" if side == "right" else "right"
    lift = -body.offset(f"{side}_knee", f"{other}_knee")[1]
    return max(0.0, min(1.0, lift / full))


class Shifter:
    def __init__(self, side="right", fast=5.0, cooldown=0.5):
        self.side = side
        self.fast = fast
        self.cooldown = Cooldown(cooldown)
        self.previous_y = None

    def update(self, body):
        if not body.visible:
            return []
        y = body.offset(f"{self.side}_wrist", "hips")[1]
        movement = y - self.previous_y if self.previous_y is not None else 0.0
        self.previous_y = y
        if body.speed(f"{self.side}_wrist", 0.12) > self.fast and self.cooldown.fire(body.t):
            return ["shift_up"] if movement < 0 else ["shift_down"]
        return []


game = Ukiyo("Forza Motorsport 6 - Body Racing", output="controller", preset="tsushima", requires=1)
game.calibrate_gesture("Open_Palm", 1.5)
game.quit_gesture("Thumb_Down", 2.0)
game.ignore_jumps_while_running(True)

shifter = Shifter("right")


@game.every_frame
def driving(body):
    wheel_active = hands_on_wheel(body)
    game.set_analog("steer", steering(body) if wheel_active else 0.0)
    game.set_state("gas", knee_pedal(body, "right") > 0.4)
    game.set_state("brake", knee_pedal(body, "left") > 0.4)

    for event in shifter.update(body):
        game.fire(event)


game.left_stick(x="steer")
game.while_("gas", hold("RT"))
game.while_("brake", hold("LT"))
game.on("shift_up", press("X"), latch=0.5)
game.on("shift_down", press("B"), latch=0.5)
game.on("crouch_start", press("A"), latch=0.6)


if __name__ == "__main__":
    sys.exit(game.run())
