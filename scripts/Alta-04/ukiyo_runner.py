"""Ukiyo 3D Runner (Godot).  Body moves are sent to the game as network messages (UDP, 127.0.0.1:5005).

Start the Godot runner first, then run this. Jump / crouch / dodge left / dodge right / run, plus hand gestures:
  Thumb up (either hand)   boost (and restart after a crash)
  Victory (either hand)    pause / resume
Calibrate: hold BOTH hands as an open palm for 1.5 s (or press c).  Quit: both hands as a fist for 2 s (or q).
"""
__version__ = "1"
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # so `ukiyo_core` is found from this folder

from ukiyo_core import Ukiyo

game = Ukiyo("Ukiyo Runner", output="network", preset="runner")
game.calibrate_gesture("Open_Palm", 1.5)
game.quit_gesture("Closed_Fist", 2.0)
game.ignore_jumps_while_running(False)          # a runner needs to jump while running

# what the Godot game receives every frame (true/false). latch keeps a one-frame move on for 0.4 s.
game.field("jump", event="jump", latch=0.4)
game.field("crouch", when="crouching")
game.field("dodge_left", event="dodge_left", latch=0.4)
game.field("dodge_right", event="dodge_right", latch=0.4)
game.field("sprint", when="sprinting")
# these work even before you calibrate
game.field("boost", edge=["Left.Thumb_Up", "Right.Thumb_Up"], latch=0.4, needs="none")
game.field("pause_toggle", edge=["Left.Victory", "Right.Victory"], latch=0.4, needs="none")
game.field("restart", edge=["Left.Thumb_Up", "Right.Thumb_Up"], latch=0.4, needs="none")

if __name__ == "__main__":
    sys.exit(game.run())
