# Project Ukiyo. Copyright (C) 2026 Roger E. SPDX-License-Identifier: GPL-3.0-only, with the additional permissions and terms in NOTICE.md
"""
Ukiyo core: the shared engine every game script is built on.

Layer 1 (this part): camera + body/hand tracking.
    Camera   - 640x480 webcam, DirectShow first; fast=True asks for 60 fps MJPG and reads frames on a thread.
    Tracker  - MediaPipe Tasks (pose + gesture recogniser) -> a plain Frame object.
    Frame    - pose (33 landmarks) + hands (21 landmarks + built-in gesture each). No OpenCV/MediaPipe types leak out.

Layer 2: Moves - walk, sprint, jump, crouch, dodge, lean, head turn/tilt, worked out from a Frame.

Layer 3: Hands - built-in gestures, recorded (custom) gestures, finger count, pointing, two-hand hold.
    .venv\\Scripts\\python.exe ukiyo_core.py --hands                      see every hand value live
    .venv\\Scripts\\python.exe ukiyo_core.py --record-gesture claw        record your own pose, then test it
    .venv\\Scripts\\python.exe ukiyo_core.py --list-gestures

Layer 4: Toolbox - Body, Held, Cooldown, Rising: building blocks for a game's own moves.

Layer 5: Outputs - KeyboardMouse, Gamepad (virtual Xbox pad), Network (UDP JSON), release_all() on each.
    .venv\\Scripts\\python.exe ukiyo_core.py --test-output check|keyboard|gamepad|network

Later layers are added below in their own sections (overlay and the game engine).

Try the common moves live (stand back so your whole body is in view; press c to calibrate):
    .venv\\Scripts\\python.exe ukiyo_core.py --moves
See the skeleton:
    .venv\\Scripts\\python.exe ukiyo_core.py            (q or Esc closes it)
Check it works without a camera:
    .venv\\Scripts\\python.exe ukiyo_core.py --selftest
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import sys
import threading
import time
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

CORE_VERSION = "0.8"
APP_VERSION = "1.0.0"       # the Ukiyo release (the app); CORE_VERSION / API_VERSION are what scripts check

# Where things live. From source: everything is in the project folder. As the packaged Ukiyo (a folder: Ukiyo.exe +
# _internal), what ships with Ukiyo (ui, AI kit, built-in games...) is in _internal (APP_DIR), and everything the
# player makes or downloads (games, gestures, settings, models, logs) lives next to Ukiyo.exe (DATA_DIR), so the
# whole of Ukiyo is one folder you can move, back up or delete. Only if that folder can't be written to (say it was
# put in Program Files) does Ukiyo use %LOCALAPPDATA%\Ukiyo instead. UKIYO_HOME overrides both.
FROZEN = bool(getattr(sys, "frozen", False))
APP_DIR = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
EXE_DIR = Path(sys.executable).resolve().parent if FROZEN else APP_DIR
FALLBACK_DATA_DIR = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "Ukiyo"


def _writable(folder: Path) -> bool:
    probe = folder / f".ukiyo-write-test-{os.getpid()}"
    try:
        probe.write_bytes(b"")
        probe.unlink()
        return True
    except OSError:
        return False


def _data_dir() -> Path:
    if os.environ.get("UKIYO_HOME"):
        return Path(os.environ["UKIYO_HOME"])
    if not FROZEN:
        return APP_DIR
    return EXE_DIR if _writable(EXE_DIR) else FALLBACK_DATA_DIR


DATA_DIR = _data_dir()
ROOT = DATA_DIR
MODELS_DIR = ROOT / "models"
LEGACY_MODELS_DIR = ROOT / "legacy" / "models"

# =====================================================================================================
# Frame: the data every later layer reads
# =====================================================================================================


class Landmark:
    """One normalised landmark (x, y in 0..1 across the mirrored image, z roughly depth, visibility 0..1)."""
    __slots__ = ("x", "y", "z", "visibility")

    def __init__(self, x: float, y: float, z: float = 0.0, visibility: float = 0.0):
        self.x, self.y, self.z, self.visibility = x, y, z, visibility

    def __repr__(self):
        return f"Landmark({self.x:.3f}, {self.y:.3f})"


@dataclass
class Hand:
    label: str                      # "Left" | "Right" (as seen in the mirrored image, i.e. the player's own hands)
    landmarks: list                 # 21 Landmark
    gesture: Optional[str] = None   # built-in gesture name ("Closed_Fist", "Open_Palm", ...) or None
    gesture_score: float = 0.0


@dataclass
class Frame:
    index: int
    t: float                        # seconds since the tracker started
    pose: Optional[list] = None     # 33 Landmark, or None when no body was found
    hands: list = field(default_factory=list)

    def hand(self, label: str) -> Optional[Hand]:
        for h in self.hands:
            if h.label == label:
                return h
        return None


# Names for the 33 pose landmarks, so code can say POSE["left_wrist"] instead of 15.
POSE = {
    "nose": 0, "left_eye_inner": 1, "left_eye": 2, "left_eye_outer": 3,
    "right_eye_inner": 4, "right_eye": 5, "right_eye_outer": 6, "left_ear": 7, "right_ear": 8,
    "mouth_left": 9, "mouth_right": 10, "left_shoulder": 11, "right_shoulder": 12,
    "left_elbow": 13, "right_elbow": 14, "left_wrist": 15, "right_wrist": 16,
    "left_pinky": 17, "right_pinky": 18, "left_index": 19, "right_index": 20,
    "left_thumb": 21, "right_thumb": 22, "left_hip": 23, "right_hip": 24,
    "left_knee": 25, "right_knee": 26, "left_ankle": 27, "right_ankle": 28,
    "left_heel": 29, "right_heel": 30, "left_foot_index": 31, "right_foot_index": 32,
}

# =====================================================================================================
# Models: found in ./models, copied from legacy/models, or downloaded from Google on first run
# =====================================================================================================

MODEL_URLS = {
    "pose_landmarker_lite.task":
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
    "gesture_recognizer.task":
        "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task",
}


def ensure_models(log=print) -> dict:
    """Return {filename: Path}. Models are never bundled with Ukiyo; they come from Google's official URLs."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, url in MODEL_URLS.items():
        dest = MODELS_DIR / name
        if not dest.exists():
            legacy = LEGACY_MODELS_DIR / name
            if legacy.exists():
                log(f"Copying {name} from legacy/models")
                shutil.copy2(legacy, dest)
            else:
                log(f"Downloading {name} from Google (first run only) ...")
                urllib.request.urlretrieve(url, dest)
        paths[name] = dest
    return paths


# =====================================================================================================
# Camera
# =====================================================================================================

FAST_FPS = 60


class Camera:
    """Webcam at 640x480, DirectShow first (most reliable on Windows).

    Camera()           plain blocking reads (what the legacy scripts did).
    Camera(fast=True)  for playing: asks for 60 fps in MJPG (most webcams only reach 60 in MJPG; their default
                       uncompressed mode is usually capped at 30), keeps a 1-frame driver buffer and reads frames
                       on its own thread so tracking always gets the newest frame, never a stale one.
                       If the camera refuses MJPG/60 it falls back to the plain settings.
    .fps   frame rate actually arriving (measured).    .mode   what was negotiated.
    """

    def __init__(self, index: int = 0, width: int = 640, height: int = 480, fast: bool = False):
        import cv2
        self._cv2 = cv2
        self.fast = fast
        self.fps = 0.0
        self.mode = "default"
        cap = self._open(index, width, height, fast)
        if fast and cap.isOpened() and not cap.read()[0]:        # the MJPG/60 request broke capture
            cap.release()
            cap = self._open(index, width, height, False)
            self.fast = fast = False
        self._cap = cap
        self.opened = cap.isOpened()
        if self.opened and fast:
            fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
            code = "".join(chr((fourcc >> 8 * i) & 0xFF) for i in range(4)).strip() or "?"
            self.mode = (f"{code} {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}"
                         f" @{cap.get(cv2.CAP_PROP_FPS):.0f} requested")
        self._cond = threading.Condition()
        self._frame = None
        self._seq = 0
        self._taken = 0
        self._failed = False
        self._stop = False
        self._thread = None
        if self.opened and fast:
            self._thread = threading.Thread(target=self._grab, name="ukiyo-camera", daemon=True)
            self._thread.start()

    def _open(self, index, width, height, fast):
        cv2 = self._cv2
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(index)
        if cap.isOpened():
            if fast:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))   # before the size, for DirectShow
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            if fast:
                cap.set(cv2.CAP_PROP_FPS, FAST_FPS)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _grab(self):
        last = None
        while not self._stop:
            ok, frame = self._cap.read()
            now = time.perf_counter()
            with self._cond:
                if not ok:
                    self._failed = True
                    self._cond.notify_all()
                    return
                self._frame = frame
                self._seq += 1
                if last is not None and now > last:
                    inst = 1.0 / (now - last)
                    self.fps = inst if not self.fps else 0.9 * self.fps + 0.1 * inst
                last = now
                self._cond.notify_all()

    def read(self):
        """The mirrored BGR image, or None if the camera stopped. In fast mode: the newest frame not yet returned
        (waits for one if needed)."""
        if self._thread is None:
            ok, frame = self._cap.read()
            return self._cv2.flip(frame, 1) if ok else None
        with self._cond:
            if not self._cond.wait_for(lambda: self._seq > self._taken or self._failed or self._stop, timeout=3.0):
                return None
            if self._seq <= self._taken:
                return None
            self._taken = self._seq
            frame = self._frame
        return self._cv2.flip(frame, 1)

    def release(self):
        self._stop = True
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._cap.release()


NO_CAMERA_HELP = (
    "Could not open the webcam. Possible causes:\n"
    "  - another app (Zoom, Teams, a browser) is using the camera - close it\n"
    "  - Windows Settings > Privacy > Camera: allow desktop apps\n"
    "  - no webcam is connected")


# =====================================================================================================
# Tracker: MediaPipe Tasks (the old mp.solutions API no longer exists)
# =====================================================================================================

# results older than this (ms) are treated as "no hands" - the recogniser stalled or the hands left the frame
STALE_GESTURE_MS = 250


def _hands_from(result) -> list:
    hands = []
    for i, lms in enumerate(result.hand_landmarks):
        label = result.handedness[i][0].category_name if result.handedness else "Right"
        gest = result.gestures[i][0] if result.gestures and result.gestures[i] else None
        hands.append(Hand(label=label, landmarks=[Landmark(l.x, l.y, l.z) for l in lms],
                          gesture=gest.category_name if gest else None,
                          gesture_score=float(gest.score) if gest else 0.0))
    return _one_hand_per_side(hands)


def _one_hand_per_side(hands: list) -> list:
    """MediaPipe now and then calls both hands "Right" (or both "Left"). Everything after this keeps one hand per side,
    so the second one would quietly stand in for the first. The image is mirrored, so the player's right hand is the
    one further right: relabel by position. One hand found twice (the two almost on top of each other): keep one."""
    if len(hands) != 2 or hands[0].label != hands[1].label:
        return hands
    a, b = hands
    size = max(abs(a.landmarks[9].y - a.landmarks[0].y) + abs(a.landmarks[9].x - a.landmarks[0].x), 1e-6)
    apart = sum(abs(p.x - q.x) + abs(p.y - q.y) for p, q in zip(a.landmarks, b.landmarks)) / len(a.landmarks)
    if apart < 0.25 * size:
        return [max(hands, key=lambda h: h.gesture_score)]
    left, right = sorted(hands, key=lambda h: h.landmarks[0].x)
    left.label, right.label = "Left", "Right"
    return [left, right]


class Tracker:
    """Mirrored BGR image in -> Frame out.

    async_gestures=True (use when playing): the gesture recogniser runs on its own thread while the pose model
    runs here, so a frame costs max(pose, gestures) instead of their sum. Hands then come from the newest finished
    result (usually the previous frame's). The default runs both in step, one frame at a time.
    """

    def __init__(self, async_gestures: bool = False, log=print):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision
        self._mp = mp
        self.async_gestures = async_gestures
        paths = ensure_models(log)
        # The models are handed over as bytes, not paths: MediaPipe can't open a path with non-English letters in
        # it (a Windows user name like "Jérôme" or "राज" would otherwise stop tracking from starting).
        base = mp_python.BaseOptions
        video = mp_vision.RunningMode.VIDEO
        self._pose = mp_vision.PoseLandmarker.create_from_options(mp_vision.PoseLandmarkerOptions(
            base_options=base(model_asset_buffer=paths["pose_landmarker_lite.task"].read_bytes()),
            running_mode=video, num_poses=1,
            min_pose_detection_confidence=0.5, min_tracking_confidence=0.5))
        self._latest = ([], -1)                       # (hands, timestamp ms) from the live-stream callback
        self._latest_lock = threading.Lock()
        if async_gestures:
            mode = {"running_mode": mp_vision.RunningMode.LIVE_STREAM, "result_callback": self._on_gestures}
        else:
            mode = {"running_mode": video}
        self._gesture = mp_vision.GestureRecognizer.create_from_options(mp_vision.GestureRecognizerOptions(
            base_options=base(model_asset_buffer=paths["gesture_recognizer.task"].read_bytes()),
            num_hands=2, min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5, **mode))
        self._start = time.time()
        self._last_ts = -1
        self._index = 0

    def _on_gestures(self, result, _image, timestamp_ms):
        hands = _hands_from(result)
        with self._latest_lock:
            self._latest = (hands, timestamp_ms)

    def process(self, bgr_mirrored) -> Frame:
        import cv2
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB,
                               data=cv2.cvtColor(bgr_mirrored, cv2.COLOR_BGR2RGB))
        ts = max(int((time.time() - self._start) * 1000), self._last_ts + 1)   # must strictly increase
        self._last_ts = ts
        if self.async_gestures:
            self._gesture.recognize_async(image, ts)                  # returns at once; the result arrives later
            pose_result = self._pose.detect_for_video(image, ts)
            with self._latest_lock:
                hands, hands_ts = self._latest
            if ts - hands_ts > STALE_GESTURE_MS:
                hands = []
        else:
            pose_result = self._pose.detect_for_video(image, ts)
            hands = _hands_from(self._gesture.recognize_for_video(image, ts))
        pose = None
        if pose_result.pose_landmarks:
            pose = [Landmark(l.x, l.y, l.z, l.visibility or 0.0) for l in pose_result.pose_landmarks[0]]
        frame = Frame(index=self._index, t=ts / 1000.0, pose=pose, hands=hands)
        self._index += 1
        return frame

    def close(self):
        self._pose.close()
        self._gesture.close()


# =====================================================================================================
# Common moves (Layer 2): what every game shares - walk, sprint, jump, crouch, dodge, lean, head turn/tilt.
# Ported from the legacy Tsushima/Minecraft detectors (one copy each), plus the fixes Roger confirmed:
#   * a step is the knees TAKING TURNS (works when running on your toes; a jump is not a step)
#   * jumps are ignored while walking/running in place (switch off with ignore_jumps_while_running=False)
#   * the dip before a jump is not a crouch
# Time is always frame.t, never the wall clock, so live play and replay behave the same.
# =====================================================================================================

NOSE, L_EAR, R_EAR = POSE["nose"], POSE["left_ear"], POSE["right_ear"]
L_SHO, R_SHO = POSE["left_shoulder"], POSE["right_shoulder"]
L_ELB, R_ELB = POSE["left_elbow"], POSE["right_elbow"]
L_WRI, R_WRI = POSE["left_wrist"], POSE["right_wrist"]
L_HIP, R_HIP = POSE["left_hip"], POSE["right_hip"]
L_KNEE, R_KNEE = POSE["left_knee"], POSE["right_knee"]


def _clamp1(v: float) -> float:
    return max(-1.0, min(1.0, v))


@dataclass
class Baseline:
    """Your standing pose, measured at calibration. Every move is measured against it."""
    hip_y: float
    knee_y: float
    torso_len: float
    left_knee_y: float
    right_knee_y: float
    shoulder_width: float
    shoulder_center_x: float
    hip_center_x: float
    nose_x: float
    nose_y: float
    ear_center_y: float

    @classmethod
    def from_pose(cls, pose) -> "Baseline":
        lh, rh, lk, rk = pose[L_HIP], pose[R_HIP], pose[L_KNEE], pose[R_KNEE]
        ls, rs, le, re = pose[L_SHO], pose[R_SHO], pose[L_EAR], pose[R_EAR]
        hip_y = (lh.y + rh.y) / 2
        return cls(hip_y=hip_y, knee_y=(lk.y + rk.y) / 2, torso_len=abs(hip_y - (ls.y + rs.y) / 2),
                   left_knee_y=lk.y, right_knee_y=rk.y, shoulder_width=abs(ls.x - rs.x),
                   shoulder_center_x=(ls.x + rs.x) / 2, hip_center_x=(lh.x + rh.x) / 2,
                   nose_x=pose[NOSE].x, nose_y=pose[NOSE].y, ear_center_y=(le.y + re.y) / 2)


@dataclass
class Tuning:
    """Every threshold of the common moves. Defaults are the Tsushima values (+ confirmed fixes).
    Distances are in torso lengths (vertical) or shoulder widths (sideways), so they don't depend on how far
    you stand from the camera. A script can change any of them: game.tune(knee_threshold=0.08)."""
    # jump: both knees rise together (raw per-frame delta: smoothing makes fast jumps miss)
    knee_threshold: float = 0.10
    jump_asymmetry: float = 0.06
    jump_rearm: float = 0.05
    jump_rearm_timeout: Optional[float] = None      # seconds; failsafe re-arm (None = only when knees settle)
    # crouch: smoothed hip+knee drop, confirmed after crouch_onset_delay so a jump's dip doesn't count
    crouch_threshold: float = 0.10
    crouch_smoothing: int = 3
    crouch_onset_delay: float = 0.15
    crouch_rise_speed: float = 1.0                  # torso lengths/s upward that marks a dip as a jump push-off
    # dodge: fast sideways hip snap
    dodge_window: float = 0.25
    dodge_threshold: float = 0.35
    dodge_cooldown: float = 0.6
    # walk / sprint: knees taking turns; fast cadence or swinging arms = sprint
    alt_threshold: float = 0.06
    step_confirm_count: int = 2
    max_step_interval: float = 1.0                  # no step for this long = stopped
    sprint_max_interval: float = 0.38               # median time between steps at or below this = sprint
    sprint_only: bool = False                       # True: slow walking is not a mode at all, only sprint / idle (the runner)
    arm_window: float = 1.0
    arm_crossings_per_sec: float = 1.2
    arm_hands_up_fraction: float = 0.4
    arm_min_samples: int = 4
    # lean (shoulders vs hips) and head
    lean_max: float = 0.30
    turn_max: float = 0.35
    pitch_max: float = 0.10
    turn_deadzone: float = 0.08                     # head beyond this fires turn_left_start / turn_right_start

    @classmethod
    def preset(cls, name: str) -> "Tuning":
        """'tsushima' (default), 'minecraft' or 'runner': how the three legacy programs were tuned."""
        t = cls()
        if name == "minecraft":
            t.jump_rearm_timeout, t.crouch_smoothing = 1.2, 5
        elif name == "runner":
            t.jump_rearm_timeout, t.crouch_smoothing, t.sprint_only = 1.0, 5, True
        elif name != "tsushima":
            raise ValueError(f"unknown preset {name!r} (use 'tsushima', 'minecraft' or 'runner')")
        return t


class _ArmCross:
    """Arm swing as a sprint cue: raised wrists crossing the body's centre line quickly."""

    def __init__(self, t: Tuning):
        self.t = t
        self.left, self.right = deque(), deque()

    def reset(self):
        self.left.clear()
        self.right.clear()

    def update(self, frame):
        now, p = frame.t, frame.pose
        cx = (p[L_SHO].x + p[R_SHO].x) / 2.0
        self.left.append((now, p[L_WRI].x - cx, p[L_WRI].y < p[L_ELB].y))
        self.right.append((now, p[R_WRI].x - cx, p[R_WRI].y < p[R_ELB].y))
        for hist in (self.left, self.right):
            while hist and now - hist[0][0] > self.t.arm_window:
                hist.popleft()

    def _rate(self, hist):
        if len(hist) < self.t.arm_min_samples:
            return 0.0
        crossings, prev = 0, None
        for _, x_rel, above in hist:
            if not above:
                prev = None
                continue
            side = 1 if x_rel > 0 else -1
            if prev is not None and side != prev:
                crossings += 1
            prev = side
        span = hist[-1][0] - hist[0][0]
        return crossings / span if span > 0 else 0.0

    def is_sprint_arms(self) -> bool:
        t = self.t
        if len(self.left) < t.arm_min_samples or len(self.right) < t.arm_min_samples:
            return False
        up = (sum(1 for p in self.left if p[2]) / len(self.left) > t.arm_hands_up_fraction
              or sum(1 for p in self.right if p[2]) / len(self.right) > t.arm_hands_up_fraction)
        return up and (self._rate(self.left) > t.arm_crossings_per_sec or self._rate(self.right) > t.arm_crossings_per_sec)


class Moves:
    """The common moves. Feed it every Frame:  events = moves.update(frame)

    events (names, each fired once):  jump  crouch_start  crouch_end  dodge_left  dodge_right
                                       walk_start  walk_stop  sprint_start  sprint_stop
                                       turn_left_start  turn_right_start
    on/off values:   walking  sprinting  moving  crouching
    analog -1..1:    lean (+ = right)   head_turn (+ = right)   head_pitch (+ = looking up)
    Nothing fires until calibrate() has been called (stand still in your normal pose first).
    """

    def __init__(self, tuning: Optional[Tuning] = None, ignore_jumps_while_running: bool = True):
        self.t = tuning or Tuning()
        self.ignore_jumps_while_running = ignore_jumps_while_running
        self.latest: Optional[Baseline] = None          # baseline of the newest pose, ready for calibrate_now()
        self.b: Optional[Baseline] = None
        self.arm = _ArmCross(self.t)
        self.reset()

    # -- lifecycle -------------------------------------------------------------------------------
    @property
    def calibrated(self) -> bool:
        return self.b is not None

    def reset(self):
        self.b = None
        self._reset_state()

    def _reset_state(self):
        self.armed = True                               # jump
        self._jump_at = float("-inf")
        self._hip, self._knee = deque(maxlen=self.t.crouch_smoothing), deque(maxlen=self.t.crouch_smoothing)
        self.crouching = False                          # crouch
        self._crouch_since = None
        self._prev_raw = None
        self._crouch_blocked = False
        self._dodge_hist = deque()                      # dodge
        self._dodge_at = float("-inf")
        self.mode = "idle"                              # walk / sprint: idle | walking | sprinting
        self._alt_side = None
        self._last_leg = None
        self._last_step_at = 0.0
        self._any_step_at = float("-inf")
        self._steps = deque(maxlen=6)
        self._confirm = 0
        self.arm.reset()
        self.lean = self.head_turn = self.head_pitch = 0.0
        self._turn_dir = 0
        self._lean_off = self._turn_off = self._pitch_off = 0.0

    def calibrate(self, pose=None):
        """Take the standing pose now (the newest seen, unless a pose is given)."""
        b = Baseline.from_pose(pose) if pose else self.latest
        if b is None:
            return False
        self.b = b
        self._reset_state()
        self._lean_off = (b.shoulder_center_x - b.hip_center_x) / b.shoulder_width if b.shoulder_width else 0.0
        self._turn_off = (b.nose_x - b.shoulder_center_x) / b.shoulder_width if b.shoulder_width else 0.0
        self._pitch_off = (b.nose_y - b.ear_center_y) / b.torso_len if b.torso_len else 0.0
        return True

    # -- values for scripts / overlay ---------------------------------------------------------------
    @property
    def walking(self) -> bool:
        return self.mode == "walking"

    @property
    def sprinting(self) -> bool:
        return self.mode == "sprinting"

    @property
    def moving(self) -> bool:
        return self.mode != "idle"

    def stepping(self, now: float) -> bool:
        """Moving, or a step in the last max_step_interval (the first steps, before walking is confirmed)."""
        return self.mode != "idle" or now - self._any_step_at < self.t.max_step_interval

    def values(self) -> dict:
        return {"walking": self.walking, "sprinting": self.sprinting, "moving": self.moving,
                "crouching": self.crouching, "lean": self.lean, "head_turn": self.head_turn,
                "head_pitch": self.head_pitch}

    # -- per frame -----------------------------------------------------------------------------------
    def update(self, frame: Frame) -> list:
        if not frame.pose:
            return []
        self.latest = Baseline.from_pose(frame.pose)
        b = self.b
        if b is None or not b.torso_len or not b.shoulder_width:
            return []
        now = frame.t
        self.arm.update(frame)
        no_jump = self.ignore_jumps_while_running and self.stepping(now)     # judged before this frame's steps
        events: list = []
        self._jump(frame, b, events)
        if no_jump and "jump" in events:
            events.remove("jump")                       # running in place, not a jump
        if "jump" in events:
            if self._crouch_since is not None:          # the drop before a jump is its dip, not a crouch
                self._crouch_since, self._crouch_blocked = None, True
        self._crouch(frame, b, events)
        self._dodge(frame, b, events)
        self._walk(frame, b, events)
        self._look(frame, b, events)
        return events

    def _jump(self, frame, b, events):
        t, p = self.t, frame.pose
        lk, rk = p[L_KNEE], p[R_KNEE]
        norm = ((lk.y + rk.y) / 2 - b.knee_y) / b.torso_len
        asym = abs((lk.y - b.knee_y) / b.torso_len - (rk.y - b.knee_y) / b.torso_len)
        if norm < -t.knee_threshold and asym < t.jump_asymmetry and self.armed:
            events.append("jump")
            self.armed, self._jump_at = False, frame.t
        if not self.armed:
            timed_out = t.jump_rearm_timeout is not None and frame.t - self._jump_at > t.jump_rearm_timeout
            if abs(norm) < t.jump_rearm or timed_out:
                self.armed = True

    def _crouch(self, frame, b, events):
        t, p = self.t, frame.pose
        hip, knee = (p[L_HIP].y + p[R_HIP].y) / 2, (p[L_KNEE].y + p[R_KNEE].y) / 2
        self._hip.append(hip)
        self._knee.append(knee)
        combined = ((sum(self._hip) / len(self._hip) - b.hip_y) / b.torso_len
                    + (sum(self._knee) / len(self._knee) - b.knee_y) / b.torso_len) / 2
        if t.crouch_onset_delay <= 0:                   # no dip guard: crouch at once
            if combined > t.crouch_threshold and not self.crouching:
                self.crouching = True
                events.append("crouch_start")
            elif combined <= t.crouch_threshold and self.crouching:
                self.crouching = False
                events.append("crouch_end")
            return
        raw = ((hip - b.hip_y) / b.torso_len + (knee - b.knee_y) / b.torso_len) / 2
        rising = False
        if self._prev_raw is not None and frame.t > self._prev_raw[0] and t.crouch_rise_speed > 0:
            rising = (self._prev_raw[1] - raw) / (frame.t - self._prev_raw[0]) > t.crouch_rise_speed
        self._prev_raw = (frame.t, raw)
        if combined > t.crouch_threshold:
            if self.crouching or self._crouch_blocked:
                return
            if rising:                                  # pushing off: this dip is a jump
                self._crouch_since, self._crouch_blocked = None, True
            elif self._crouch_since is None:
                self._crouch_since = frame.t
            elif frame.t - self._crouch_since >= t.crouch_onset_delay:
                self._crouch_since, self.crouching = None, True
                events.append("crouch_start")
        else:
            self._crouch_since, self._crouch_blocked = None, False
            if self.crouching:
                self.crouching = False
                events.append("crouch_end")

    def _dodge(self, frame, b, events):
        t, p, now = self.t, frame.pose, frame.t
        x = (p[L_HIP].x + p[R_HIP].x) / 2
        hist = self._dodge_hist
        hist.append((now, x))
        while hist and now - hist[0][0] > t.dodge_window:
            hist.popleft()
        if len(hist) < 2 or now - self._dodge_at <= t.dodge_cooldown:
            return
        delta = (x - hist[0][1]) / b.shoulder_width
        if delta > t.dodge_threshold:
            events.append("dodge_right")
        elif delta < -t.dodge_threshold:
            events.append("dodge_left")
        if delta > t.dodge_threshold or delta < -t.dodge_threshold:
            self._dodge_at = now
            hist.clear()

    def _walk(self, frame, b, events):
        t, p, now = self.t, frame.pose, frame.t
        left = (p[L_KNEE].y - b.left_knee_y) / b.torso_len
        right = (p[R_KNEE].y - b.right_knee_y) / b.torso_len
        diff = right - left                             # > 0: the left knee is the higher one (smaller y)
        side = "left" if diff > t.alt_threshold else ("right" if diff < -t.alt_threshold else None)
        if side is not None and side != self._alt_side:
            self._alt_side = side
            self._any_step_at = now
            if self._last_leg is None:
                self._last_leg, self._last_step_at, self._confirm = side, now, 1
            elif side != self._last_leg:
                self._confirm += 1
                self._last_leg, self._last_step_at = side, now
                self._steps.append(now)
                if t.sprint_only:                       # only fast stepping counts; slower stepping is idle
                    should = self._confirm >= t.step_confirm_count and self._classify() == "sprinting"
                    if should and self.mode == "idle":
                        events.append("sprint_start")
                    elif not should and self.mode == "sprinting":
                        events.append("sprint_stop")
                    self.mode = "sprinting" if should else "idle"
                elif self.mode == "idle" and self._confirm >= t.step_confirm_count:
                    self.mode = self._classify()
                    events.append(f"{self.mode[:-3]}_start")
                elif self.mode != "idle":
                    self.mode = self._classify()
            else:
                self._last_leg, self._last_step_at, self._confirm = side, now, 1
        if now - self._last_step_at > t.max_step_interval and self.mode != "idle":
            events.append(f"{self.mode[:-3]}_stop")
            self.mode, self._confirm, self._last_leg = "idle", 0, None
            self._steps.clear()

    def _classify(self) -> str:
        fast = False
        if len(self._steps) >= 2:
            iv = sorted(self._steps[i] - self._steps[i - 1] for i in range(1, len(self._steps)))
            fast = iv[len(iv) // 2] <= self.t.sprint_max_interval
        return "sprinting" if fast or self.arm.is_sprint_arms() else "walking"

    def _look(self, frame, b, events):
        t, p = self.t, frame.pose
        lean = ((p[L_SHO].x + p[R_SHO].x) / 2 - (p[L_HIP].x + p[R_HIP].x) / 2) / b.shoulder_width - self._lean_off
        self.lean = _clamp1(lean / t.lean_max)
        turn = (p[NOSE].x - (p[L_SHO].x + p[R_SHO].x) / 2) / b.shoulder_width - self._turn_off
        pitch = (p[NOSE].y - (p[L_EAR].y + p[R_EAR].y) / 2) / b.torso_len - self._pitch_off
        self.head_turn = _clamp1(turn / t.turn_max)
        self.head_pitch = _clamp1(-pitch / t.pitch_max)          # + = looking up
        direction = 1 if turn > t.turn_deadzone else (-1 if turn < -t.turn_deadzone else 0)
        if direction != self._turn_dir and direction:
            events.append("turn_right_start" if direction > 0 else "turn_left_start")
        self._turn_dir = direction


# =====================================================================================================
# Hands (Layer 3): gestures (built-in + the ones you record), finger count, pointing, two-hand hold
#
#   hands = Hands(custom=load_gestures(["claw"]))
#   events = hands.update(frame)          e.g. "Right.Closed_Fist", "Left.claw", "Left.fingers:3", "Right.point:up"
#   hands.gesture["Left"]                 label held right now (or None)       hands.fingers["Left"]   0-5 / None
#   hands.pointing["Right"]               "up" "down" "left" "right" / None
#   hold = HoldBoth("Open_Palm", 1.5);  hold.update(hands, frame.t) -> True once, when both hands held the pose
#
# Hand labels are the player's own hands in the mirrored image, exactly as the legacy scripts used them.
# =====================================================================================================

GESTURES = ("Closed_Fist", "Open_Palm", "Pointing_Up", "Thumb_Down", "Thumb_Up", "Victory", "ILoveYou")
GESTURES_DIR = ROOT / "gestures"
CUSTOM_NAME_RE = r"[a-z][a-z0-9_]{1,23}"
IGNORED_LABELS = frozenset({"None", "none"})

# --- fingers and pointing (from one hand's 21 landmarks) ---------------------------------------------
_TIPS = {"index": 8, "middle": 12, "ring": 16, "pinky": 20}
_PIPS = {"index": 6, "middle": 10, "ring": 14, "pinky": 18}


def count_fingers(hand) -> int:
    """0-5. Index..pinky: tip above its middle joint. The thumb only decides 4 vs 5 (the least reliable part)."""
    count = sum(1 for f in _TIPS if hand[_TIPS[f]].y < hand[_PIPS[f]].y)
    if count == 4:
        tip, ip, mcp = hand[4], hand[3], hand[5]
        if math.hypot(tip.x - mcp.x, tip.y - mcp.y) > math.hypot(ip.x - mcp.x, ip.y - mcp.y) * 1.2:
            count = 5
    return count


def point_direction(hand) -> Optional[str]:
    """"up" / "down" / "left" / "right" when the index finger is out and the other three are curled, else None."""
    out = hand[8].y < hand[6].y
    curled = all(hand[_TIPS[f]].y > hand[_PIPS[f]].y for f in ("middle", "ring", "pinky"))
    if not (out and curled):
        return None
    dx, dy = hand[8].x - hand[5].x, hand[8].y - hand[5].y
    if abs(dx) > abs(dy):
        return "right" if dx > 0 else "left"
    return "up" if dy < 0 else "down"


# --- recorded (custom) gestures --------------------------------------------------------------------------
# A recorded gesture is ~60 snapshots of the 21 hand points taken while you hold the pose. Each snapshot is moved
# so the wrist is at 0,0 and scaled so wrist -> middle knuckle = 1 ("palm lengths"), so where your hand is and how
# far from the camera it is don't matter. A left hand is mirrored, so a gesture recorded with one hand works with
# the other. Orientation is kept (a claw facing the camera is not a claw facing down). A live hand matches when its
# nearest snapshot is within the gesture's limit (how much your own snapshots wobbled, times Strict/Normal/Loose).
# Distance is measured finger by finger and the worst finger counts: the palm and knuckles look alike in every pose,
# so averaging over the whole hand let a fist or a thumbs-up pass for a claw. A recorded gesture also remembers which
# built-in gesture (if any) MediaPipe saw while it was recorded ("looks_like"); a different built-in that MediaPipe
# is sure about wins over it. Stored as gestures/<name>.json: numbers and a label only, never pictures or code.

Z_WEIGHT = 0.5                           # MediaPipe's hand depth is noisy: count it half
MAX_SAMPLES, MIN_SAMPLES = 120, 15
TOLERANCE = {"strict": 0.75, "normal": 1.0, "loose": 1.35}
CUSTOM_SCORE = 0.9                       # the confidence a custom match reports
FINGER_POINTS = ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))
LIMIT_MIN, LIMIT_MAX = 0.16, 0.28        # palm lengths, for the worst finger (one finger bent the other way ~0.35+)
BEND_MARGIN = 45.0                       # degrees a live finger may bend more/less than every snapshot (normal tolerance)
BUILTIN_BEATS_CUSTOM = 0.8               # a built-in this sure (and not what the recording looked like) wins
_UNKNOWN = object()


class GestureError(ValueError):
    pass


def check_gesture_name(name) -> str:
    if not isinstance(name, str) or not re.fullmatch(CUSTOM_NAME_RE, name):
        raise GestureError("a gesture name is 2-24 lower-case letters, digits or _ and starts with a letter")
    if name in {g.lower() for g in GESTURES} | {"none"}:
        raise GestureError(f"'{name}' is the name of a built-in gesture")
    return name


def hand_features(landmarks, label: str):
    """21 landmarks -> (21, 3) array in palm lengths (position/size independent), or None if unusable."""
    pts = np.array([[l.x, l.y, l.z * Z_WEIGHT] for l in landmarks], dtype=float)
    if pts.shape != (21, 3):
        return None
    pts -= pts[0]
    scale = float(np.linalg.norm(pts[9, :2]))
    if scale < 1e-6:
        return None
    pts /= scale
    if label == "Left":
        pts[:, 0] = -pts[:, 0]
    return pts


def _dists(sample, samples):
    """For each snapshot: how far its worst finger is from `sample` (the mean point distance of that finger)."""
    d = np.linalg.norm(samples - sample, axis=-1)                                   # (..., 21)
    return np.max(np.stack([d[..., list(f)].mean(axis=-1) for f in FINGER_POINTS], axis=-1), axis=-1)


def finger_bends(feat) -> np.ndarray:
    """(..., 21, 3) hand features -> (..., 5) how bent each finger is (thumb..pinky), in degrees: the turns along
    wrist -> knuckle -> joints -> tip, with depth at full weight. A claw and an open hand can look alike from the
    front (the fingers curl towards the camera); their bends are far apart (~155 vs ~15 degrees)."""
    p = np.array(feat, dtype=float)
    p[..., 2] /= Z_WEIGHT
    out = []
    for f in FINGER_POINTS:
        v = np.diff(p[..., (0,) + f, :], axis=-2)
        v /= np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9
        cos = np.clip((v[..., :-1, :] * v[..., 1:, :]).sum(axis=-1), -1.0, 1.0)
        out.append(np.degrees(np.arccos(cos)).sum(axis=-1))
    return np.stack(out, axis=-1)


def _threshold(samples) -> float:
    """The line a live hand must be inside: how much the recorded snapshots wobbled, plus room for a live camera."""
    spread = float(np.percentile(_dists(samples.mean(axis=0), samples), 90))
    return min(LIMIT_MAX, max(LIMIT_MIN, spread * 1.5 + 0.08))


class CustomGesture:
    def __init__(self, name, samples, threshold=None, tolerance="normal", looks_like=_UNKNOWN):
        self.name = check_gesture_name(name)
        self.samples = np.asarray(samples, dtype=float).reshape(-1, 21, 3)
        self.threshold = _threshold(self.samples)            # always from the snapshots (older files used another measure)
        self.tolerance = tolerance if tolerance in TOLERANCE else "normal"
        self.looks_like_known = looks_like is not _UNKNOWN   # files from before this was recorded don't know
        self.looks_like = None if looks_like is _UNKNOWN else looks_like
        bends = finger_bends(self.samples)
        self.bend_lo, self.bend_hi = bends.min(axis=0), bends.max(axis=0)

    @property
    def limit(self) -> float:
        return self.threshold * TOLERANCE[self.tolerance]

    def nearest(self, feat) -> float:
        return float(_dists(feat, self.samples).min())

    def bends_fit(self, feat) -> bool:
        """Every finger bent about as much as in the snapshots (catches what the outline alone misses)."""
        b, m = finger_bends(feat), BEND_MARGIN * TOLERANCE[self.tolerance]
        return bool(np.all((b >= self.bend_lo - m) & (b <= self.bend_hi + m)))

    def to_json(self) -> dict:
        d = {"schema": 1, "name": self.name, "tolerance": self.tolerance, "threshold": round(self.threshold, 4),
             "created": time.strftime("%Y-%m-%d"),
             "samples": [[round(v, 4) for v in s.reshape(-1)] for s in self.samples]}
        if self.looks_like_known:
            d["looks_like"] = self.looks_like
        return d

    @classmethod
    def from_json(cls, d) -> "CustomGesture":
        ok = (isinstance(d, dict) and d.get("schema") == 1 and isinstance(d.get("samples"), list) and d["samples"]
              and all(isinstance(s, list) and len(s) == 63 and all(isinstance(v, (int, float)) for v in s)
                      for s in d["samples"])
              and isinstance(d.get("threshold"), (int, float)) and 0 < d["threshold"] < 2)
        if not ok:
            raise GestureError("not a valid recorded-gesture file")
        looks = d.get("looks_like", _UNKNOWN)
        if looks is not _UNKNOWN and looks not in GESTURES:
            looks = None
        return cls(d.get("name"), d["samples"], d["threshold"], d.get("tolerance", "normal"), looks)


def build_gesture(name, feats, tolerance="normal", existing: Optional[CustomGesture] = None,
                  seen: Optional[list] = None) -> CustomGesture:
    """A gesture from a list of snapshots (or ``existing`` plus more snapshots, to teach it another angle).
    ``seen``: the built-in gesture MediaPipe named for each snapshot (or None), to remember what it looks like."""
    labels = list(seen) if seen is not None else [None] * len(feats)
    pairs = [(f, l) for f, l in zip(feats, labels) if f is not None]
    if len(pairs) < MIN_SAMPLES:
        raise GestureError("your hand wasn't seen clearly enough - keep it in view, facing the camera, and try again")
    samples = np.stack([f for f, _ in pairs])
    looks = _UNKNOWN
    if seen is not None:
        named = [l for _, l in pairs if l in GESTURES]
        top = max(set(named), key=named.count) if named else None
        looks = top if top and named.count(top) >= len(pairs) / 2 else None
    if existing is not None:
        samples = np.concatenate([existing.samples, samples])
        tolerance = existing.tolerance
        if looks is _UNKNOWN and existing.looks_like_known:
            looks = existing.looks_like
    if len(samples) > MAX_SAMPLES:
        samples = samples[np.linspace(0, len(samples) - 1, MAX_SAMPLES).round().astype(int)]
    return CustomGesture(name, samples, None, tolerance, looks)


class GestureStore:
    """gestures/<name>.json"""

    def __init__(self, folder=None):
        self.folder = Path(folder) if folder else GESTURES_DIR

    def path(self, name) -> Path:
        return self.folder / f"{check_gesture_name(name)}.json"

    def names(self) -> list:
        if not self.folder.is_dir():
            return []
        return sorted(p.stem for p in self.folder.glob("*.json") if re.fullmatch(CUSTOM_NAME_RE, p.stem))

    def load(self, name) -> CustomGesture:
        try:
            g = CustomGesture.from_json(json.loads(self.path(name).read_text(encoding="utf-8")))
        except OSError:
            raise GestureError(f"no recorded gesture called '{name}'") from None
        except ValueError as e:
            raise GestureError(f"the gesture file for '{name}' is damaged ({e})") from None
        if g.name != name:
            raise GestureError(f"the gesture file for '{name}' is damaged")
        return g

    def save(self, g: CustomGesture):
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.path(g.name)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(g.to_json()), encoding="utf-8")
        os.replace(tmp, path)

    def delete(self, name) -> bool:
        path = self.path(name)
        if path.is_file():
            path.unlink()
            return True
        return False


def load_gestures(names, store: Optional[GestureStore] = None) -> dict:
    """{name: CustomGesture} for the recorded gestures a script needs. Raises GestureError listing missing ones."""
    store, found, missing = store or GestureStore(), {}, []
    for n in names:
        try:
            found[n] = store.load(n)
        except GestureError:
            missing.append(n)
    if missing:
        raise GestureError("missing recorded gesture(s): " + ", ".join(missing) +
                           "  -> record each with:  python ukiyo_core.py --record-gesture NAME")
    return found


# --- triggers (time is always passed in: frame.t) ---------------------------------------------------------


class HoldBoth:
    """Fires once when BOTH hands show ``label`` continuously for ``seconds`` (calibrate / quit gestures).
    A cooldown after firing stops the held pose firing again at once. progress(now) is 0..1 for on-screen feedback."""

    def __init__(self, label: str, seconds: float, cooldown: float = 2.0):
        self.label, self.seconds, self.cooldown = label, seconds, cooldown
        self._start: Optional[float] = None
        self._until = float("-inf")

    def progress(self, now: float) -> float:
        return 0.0 if self._start is None else min(1.0, (now - self._start) / self.seconds)

    def update(self, hands: "Hands", now: float) -> bool:
        both = hands.gesture["Left"] == self.label and hands.gesture["Right"] == self.label
        if now < self._until or not both:
            self._start = None
            return False
        if self._start is None:
            self._start = now
            return False
        if now - self._start >= self.seconds:
            self._start, self._until = None, now + self.cooldown
            return True
        return False


class _FingerChange:
    """Fires the new count when a hand's finger count settles on a new non-zero value (held 2 frames)."""

    def __init__(self, confirm: int = 2):
        self.confirm, self.stable, self.cand, self.n = confirm, 0, None, 0

    def update(self, count):
        self.n = self.n + 1 if count == self.cand else 1
        self.cand = count
        fired = None
        if self.n >= self.confirm:
            if count != self.stable and count >= 1:
                fired = count
            self.stable = count
        return fired


class _PointChange:
    """Fires the direction once per distinct pointing gesture, with a cooldown."""

    def __init__(self, cooldown: float = 0.6):
        self.last, self.cooldown, self.fired_at = None, cooldown, float("-inf")

    def update(self, direction, now):
        fired = None
        if direction is not None and direction != self.last and now - self.fired_at > self.cooldown:
            fired, self.fired_at = direction, now
        self.last = direction
        return fired


class _Debounce:
    """Minecraft-style steadier gestures: a label must be seen 3 frames in a row to start and missing 3 to end,
    with a confidence band (enter 0.65 / stay 0.45) so a slightly weaker score doesn't drop it."""
    ENTER, EXIT, CONFIRM, RELEASE = 0.65, 0.45, 3, 3

    def __init__(self):
        self.active = {"Left": None, "Right": None}
        self.cand = {"Left": None, "Right": None}
        self.cand_n = {"Left": 0, "Right": 0}
        self.absent = {"Left": 0, "Right": 0}

    def step(self, side, observed):
        if observed == self.active[side]:
            self.absent[side], self.cand[side], self.cand_n[side] = 0, None, 0
        elif observed is not None:
            self.cand_n[side] = self.cand_n[side] + 1 if self.cand[side] == observed else 1
            self.cand[side] = observed
            if self.cand_n[side] >= self.CONFIRM:
                self.active[side], self.cand[side], self.cand_n[side], self.absent[side] = observed, None, 0, 0
        else:
            self.cand[side], self.cand_n[side] = None, 0
            if self.active[side] is not None:
                self.absent[side] += 1
                if self.absent[side] >= self.RELEASE:
                    self.active[side], self.absent[side] = None, 0
        return self.active[side]


class Hands:
    """Everything about the hands for one Frame. Feed every frame (even with no hands in it): hands.update(frame)."""

    def __init__(self, custom: Optional[dict] = None, min_confidence: float = 0.6, debounce: bool = False):
        self.custom = custom or {}                    # name -> CustomGesture (checked before the built-in ones)
        self.min_confidence = min_confidence
        self._debounce = _Debounce() if debounce else None
        sides = ("Left", "Right")
        self.gesture = {s: None for s in sides}       # label held right now
        self.fingers = {s: None for s in sides}       # 0-5 for a visible hand, else None
        self.pointing = {s: None for s in sides}
        self.landmarks = {s: None for s in sides}
        self.custom_match = {s: None for s in sides}  # (name, percent) while a recorded gesture matches
        self._prev = {s: None for s in sides}
        self._finger = {s: _FingerChange() for s in sides}
        self._point = {s: _PointChange() for s in sides}

    def update(self, frame: Frame) -> list:
        sides = ("Left", "Right")
        seen, observed = {}, {s: None for s in sides}
        self.custom_match = {s: None for s in sides}
        for hand in frame.hands:
            seen[hand.label] = hand
            label, score = hand.gesture, hand.gesture_score
            match = self.recorded_match(hand)
            if match:
                label, score = match[0], CUSTOM_SCORE
                self.custom_match[hand.label] = match
            if self._debounce is not None:
                active = self._debounce.active[hand.label]
                ok = label is not None and label not in IGNORED_LABELS and (
                    score >= _Debounce.ENTER or (label == active and score >= _Debounce.EXIT))
            else:
                ok = label is not None and label not in IGNORED_LABELS and score >= self.min_confidence
            if ok:
                observed[hand.label] = label
        events = []
        for s in sides:
            label = self._debounce.step(s, observed[s]) if self._debounce is not None else observed[s]
            self.gesture[s] = label
            if label is not None and label != self._prev[s]:
                events.append(f"{s}.{label}")
            self._prev[s] = label
            hand = seen.get(s)
            self.landmarks[s] = hand.landmarks if hand else None
            self.fingers[s] = count_fingers(hand.landmarks) if hand else None
            self.pointing[s] = point_direction(hand.landmarks) if hand else None
            n = self._finger[s].update(self.fingers[s] or 0)
            if n is not None:
                events.append(f"{s}.fingers:{n}")
            d = self._point[s].update(self.pointing[s], frame.t)
            if d is not None:
                events.append(f"{s}.point:{d}")
        return events

    def recorded_match(self, hand) -> Optional[tuple]:
        """The recorded gesture this one hand is making -> (name, percent match), or None."""
        if not self.custom:
            return None
        name, pct = self._match(hand)
        if name is None or self._builtin_wins(hand, self.custom[name]):
            return None
        return name, pct

    def _match(self, hand):
        """Closest recorded gesture within its limit -> (name, percent match), or (None, 0)."""
        feat = hand_features(hand.landmarks, hand.label)
        if feat is None:
            return None, 0
        best, best_r = None, None
        for name, g in self.custom.items():
            r = g.nearest(feat) / g.limit
            if r <= 1.0 and (best_r is None or r < best_r) and g.bends_fit(feat):
                best, best_r = name, r
        return (best, int(round(100 * (1 - best_r)))) if best else (None, 0)

    @staticmethod
    def _builtin_wins(hand, g) -> bool:
        """MediaPipe is sure it sees a built-in gesture this recording didn't look like: trust MediaPipe."""
        return (g.looks_like_known and hand.gesture in GESTURES and hand.gesture != g.looks_like
                and (hand.gesture_score or 0) >= BUILTIN_BEATS_CUSTOM)

    def score(self, hand, name: str) -> Optional[int]:
        """How closely a hand matches one recorded gesture, 0-100 (even below the line; None if unusable)."""
        g = self.custom.get(name)
        feat = hand_features(hand.landmarks, hand.label) if g else None
        if feat is None:
            return None
        return max(0, int(round(100 * (1 - g.nearest(feat) / g.limit)))) if g.bends_fit(feat) else 0


# =====================================================================================================
# Toolbox (Layer 4): small building blocks for writing a game's own moves (a sword swing, a punch, an aim pose).
#
#   body.above("left_wrist", "nose")          True/False        body.below(a, b)
#   body.distance("right_wrist", "right_ear") in torso lengths  body.angle("left_shoulder", "left_elbow", "left_wrist")
#   body.speed("right_wrist")                 torso lengths per second (moving fast ~ 9)
#   body.offset(a, b)                         (dx, dy) of a relative to b, in torso lengths
#   Held(0.15)   true only after the condition has been true this long      Rising()    true once when it turns on
#   Cooldown(0.4) don't fire again for this long
#
# Point names: any key of POSE ("right_wrist", "nose", ...) or a midpoint: shoulders hips ears eyes elbows wrists
# knees ankles. Distances are in torso lengths (your calibrated shoulder-to-hip length), so they don't depend on how
# far you stand from the camera. y grows DOWNWARD in the image: "above" means a smaller y.
# =====================================================================================================

_MIDPOINTS = {"shoulders": ("left_shoulder", "right_shoulder"), "hips": ("left_hip", "right_hip"),
              "ears": ("left_ear", "right_ear"), "eyes": ("left_eye", "right_eye"),
              "elbows": ("left_elbow", "right_elbow"), "wrists": ("left_wrist", "right_wrist"),
              "knees": ("left_knee", "right_knee"), "ankles": ("left_ankle", "right_ankle")}


class Body:
    """The newest pose with helpers for writing moves. The engine calls update(frame) every frame, calibrate() when you
    calibrate, and attaches .moves and .hands, so a script's per-frame function gets everything in one object."""

    def __init__(self, moves: Optional["Moves"] = None, hands: Optional["Hands"] = None):
        self.frame: Optional[Frame] = None
        self.t = 0.0                                  # time of the newest frame (seconds)
        self.moves, self.hands = moves, hands
        self._torso: Optional[float] = None           # calibrated torso length
        self._hist: dict = {}                         # point name -> deque of (t, x, y), kept once speed() asks

    @property
    def visible(self) -> bool:
        return bool(self.frame and self.frame.pose)

    def calibrate(self, baseline: Baseline):
        self._torso = baseline.torso_len
        for h in self._hist.values():
            h.clear()

    def update(self, frame: Frame):
        self.frame, self.t = frame, frame.t
        if frame.pose:
            for name, hist in self._hist.items():
                x, y = self.xy(name)
                hist.append((frame.t, x, y))
                while hist and frame.t - hist[0][0] > 1.0:
                    hist.popleft()

    @property
    def scale(self) -> float:
        """One torso length in image units: the calibrated one, else measured from the current pose."""
        if self._torso:
            return self._torso
        if self.visible:
            p = self.frame.pose
            return abs((p[L_HIP].y + p[R_HIP].y) / 2 - (p[L_SHO].y + p[R_SHO].y) / 2) or 1.0
        return 1.0

    # -- points ----------------------------------------------------------------------------------------
    def point(self, name: str) -> Landmark:
        if name in POSE:
            return self.frame.pose[POSE[name]]
        if name in _MIDPOINTS:
            a, b = (self.frame.pose[POSE[n]] for n in _MIDPOINTS[name])
            return Landmark((a.x + b.x) / 2, (a.y + b.y) / 2, (a.z + b.z) / 2, min(a.visibility, b.visibility))
        raise KeyError(f"unknown body point {name!r}; use one of: {', '.join(list(POSE) + list(_MIDPOINTS))}")

    def xy(self, name: str) -> tuple:
        p = self.point(name)
        return p.x, p.y

    # -- measurements (all safe to call when no body is visible: they return False / 0) ------------------
    def above(self, a: str, b: str, margin: float = 0.0) -> bool:
        """a is higher than b by more than `margin` torso lengths."""
        return self.visible and self.point(a).y < self.point(b).y - margin * self.scale

    def below(self, a: str, b: str, margin: float = 0.0) -> bool:
        return self.visible and self.point(a).y > self.point(b).y + margin * self.scale

    def offset(self, a: str, b: str) -> tuple:
        """(dx, dy) of a relative to b in torso lengths. dx > 0: a is to the right in the image; dy > 0: a is lower."""
        if not self.visible:
            return 0.0, 0.0
        pa, pb, s = self.point(a), self.point(b), self.scale
        return (pa.x - pb.x) / s, (pa.y - pb.y) / s

    def distance(self, a: str, b: str) -> float:
        """Straight-line distance between two points, in torso lengths (inf if no body is visible)."""
        if not self.visible:
            return float("inf")
        pa, pb = self.point(a), self.point(b)
        return math.hypot(pa.x - pb.x, pa.y - pb.y) / self.scale

    def angle(self, a: str, b: str, c: str) -> float:
        """The angle at b between a and c, in degrees (an arm held straight = 180, elbow bent at a right angle = 90)."""
        if not self.visible:
            return 0.0
        pa, pb, pc = self.point(a), self.point(b), self.point(c)
        v1, v2 = (pa.x - pb.x, pa.y - pb.y), (pc.x - pb.x, pc.y - pb.y)
        n = math.hypot(*v1) * math.hypot(*v2)
        if n < 1e-9:
            return 0.0
        return math.degrees(math.acos(max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / n))))

    def speed(self, name: str, window: float = 0.15) -> float:
        """How fast a point has moved over the last `window` seconds, in torso lengths per second.
        The first call for a point starts watching it, so it reads 0 until a few frames have passed."""
        if name not in self._hist:
            self._hist[name] = deque()
            if self.visible:
                x, y = self.xy(name)                  # also rejects an unknown name
                self._hist[name].append((self.t, x, y))
            elif name not in POSE and name not in _MIDPOINTS:
                raise KeyError(f"unknown body point {name!r}")
            return 0.0
        hist = [s for s in self._hist[name] if self.t - s[0] <= window]
        if len(hist) < 2 or not self.visible:
            return 0.0
        (t0, x0, y0), (t1, x1, y1) = hist[0], hist[-1]
        return (math.hypot(x1 - x0, y1 - y0) / self.scale) / (t1 - t0) if t1 > t0 else 0.0


class Held:
    """True only once a condition has been true continuously for `seconds` (and for as long as it stays true)."""

    def __init__(self, seconds: float):
        self.seconds, self._since = seconds, None

    def update(self, condition: bool, now: float) -> bool:
        if not condition:
            self._since = None
            return False
        if self._since is None:
            self._since = now
        return now - self._since >= self.seconds


class Cooldown:
    """Stops something firing again for `seconds`.   if cd.fire(body.t): press(...)"""

    def __init__(self, seconds: float):
        self.seconds, self._at = seconds, float("-inf")

    def ready(self, now: float) -> bool:
        return now - self._at >= self.seconds

    def fire(self, now: float) -> bool:
        """True (and starts the cooldown) if it is ready, else False."""
        if self.ready(now):
            self._at = now
            return True
        return False


class Rising:
    """True for one frame when a condition goes from False to True."""

    def __init__(self):
        self._prev = False

    def update(self, condition: bool) -> bool:
        fired = bool(condition) and not self._prev
        self._prev = bool(condition)
        return fired


# =====================================================================================================
# Outputs (Layer 5): where a move's input goes. All three share one rule: they never crash the game loop; a missing
# backend or driver turns the output into a no-op with ONE clear message (see .available / .error).
#
#   KeyboardMouse()   keys + mouse (pydirectinput):   key_down/key_up/tap(key)  mouse_move(dx, dy)  mouse_down/up/tap(btn)  wheel(n)
#   Gamepad()         virtual Xbox pad (vgamepad):    button_down/up/tap("A")  set_stick("left", x, y)  set_trigger("right", 0..1)
#   Network()         UDP JSON to Godot & co:         send({...})   (the full state every frame; robust to lost packets)
#
# Every output has release_all(): lets go of every key / button / stick / trigger it is holding. The engine calls it
# when a game stops, the quit gesture fires, or a script crashes, so nothing is left held down.
# Hard-won rules: pydirectinput PAUSE = 0 (its default caps you at ~6-10 fps), and a tap must be HELD ~70 ms (on a
# timer, never blocking) or games miss it.
# =====================================================================================================

TAP_SECONDS = 0.07
WHEEL_DELTA = 120                       # one wheel notch, as Windows counts it


class Timers:
    """Runs delayed actions (a tap's release) on a background timer."""

    def call_later(self, delay: float, fn):
        t = threading.Timer(delay, fn)
        t.daemon = True
        t.start()


class ManualTimers:
    """Virtual-time timers for tests and replay: delayed actions run when advance(t) reaches them."""

    def __init__(self):
        self.now, self._pending = 0.0, []

    def call_later(self, delay: float, fn):
        self._pending.append((self.now + delay, fn))

    def advance(self, t: float):
        self.now = t
        due = sorted((p for p in self._pending if p[0] <= t), key=lambda p: p[0])
        self._pending = [p for p in self._pending if p[0] > t]
        for _, fn in due:
            fn()


class Output:
    available = True
    error: Optional[str] = None

    def __init__(self):
        self._warned = set()

    def _warn(self, message: str):
        if message not in self._warned:
            self._warned.add(message)
            print(f"[output] {message}")

    def _fail(self, message: str):
        self.available, self.error = False, message
        self._warn(message)

    def begin_frame(self):
        """A frame's writes start (a backend may hold them back and send them together)."""

    def end_frame(self):
        """A frame's writes are done: send anything held back."""

    def release_all(self):
        """Let go of everything held."""

    def close(self):
        self.release_all()


def _import_backend(name: str):
    try:
        return __import__(name)
    except ImportError:
        return None


def valid_key(key: str) -> bool:
    """True if `key` is a key name the keyboard output understands ("w", "space", "shift", "f5", ...)."""
    di = _import_backend("pydirectinput")
    return di is None or key in getattr(di, "KEYBOARD_MAPPING", {key: 0})


def _send_wheel(notches: int):
    """Mouse wheel through Windows' SendInput (pydirectinput has no wheel). Positive = up / away from you."""
    if sys.platform != "win32":
        return
    import ctypes
    from ctypes import wintypes

    class MOUSEINPUT(ctypes.Structure):
        _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("mouseData", wintypes.DWORD),
                    ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_size_t)]

    class INPUT(ctypes.Structure):
        class _U(ctypes.Union):
            _fields_ = [("mi", MOUSEINPUT), ("_pad", ctypes.c_byte * 32)]      # pad to the largest member
        _anonymous_ = ("u",)
        _fields_ = [("type", wintypes.DWORD), ("u", _U)]

    inp = INPUT(type=0)
    inp.mi = MOUSEINPUT(0, 0, ctypes.c_uint32(notches * WHEEL_DELTA).value, 0x0800, 0, 0)
    ctypes.windll.user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))


class KeyboardMouse(Output):
    kind = "keyboard"

    def __init__(self, timers=None, backend=None):
        super().__init__()
        self.timers = timers or Timers()
        self._keys, self._buttons = set(), set()                # what is held down right now
        self._di = backend or _import_backend("pydirectinput")
        if self._di is None:
            self._fail("keyboard/mouse backend not installed (pip install pydirectinput) - no input will be sent")
        else:
            self._di.FAILSAFE = False        # small relative moves must not trip the corner failsafe
            self._di.PAUSE = 0

    def _call(self, fn, *a, **k):
        if self._di is None:
            return
        try:
            fn(*a, **k)
        except Exception as e:               # a bad key name must not stop the game loop
            self._warn(f"keyboard/mouse: {e}")

    def key_down(self, key):
        if key is not None and self._di is not None:
            self._keys.add(key)
            self._call(self._di.keyDown, key)

    def key_up(self, key):
        if key is not None and self._di is not None:
            self._keys.discard(key)
            self._call(self._di.keyUp, key)

    def tap(self, key, hold=TAP_SECONDS):
        """Press now, release after `hold` seconds (never blocks)."""
        if key is None or self._di is None:
            return
        self.key_down(key)
        self.timers.call_later(hold, lambda: self.key_up(key))

    def mouse_move(self, dx, dy=0):
        if self._di is not None and (int(dx) or int(dy)):
            self._call(self._di.moveRel, int(dx), int(dy), relative=True)

    def mouse_down(self, button="left"):
        if self._di is not None:
            self._buttons.add(button)
            self._call(self._di.mouseDown, button=button)

    def mouse_up(self, button="left"):
        if self._di is not None:
            self._buttons.discard(button)
            self._call(self._di.mouseUp, button=button)

    def mouse_tap(self, button="left", hold=TAP_SECONDS):
        if self._di is None:
            return
        self.mouse_down(button)
        self.timers.call_later(hold, lambda: self.mouse_up(button))

    def wheel(self, notches: int):
        """Turn the mouse wheel by whole notches (positive = up / away from you)."""
        if self._di is not None and notches:
            self._call(getattr(self._di, "scroll", None) or _send_wheel, int(notches))

    def release_all(self):
        for key in list(self._keys):
            self.key_up(key)
        for button in list(self._buttons):
            self.mouse_up(button)


GAMEPAD_BUTTONS = {
    "A": "XUSB_GAMEPAD_A", "B": "XUSB_GAMEPAD_B", "X": "XUSB_GAMEPAD_X", "Y": "XUSB_GAMEPAD_Y",
    "LB": "XUSB_GAMEPAD_LEFT_SHOULDER", "RB": "XUSB_GAMEPAD_RIGHT_SHOULDER",
    "L3": "XUSB_GAMEPAD_LEFT_THUMB", "R3": "XUSB_GAMEPAD_RIGHT_THUMB",
    "BACK": "XUSB_GAMEPAD_BACK", "START": "XUSB_GAMEPAD_START",
    "DPAD_UP": "XUSB_GAMEPAD_DPAD_UP", "DPAD_DOWN": "XUSB_GAMEPAD_DPAD_DOWN",
    "DPAD_LEFT": "XUSB_GAMEPAD_DPAD_LEFT", "DPAD_RIGHT": "XUSB_GAMEPAD_DPAD_RIGHT",
}


class Gamepad(Output):
    kind = "controller"

    """A virtual Xbox 360 pad. Swappable: nothing outside this class knows about the driver package.

    Writes are sent to the driver once per frame (begin_frame / end_frame), and a write that changes nothing (same
    stick position, button already down) is skipped. A delayed release from a timer thread is sent at once, so a
    tap still lasts its ~70 ms. We never bundle a driver installer: if the driver is missing the pad is a no-op
    with a clear message."""

    def __init__(self, timers=None, backend=None):
        super().__init__()
        self.timers = timers or Timers()
        self._lock = threading.Lock()
        self._last: dict = {}                       # channel -> last value written
        self._pressed: set = set()
        self._batch_thread = None                   # the thread inside begin_frame / end_frame
        self._dirty = False
        self._vg = self._pad = None
        if backend is not None:                     # tests: backend = (module-like with XUSB_BUTTON, pad)
            self._vg, self._pad = backend
            return
        try:
            import vgamepad as vg
            self._pad = vg.VX360Gamepad()
            self._vg = vg
        except ImportError:
            self._fail("gamepad driver not installed (python package 'vgamepad' missing) - gamepad input will NOT be sent")
        except Exception as e:                      # driver missing / not running
            self._fail(f"gamepad driver not installed or not running ({e}) - gamepad input will NOT be sent")

    def begin_frame(self):
        self._batch_thread = threading.get_ident()

    def end_frame(self):
        with self._lock:
            self._batch_thread = None
            if self._dirty and self.available:
                self._send()
            self._dirty = False

    def _send(self):
        try:
            self._pad.update()
        except Exception as e:
            self._warn(f"gamepad: {e}")

    def _do(self, fn):
        if not self.available:
            return
        with self._lock:
            try:
                fn()
            except Exception as e:
                self._warn(f"gamepad: {e}")
                return
            if self._batch_thread == threading.get_ident():
                self._dirty = True                  # sent once, at end_frame
            else:
                self._send()

    def _changed(self, channel, value) -> bool:
        if self._last.get(channel) == value:
            return False
        self._last[channel] = value
        return True

    def _button(self, name):
        if name not in GAMEPAD_BUTTONS:
            raise ValueError(f"unknown gamepad button {name!r}; use one of: {', '.join(GAMEPAD_BUTTONS)}")
        return getattr(self._vg.XUSB_BUTTON, GAMEPAD_BUTTONS[name])

    def set_stick(self, side: str, x: float = 0.0, y: float = 0.0):
        """side "left" / "right"; x, y from -1 to 1 (y = +1 is up / forward)."""
        x, y = _clamp1(x), _clamp1(y)
        if self.available and self._changed(side + "_stick", (x, y)):
            fn = self._pad.left_joystick_float if side == "left" else self._pad.right_joystick_float
            self._do(lambda: fn(x_value_float=x, y_value_float=y))

    def set_trigger(self, side: str, value: float):
        """side "left" (LT) / "right" (RT); value 0 to 1."""
        value = max(0.0, min(1.0, value))
        if self.available and self._changed(side + "_trigger", value):
            fn = self._pad.left_trigger_float if side == "left" else self._pad.right_trigger_float
            self._do(lambda: fn(value_float=value))

    def button_down(self, name: str):
        if self.available and name not in self._pressed:
            button = self._button(name)
            self._pressed.add(name)
            self._do(lambda: self._pad.press_button(button=button))

    def button_up(self, name: str):
        if self.available and name in self._pressed:
            button = self._button(name)
            self._pressed.discard(name)
            self._do(lambda: self._pad.release_button(button=button))

    def tap(self, name: str, hold=TAP_SECONDS):
        if self.available:
            self.button_down(name)
            self.timers.call_later(hold, lambda: self.button_up(name))

    def release_all(self):
        if not self.available:
            return
        for name in list(self._pressed):
            self.button_up(name)
        self.set_stick("left", 0.0, 0.0)
        self.set_stick("right", 0.0, 0.0)
        self.set_trigger("left", 0.0)
        self.set_trigger("right", 0.0)


class Network(Output):
    kind = "network"

    """The full state as JSON over UDP, every frame (the Godot runner listens on 127.0.0.1:5005).
    Full state rather than changes, so a lost packet is corrected by the next one."""

    def __init__(self, host: str = "127.0.0.1", port: int = 5005):
        super().__init__()
        import socket
        self.addr = (host, port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def send(self, state: dict):
        try:
            self.sock.sendto(json.dumps(state).encode("utf-8"), self.addr)
        except Exception as e:
            self._warn(f"network send failed: {e}")

    def close(self):
        self.sock.close()


def check_outputs() -> dict:
    """{"keyboard": (ok, message), "gamepad": (ok, message)} - what this PC can do. Never raises."""
    kb = _import_backend("pydirectinput") is not None
    pad = Gamepad()
    res = {"keyboard": (kb, "keyboard/mouse OK" if kb else "keyboard/mouse backend not installed (pip install pydirectinput)"),
           "gamepad": (pad.available, "gamepad driver OK" if pad.available else pad.error)}
    pad.close()
    return res


class DryRun(Output):
    """Pretends to be the game's output and only prints what it would press: for trying a script without the game
    (python ukiyo_core.py --try my_game.py) and for --check. Sticks, mouse moves and packets are not printed every
    frame; presses, holds and changed network fields are."""

    def __init__(self, kind: str = "keyboard", echo: bool = True):
        super().__init__()
        self.kind, self.echo, self._last_packet = kind, echo, {}
        self.calls: list = []

    def _say(self, *what):
        self.calls.append(what)
        if self.echo:
            print("[dry run] " + " ".join(str(w) for w in what), flush=True)

    def tap(self, target, hold=None): self._say("tap", target)
    def key_down(self, key): self._say("hold", key)
    def key_up(self, key): self._say("let go", key)
    def button_down(self, button): self._say("hold", button)
    def button_up(self, button): self._say("let go", button)
    def mouse_down(self, button="left"): self._say("hold", "mouse_" + button)
    def mouse_up(self, button="left"): self._say("let go", "mouse_" + button)
    def mouse_tap(self, button="left", hold=None): self._say("tap", "mouse_" + button)
    def wheel(self, notches): self._say("wheel", notches)
    def set_trigger(self, side, value): self.calls.append(("trigger", side, value))
    def set_stick(self, side, x=0.0, y=0.0): self.calls.append(("stick", side, round(x, 2), round(y, 2)))
    def mouse_move(self, dx, dy=0): self.calls.append(("mouse", dx, dy))

    def send(self, packet: dict):
        on = {k for k, v in packet.items() if v is True} | {f"{k}={v}" for k, v in packet.items() if isinstance(v, str) and v}
        if on != self._last_packet:
            self._last_packet = on
            self._say("fields on:", ", ".join(sorted(on)) or "(none)")


# =====================================================================================================
# Engine (Layer 6): the Ukiyo class a game script uses. It ties camera -> moves/hands -> rules -> output together.
#
#   game = Ukiyo("My game", output="controller")           # "keyboard" | "controller" | "network"
#   game.calibrate_gesture("ILoveYou"); game.quit_gesture("Thumb_Down")
#   game.on("jump", press("A"))                             # once, when the move happens
#   game.while_("crouching", hold("R3"))                    # for as long as it is true
#   game.on_gesture("Right", "Closed_Fist", press("RB"))    # hand gestures work the same way
#   game.left_stick(x="lean", y="moving")                   # body value -> stick / mouse
#   game.run()
#
# What a rule can listen for:   moves: jump crouch_start crouch_end dodge_left dodge_right walk_start walk_stop
#   sprint_start sprint_stop turn_left_start turn_right_start;   states: walking sprinting moving crouching;
#   hands: "Right.Closed_Fist" (a hand shows a gesture; "Either." for any hand), "Left.fingers:3", "Right.point:up";
#   anything the script makes itself with game.fire("name") / game.set_state("name", True).
# Actions: press("A") press("space", double=True) press("mouse_left") press("wheel_up") hold("w", "ctrl") hold("LT")
# Controller targets: A B X Y LB RB L3 R3 BACK START DPAD_UP/DOWN/LEFT/RIGHT, LT RT. Keyboard targets: any key name
# ("w" "space" "shift" "ctrl" "f5"), mouse_left/right/middle, wheel_up/wheel_down.
# Core commands are frozen once released: scripts keep working when Ukiyo is updated.
# =====================================================================================================

API_VERSION = 1
DOUBLE_TAP_DELAY = 0.15                 # second press of a double tap: after the first's 70 ms hold + a gap
WHEEL_REPEAT_SECONDS = 0.18             # a held wheel target turns again this often (the Minecraft hotbar value)
MOUSE_BUTTONS = ("mouse_left", "mouse_right", "mouse_middle")
_NEG = float("-inf")
_SIDES = ("Left", "Right")


class ScriptError(ValueError):
    """A game script asked for something that doesn't exist; the message says what to use instead."""


@dataclass
class Action:
    kind: str                           # "press" | "hold"
    targets: tuple
    double: bool = False                # press twice quickly (Minecraft's fly toggle)
    repeat: Optional[float] = None      # a held wheel turns again every `repeat` seconds


def press(*targets: str, double: bool = False) -> Action:
    """Tap: down for ~70 ms, then up. press("A")   press("space", double=True)   press("wheel_up")"""
    return Action("press", targets, double)


def hold(*targets: str, repeat: Optional[float] = None) -> Action:
    """Down while the rule's condition is true. hold("LB")   hold("w", "ctrl")   hold("wheel_up", repeat=0.18)"""
    return Action("hold", targets, False, repeat)


def _gesture_ref(s):
    """"Left.Closed_Fist" -> ("Left", "Closed_Fist");  "Either.Thumb_Up" -> (None, "Thumb_Up");  anything else None."""
    if isinstance(s, str) and "." in s and ":" not in s:
        side, label = s.split(".", 1)
        if side in _SIDES or side == "Either":
            return (None if side == "Either" else side), label
    return None


class _Ctx:
    """What one frame looks like to the rules."""
    __slots__ = ("now", "events", "states", "analog", "gesture", "pose", "frame")


def _as_list(x):
    return list(x) if isinstance(x, (list, tuple)) else [x]


class _Level:
    """true/false right now: a state name, a gesture a hand is showing, or a function. A list means any of them."""

    def __init__(self, spec):
        self.items = []
        for s in _as_list(spec):
            ref = _gesture_ref(s)
            if ref:
                self.items.append(("gesture", ref))
            elif callable(s):
                self.items.append(("call", s))
            elif isinstance(s, str):
                self.items.append(("state", s))
            else:
                raise ScriptError(f"can't use {s!r} as a state: use a name like 'crouching', 'Right.Open_Palm' or a function")

    def eval(self, ctx) -> bool:
        out = False
        for kind, v in self.items:
            if kind == "gesture":
                side, label = v
                out |= (ctx.gesture[side] == label) if side else (ctx.gesture["Left"] == label or ctx.gesture["Right"] == label)
            elif kind == "call":
                out |= bool(v())
            else:
                out |= bool(ctx.states.get(v, False))
        return out


class _Trigger:
    """Something that HAPPENS: a move/hand event (counted), or the moment a gesture / function turns on."""

    def __init__(self, spec):
        items = _as_list(spec)
        refs = [_gesture_ref(s) for s in items]
        if all(r is not None for r in refs) or all(callable(s) for s in items):
            self.is_event, self.level, self.prev = False, _Level(items), False
        elif any(r is not None for r in refs) or any(callable(s) for s in items):
            raise ScriptError("one rule can't mix gestures/functions with event names; make two rules")
        else:
            self.is_event, self.names = True, items

    def count(self, ctx) -> int:
        return sum(ctx.events.get(n, 0) for n in self.names)

    def fired(self, ctx) -> bool:
        if self.is_event:
            return self.count(ctx) > 0
        cur = self.level.eval(ctx)
        fired, self.prev = cur and not self.prev, cur
        return fired


class _Latch:
    """Keeps a pulse 'on' for `seconds` after it last fired (a one-frame event becomes a short level)."""

    def __init__(self, seconds):
        self.seconds, self.until = seconds, _NEG

    def level(self, pulse, now):
        if pulse:
            self.until = now + self.seconds
        return now < self.until


class _Rule:
    def __init__(self, game, needs):
        if needs not in ("pose", "calibrated", "none"):
            raise ScriptError("needs must be 'pose' (default), 'calibrated' or 'none'")
        self.game, self.needs = game, needs

    def active(self, ctx) -> bool:
        return self.needs == "none" or (self.game.calibrated and (self.needs == "calibrated" or ctx.pose))

    def release(self):
        pass


class _TapRule(_Rule):
    def __init__(self, game, trigger, action, latch, needs, label):
        super().__init__(game, needs)
        self.trig, self.action, self.label = _Trigger(trigger), action, label
        self.latch = _Latch(latch) if latch else None
        self.prev = False
        self.count_mode = self.trig.is_event and self.latch is None          # one tap per event

    def run(self, ctx):
        if self.count_mode:
            for _ in range(self.trig.count(ctx)):
                self.game._tap(self.action, self.label)
            return
        cur = self.trig.fired(ctx)
        if self.latch:
            level = self.latch.level(cur, ctx.now)
            if level and not self.prev:
                self.game._tap(self.action, self.label)
            self.prev = level
        elif cur:
            self.game._tap(self.action, self.label)


class _HoldRule(_Rule):
    def __init__(self, game, state, action, needs, label):
        super().__init__(game, needs)
        self.cond, self.action, self.label = _Level(state), action, label
        self.prev, self.next_turn = False, _NEG
        self.wheel = any(t.startswith("wheel_") for t in action.targets)
        self.repeat = action.repeat if action.repeat is not None else WHEEL_REPEAT_SECONDS

    def run(self, ctx):
        g, cur = self.game, self.cond.eval(ctx)
        if self.wheel:                              # a wheel can't be held: turn it now, then every `repeat`
            if cur and (not self.prev or ctx.now >= self.next_turn):
                g._tap(self.action, self.label, log=not self.prev)
                self.next_turn = ctx.now + self.repeat
            self.prev = cur
            return
        for t in self.action.targets:
            if t in ("LT", "RT"):                   # a radial-menu pulse owns the trigger until it finishes
                side = "left" if t == "LT" else "right"
                if ctx.now >= g.trigger_lock[side]:
                    if cur and not self.prev:
                        g.out.set_trigger(side, 1.0)
                    elif not cur and self.prev:
                        g.out.set_trigger(side, 0.0)
        if cur != self.prev:
            g._set_down(self.action, cur)
            if cur:
                g._log(self.label)
        self.prev = cur

    def release(self):
        self.prev = False


class _Axis:
    def __init__(self, target, source, sens, freeze, grace):
        self.target, self.sens, self.freeze, self.grace = target, sens, freeze, grace
        self.sign, self.source = 1.0, source
        if isinstance(source, str) and source.startswith("-"):
            self.sign, self.source = -1.0, source[1:]
        self.suppress_until, self.last = _NEG, 0.0

    def value(self, ctx) -> float:
        src = self.source
        if callable(src):
            v = float(src())
        elif src in ctx.analog:
            v = ctx.analog[src]
            if self.freeze:                         # frozen while an arm is mid-swing (and `grace` s after)
                if ctx.states.get(self.freeze):
                    self.suppress_until = ctx.now + self.grace
                if ctx.now >= self.suppress_until:
                    self.last = v
                v = self.last
        else:
            v = 1.0 if ctx.states.get(src, False) else 0.0
        return v * self.sign


class _PointRule(_Rule):
    def __init__(self, game, hands, directions, cooldown, needs):
        super().__init__(game, needs)
        self.hands, self.dirs, self.trig = hands, directions, _PointChange(cooldown)

    def run(self, ctx):
        for side in self.hands:
            if self.game.hands.landmarks[side] is None:
                continue
            fired = self.trig.update(self.game.hands.pointing[side], ctx.now)
            if fired and fired in self.dirs:
                self.game._tap(self.dirs[fired], f"point {fired}")


class _FingerWheelRule(_Rule):
    def __init__(self, game, hand, trigger, stick, angles, hold_seconds, confirm, needs):
        super().__init__(game, needs)
        self.hand, self.trigger, self.stick, self.angles, self.hold = hand, trigger, stick, angles, hold_seconds
        self.trig = _FingerChange(confirm)

    def run(self, ctx):
        n = self.game.hands.fingers[self.hand]
        if n is None:
            return
        fired = self.trig.update(n)
        if fired in self.angles:
            self.game.radial(self.trigger, self.stick, self.angles[fired], self.hold)
            self.game._log(f"{self.hand} {fired} fingers")


class _FieldRule(_Rule):
    def __init__(self, game, name, when, event, edge, latch, needs, value=None, gesture=None):
        super().__init__(game, needs)
        self.name = name
        self.level = _Level(when) if when else None
        self.events = _as_list(event) if event else []
        self.edges = [(_Level(e), [False]) for e in _as_list(edge)] if edge else []
        self.latch = _Latch(latch) if latch else None
        self.value = _Axis(name, value, 1.0, None, 0.0) if value is not None else None
        self.gesture = gesture

    def run(self, ctx):
        if self.value is not None:                  # a number: -1..1 (an analog value) or 0/1 (a state)
            self.game.packet[self.name] = round(_clamp1(self.value.value(ctx)), 3)
            return
        if self.gesture:                            # the gesture that hand shows right now, or ""
            self.game.packet[self.name] = ctx.gesture.get(self.gesture) or ""
            return
        cur = self.level.eval(ctx) if self.level else False
        cur |= sum(ctx.events.get(n, 0) for n in self.events) > 0
        for lv, prev in self.edges:                 # a rising edge of each one separately, all evaluated
            now_on = lv.eval(ctx)
            cur |= now_on and not prev[0]
            prev[0] = now_on
        if self.latch:
            cur = self.latch.level(cur, ctx.now)
        self.game.packet[self.name] = bool(cur)


class _LauncherLink:
    """The pipe between a game script and the launcher that started it: commands in on stdin, status out on stdout.
    stdin closing (the launcher went away) counts as 'stop', so keys are always released."""

    def __init__(self):
        self._q: deque = deque()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        try:
            for line in sys.stdin:
                self._q.append(line.strip().lower())
        except (OSError, ValueError):
            pass
        self._q.append("stop")

    def commands(self) -> list:
        out = []
        while self._q:
            out.append(self._q.popleft())
        return out

    @staticmethod
    def emit(**event):
        try:
            print("@ukiyo " + json.dumps(event), flush=True)
        except (OSError, ValueError):
            pass


class Ukiyo:
    """One game. Build it in a script, add rules, call run()."""

    def __init__(self, name: str, output="keyboard", preset: str = "tsushima", requires: int = 1,
                 host: str = "127.0.0.1", port: int = 5005, timers=None):
        if requires > API_VERSION:
            raise ScriptError(f"this script needs Ukiyo core API {requires}, but this is {API_VERSION}: update Ukiyo")
        self.name = name
        self.timers = timers or Timers()
        self._net = (host, port)
        if isinstance(output, Output):
            self.out, self.kind = output, output.kind
        elif output in ("keyboard", "controller", "network"):
            self.kind, self.out = output, None
        else:
            raise ScriptError("output must be 'keyboard', 'controller' or 'network'")
        self.tuning = Tuning.preset(preset)
        self._ignore_jumps, self._debounce = True, False
        self._needs_gestures: list = []
        self._wants_gestures: list = []
        self._calibrate_spec = self._quit_spec = None
        self.rules: list = []
        self.axes: list = []
        self.callbacks: list = []
        self.packet: dict = {}
        self.fields: list = []
        self._field_default: dict = {}
        self.states: dict = {}                      # script-made on/off values
        self.analog: dict = {}                      # script-made -1..1 values
        self._fired: dict = {}
        self.stick_lock = {"left": _NEG, "right": _NEG}
        self.trigger_lock = {"left": _NEG, "right": _NEG}
        self.log: list = []                         # (time, text) of what the rules just did, newest last
        self.should_quit = False
        self.t = 0.0
        self.moves = self.hands = self.body = self.cal_hold = self.quit_hold = None
        self._link = None                           # set by run() when the launcher started this script

    # ---------------- setup ----------------
    def calibrate_gesture(self, label: str, seconds: float = 1.5):
        """Hold this gesture with BOTH hands to calibrate (the 'c' key always works too)."""
        self._calibrate_spec = (label, seconds)

    def quit_gesture(self, label: str, seconds: float = 2.0):
        """Hold this gesture with BOTH hands to stop (the 'q' key always works too)."""
        self._quit_spec = (label, seconds)

    def ignore_jumps_while_running(self, on: bool = True):
        """Running in place lifts both knees together and looks like a jump; on = drop jumps while you walk/run."""
        self._ignore_jumps = on

    def tune(self, **settings):
        """Change thresholds, e.g. game.tune(knee_threshold=0.08, dodge_threshold=0.3). See Tuning for the list."""
        for k, v in settings.items():
            if not hasattr(self.tuning, k):
                raise ScriptError(f"unknown setting {k!r}; the settings are: {', '.join(vars(self.tuning))}")
            setattr(self.tuning, k, v)

    def debounce_gestures(self, on: bool = True):
        """Steadier gestures (3 frames to start, 3 to end): good for holding a mouse button with a fist."""
        self._debounce = on

    def needs_gestures(self, *names: str, optional: bool = False):
        """Recorded gestures this script uses. A missing one stops the game with a message saying how to record it,
        unless optional=True (then the rules using it simply never fire)."""
        (self._wants_gestures if optional else self._needs_gestures).extend(names)

    # ---------------- rules ----------------
    def _check_action(self, action):
        if not isinstance(action, Action):
            raise ScriptError("the second argument must be press(...) or hold(...)")
        if self.kind == "network":
            raise ScriptError("a network game sends fields to the other program: use game.field(...), not press/hold")
        if not action.targets:
            raise ScriptError("press()/hold() needs at least one button or key")
        for t in action.targets:
            if self.kind == "controller":
                if t not in GAMEPAD_BUTTONS and t not in ("LT", "RT"):
                    raise ScriptError(f"unknown controller button {t!r}; use one of: "
                                      f"{', '.join(list(GAMEPAD_BUTTONS) + ['LT', 'RT'])}")
            elif t in MOUSE_BUTTONS or t in ("wheel_up", "wheel_down"):
                pass
            elif not valid_key(t):
                raise ScriptError(f"unknown key {t!r}; use names like w, space, shift, ctrl, e, f5, mouse_left, wheel_up")
        if action.kind == "hold" and any(t.startswith("wheel_") for t in action.targets) and len(action.targets) > 1:
            raise ScriptError("a wheel target can't be held together with other keys")

    @staticmethod
    def _label(spec, action):
        return f"{'/'.join(map(str, _as_list(spec)))} -> {'+'.join(action.targets)}"

    def on(self, trigger, action: Action, latch: Optional[float] = None, needs: str = "pose"):
        """Do `action` each time `trigger` happens: an event name, a gesture like "Right.Closed_Fist", or a list of
        them. latch=0.4 keeps a short event on for that long so it can't re-trigger inside the window."""
        self._check_action(action)
        label = self._label(trigger, action)
        if action.kind == "press":
            self.rules.append(_TapRule(self, trigger, action, latch, needs, label))
        else:
            self.rules.append(_HoldRule(self, trigger, action, needs, label))

    def while_(self, state, action: Action, needs: str = "pose"):
        """Keep `action` (hold(...)) down while `state` is true: "crouching", "Right.Open_Palm", a function..."""
        self._check_action(action)
        if action.kind == "press":
            raise ScriptError("while_ needs hold(...); to tap once when something happens use on(...)")
        self.rules.append(_HoldRule(self, state, action, needs, self._label(state, action)))

    @staticmethod
    def _gestures(hand, gesture):
        if hand not in ("Left", "Right", "Either"):
            raise ScriptError("hand must be 'Left', 'Right' or 'Either'")
        return [f"{h}.{gesture}" for h in (_SIDES if hand == "Either" else (hand,))]

    def on_gesture(self, hand: str, gesture: str, action: Action, latch: Optional[float] = None, needs: str = "pose"):
        """Tap when a hand starts showing a gesture (built-in like "Closed_Fist" or a recorded one like "claw")."""
        self.on(self._gestures(hand, gesture), action, latch, needs)

    def while_gesture(self, hand: str, gesture: str, action: Action, needs: str = "pose"):
        """Hold while a hand shows a gesture."""
        self.while_(self._gestures(hand, gesture), action, needs)

    def point(self, hands=("Left", "Right"), cooldown: float = 0.6, needs: str = "pose", **directions: Action):
        """Pointing a finger up/down/left/right taps the action for that direction:
        game.point(up=press("DPAD_UP"), down=press("DPAD_DOWN"), left=press("DPAD_LEFT"), right=press("DPAD_RIGHT"))"""
        for d, a in directions.items():
            if d not in ("up", "down", "left", "right"):
                raise ScriptError("point directions are up, down, left, right")
            self._check_action(a)
        self.rules.append(_PointRule(self, list(hands), directions, cooldown, needs))

    def finger_wheel(self, hand: str, trigger: str, stick: str, angles: dict, hold_seconds: float = 0.25,
                     confirm_frames: int = 2, needs: str = "pose"):
        """Radial menu by finger count: showing N fingers on `hand` pulls `trigger` ("left"/"right") and points
        `stick` at angles[N] degrees (0 = up, clockwise) for hold_seconds."""
        if self.kind != "controller":
            raise ScriptError("finger_wheel needs a controller game")
        self.rules.append(_FingerWheelRule(self, hand, trigger, stick, {int(k): v for k, v in angles.items()},
                                           hold_seconds, confirm_frames, needs))

    def _axis(self, target, source, sens, freeze, grace):
        if source is not None:
            self.axes.append(_Axis(target, source, sens, freeze, grace))

    def left_stick(self, x=None, y=None, freeze_while: Optional[str] = None, grace: float = 0.0):
        """Body value -> left stick. x / y: "lean", "head_turn", "head_pitch", a state like "moving" (= full push while
        true), a function, or the same with a leading "-" to flip it. Several rules on one stick add up."""
        if self.kind != "controller":
            raise ScriptError("sticks need a controller game (for a keyboard game use game.mouse(...))")
        self._axis("left_stick_x", x, 0, freeze_while, grace)
        self._axis("left_stick_y", y, 0, freeze_while, grace)

    def right_stick(self, x=None, y=None, freeze_while: Optional[str] = None, grace: float = 0.0):
        if self.kind != "controller":
            raise ScriptError("sticks need a controller game (for a keyboard game use game.mouse(...))")
        self._axis("right_stick_x", x, 0, freeze_while, grace)
        self._axis("right_stick_y", y, 0, freeze_while, grace)

    def mouse(self, x=None, y=None, sensitivity: float = 15, freeze_while: Optional[str] = None, grace: float = 0.0):
        """Body value -> mouse movement (pixels per frame at full push = sensitivity)."""
        if self.kind != "keyboard":
            raise ScriptError("the mouse needs a keyboard game")
        self._axis("mouse_x", x, sensitivity, freeze_while, grace)
        self._axis("mouse_y", y, sensitivity, freeze_while, grace)

    def field(self, name: str, when=None, event=None, edge=None, latch: Optional[float] = None, needs: str = "pose",
              value=None, gesture: Optional[str] = None):
        """Network games: a value in the packet sent every frame. True/false: when = state(s), event = event name(s),
        edge = gesture(s) that count the moment they appear; latch keeps a one-frame event on for that long.
        A number instead: value = an analog name ("lean", "-head_pitch") or a function, -1..1.
        A text instead: gesture = "Left" / "Right", the gesture that hand shows ("" for none)."""
        if self.kind != "network":
            raise ScriptError("fields are for network games (output='network')")
        if not isinstance(name, str) or not name:
            raise ScriptError("a field needs a name, like game.field(\"jump\", event=\"jump\")")
        if (value is not None or gesture) and (when or event or edge):
            raise ScriptError(f"field {name!r}: use value= or gesture= on its own, not with when/event/edge")
        if gesture and gesture not in ("Left", "Right"):
            raise ScriptError(f"field {name!r}: gesture is \"Left\" or \"Right\" (the hand to report)")
        if value is not None and not (callable(value) or isinstance(value, str)):
            raise ScriptError(f"field {name!r}: value is an analog name like \"lean\" or a function")
        if name not in self.fields:
            self.fields.append(name)
        self._field_default[name] = 0.0 if value is not None else "" if gesture else False
        self.rules.append(_FieldRule(self, name, when, event, edge, latch, needs, value, gesture))

    def every_frame(self, fn=None, always: bool = False):
        """Decorator: fn(body) runs each frame (after calibration, with a body in view unless always=True). Make your
        own moves here with the toolbox, then game.fire(...) / game.set_state(...) so rules can use them."""
        def register(f):
            self.callbacks.append((f, always))
            return f
        return register(fn) if fn else register

    # ---------------- things a script's own moves use ----------------
    def fire(self, event: str):
        """A one-off event of your own (this frame): a rule can listen with game.on("event", ...)."""
        self._fired[event] = self._fired.get(event, 0) + 1

    def set_state(self, name: str, value: bool):
        """An on/off value of your own, for game.while_("name", ...)."""
        self.states[name] = bool(value)

    def set_analog(self, name: str, value: float):
        """A -1..1 value of your own, for game.left_stick(x="name")."""
        self.analog[name] = _clamp1(float(value))

    def radial(self, trigger: Optional[str], stick: str, angle: float, hold_seconds: float = 0.25):
        """Radial menu pick: pull `trigger` ("left"/"right"/None) and point `stick` at `angle` degrees (0 = up,
        clockwise) for hold_seconds, then let go. Other rules leave that stick/trigger alone meanwhile."""
        until = self.t + hold_seconds + 0.05
        rad = math.radians(angle)
        self.stick_lock[stick] = until
        if trigger:
            self.trigger_lock[trigger] = until
            self.out.set_trigger(trigger, 1.0)
        self.out.set_stick(stick, math.sin(rad), math.cos(rad))

        def let_go():
            if trigger:
                self.out.set_trigger(trigger, 0.0)
            self.out.set_stick(stick, 0.0, 0.0)
        self.timers.call_later(hold_seconds, let_go)

    # ---------------- outputs ----------------
    def _tap_target(self, t):
        out = self.out
        if self.kind == "controller":
            if t in ("LT", "RT"):
                side = "left" if t == "LT" else "right"
                out.set_trigger(side, 1.0)
                self.timers.call_later(TAP_SECONDS, lambda: out.set_trigger(side, 0.0))
            else:
                out.tap(t)
        elif t in MOUSE_BUTTONS:
            out.mouse_tap(t[6:])
        elif t in ("wheel_up", "wheel_down"):
            out.wheel(1 if t == "wheel_up" else -1)
        else:
            out.tap(t)

    def _tap(self, action: Action, label: str = "", log: bool = True):
        for t in action.targets:
            self._tap_target(t)
        if action.double:
            def again():
                for t in action.targets:
                    self._tap_target(t)
            self.timers.call_later(DOUBLE_TAP_DELAY, again)
        if log and label:
            self._log(label)

    def _set_down(self, action: Action, down: bool):
        out = self.out
        for t in action.targets:
            if t in ("LT", "RT"):
                continue                                    # triggers are handled with their radial-menu lock
            if self.kind == "controller":
                (out.button_down if down else out.button_up)(t)
            elif t in MOUSE_BUTTONS:
                (out.mouse_down if down else out.mouse_up)(t[6:])
            else:
                (out.key_down if down else out.key_up)(t)

    def _log(self, text: str):
        self.log.append((time.perf_counter(), text))
        del self.log[:-30]
        if self._link:
            self._link.emit(event="action", action=text)

    def release_all(self):
        """Let go of everything (stop, quit, pause, crash)."""
        for r in self.rules:
            r.release()
        if self.out is not None:
            self.out.release_all()
        for k in self.stick_lock:
            self.stick_lock[k] = self.trigger_lock[k] = _NEG

    # ---------------- running ----------------
    def prepare(self, custom: Optional[dict] = None):
        """Build everything a run needs (the camera is not touched). Raises GestureError for a missing gesture."""
        if custom is None:
            custom = load_gestures(self._needs_gestures) if self._needs_gestures else {}
            store = GestureStore()
            for name in self._wants_gestures:
                try:
                    custom[name] = store.load(name)
                except GestureError:
                    print(f"[note] recorded gesture '{name}' not found: rules using it are off "
                          f"(record it: python ukiyo_core.py --record-gesture {name})")
        self.moves = Moves(self.tuning, self._ignore_jumps)
        self.hands = Hands(custom, debounce=self._debounce)
        self.body = Body(self.moves, self.hands)
        if self._calibrate_spec:
            self.cal_hold = HoldBoth(*self._calibrate_spec)
        if self._quit_spec:
            self.quit_hold = HoldBoth(*self._quit_spec)
        if self.out is None:
            if self.kind == "keyboard":
                self.out = KeyboardMouse(self.timers)
            elif self.kind == "controller":
                self.out = Gamepad(self.timers)
            else:
                self.out = Network(*self._net)
        return self

    @property
    def calibrated(self) -> bool:
        return bool(self.moves and self.moves.calibrated)

    def calibrate_now(self) -> bool:
        if not self.moves.calibrate():
            print("No body seen yet - make sure you're in view.")
            return False
        self.body.calibrate(self.moves.b)
        self._log("-- calibrated --")
        print("[Calibrated]")
        if self._link:
            self._link.emit(event="calibrated")
        return True

    def step(self, frame: Frame):
        """One frame, in the same order the legacy loops used: hands -> calibrate/quit -> moves -> your functions ->
        rules -> sticks/mouse -> network."""
        out, now = self.out, frame.t
        self.t = now
        out.begin_frame()
        try:
            events: dict = {}
            for e in self.hands.update(frame):
                events[e] = events.get(e, 0) + 1
            if self.cal_hold and self.cal_hold.update(self.hands, now):
                self.calibrate_now()
            if self.quit_hold and self.quit_hold.update(self.hands, now):
                print("[Quit gesture held - stopping]")
                if self._link:
                    self._link.emit(event="quit_requested")
                self.should_quit = True
            for e in self.moves.update(frame):
                events[e] = events.get(e, 0) + 1
            self.body.update(frame)
            self._fired = {}
            if self.calibrated:
                for fn, always in self.callbacks:
                    if always or frame.pose:
                        fn(self.body)
            for e, n in self._fired.items():
                events[e] = events.get(e, 0) + n
            ctx = _Ctx()
            ctx.now, ctx.events, ctx.pose, ctx.frame = now, events, bool(frame.pose), frame
            ctx.states = {**self.moves.values(), "calibrated": self.calibrated, **self.states}
            ctx.analog = {"lean": self.moves.lean, "head_turn": self.moves.head_turn,
                          "head_pitch": self.moves.head_pitch, **self.analog}
            ctx.gesture = self.hands.gesture
            self.packet = {n: self._field_default.get(n, False) for n in self.fields}
            for rule in self.rules:
                if rule.active(ctx):
                    rule.run(ctx)
            if self.kind != "network":
                self._flush_axes(ctx)
        finally:
            out.end_frame()
        if self.kind == "network":
            out.send(self.packet)                   # every frame, even uncalibrated (pause / restart must get through)

    def _flush_axes(self, ctx):
        if not self.axes or not self.calibrated or not ctx.pose:
            return
        vals: dict = {}
        for a in self.axes:                         # several rules on one axis add up
            vals[a.target] = vals.get(a.target, 0.0) + a.value(ctx)
        if self.kind == "keyboard":
            sens = {a.target: a.sens for a in reversed(self.axes)}
            self.out.mouse_move(vals.get("mouse_x", 0.0) * sens.get("mouse_x", 0.0),
                                vals.get("mouse_y", 0.0) * sens.get("mouse_y", 0.0))
            return
        for side in ("left", "right"):
            if any(a.target.startswith(side) for a in self.axes) and ctx.now >= self.stick_lock[side]:
                self.out.set_stick(side, _clamp1(vals.get(f"{side}_stick_x", 0.0)), _clamp1(vals.get(f"{side}_stick_y", 0.0)))

    def run(self, camera_index: Optional[int] = None) -> int:
        """Open the camera and play until the quit gesture, 'q' / Esc in the window, or Ctrl+C.

        Started by the launcher (env UKIYO_LAUNCHER=1) it also takes commands on stdin (stop, calibrate, pause,
        resume, feed on/off; stdin closing = stop) and reports its status as '@ukiyo {json}' lines on stdout. With
        UKIYO_FEED=1 (or 'feed on') it also sends a small camera picture with the skeleton for the launcher's overlay:
        it goes through a pipe to the launcher on this PC, never anywhere else."""
        global _RUN_CALLED
        _RUN_CALLED = True
        if os.environ.get("UKIYO_CHECK") == "1":
            return self.check()
        if os.environ.get("UKIYO_DRY_RUN") == "1":
            self.out = DryRun(self.kind)
            print("DRY RUN: nothing is sent to any game; what would be pressed is printed here.")
        import cv2
        link = _LauncherLink() if os.environ.get("UKIYO_LAUNCHER") == "1" else None
        self._link = link
        if camera_index is None:
            camera_index = int(os.environ.get("UKIYO_CAMERA", "0") or 0)
        show = os.environ.get("UKIYO_WINDOW", "1") != "0"
        feed, next_feed = link is not None and os.environ.get("UKIYO_FEED") == "1", 0.0
        try:
            self.prepare()
        except GestureError as e:
            print(e)
            return 1
        if self.kind != "network" and self.out.available is False:
            print(f"Warning: {self.out.error}")
            if link:          # kind "controller": the app offers a link to the driver's official page
                link.emit(event="warning", message=self.out.error, kind=self.kind)
        cam = Camera(camera_index, fast=True)
        if not cam.opened:
            print(NO_CAMERA_HELP)
            return 1
        print(f"{self.name}: camera {cam.mode}")
        tracker = Tracker(async_gestures=True)
        key = "press c in the camera window" if show else "the Calibrate button" if link else ""
        how = " or ".join(x for x in ((f"both hands {self._calibrate_spec[0]} for {self._calibrate_spec[1]:g} s"
                                       if self._calibrate_spec else ""), key) if x) or "nothing set"
        stop = " or ".join(x for x in (("both hands " + self._quit_spec[0] if self._quit_spec else ""),
                                       "q / Esc in the camera window" if show else "", "the Stop button" if link else "",
                                       "Ctrl+C" if not show and not link else "") if x)
        print(f"Stand still, whole body in view, then calibrate ({how}). Quit: {stop}.")
        if link:
            link.emit(event="state", state="running", game=self.name)
        title, fps, last, paused, next_status = f"Ukiyo - {self.name}", 0.0, None, False, 0.0
        try:
            while not self.should_quit:
                for cmd in (link.commands() if link else ()):
                    if cmd == "stop":
                        self.should_quit = True
                    elif cmd == "calibrate":
                        self.calibrate_now()
                    elif cmd in ("pause", "resume") and paused != (cmd == "pause"):
                        paused = cmd == "pause"
                        if paused:
                            self.release_all()
                        link.emit(event="state", state="paused" if paused else "running", game=self.name)
                    elif cmd in ("feed on", "feed off"):
                        feed = cmd == "feed on"
                if self.should_quit:
                    break
                image = cam.read()
                if image is None:
                    print("The camera stopped sending frames.")
                    break
                frame = tracker.process(image)
                if not paused:
                    self.step(frame)
                now = time.perf_counter()
                if last is not None:
                    inst = 1.0 / max(now - last, 1e-6)
                    fps = inst if not fps else 0.9 * fps + 0.1 * inst
                last = now
                if link and now >= next_status:
                    next_status = now + 0.25
                    link.emit(**self.status(fps, paused))
                if feed and now >= next_feed:
                    next_feed = now + 1 / FEED_FPS
                    link.emit(event="feed", jpg=self._feed_jpeg(image, frame))
                if show:
                    self._draw(image, frame, fps, cam.fps, now)
                    cv2.imshow(title, image)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("c"):
                        self.calibrate_now()
                    if key in (ord("q"), 27) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                        break
        except KeyboardInterrupt:
            pass
        finally:
            self.release_all()
            self.out.close()
            cam.release()
            tracker.close()
            if show:
                cv2.destroyAllWindows()
            if link:
                link.emit(event="state", state="stopped", game=self.name)
        return 0

    def check(self) -> int:
        """Without a camera or a game: build the script, feed it a few made-up frames (standing, jumping, crouching,
        each built-in gesture on each hand) so its rules and own moves really run, and print what it would do."""
        out = DryRun(self.kind, echo=False)
        self.out, self.timers = out, ManualTimers()
        self.prepare(custom={})
        have = set(GestureStore().names())
        print(f"Script: {self.name}   output: {self.kind}   core API {API_VERSION}")
        print(f"Rules: {len(self.rules)}" + "".join(f"\n  - {r.label}" for r in self.rules if getattr(r, 'label', '')))
        if self.axes:
            print("Sticks / mouse: " + ", ".join(f"{a.target} <- {'-' if a.sign < 0 else ''}"
                                                 f"{a.source if isinstance(a.source, str) else 'your function'}"
                                                 for a in self.axes))
        if self.fields:
            print("Fields sent: " + ", ".join(self.fields))
        for names, kind in ((self._needs_gestures, "needs"), (self._wants_gestures, "can use")):
            for n in names:
                print(f"Gesture it {kind}: {n} ({'recorded' if n in have else 'NOT recorded yet: record it in the app or with --record-gesture ' + n})")
        if self._calibrate_spec:
            print(f"Calibrate: both hands {self._calibrate_spec[0]} for {self._calibrate_spec[1]:g} s")
        if self._quit_spec:
            print(f"Quit: both hands {self._quit_spec[0]} for {self._quit_spec[1]:g} s")
        frames, t, i = [], 0.0, 0

        def pose(knee=0.0, hip=0.0, hand_y=0.5):
            p = [Landmark(0.5, 0.5, 0.0, 1.0) for _ in range(33)]
            spots = {"nose": (0.5, 0.18), "left_eye": (0.48, 0.17), "right_eye": (0.52, 0.17), "left_ear": (0.47, 0.17),
                     "right_ear": (0.53, 0.17), "left_shoulder": (0.45, 0.3), "right_shoulder": (0.55, 0.3),
                     "left_elbow": (0.42, 0.42), "right_elbow": (0.58, 0.42), "left_wrist": (0.41, hand_y),
                     "right_wrist": (0.59, hand_y), "left_hip": (0.47, 0.55 + hip), "right_hip": (0.53, 0.55 + hip),
                     "left_knee": (0.47, 0.75 + knee), "right_knee": (0.53, 0.75 + knee),
                     "left_ankle": (0.47, 0.92), "right_ankle": (0.53, 0.92)}
            for name, (x, y) in spots.items():
                p[POSE[name]] = Landmark(x, y, 0.0, 1.0)
            return p
        plan = [(pose(), [], 1.0), (pose(knee=-0.08), [], 0.2), (pose(), [], 0.8), (pose(hip=0.07, knee=0.06), [], 0.8),
                (pose(hand_y=0.1), [], 0.5), (pose(), [], 0.5)]
        for g in GESTURES:
            for side in _SIDES:
                h = _synthetic_hand(side)
                h.gesture, h.gesture_score = g, 0.9
                plan += [(pose(), [h], 0.3), (pose(), [], 0.2)]
        try:
            for p, hands, secs in plan:
                for _ in range(max(1, int(secs * 30))):
                    self.timers.advance(t)
                    self.step(Frame(i, t, pose=p, hands=hands))
                    if i == 15:
                        self.calibrate_now()
                    t, i = t + 1 / 30, i + 1
            self.release_all()
        except Exception as e:                      # show where in THE SCRIPT it broke
            import traceback
            tb = [f for f in traceback.extract_tb(e.__traceback__) if Path(f.filename).resolve() != Path(__file__).resolve()]
            where = f" (line {tb[-1].lineno} of {Path(tb[-1].filename).name}: {tb[-1].line})" if tb else ""
            print(f"\nPROBLEM while playing made-up moves: {type(e).__name__}: {e}{where}")
            return 1
        did = sorted({" ".join(map(str, c[:2])) for c in out.calls if c[0] in ("tap", "hold", "fields on:")})
        print("Made-up moves made it do: " + (", ".join(did) if did else "nothing (fine if its moves are unusual)"))
        print("\nOK: the script loads and runs. Now play it for real.")
        return 0

    def status(self, fps: float = 0.0, paused: bool = False) -> dict:
        """What the launcher's session page and overlay show: calibrated, active moves, hand gestures, fps."""
        active = [k for k, v in {**self.moves.values(), **self.states}.items() if v is True and k != "moving"]
        hands = {}
        for side in _SIDES:
            match = self.hands.custom_match.get(side)
            if match:
                hands[side] = f"{match[0]} {match[1]:.0f}%"
            elif self.hands.gesture.get(side):
                hands[side] = self.hands.gesture[side]
        return {"event": "status", "game": self.name, "calibrated": self.calibrated, "active": active,
                "gestures": hands, "fps": round(fps), "paused": paused}

    def _feed_jpeg(self, image, frame) -> str:
        """The overlay's camera picture: small, the skeleton and hands drawn on, and the calibrate/quit hold bars."""
        import base64
        import cv2
        h, w = image.shape[:2]
        small = cv2.resize(image, (FEED_WIDTH, max(1, round(h * FEED_WIDTH / w))), interpolation=cv2.INTER_AREA)
        draw_skeleton(small, frame)
        sh = small.shape[0]
        for hold, y in ((self.cal_hold, sh - 8), (self.quit_hold, sh - 16)):
            p = hold.progress(frame.t) if hold else 0.0
            if p > 0:
                cv2.rectangle(small, (0, y), (int(FEED_WIDTH * p), y + 5), (0, 200, 255), -1)
        ok, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 70])
        return base64.b64encode(jpg.tobytes()).decode("ascii") if ok else ""

    def _draw(self, image, frame, fps, cam_fps, now):
        import cv2
        draw_frame(image, frame, fps, cam_fps)
        note = ""
        if not self.calibrated:
            note = ("Not calibrated - " + (f"both hands {self._calibrate_spec[0]}, or " if self._calibrate_spec else "")
                    + "press c")
        h = image.shape[0]
        for hold, text, y in ((self.cal_hold, "calibrating", h - 40), (self.quit_hold, "quitting", h - 60)):
            p = hold.progress(frame.t) if hold else 0.0
            if p > 0:
                cv2.rectangle(image, (10, y), (10 + int(180 * p), y + 8), (0, 200, 255), -1)
                cv2.putText(image, text, (200, y + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 255), 1, cv2.LINE_AA)
        draw_moves(image, self.moves, self.log, now, note)


# =====================================================================================================
# Drawing (the camera windows and the overlay's camera picture)
# =====================================================================================================

POSE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10), (11, 12), (11, 13), (13, 15),
    (15, 17), (15, 19), (15, 21), (17, 19), (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24), (23, 25), (24, 26), (25, 27), (26, 28), (27, 29), (28, 30), (29, 31),
    (30, 32), (27, 31), (28, 32),
]
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]


FEED_WIDTH, FEED_FPS = 384, 12            # the overlay's camera picture


def draw_skeleton(image, frame: Frame):
    """Only the body and hand lines (no text), thin enough for a small picture."""
    import cv2
    h, w = image.shape[:2]
    if frame.pose:
        pts = [(int(l.x * w), int(l.y * h)) for l in frame.pose]
        for a, b in POSE_CONNECTIONS:
            cv2.line(image, pts[a], pts[b], (0, 220, 0), 2, cv2.LINE_AA)
    for hand in frame.hands:
        pts = [(int(l.x * w), int(l.y * h)) for l in hand.landmarks]
        for a, b in HAND_CONNECTIONS:
            cv2.line(image, pts[a], pts[b], (255, 120, 0), 1, cv2.LINE_AA)
        for p in pts:
            cv2.circle(image, p, 1, (0, 255, 255), -1)


def draw_frame(image, frame: Frame, fps: float = 0.0, cam_fps: float = 0.0):
    """Draw the skeleton, hands + gesture names and FPS onto a BGR image (in place)."""
    import cv2
    h, w = image.shape[:2]
    if frame.pose:
        pts = [(int(l.x * w), int(l.y * h)) for l in frame.pose]
        for a, b in POSE_CONNECTIONS:
            cv2.line(image, pts[a], pts[b], (0, 220, 0), 2)
        for p in pts:
            cv2.circle(image, p, 4, (0, 0, 255), -1)
    for hand in frame.hands:
        pts = [(int(l.x * w), int(l.y * h)) for l in hand.landmarks]
        for a, b in HAND_CONNECTIONS:
            cv2.line(image, pts[a], pts[b], (255, 120, 0), 2)
        for p in pts:
            cv2.circle(image, p, 3, (0, 255, 255), -1)
        label = f"{hand.label}: {hand.gesture or '-'}"
        cv2.putText(image, label, (pts[0][0] - 20, max(pts[0][1] + 22, 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    text = f"tracking {fps:.0f} fps" + (f"   camera {cam_fps:.0f} fps" if cam_fps else "")
    cv2.putText(image, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
    if not frame.pose:
        cv2.putText(image, "no body found - step back so your whole body is in view", (10, h - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 140, 255), 1, cv2.LINE_AA)


# =====================================================================================================
# Commands:  python ukiyo_core.py              skeleton view
#            python ukiyo_core.py --moves       skeleton + the common moves live
#            python ukiyo_core.py --camera-test measure the webcam's real speed
#            python ukiyo_core.py --selftest    check the tracker and moves work (no camera needed)
# =====================================================================================================


def _full_body(pose) -> bool:
    """Hips and knees clearly visible (needed to calibrate)."""
    return all(pose[POSE[n]].visibility > 0.5 for n in ("left_hip", "right_hip", "left_knee", "right_knee"))


def draw_moves(image, moves: "Moves", log: list, now: float, note: str = ""):
    """Panel on the right: which moves are on, the three analog values, and the latest events."""
    import cv2
    h, w = image.shape[:2]
    x0 = w - 215
    cv2.rectangle(image, (x0 - 8, 36), (w - 4, h - 4), (25, 25, 25), -1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    v = moves.values()
    y = 58
    for name in ("walking", "sprinting", "crouching"):
        on = v[name]
        cv2.circle(image, (x0 + 6, y - 5), 6, (0, 220, 0) if on else (70, 70, 70), -1)
        cv2.putText(image, name, (x0 + 20, y), font, 0.5, (255, 255, 255) if on else (130, 130, 130), 1, cv2.LINE_AA)
        y += 22
    y += 4
    for name in ("lean", "head_turn", "head_pitch"):
        val = v[name]
        cv2.putText(image, name, (x0, y), font, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
        cx, bw = x0 + 140, 50
        cv2.rectangle(image, (cx - bw, y - 9), (cx + bw, y + 1), (70, 70, 70), 1)
        cv2.line(image, (cx, y - 11), (cx, y + 3), (120, 120, 120), 1)
        cv2.rectangle(image, (cx, y - 8), (cx + int(val * bw), y), (0, 200, 255), -1)
        y += 22
    y += 6
    cv2.putText(image, "moves", (x0, y), font, 0.45, (150, 150, 150), 1, cv2.LINE_AA)
    y += 20
    for t, name in log[-9:][::-1]:
        fade = max(0.35, 1.0 - (now - t) / 6.0)
        c = tuple(int(255 * fade) for _ in range(3))
        cv2.putText(image, name, (x0, y), font, 0.5, c, 1, cv2.LINE_AA)
        y += 20
    if note:
        cv2.putText(image, note, (10, h - 12), font, 0.6, (0, 200, 255), 2, cv2.LINE_AA)


def view(moves_mode: bool = False):
    import cv2
    cam = Camera(fast=True)
    if not cam.opened:
        print(NO_CAMERA_HELP)
        return 1
    print(f"Camera: {cam.mode}")
    tracker = Tracker(async_gestures=True)
    moves = Moves() if moves_mode else None
    if moves_mode:
        print("Stand back so your whole body is in view and stand still in your normal pose.\n"
              "It calibrates by itself ~4 s after it can see your knees; press c any time to calibrate again.\n"
              "Then walk / run in place, jump, crouch, step sideways, lean, turn and nod your head. q or Esc quits.")
    else:
        print("Showing your skeleton. Press q or Esc in the window to quit.")
    fps, last, log, ready_since, announced = 0.0, None, [], None, False
    try:
        while True:
            image = cam.read()
            if image is None:
                print("The camera stopped sending frames.")
                return 1
            frame = tracker.process(image)
            now = time.perf_counter()
            if last is not None:
                inst = 1.0 / max(now - last, 1e-6)
                fps = inst if not fps else 0.9 * fps + 0.1 * inst
            last = now
            draw_frame(image, frame, fps, cam.fps)
            cv2.putText(image, cam.mode, (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
            key = cv2.waitKey(1) & 0xFF
            if moves is not None:
                note = ""
                if not moves.calibrated:
                    if frame.pose and _full_body(frame.pose):
                        ready_since = ready_since or now
                        left = 4.0 - (now - ready_since)
                        note = f"Stand still - calibrating in {max(left, 0):.0f}"
                        if left <= 0:
                            moves.update(frame)
                            moves.calibrate()
                    else:
                        ready_since = None
                        note = "Step back: hips and knees must be visible"
                if key == ord("c") and frame.pose:
                    moves.update(frame)
                    moves.calibrate()
                    log.append((now, "-- calibrated --"))
                    print("calibrated")
                    announced = True
                for name in moves.update(frame):
                    log.append((now, name))
                    print(f"{frame.t:7.2f}s  {name}")
                if moves.calibrated and not announced:
                    announced = True
                    log.append((now, "-- calibrated --"))
                    print("calibrated")
                draw_moves(image, moves, log, now, note)
            cv2.imshow("Ukiyo - moves" if moves_mode else "Ukiyo - skeleton view", image)
            if key in (ord("q"), 27):
                break
    finally:
        cam.release()
        tracker.close()
        cv2.destroyAllWindows()
    return 0


def draw_hands(image, hands: "Hands", log: list, now: float, hold: float = 0.0, note: str = ""):
    """Panel on the right: per hand its gesture, recorded-gesture match %, finger count and pointing; latest events."""
    import cv2
    h, w = image.shape[:2]
    x0 = w - 235
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.rectangle(image, (x0 - 8, 36), (w - 4, h - 4), (25, 25, 25), -1)
    y = 58
    for side in ("Left", "Right"):
        seen = hands.landmarks[side] is not None
        cv2.putText(image, side + (" hand" if seen else " hand (not seen)"), (x0, y), font, 0.5,
                    (255, 255, 255) if seen else (110, 110, 110), 1, cv2.LINE_AA)
        y += 20
        if seen:
            m = hands.custom_match[side]
            lines = [f"gesture  {hands.gesture[side] or '-'}" + (f"  ({m[1]}%)" if m else ""),
                     f"fingers  {hands.fingers[side]}", f"pointing {hands.pointing[side] or '-'}"]
            for line in lines:
                cv2.putText(image, line, (x0 + 8, y), font, 0.45, (0, 220, 220), 1, cv2.LINE_AA)
                y += 18
        y += 8
    if hold > 0:
        cv2.rectangle(image, (x0, y), (x0 + int(200 * hold), y + 10), (0, 200, 255), -1)
        cv2.putText(image, "both palms held...", (x0, y + 26), font, 0.45, (0, 200, 255), 1, cv2.LINE_AA)
        y += 36
    cv2.putText(image, "events", (x0, y), font, 0.45, (150, 150, 150), 1, cv2.LINE_AA)
    y += 20
    for t, name in log[-8:][::-1]:
        c = tuple(int(255 * max(0.35, 1.0 - (now - t) / 6.0)) for _ in range(3))
        cv2.putText(image, name, (x0, y), font, 0.45, c, 1, cv2.LINE_AA)
        y += 19
    if note:
        cv2.putText(image, note, (10, h - 12), font, 0.6, (0, 200, 255), 2, cv2.LINE_AA)


def _record_phase(cam, tracker, name, side, seconds, tolerance, store) -> bool:
    """Countdown, then ~`seconds` of snapshots of the hand -> saved as gestures/<name>.json. True if saved."""
    import cv2
    existing = None
    try:
        existing = store.load(name)
        print(f"'{name}' already exists: adding these snapshots to it (a new angle makes it easier to hit).")
    except GestureError as e:
        if store.path(name).is_file():
            print(f"The old '{name}' file is unusable ({e}); recording it fresh.")
    print(f"Recording '{name}' with the {side if side != 'either' else 'first visible'} hand: "
          f"make the pose, hold it {seconds:.0f} s after the countdown, and move it slightly.")
    feats, seen, start, font = [], [], time.perf_counter(), cv2.FONT_HERSHEY_SIMPLEX
    countdown = 3.0
    while True:
        image = cam.read()
        if image is None:
            print("The camera stopped sending frames.")
            return False
        frame = tracker.process(image)
        draw_frame(image, frame)
        t = time.perf_counter() - start
        if t < countdown:
            cv2.putText(image, f"Make the '{name}' pose... {countdown - t + 0.99:.0f}", (20, 70), font, 1.0,
                        (0, 200, 255), 2, cv2.LINE_AA)
        else:
            for h in frame.hands:
                if side in ("either", h.label):
                    feats.append(hand_features(h.landmarks, h.label))
                    seen.append(h.gesture if (h.gesture_score or 0) >= 0.6 else None)
                    break
            frac = min(1.0, (t - countdown) / seconds)
            cv2.rectangle(image, (20, 90), (20 + int(300 * frac), 104), (0, 0, 255), -1)
            cv2.putText(image, f"RECORDING  {sum(f is not None for f in feats)} snapshots", (20, 70), font, 0.9,
                        (0, 0, 255), 2, cv2.LINE_AA)
        cv2.imshow("Ukiyo - record gesture", image)
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            print("Cancelled.")
            return False
        if t >= countdown + seconds:
            break
    try:
        g = build_gesture(name, feats, tolerance, existing, seen=seen)
    except GestureError as e:
        print(f"Not saved: {e}")
        return False
    store.save(g)
    print(f"Saved gestures/{name}.json ({len(g.samples)} snapshots, tolerance {g.tolerance}). "
          f"Now test it: hold the pose and watch the match %. q quits.")
    return True


def hands_view(record: Optional[dict] = None):
    """Live view of the hands: gestures (built-in + every recorded one), finger count, pointing, two-palm hold.
    With `record`, records that gesture first."""
    import cv2
    store = GestureStore()
    cam = Camera(fast=True)
    if not cam.opened:
        print(NO_CAMERA_HELP)
        return 1
    tracker = Tracker(async_gestures=record is None)
    try:
        if record and not _record_phase(cam, tracker, store=store, **record):
            return 1
        custom = {}
        for n in store.names():
            try:
                custom[n] = store.load(n)
            except GestureError as e:
                print(f"skipping gesture '{n}': {e}")
        hands, hold, log = Hands(custom), HoldBoth("Open_Palm", 1.5), []
        if record is None:
            print(f"Show your hands. Recorded gestures loaded: {', '.join(custom) or 'none'}.   q or Esc quits.")
        fps, last = 0.0, None
        while True:
            image = cam.read()
            if image is None:
                print("The camera stopped sending frames.")
                return 1
            frame = tracker.process(image)
            now = time.perf_counter()
            if last is not None:
                inst = 1.0 / max(now - last, 1e-6)
                fps = inst if not fps else 0.9 * fps + 0.1 * inst
            last = now
            for name in hands.update(frame):
                log.append((now, name))
                print(f"{frame.t:7.2f}s  {name}")
            if hold.update(hands, frame.t):
                log.append((now, "** both palms held **"))
                print("both palms held for 1.5 s")
            draw_frame(image, frame, fps, cam.fps)
            draw_hands(image, hands, log, now, hold.progress(frame.t))
            cv2.imshow("Ukiyo - hands", image)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        cam.release()
        tracker.close()
        cv2.destroyAllWindows()
    return 0


def list_gestures():
    store = GestureStore()
    names = store.names()
    if not names:
        print("No recorded gestures yet. Record one:  python ukiyo_core.py --record-gesture claw")
    for n in names:
        try:
            g = store.load(n)
            print(f"{n:24s} {len(g.samples):3d} snapshots   tolerance {g.tolerance}")
        except GestureError as e:
            print(f"{n:24s} unusable: {e}")
    return 0


def camera_test():
    """Measures how fast your webcam really delivers frames in each mode (no tracking, nothing saved).
    Webcams often drop to 15-20 fps in a dim room (auto-exposure), so run it once in dim and once in bright light."""
    import cv2
    modes = [("default (what the legacy scripts used)", None, None),
             ("MJPG, ask for 60 fps", "MJPG", 60),
             ("MJPG, ask for 30 fps", "MJPG", 30)]
    print("Measuring camera speed, 3 seconds per mode. Stay in view of the camera.\n")
    for label, fourcc, fps_req in modes:
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            print(NO_CAMERA_HELP)
            return 1
        if fourcc:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        if fps_req:
            cap.set(cv2.CAP_PROP_FPS, fps_req)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        for _ in range(10):                                   # let exposure settle
            cap.read()
        n, brightness, t0 = 0, 0.0, time.perf_counter()
        while time.perf_counter() - t0 < 3.0:
            ok, img = cap.read()
            if not ok:
                break
            n += 1
            brightness += float(img.mean())
        dt = time.perf_counter() - t0
        cap.release()
        if n:
            print(f"{label:42s} {n / dt:5.1f} fps   (image brightness {brightness / n:.0f}/255)")
        else:
            print(f"{label:42s} no frames")
    print("\nIf every mode is stuck near 15-20 fps, the room is too dark for the camera: turn on a light"
          " (in front of you, not behind) and run this again.")
    return 0


def _moves_selftest() -> bool:
    """A made-up standing pose, then: both knees rise (jump), hips drop (crouch), a sideways snap (dodge)."""
    def pose(knee_dy=0.0, hip_dy=0.0, hip_dx=0.0):
        p = [Landmark(0.5, 0.5, 0.0, 1.0) for _ in range(33)]
        def put(name, x, y):
            p[POSE[name]] = Landmark(x, y, 0.0, 1.0)
        put("nose", 0.5, 0.18); put("left_ear", 0.47, 0.17); put("right_ear", 0.53, 0.17)
        put("left_shoulder", 0.45, 0.3); put("right_shoulder", 0.55, 0.3)
        put("left_hip", 0.47 + hip_dx, 0.55 + hip_dy); put("right_hip", 0.53 + hip_dx, 0.55 + hip_dy)
        put("left_knee", 0.47, 0.75 + knee_dy); put("right_knee", 0.53, 0.75 + knee_dy)
        return p
    m, seen, t, i = Moves(), [], 0.0, 0

    def feed(p, secs):
        nonlocal t, i
        for _ in range(int(secs * 30)):
            seen.extend(m.update(Frame(index=i, t=t, pose=p)))
            t += 1 / 30
            i += 1
    feed(pose(), 0.5)
    m.calibrate()
    feed(pose(), 0.5)
    feed(pose(knee_dy=-0.08), 0.2); feed(pose(), 1.0)                  # knees up: jump
    feed(pose(hip_dy=0.07, knee_dy=0.06), 1.0); feed(pose(), 0.5)      # squat down and up: crouch
    feed(pose(hip_dx=0.12), 0.1); feed(pose(hip_dx=0.12), 1.0)         # hips snap right: dodge
    good = seen == ["jump", "crouch_start", "crouch_end", "dodge_right"]
    print(f"moves: {seen} ok={good}")
    return good


def _outputs_selftest() -> bool:
    """Fake backends record what they are told: no real key is pressed, no pad is created."""
    class FakeDI:
        FAILSAFE, PAUSE, KEYBOARD_MAPPING = True, 0.1, {"w": 1, "space": 2}

        def __init__(self):
            self.calls = []

        def __getattr__(self, name):
            return lambda *a, **k: self.calls.append((name, a, k))
    di, timers = FakeDI(), ManualTimers()
    kb = KeyboardMouse(timers, backend=di)
    kb.tap("space")
    kb.key_down("w")
    kb.mouse_down("left")
    kb.mouse_move(5, 0)
    early = [c[0] for c in di.calls]
    timers.advance(0.1)                                           # the tap's release is due
    tapped = ("keyUp", ("space",), {}) in di.calls
    kb.release_all()
    released = ("keyUp", ("w",), {}) in di.calls and ("mouseUp", (), {"button": "left"}) in di.calls
    kb_ok = (early == ["keyDown", "keyDown", "mouseDown", "moveRel"] and tapped and released
             and di.PAUSE == 0 and di.FAILSAFE is False and not kb._keys)

    class FakePad:
        def __init__(self):
            self.log, self.updates = [], 0

        def __getattr__(self, name):
            if name == "update":
                return self._update
            return lambda **k: self.log.append((name, k))

        def _update(self):
            self.updates += 1

    class FakeVg:
        class XUSB_BUTTON:
            XUSB_GAMEPAD_A = "A!"
            XUSB_GAMEPAD_LEFT_SHOULDER = "LB!"
    pad, timers = FakePad(), ManualTimers()
    gp = Gamepad(timers, backend=(FakeVg, pad))
    gp.begin_frame()
    gp.set_stick("left", 0.5, 2.0)                                # clamped to 1.0
    gp.set_stick("left", 0.5, 2.0)                                # unchanged: skipped
    gp.button_down("LB")
    gp.end_frame()
    one_update = pad.updates == 1 and len(pad.log) == 2
    gp.tap("A")
    timers.advance(0.1)
    tap_ok = [c for c in pad.log if c[0] in ("press_button", "release_button") and c[1]["button"] == "A!"] == [
        ("press_button", {"button": "A!"}), ("release_button", {"button": "A!"})]
    gp.set_trigger("right", 1.0)
    gp.release_all()
    clean = (("release_button", {"button": "LB!"}) in pad.log and pad.log[-1] == ("right_trigger_float", {"value_float": 0.0})
             and ("left_joystick_float", {"x_value_float": 0.0, "y_value_float": 0.0}) in pad.log)
    try:
        gp.button_down("Q")
        bad_name = False
    except ValueError:
        bad_name = True
    gp_ok = one_update and tap_ok and clean and bad_name

    import socket
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind(("127.0.0.1", 0))
    rx.settimeout(2.0)
    net = Network("127.0.0.1", rx.getsockname()[1])
    state = {"jump": True, "crouch": False, "sprint": False}
    net.send(state)
    try:
        got = json.loads(rx.recv(4096).decode("utf-8"))
    except OSError:
        got = None
    net.close()
    rx.close()
    net_ok = got == state

    class Broken(Gamepad):                                        # a driver that is missing must not raise
        def __init__(self):
            Output.__init__(self)
            self._fail("gamepad driver not installed (test)")
    broken = Broken()
    broken.set_stick("left", 1, 1)
    broken.tap("A")
    broken.release_all()
    missing_ok = not broken.available and broken.error
    print(f"outputs: keyboard {kb_ok}, gamepad {gp_ok}, network {net_ok}, missing driver is harmless {bool(missing_ok)}")
    return bool(kb_ok and gp_ok and net_ok and missing_ok)


def test_output(kind: str) -> int:
    """Presses real inputs so you can see them work. Says what it will do first."""
    if kind == "check":
        for name, (ok, msg) in check_outputs().items():
            print(f"{name:9s} {'OK ' if ok else 'MISSING'}  {msg}")
        return 0
    if kind == "network":
        net = Network()
        print("Sending 3 seconds of Godot-runner packets to 127.0.0.1:5005 (jump flashes once a second).")
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 3.0:
            t = time.perf_counter() - t0
            net.send({"jump": int(t) != int(t - 0.03) and t > 0.5, "crouch": False, "dodge_left": False,
                      "dodge_right": False, "sprint": True, "boost": False, "pause_toggle": False, "restart": False})
            time.sleep(1 / 30)
        print("Done. (If the Godot runner was open, it should have run and jumped.)")
        return 0
    if kind == "keyboard":
        kb = KeyboardMouse()
        if not kb.available:
            return 1
        print("In 6 seconds Ukiyo will TYPE the letters  ukiyo  and then press and hold  a  for half a second,\n"
              "into whatever window has focus. Click into Notepad (or any text box) now. Nothing else is touched.")
        for n in range(6, 0, -1):
            print(f"  {n} ...", end="\r", flush=True)
            time.sleep(1)
        for ch in "ukiyo":
            kb.tap(ch)
            time.sleep(0.15)
        kb.key_down("a")
        time.sleep(0.5)
        kb.key_up("a")
        time.sleep(0.2)
        kb.release_all()
        print("Done. You should see:  ukiyoaaaa...  (the held a repeats). Nothing is left pressed.")
        return 0
    if kind == "gamepad":
        pad = Gamepad()
        if not pad.available:
            print("\nThe pad could not be created, so games can't see a controller. If you have installed the driver,\n"
                  "restart the PC once; if not, the gamepad driver has to be installed first (we don't bundle it).")
            return 1
        print("A virtual Xbox controller now exists. To SEE it: press Win+R, type  joy.cpl , Enter, choose the\n"
              "'Xbox 360 Controller' and click Properties. In 8 seconds Ukiyo will: tap A, B, X, Y, hold LB for a\n"
              "second, move the left stick in a circle, and squeeze the right trigger.")
        for n in range(8, 0, -1):
            print(f"  {n} ...", end="\r", flush=True)
            time.sleep(1)
        for b in ("A", "B", "X", "Y"):
            pad.tap(b)
            time.sleep(0.4)
        pad.button_down("LB")
        time.sleep(1.0)
        pad.button_up("LB")
        for k in range(60):
            a = k / 60 * 2 * math.pi
            pad.set_stick("left", math.cos(a), math.sin(a))
            time.sleep(0.03)
        pad.set_stick("left", 0, 0)
        for k in range(21):
            pad.set_trigger("right", k / 20)
            time.sleep(0.05)
        pad.release_all()
        print("Done. Everything is released.")
        return 0
    print("choose one of: check, keyboard, gamepad, network")
    return 1


def _synthetic_hand(label="Right", extended=("index", "middle", "ring", "pinky"), wobble=0.0, spread=1.0, seed=0):
    """21 made-up landmarks: wrist at the bottom, fingers up; `extended` fingers straight, the rest curled."""
    rng = np.random.default_rng(seed)
    pts = [Landmark(0.5, 0.9, 0.0)] + [Landmark(0.5, 0.5, 0.0) for _ in range(20)]
    pts[1], pts[2], pts[3], pts[4] = (Landmark(0.44, 0.86, 0), Landmark(0.40, 0.82, 0),
                                      Landmark(0.38, 0.78, 0), Landmark(0.34, 0.74, 0))
    xs = {"index": 0.45, "middle": 0.50, "ring": 0.55, "pinky": 0.60}
    base = {"index": 5, "middle": 9, "ring": 13, "pinky": 17}
    for f, i in base.items():
        x = 0.5 + (xs[f] - 0.5) * spread
        up = f in extended
        pts[i] = Landmark(x, 0.70, 0)
        pts[i + 1] = Landmark(x, 0.60 if up else 0.62, 0)
        pts[i + 2] = Landmark(x, 0.55 if up else 0.67, 0)
        pts[i + 3] = Landmark(x, 0.50 if up else 0.68, 0)
    if wobble:
        for p in pts:
            p.x += rng.normal(0, wobble)
            p.y += rng.normal(0, wobble)
    if label == "Left":                              # a left hand is the mirror image of a right hand
        for p in pts:
            p.x = 1.0 - p.x
    return Hand(label=label, landmarks=pts)


def _hands_selftest() -> bool:
    ok, t, i = True, 0.0, 0

    def run(hands, hand_list):
        nonlocal t, i
        ev = hands.update(Frame(index=i, t=t, hands=hand_list))
        t += 1 / 30
        i += 1
        return ev

    # finger count and pointing from landmarks
    counts = [count_fingers(_synthetic_hand(extended=e).landmarks) for e in
              [(), ("index",), ("index", "middle"), ("index", "middle", "ring")]]
    point = point_direction(_synthetic_hand(extended=("index",)).landmarks)
    good = counts == [0, 1, 2, 3] and point == "up"
    print(f"hands: finger counts {counts}, point {point} ok={good}")
    ok &= good

    # built-in gesture event once, held label, both-palms hold
    hands, hold, fired, events = Hands(), HoldBoth("Open_Palm", 1.0), 0, []
    for n in range(45):
        ls = [Hand("Left", _synthetic_hand("Left").landmarks, "Open_Palm", 0.9),
              Hand("Right", _synthetic_hand("Right").landmarks, "Open_Palm", 0.9)]
        events += run(hands, ls)
        fired += hold.update(hands, t)
    good = events.count("Left.Open_Palm") == 1 and events.count("Right.Open_Palm") == 1 and fired == 1
    print(f"hands: events {events}, hold fired {fired} ok={good}")
    ok &= good

    # a recorded gesture is learned from snapshots, then matched (and a different hand shape is not)
    feats = [hand_features(_synthetic_hand("Right", ("index", "pinky"), wobble=0.004, seed=s).landmarks, "Right")
             for s in range(60)]
    g = build_gesture("rock_on", feats)
    hands = Hands({"rock_on": g})
    mirrored = Hand("Left", _synthetic_hand("Left", ("index", "pinky"), wobble=0.004, seed=99).landmarks, "Closed_Fist", 0.8)
    other = Hand("Right", _synthetic_hand("Right", ("index", "middle", "ring", "pinky"), seed=5).landmarks, "Open_Palm", 0.9)
    run(hands, [mirrored])
    left_ok = hands.gesture["Left"] == "rock_on" and hands.custom_match["Left"] is not None
    run(hands, [other])
    right_ok = hands.gesture["Right"] == "Open_Palm"
    roundtrip = CustomGesture.from_json(json.loads(json.dumps(g.to_json())))
    good = left_ok and right_ok and np.allclose(roundtrip.samples, g.samples, atol=1e-3)
    # one finger different (the thumb sticking out) is a different gesture, though the palm matches
    thumb = _synthetic_hand("Right", ("index", "pinky"), seed=7)
    for i, (x, y) in zip((1, 2, 3, 4), ((0.45, 0.84), (0.42, 0.78), (0.40, 0.72), (0.39, 0.66))):
        thumb.landmarks[i] = Landmark(x, y, 0)
    one_finger = hands._match(thumb)[0] is None
    # a recording that MediaPipe saw as no built-in gesture: a sure built-in wins, an unsure one doesn't
    g2 = build_gesture("rock_on", feats, seen=[None] * len(feats))
    h2 = Hands({"rock_on": g2})
    same = _synthetic_hand("Right", ("index", "pinky"), wobble=0.004, seed=42).landmarks
    run(h2, [Hand("Right", same, "Thumb_Up", 0.9)])
    sure_builtin = h2.gesture["Right"] == "Thumb_Up"
    run(h2, [Hand("Right", same, "Thumb_Up", 0.6)])
    unsure_builtin = h2.gesture["Right"] == "rock_on"
    kept = CustomGesture.from_json(json.loads(json.dumps(g2.to_json()))).looks_like_known
    good &= one_finger and sure_builtin and unsure_builtin and kept
    print(f"hands: one finger different isn't a match={one_finger}, sure built-in wins={sure_builtin}, "
          f"unsure built-in doesn't={unsure_builtin}, remembered what it looked like={kept}")
    # both hands called "Right": the one further left becomes "Left"; one hand found twice is kept once;
    # and a match belongs to the hand making it, not to every hand on that side
    shift = lambda lms, dx: [Landmark(l.x + dx, l.y, l.z) for l in lms]
    rock = _synthetic_hand("Right", ("index", "pinky"), wobble=0.004, seed=43).landmarks
    open_ = _synthetic_hand("Right", seed=6).landmarks
    two = _one_hand_per_side([Hand("Right", shift(rock, 0.2)), Hand("Right", shift(open_, -0.2), "Open_Palm", 0.9)])
    relabelled = sorted((h.label, h.gesture) for h in two) == [("Left", "Open_Palm"), ("Right", None)]
    once = len(_one_hand_per_side([Hand("Right", open_, "Open_Palm", 0.9), Hand("Right", shift(open_, 0.01))])) == 1
    h3 = Hands({"rock_on": g})
    own = h3.recorded_match(Hand("Right", open_)) is None and h3.recorded_match(Hand("Right", rock)) is not None
    good &= relabelled and once and own
    print(f"hands: same-side pair relabelled={relabelled}, one hand found twice kept once={once}, "
          f"match is per hand={own}")
    # a claw (fingers curled towards the camera) vs an open hand: even with the outline limit wide open,
    # the finger bends tell them apart
    def curled(seed):
        h = _synthetic_hand("Right", ("index", "middle", "ring", "pinky"), wobble=0.002, seed=seed)
        for k in (5, 9, 13, 17):
            for j, (y, z, was) in zip((1, 2, 3), ((0.64, -0.07, 0.60), (0.63, -0.12, 0.55), (0.66, -0.15, 0.50))):
                h.landmarks[k + j].y += y - was
                h.landmarks[k + j].z = z
        return h
    gc = build_gesture("claw", [hand_features(curled(s).landmarks, "Right") for s in range(40)])
    gc.threshold = 10.0
    h4 = Hands({"claw": gc})
    flat = h4.recorded_match(_synthetic_hand("Right", ("index", "middle", "ring", "pinky"), seed=6)) is None
    curl = h4.recorded_match(curled(77)) is not None
    good &= flat and curl
    print(f"hands: open hand isn't the claw={flat}, the claw is={curl}")
    print(f"hands: recorded gesture matches mirrored hand={left_ok}, not a different shape={right_ok}, "
          f"saved/loaded={np.allclose(roundtrip.samples, g.samples, atol=1e-3)} ok={good}")
    ok &= good
    try:
        check_gesture_name("Open_Palm")
        ok = False
    except GestureError:
        pass
    return ok


def _toolbox_selftest() -> bool:
    def pose(**pts):
        p = [Landmark(0.5, 0.5, 0.0, 1.0) for _ in range(33)]
        base = {"nose": (0.5, 0.18), "left_shoulder": (0.45, 0.3), "right_shoulder": (0.55, 0.3),
                "left_hip": (0.47, 0.55), "right_hip": (0.53, 0.55), "left_wrist": (0.4, 0.5)}
        base.update(pts)
        for n, (x, y) in base.items():
            p[POSE[n]] = Landmark(x, y, 0.0, 1.0)
        return p
    body = Body()
    body.update(Frame(0, 0.0, pose=pose()))
    torso = body.scale                                            # 0.25 here
    checks = {
        "scale": abs(torso - 0.25) < 1e-9,
        "above": body.above("nose", "left_wrist") and not body.above("left_wrist", "nose")
                 and not body.above("left_wrist", "nose", margin=5),
        "below": body.below("left_hip", "left_shoulder"),
        "distance": abs(body.distance("left_shoulder", "right_shoulder") - 0.1 / 0.25) < 1e-9,
        "offset": all(abs(a - b) < 1e-9 for a, b in zip(body.offset("right_shoulder", "left_shoulder"), (0.4, 0.0))),
        "midpoint": abs(body.xy("shoulders")[0] - 0.5) < 1e-9}
    # angle: a right angle, then a straight line
    p = pose(left_shoulder=(0.4, 0.3), nose=(0.4, 0.4), left_wrist=(0.5, 0.4))
    body.update(Frame(1, 0.03, pose=p))
    right_angle = abs(body.angle("left_shoulder", "nose", "left_wrist") - 90) < 1e-6
    p = pose(left_shoulder=(0.3, 0.4), nose=(0.4, 0.4), left_wrist=(0.5, 0.4))
    body.update(Frame(2, 0.06, pose=p))
    straight = abs(body.angle("left_shoulder", "nose", "left_wrist") - 180) < 1e-6
    checks["angle"] = right_angle and straight
    # speed: the wrist moves 0.025 image units (= 0.1 torso) per 1/30 s = 3 torso lengths per second
    body = Body()
    body.update(Frame(0, 0.0, pose=pose()))
    body.speed("left_wrist")
    speeds = []
    for n in range(1, 8):
        body.update(Frame(n, n / 30, pose=pose(left_wrist=(0.4 + 0.025 * n, 0.5))))
        speeds.append(body.speed("left_wrist"))
    checks["speed"] = abs(speeds[-1] - 3.0) < 1e-6 and speeds[0] > 0
    held, cd, ris = Held(0.2), Cooldown(0.5), Rising()
    h = [held.update(c, t / 10) for t, c in enumerate([True, True, True, True, False, True])]
    checks["held"] = h == [False, False, True, True, False, False]
    checks["cooldown"] = [cd.fire(t) for t in (0.0, 0.2, 0.5, 0.9, 1.1)] == [True, False, True, False, True]
    checks["rising"] = [ris.update(c) for c in (False, True, True, False, True)] == [False, True, False, False, True]
    try:
        body.point("elbo")
        checks["unknown name"] = False
    except KeyError:
        checks["unknown name"] = True
    bad = [k for k, v in checks.items() if not v]
    print(f"toolbox: {len(checks) - len(bad)}/{len(checks)} checks ok" + (f"   FAILED: {bad}" if bad else ""))
    return not bad


def _engine_selftest() -> bool:
    """A made-up body through a tiny keyboard game and a tiny network game, with fake outputs."""
    class FakeKeys(Output):
        kind = "keyboard"
        def __init__(self):
            super().__init__()
            self.log = []
        def key_down(self, k): self.log.append(("down", k))
        def key_up(self, k): self.log.append(("up", k))
        def tap(self, k, hold=0.07): self.log.append(("tap", k))
        def mouse_down(self, b="left"): self.log.append(("down", "mouse_" + b))
        def mouse_up(self, b="left"): self.log.append(("up", "mouse_" + b))
        def mouse_move(self, dx, dy=0): pass
        def release_all(self): pass

    class FakeNet(Output):
        kind = "network"
        def __init__(self):
            super().__init__()
            self.packets = []
        def send(self, packet): self.packets.append(dict(packet))
        def release_all(self): pass

    def pose(knee_dy=0.0, hip_dy=0.0):
        p = [Landmark(0.5, 0.5, 0.0, 1.0) for _ in range(33)]
        for name, (x, y) in {"nose": (0.5, 0.18), "left_ear": (0.47, 0.17), "right_ear": (0.53, 0.17),
                             "left_shoulder": (0.45, 0.3), "right_shoulder": (0.55, 0.3),
                             "left_hip": (0.47, 0.55 + hip_dy), "right_hip": (0.53, 0.55 + hip_dy),
                             "left_knee": (0.47, 0.75 + knee_dy), "right_knee": (0.53, 0.75 + knee_dy)}.items():
            p[POSE[name]] = Landmark(x, y, 0.0, 1.0)
        return p

    fist = Hand("Right", [Landmark(0.5, 0.5, 0.0, 1.0) for _ in range(21)], gesture="Closed_Fist", gesture_score=0.9)

    def make(game, out):
        timers = ManualTimers()
        game.out, game.timers = out, timers
        game.prepare(custom={})
        return timers

    def run(game, timers, plan):
        """plan: list of (frame_factory, seconds); the fake output keeps the log."""
        t, i = 0.0, 0
        for make_frame, secs in plan:
            for _ in range(int(secs * 30)):
                timers.advance(t)
                game.step(make_frame(i, t))
                t += 1 / 30
                i += 1

    checks = {}
    # ---- keyboard game
    keys = FakeKeys()
    g = Ukiyo("selftest", output=keys)
    g.while_("crouching", hold("shift"))
    g.on("jump", press("space"), latch=0.4)
    g.while_gesture("Right", "Closed_Fist", hold("mouse_left"), needs="calibrated")
    timers = make(g, keys)
    standing = lambda i, t: Frame(i, t, pose=pose())
    run(g, timers, [(standing, 0.5)])
    g.calibrate_now()
    run(g, timers, [(standing, 0.5),
                    (lambda i, t: Frame(i, t, pose=pose(knee_dy=-0.08)), 0.2), (standing, 1.0),            # jump
                    (lambda i, t: Frame(i, t, pose=pose(hip_dy=0.07, knee_dy=0.06)), 1.0), (standing, 0.5),   # crouch
                    (lambda i, t: Frame(i, t, pose=pose(), hands=[fist]), 0.5), (standing, 0.3)])           # fist
    checks["jump taps space"] = ("tap", "space") in keys.log and keys.log.count(("tap", "space")) == 1
    checks["crouch holds shift"] = keys.log.index(("down", "shift")) < keys.log.index(("up", "shift"))
    checks["fist holds mouse"] = ("down", "mouse_left") in keys.log and ("up", "mouse_left") in keys.log
    # a rule that needs calibration does nothing before it
    keys2 = FakeKeys()
    g2 = Ukiyo("selftest2", output=keys2)
    g2.while_gesture("Right", "Closed_Fist", hold("mouse_left"), needs="calibrated")
    t2 = make(g2, keys2)
    run(g2, t2, [(lambda i, t: Frame(i, t, pose=pose(), hands=[fist]), 0.5)])
    checks["needs calibration"] = keys2.log == []
    # ---- network game
    net = FakeNet()
    g3 = Ukiyo("selftest3", output=net, preset="runner")
    g3.field("jump", event="jump", latch=0.4)
    g3.field("crouch", when="crouching")
    t3 = make(g3, net)
    run(g3, t3, [(standing, 0.5)])
    g3.calibrate_now()
    run(g3, t3, [(standing, 0.5), (lambda i, t: Frame(i, t, pose=pose(knee_dy=-0.08)), 0.2), (standing, 1.0),
                 (lambda i, t: Frame(i, t, pose=pose(hip_dy=0.07, knee_dy=0.06)), 1.0)])
    checks["packet every frame"] = len(net.packets) >= 90 and all({"jump", "crouch"} <= set(p) for p in net.packets)
    checks["packet jump latched"] = any(p["jump"] for p in net.packets) and not net.packets[0]["jump"]
    checks["packet crouch"] = any(p["crouch"] for p in net.packets)
    # ---- mistakes in a script get a clear message
    def raises(fn):
        try:
            fn()
        except ScriptError:
            return True
        return False
    bad = Ukiyo("bad", output="controller")
    checks["unknown button"] = raises(lambda: bad.on("jump", press("Z")))
    checks["while_ needs hold"] = raises(lambda: bad.while_("crouching", press("A")))
    checks["network rejects press"] = raises(lambda: Ukiyo("n", output="network").on("jump", press("A")))
    checks["bad output"] = raises(lambda: Ukiyo("x", output="joystick"))
    checks["too-new script"] = raises(lambda: Ukiyo("x", requires=API_VERSION + 1))
    failed = [k for k, v in checks.items() if not v]
    print(f"engine: {len(checks) - len(failed)}/{len(checks)} checks ok" + (f"   FAILED: {failed}" if failed else ""))
    return not failed


def selftest():
    """Runs the tracker on blank and noise images: proves models load, Frame comes out, drawing works."""
    import numpy as np
    tracker = Tracker()
    ok = True
    try:
        rng = np.random.default_rng(0)
        for i, image in enumerate([np.zeros((480, 640, 3), np.uint8),
                                   rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)]):
            frame = tracker.process(image)
            draw_frame(image, frame, 30.0)
            good = isinstance(frame, Frame) and frame.index == i and isinstance(frame.hands, list)
            print(f"frame {i}: pose={'yes' if frame.pose else 'no'}, hands={len(frame.hands)}, ok={good}")
            ok &= good
    finally:
        tracker.close()
    ok &= _moves_selftest()
    ok &= _hands_selftest()
    ok &= _toolbox_selftest()
    ok &= _outputs_selftest()
    ok &= _engine_selftest()
    print("selftest passed" if ok else "selftest FAILED")
    return 0 if ok else 1


# =====================================================================================================
# Reading and scanning a game script without running it (the launcher, the community list and --scan use these)
# =====================================================================================================

SAFE_IMPORTS = {"ukiyo_core", "sys", "pathlib", "math", "time", "random", "collections", "dataclasses", "typing",
                "enum", "itertools", "functools", "statistics", "__future__"}
_RISKY_CALLS = {
    "open": "opens a file", "exec": "runs code made from text", "eval": "runs code made from text",
    "compile": "builds code from text", "__import__": "imports a module by name", "input": "waits for typing",
    "breakpoint": "starts a debugger", "getattr": "reaches things by name (can hide what it uses)",
    "setattr": "changes things by name", "delattr": "deletes things by name", "globals": "reaches hidden internals",
    "locals": "reaches hidden internals", "vars": "reaches hidden internals",
}
_RISKY_METHODS = {
    "write_text": "writes a file", "write_bytes": "writes a file", "read_text": "reads a file",
    "read_bytes": "reads a file", "open": "opens a file", "unlink": "deletes a file", "rmdir": "deletes a folder",
    "rmtree": "deletes a folder", "rename": "renames a file", "mkdir": "makes a folder",
    "touch": "makes a file", "chmod": "changes file permissions", "symlink_to": "makes a link", "iterdir": "lists files",
    "glob": "lists files", "rglob": "lists files", "system": "runs a program", "popen": "runs a program",
    "startfile": "opens a program or file", "urlopen": "uses the internet",
}
_RISKY_ATTRS = {
    "modules": "reaches every loaded module (including ones that touch files and the internet)",
    "os": "reaches the os module", "shutil": "reaches the shutil module", "subprocess": "reaches subprocess",
    "socket": "reaches the network", "urllib": "reaches the internet", "ctypes": "reaches Windows directly",
    "importlib": "imports modules by name", "builtins": "reaches Python's built-ins", "runpy": "runs other code",
    "__subclasses__": "reaches hidden internals", "__globals__": "reaches hidden internals",
    "__builtins__": "reaches Python's built-ins", "__code__": "reaches hidden internals",
    "__dict__": "reaches hidden internals", "__bases__": "reaches hidden internals", "__mro__": "reaches hidden internals",
    "__class__": "reaches hidden internals", "__getattribute__": "reaches hidden internals",
    "__loader__": "reaches hidden internals", "__import__": "imports a module by name",
}
_RISKY_NAMES = {"__builtins__": "reaches Python's built-ins", "__loader__": "reaches hidden internals",
                "__spec__": "reaches hidden internals"}


def scan_script(source: str) -> list:
    """Things in a game script worth a human look before running it: imports beyond the core and a few harmless
    standard modules, files, programs, the internet, and tricks that hide what code does. A heuristic, not a
    guarantee: an empty list means nothing obvious, never "safe". Returns [{"line": n, "text": "..."}]."""
    import ast
    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        return [{"line": e.lineno or 0, "text": f"Python syntax error: {e.msg}"}]
    found, seen = [], set()

    def flag(node, text):
        key = (getattr(node, "lineno", 0), text)
        if key not in seen:
            seen.add(key)
            found.append({"line": key[0], "text": text})

    core_modules = {k for k, v in globals().items() if type(v).__name__ == "module"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] not in SAFE_IMPORTS:
                    flag(node, f"imports {a.name} (scripts only need ukiyo_core and a few plain Python modules)")
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if node.level or mod not in SAFE_IMPORTS:
                flag(node, f"imports from {node.module or '.'} (scripts only need ukiyo_core and a few plain "
                           f"Python modules)")
            elif mod == "ukiyo_core":
                for a in node.names:
                    if a.name == "*" or a.name in core_modules or a.name.startswith("_"):
                        flag(node, f"takes {a.name} from ukiyo_core (not part of the script API)")
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name) and fn.id in _RISKY_CALLS:
                flag(node, f"calls {fn.id}(): {_RISKY_CALLS[fn.id]}")
            elif isinstance(fn, ast.Attribute) and fn.attr in _RISKY_METHODS:
                flag(node, f"calls .{fn.attr}(): {_RISKY_METHODS[fn.attr]}")
        elif isinstance(node, ast.Attribute) and node.attr in _RISKY_ATTRS:
            flag(node, f"uses .{node.attr}: {_RISKY_ATTRS[node.attr]}")
        elif isinstance(node, ast.Name) and node.id in _RISKY_NAMES:
            flag(node, f"uses {node.id}: {_RISKY_NAMES[node.id]}")
    found.sort(key=lambda f: f["line"])
    return found


def script_info(source: str, filename: str = "game.py") -> dict:
    """Name, output, help text, gestures and needed core API of a game script, read from its source (never run)."""
    import ast
    stem = Path(filename).stem
    info = {"id": stem, "file": Path(filename).name, "name": stem.replace("_", " ").title(), "output": "keyboard",
            "help": "", "about": "", "needs": [], "optional": [], "requires": 1, "author": "", "version": "",
            "error": None}
    try:
        tree = ast.parse(source, filename=info["file"])
    except SyntaxError as e:
        info["error"] = f"Python syntax error on line {e.lineno}: {e.msg}"
        return info
    doc = (ast.get_docstring(tree) or "").strip()
    info["help"] = doc
    info["about"] = doc.splitlines()[0].strip() if doc else ""
    found = False

    def const(node):
        return node.value if isinstance(node, ast.Constant) else None

    for node in tree.body:                                   # __author__ = "..." / __version__ = "..." at the top
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name, value = node.targets[0].id, const(node.value)
            if name in ("__author__", "__version__") and isinstance(value, (str, int, float)):
                info[name.strip("_")] = str(value).strip()[:60]
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        fname = fn.id if isinstance(fn, ast.Name) else fn.attr if isinstance(fn, ast.Attribute) else None
        kw = {k.arg: const(k.value) for k in node.keywords if k.arg}
        if fname == "Ukiyo":
            found = True
            args = [const(a) for a in node.args]
            name = kw.get("name") or (args[0] if args else None)
            if isinstance(name, str) and name.strip():
                info["name"] = name.strip()
            out = kw.get("output") or (args[1] if len(args) > 1 else None)
            if out in ("keyboard", "controller", "network"):
                info["output"] = out
            if isinstance(kw.get("requires"), int):
                info["requires"] = kw["requires"]
        elif fname == "needs_gestures":
            names = [const(a) for a in node.args if isinstance(const(a), str)]
            info["optional" if kw.get("optional") else "needs"].extend(names)
    if not found:
        info["error"] = "this isn't a Ukiyo game script (it never creates Ukiyo(...))"
    elif info["requires"] > API_VERSION:
        info["error"] = (f"this script needs a newer Ukiyo (core API {info['requires']}; this one has "
                         f"{API_VERSION})")
    return info


def scan_report(path) -> int:
    """--scan: print what a script is and anything in it worth a look before running it."""
    path = Path(path)
    try:
        source = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:
        print(f"Can't read {path}: {e}")
        return 1
    info = script_info(source, path.name)
    print(f"{info['name']}  ({info['output']}{', by ' + info['author'] if info['author'] else ''})")
    if info["about"]:
        print(f"  {info['about']}")
    if info["error"]:
        print(f"PROBLEM: {info['error']}")
    flags = scan_script(source)
    if flags:
        print("Worth a look before you run it:")
        for f in flags:
            print(f"  line {f['line']}: {f['text']}")
    else:
        print("Nothing unusual found (that's a quick check, not a promise: read scripts from strangers).")
    return 1 if info["error"] else 0


_RUN_CALLED = False


def run_script(path, mode_env: str) -> int:
    """Run a game script file in check or dry-run mode, reporting mistakes in plain words."""
    import runpy
    import traceback
    global _RUN_CALLED
    path = Path(path)
    if not path.is_file():
        print(f"No such file: {path}")
        return 1
    os.environ[mode_env] = "1"
    sys.path.insert(0, str(path.resolve().parent))
    _RUN_CALLED = False
    try:
        runpy.run_path(str(path), run_name="__main__")
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
        if isinstance(e.code, str):
            print(e.code)
        return code
    except Exception as e:
        tb = [f for f in traceback.extract_tb(e.__traceback__) if Path(f.filename).resolve() == path.resolve()]
        where = f" (line {tb[-1].lineno}: {tb[-1].line})" if tb else ""
        print(f"PROBLEM in {path.name}: {type(e).__name__}: {e}{where}")
        return 1
    if not _RUN_CALLED:
        print(f"PROBLEM in {path.name}: it never calls game.run(). End the script with:\n"
              f"    if __name__ == \"__main__\":\n        sys.exit(game.run())")
        return 1
    return 0


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="ukiyo_core.py", description="Ukiyo core: try the tracking from the command line.")
    ap.add_argument("--moves", action="store_true", help="skeleton + the common moves live (press c to calibrate)")
    ap.add_argument("--hands", action="store_true", help="hands live: gestures, recorded gestures, fingers, pointing")
    ap.add_argument("--record-gesture", metavar="NAME", help="record your own hand pose, e.g. claw")
    ap.add_argument("--hand", choices=["Left", "Right", "either"], default="either", help="hand to record (default either)")
    ap.add_argument("--tolerance", choices=list(TOLERANCE), default="normal", help="how exact the pose must be")
    ap.add_argument("--seconds", type=float, default=3.0, help="how long to hold the pose while recording")
    ap.add_argument("--list-gestures", action="store_true", help="list recorded gestures")
    ap.add_argument("--delete-gesture", metavar="NAME", help="delete a recorded gesture")
    ap.add_argument("--test-output", choices=["check", "keyboard", "gamepad", "network"],
                    help="try an output for real: check (what is installed), keyboard, gamepad, network")
    ap.add_argument("--camera-test", action="store_true", help="measure the webcam's real speed")
    ap.add_argument("--selftest", action="store_true", help="check the tracker, moves and hands work (no camera)")
    ap.add_argument("--check", metavar="SCRIPT", help="check a game script: loads it and plays made-up moves (no camera, nothing sent)")
    ap.add_argument("--try", dest="try_", metavar="SCRIPT", help="play a game script with the camera, but only PRINT what it would press")
    ap.add_argument("--scan", metavar="SCRIPT", help="read a game script without running it: what it is, and anything worth a look")
    a = ap.parse_args(argv)
    if a.check:
        return run_script(a.check, "UKIYO_CHECK")
    if a.try_:
        return run_script(a.try_, "UKIYO_DRY_RUN")
    if a.scan:
        return scan_report(a.scan)
    if a.selftest:
        return selftest()
    if a.camera_test:
        return camera_test()
    if a.test_output:
        return test_output(a.test_output)
    if a.list_gestures:
        return list_gestures()
    if a.delete_gesture:
        try:
            print("Deleted." if GestureStore().delete(a.delete_gesture) else "No gesture with that name.")
        except GestureError as e:
            print(e)
            return 1
        return 0
    if a.record_gesture:
        try:
            check_gesture_name(a.record_gesture)
        except GestureError as e:
            print(e)
            return 1
        return hands_view({"name": a.record_gesture, "side": a.hand, "seconds": a.seconds, "tolerance": a.tolerance})
    if a.hands:
        return hands_view()
    return view(a.moves)


if __name__ == "__main__":
    sys.exit(main())
