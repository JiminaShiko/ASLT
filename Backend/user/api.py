"""
Flask bridge from the HTML translator to the ASL landmark console pipeline.

Shares the detector, backend, frame gate, smoother, motion rules, and overlay
renderer with asl_landmark_app/src/live.py. Registered on the main app in
Backend/app.py.
"""

import base64
import gc
import io
import json
import math
import os
import re
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("ABSL_PROPAGATE_CXX_STD", "1")

import cv2
import numpy as np
from flask import Blueprint, current_app, jsonify, request, send_file, session as flask_session
from PIL import Image
from werkzeug.utils import secure_filename

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_DIR.parent
MODEL_DIR = PROJECT_ROOT / "Model"
LANDMARK_APP = MODEL_DIR / "asl_landmark_app"
sys.path.insert(0, str(MODEL_DIR))

from asl_landmark_app.src import config as landmark_config  # noqa: E402
from asl_landmark_app.src import hand_backend, live as landmark_live  # noqa: E402
from asl_landmark_app.src import normalize, smoothing  # noqa: E402
from videoModel.src import config as words_config  # noqa: E402
from .translation_log import SIGN_TO_TEXT, record_translation  # noqa: E402
from .tracking import (  # noqa: E402
    PoseOverlay, body_points, hand_points, head_payload, packed_hand_points,
)

MAX_SIDE = 560       # matches the page's LIVE_MAX_SIDE; smaller = faster decode
# A live camera sends about 30 frames a second. A session that sent nothing
# for this long belongs to a closed or reloaded page and must not keep its
# MediaPipe graph and torch model alive.
LIVE_IDLE_SECONDS = 30.0
MAX_UPLOAD_VIDEO_BYTES = 25 * 1024 * 1024
MAX_UPLOAD_VIDEO_SECONDS = 20
UPLOAD_VIDEO_EXTENSIONS = {".avi", ".m4v", ".mkv", ".mov", ".mp4", ".webm"}
TTS_MAX_CHARS = 500
TTS_CHUNK_CHARS = 200
TTS_TIMEOUT = 15
TTS_LANG_PATTERN = re.compile(r"^[a-z]{2,3}(?:-[a-z]{2,4})?$")
DEFAULT_SETTINGS = {
    "profile": landmark_config.PROFILE_DEFAULT,
    "backend": "torch",
    # Letters: 0.75 floor, 5 of the last 7 frames must agree, and 1.2 s of
    # silence after a written letter.
    "conf": 0.75,
    "margin": 0.10,
    "pair_margins": None,
    "vote": 7,
    "min_votes": 5,
    "cooldown": 1.2,
    "hold": 0.5,
    "motion": True,
    # Body/face trace is opt-in. The browser hand tracker already supplies the
    # hand skeleton, so enabling the server-side Holistic graph by default only
    # spent CPU and GPU/TFLite memory on every camera page.
    "landmarks": False,
    "motion_debug": False,
    "mirror": False,
    "recover": 2,
    "recover_every": 5,
    "recover_conf": 0.3,
    "recover_flip": True,
    "jz": "",
    "calibrate_reps": 3,
}
WORD_DEFAULT_SETTINGS = {
    # The camera pages post on a 30 fps grid, but a 560 px JPEG round trip
    # measures 24-36 ms here and the word model counts frames for its
    # onset/rest debounce, so the declared rate must be the real one:
    # TARGET_LIVE_FPS is the rate the model's own benchmark targets.
    "fps": float(words_config.TARGET_LIVE_FPS),
    "stride": max(1, int(words_config.LIVE_STRIDE)),
    "buffer": float(words_config.BUFFER_SECONDS),
    # The live cut reading needs a lower floor than the offline clip policy;
    # LIVE_CONFIDENCE_MIN carries the measurement that chose it.
    "conf": float(words_config.LIVE_CONFIDENCE_MIN),
    "margin": float(words_config.MARGIN_MIN),
    # A word must be read the same way on this many consecutive frames, and no
    # two words are typed closer together than "cooldown" seconds.
    "min_run": int(words_config.MIN_RUN_READINGS),
    "cooldown": float(words_config.COMMIT_COOLDOWN_S),
}
# The number model owns its weights but shares this feature code and the letter
# pipeline. Digits are static handshapes, so there is no motion/J-Z stage.
NUMBER_MODEL_DIR = MODEL_DIR / "numberModel" / "models"
NUMBER_WEIGHTS = NUMBER_MODEL_DIR / "asl_numbers.pt"
NUMBER_META = NUMBER_MODEL_DIR / "asl_numbers.meta.json"
NUMBER_DEFAULT_SETTINGS = {
    # Digits: 0.80 floor, 5 of the last 7 frames must agree, 1.2 s cooldown.
    "conf": 0.80,
    "margin": 0.10,
    "vote": 7,
    "min_votes": 5,
    "cooldown": 1.2,
    "hold": 0.5,
    "recover": 2,
    "recover_every": 5,
    "recover_conf": 0.3,
    "recover_flip": True,
}

api_bp = Blueprint("asl_translation_api", __name__)

SESSIONS = {}
SESSIONS_LOCK = threading.Lock()
WORD_SESSIONS = {}
WORD_SESSIONS_LOCK = threading.Lock()
NUMBER_SESSIONS = {}
NUMBER_SESSIONS_LOCK = threading.Lock()
STATIC_DETECTOR_LOCK = threading.Lock()
STATIC_DETECTOR = None
STATIC_RECOVERY = None


def _close_owned_sessions(store, lock, owner):
    """Close a user's previous sessions before opening a new one.

    Navigating away from a camera page without pressing Stop (or reloading it)
    used to leave its session running in the server: its frame loop kept the
    Torch model and, for words, a whole Holistic graph alive. Starting a new
    session for the same account now retires the old one first, so switching
    models cannot accumulate MediaPipe graphs until AllocateTensors fails.
    Anonymous sessions (owner is None) are left alone so they cannot collide.
    """
    if owner is None:
        return
    with lock:
        stale = [key for key, value in store.items()
                 if getattr(value, "owner", None) == owner]
        sessions = [store.pop(key) for key in stale]
    for session in sessions:
        try:
            session.close()
        except Exception:
            pass


def _retire_owned_sessions(owner):
    """Close this account's sessions in every live store.

    A page can leave a letters session behind and then open a word session; the
    stale letters session is in a different dict, so each start has to sweep all
    three stores or a crashed/reloaded page keeps its old pipeline alive.
    """
    _close_owned_sessions(SESSIONS, SESSIONS_LOCK, owner)
    _close_owned_sessions(WORD_SESSIONS, WORD_SESSIONS_LOCK, owner)
    _close_owned_sessions(NUMBER_SESSIONS, NUMBER_SESSIONS_LOCK, owner)


def _reap_idle_sessions(now: float | None = None) -> int:
    """Close camera sessions that sent no frame for LIVE_IDLE_SECONDS.

    A page that is closed or reloaded without Stop leaves its session behind.
    Anonymous sessions have no owner to retire them, so idle time is the only
    sign that the page is gone. Each closed session releases its MediaPipe
    graph and torch model, which is what ran the server out of memory when
    old sessions piled up.
    """
    now = time.monotonic() if now is None else now
    closed = 0
    for store, lock in ((SESSIONS, SESSIONS_LOCK),
                        (WORD_SESSIONS, WORD_SESSIONS_LOCK),
                        (NUMBER_SESSIONS, NUMBER_SESSIONS_LOCK)):
        with lock:
            stale = [key for key, value in store.items()
                     if now - getattr(value, "last_activity", 0.0)
                     > LIVE_IDLE_SECONDS]
            sessions = [store.pop(key) for key in stale]
        for session in sessions:
            closed += 1
            try:
                session.close()
            except Exception:
                pass
    if closed:
        gc.collect()
    return closed


@lru_cache(maxsize=8)
def get_backend(name, profile):
    return landmark_live.build_backend(name, profile=profile)


class _NumberTorchBackend:
    """The numbers MLP; TorchBackend reads the letter config, so it cannot load this one."""

    name = "torch"

    def __init__(self, weights, meta):
        import torch
        from asl_landmark_app.src import model as landmark_model

        self.torch = torch
        self.net = landmark_model.load_model(
            weights, int(meta["model"]["in_dim"]), len(meta["labels"]),
            tuple(meta["model"]["hidden"]), float(meta["model"]["dropout"]),
        )

    def __call__(self, feats):
        with self.torch.no_grad():
            logits = self.net(self.torch.from_numpy(feats[None, :]))
            return self.torch.softmax(logits, 1).numpy()[0]


@lru_cache(maxsize=1)
def get_number_backend():
    """Load the trained 0-9 model; fails before the first frame on feature drift."""
    if not (NUMBER_WEIGHTS.is_file() and NUMBER_META.is_file()):
        raise ValueError(
            "The number model is not installed: "
            f"{NUMBER_WEIGHTS} and {NUMBER_META}")
    meta = json.loads(NUMBER_META.read_text(encoding="utf-8"))
    want, have = normalize.feature_dim(), int(meta["model"]["in_dim"])
    if want != have:
        raise ValueError(
            f"Feature mismatch: the number model takes {have} inputs, but "
            f"normalize.features() returns {want}. Retrain it: "
            "python src/train.py --profile numbers (in Model/numberModel).")
    return _NumberTorchBackend(NUMBER_WEIGHTS, meta), meta["labels"]


def validate_number_settings(payload):
    settings = dict(NUMBER_DEFAULT_SETTINGS)
    if payload:
        settings.update(payload)
    for key in ("conf", "margin", "recover_conf"):
        settings[key] = float(settings[key])
        if not 0.0 <= settings[key] <= 1.0:
            raise ValueError(f"{key} must be between 0 and 1")
    settings["vote"] = int(settings["vote"])
    settings["min_votes"] = int(settings["min_votes"])
    settings["cooldown"] = float(settings["cooldown"])
    settings["hold"] = float(settings["hold"])
    settings["recover"] = int(settings["recover"])
    settings["recover_every"] = int(settings["recover_every"])
    if not 1 <= settings["vote"] <= 60:
        raise ValueError("vote must be between 1 and 60")
    if not 1 <= settings["min_votes"] <= settings["vote"]:
        raise ValueError("min_votes must be between 1 and vote")
    if not 0.0 <= settings["cooldown"] <= 10.0:
        raise ValueError("cooldown must be between 0 and 10 seconds")
    if not 0.0 <= settings["hold"] <= 10.0:
        raise ValueError("hold must be between 0 and 10 seconds")
    if settings["recover"] < 0 or settings["recover_every"] < 1:
        raise ValueError("recovery frame counts are invalid")
    return settings


def available_profiles():
    return [
        profile for profile in sorted(landmark_config.PROFILES)
        if landmark_config.model_path(profile).is_file()
        and landmark_config.meta_path(profile).is_file()
    ]


def validate_settings(payload):
    settings = dict(DEFAULT_SETTINGS)
    if payload:
        settings.update(payload)
    if settings["profile"] not in available_profiles():
        raise ValueError(f"Unknown or unavailable model profile: {settings['profile']}")
    if settings["backend"] not in ("torch", "onnx"):
        raise ValueError("backend must be 'torch' or 'onnx'")
    for key, low, high in (
        ("conf", 0.0, 1.0), ("margin", 0.0, 1.0),
        ("recover_conf", 0.0, 1.0),
    ):
        settings[key] = float(settings[key])
        if not low <= settings[key] <= high:
            raise ValueError(f"{key} must be between {low} and {high}")
    settings["vote"] = int(settings["vote"])
    settings["min_votes"] = int(settings["min_votes"])
    settings["cooldown"] = float(settings["cooldown"])
    settings["hold"] = float(settings["hold"])
    if not 1 <= settings["vote"] <= 60:
        raise ValueError("vote must be between 1 and 60")
    if not 1 <= settings["min_votes"] <= settings["vote"]:
        raise ValueError("min_votes must be between 1 and vote")
    if not 0.0 <= settings["cooldown"] <= 10.0:
        raise ValueError("cooldown must be between 0 and 10 seconds")
    if not 0.0 <= settings["hold"] <= 10.0:
        raise ValueError("hold must be between 0 and 10 seconds")
    settings["recover"] = int(settings["recover"])
    settings["recover_every"] = int(settings["recover_every"])
    settings["calibrate_reps"] = int(settings["calibrate_reps"])
    if settings["recover"] < 0 or settings["recover_every"] < 1:
        raise ValueError("recovery frame counts are invalid")
    if settings["calibrate_reps"] < 1:
        raise ValueError("calibrate_reps must be at least 1")
    pair_spec = settings["pair_margins"]
    settings["pairs"] = (
        landmark_live.resolve_pair_margins(pair_spec)
        if pair_spec is not None else dict(landmark_live.PAIR_MARGINS)
    )
    settings["jz"] = str(settings["jz"] or "")
    settings["jz_thresholds"] = (
        landmark_live.parse_spec(settings["jz"]) if settings["jz"] else {}
    )
    return settings


def json_safe(value):
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def decode_image(data_url_or_b64):
    # a binary frame (the page posts raw JPEG bytes) or a data URL / base64
    if isinstance(data_url_or_b64, (bytes, bytearray)):
        return Image.open(io.BytesIO(bytes(data_url_or_b64))).convert("RGB")
    b64 = data_url_or_b64
    if "," in b64:
        b64 = b64.split(",", 1)[1]
    return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")


def reduce_image(image):
    width, height = image.size
    longest = max(width, height)
    if longest <= MAX_SIDE:
        return image
    scale = MAX_SIDE / longest
    return image.resize(
        (max(1, round(width * scale)), max(1, round(height * scale))),
        Image.Resampling.LANCZOS,
    )


def image_to_bgr(image):
    return cv2.cvtColor(np.asarray(image.convert("RGB"), dtype=np.uint8),
                        cv2.COLOR_RGB2BGR)


def image_to_rgb(image):
    return np.ascontiguousarray(np.asarray(image.convert("RGB"),
                                           dtype=np.uint8))


class LiveSession:
    def __init__(self, raw_settings):
        self.lock = threading.RLock()
        self.owner = None
        self.settings = validate_settings(raw_settings)
        self.backend, self.labels = get_backend(
            self.settings["backend"], self.settings["profile"])
        # Built on the first image frame: landmark frames from the page never need it.
        self.detector = None
        # Temporal filter: the same smoothed landmarks feed the classifier, the
        # stroke head and the overlay, so the skeleton and the reading agree.
        self.filter = smoothing.LandmarkFilter() if smoothing.smoothing_enabled() else None
        self.recovery = (
            hand_backend.Recovery(
                conf=self.settings["recover_conf"],
                after=self.settings["recover"],
                every=self.settings["recover_every"],
                flip=self.settings["recover_flip"],
            ) if self.settings["recover"] else None
        )
        self.smoother = landmark_live.Smoother(
            conf=self.settings["conf"],
            vote=self.settings["vote"],
            hold=self.settings["hold"],
            min_votes=self.settings["min_votes"],
            cooldown=self.settings["cooldown"],
        )
        self.motion = landmark_live.MotionDecider()
        if self.settings["jz_thresholds"]:
            self.motion.apply_thresholds(
                self.settings["jz_thresholds"],
                source="web --jz " + self.settings["jz"],
            )
        self.text = ""
        self.text_version = 0
        self.landmarks = None
        self.held = None
        self.held_conf = 0.0
        self.call = landmark_live.blank_call()
        self.motion_letter = None
        self.fps = 0.0
        self.frames = 0
        self.hands = 0
        self.started_at = time.monotonic()
        self.last_activity = self.started_at
        self.last_frame_ms = 0.0
        # Two landmark frames can be in flight at once. Reading an older one
        # after a newer one would put the J/Z window and the hold timer out of
        # time order, so the frame sequence is checked and stale frames are
        # answered with the current reading instead of being processed.
        self.last_seq = None
        # EMA of arrival intervals, so the readout follows the live rate instead
        # of averaging in a slow start for the rest of the session.
        self._last_frame_mono = 0.0
        self.streak = 0
        self.cal = None
        self.cal_result = None
        self.force_next = False
        self.recent_commits = []
        # One note per typed letter: the top-3 the model saw and whether the
        # letter came out of an UNCERTAIN / low-confidence stretch. Returned
        # when the session stops so the page can attach it to history.
        self.commit_notes = []
        self.uncertain_at = {}
        self.started_wall = time.time()
        # Body/face trace for the overlay only; recognition still runs on the
        # hand detector, so enabling it can never change a reading. The pass
        # runs on a worker thread so the answer never waits for it.
        self.pose = PoseOverlay() if self.settings["landmarks"] else None
        self._pose_lock = threading.Lock()
        self._pose_busy = False
        self._pose_payload = {"head": {"lines": [], "dots": []}, "body": []}
        self.overlay = {"hands": [], "head": {"lines": [], "dots": []},
                        "body": []}
        self.last_recovery = ""

    def process_frame(self, image=None, landmarks=None, browser=False,
                      seq=None):
        with self.lock:
            if seq is not None and self.last_seq is not None \
                    and seq <= self.last_seq:
                self.last_activity = time.monotonic()
                return self.response()
            if seq is not None:
                self.last_seq = seq
            started = time.perf_counter()
            now_mono = time.monotonic()
            self.last_activity = now_mono
            self.frames += 1
            if self._last_frame_mono:
                interval = now_mono - self._last_frame_mono
                if interval > 0:
                    instant = 1.0 / interval
                    self.fps = (instant if self.fps <= 0 else
                                self.fps * 0.85 + instant * 0.15)
            self._last_frame_mono = now_mono
            rgb = None
            if browser:
                # The page's hand tracker already found the landmarks, so this
                # frame skips decoding, detection and recovery entirely.
                result = hand_backend.HandResult(landmarks, None, 0.0)
                self.streak = 0 if landmarks is not None else self.streak + 1
                self.last_recovery = ""
                # An optional image still feeds the body/face trace only.
                if image is not None and self.pose is not None:
                    rgb = image_to_rgb(reduce_image(image))
            else:
                if self.detector is None:
                    self.detector = hand_backend.create_detector(static=False)
                image = reduce_image(image)
                # Only the overlay needs RGB; recognition converts BGR itself, so
                # skip the extra round trip when the trace is off.
                if self.pose is not None:
                    rgb = image_to_rgb(image)
                    frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                else:
                    frame = image_to_bgr(image)
                timestamp_ms = int((now_mono - self.started_at) * 1000)
                result, how = hand_backend.detect_frame(
                    self.detector, frame, timestamp_ms, self.recovery,
                    empty_streak=self.streak + 1,
                )
                self.last_recovery = how if how in ("direct_0.3", "flip_0.3") else ""
                self.streak = self.streak + 1 if result.landmarks is None else 0
            # Recognition runs on the raw landmarks the models were trained on;
            # the filter exists to stop the drawn skeleton vibrating. Smoothing
            # the input would change probabilities nobody measured.
            lms = result.landmarks
            if lms is None:
                if self.filter is not None:
                    self.filter.reset()
                self.landmarks = None
            elif self.filter is not None:
                self.landmarks = self.filter(lms, now_mono)
            else:
                self.landmarks = lms
            call = landmark_live.blank_call()
            now = time.time()
            if lms is not None:
                self.hands += 1
                probabilities = self.backend(normalize.features(lms))
                call = landmark_live.frame_call(
                    probabilities, self.labels, self.settings["conf"],
                    self.settings["margin"], pairs=self.settings["pairs"],
                )
            if self.settings["motion"]:
                if lms is None:
                    self.motion.reset()
                else:
                    shown = call["top3"][0][0] if call["top3"] else None
                    if self.cal is not None and not self.cal.done:
                        motion_letter = self.cal.step(
                            now, lms, shown, call["conf"])
                        if self.cal.done:
                            self.cal_result = self.cal.result
                            self.cal = None
                    else:
                        motion_letter = self.motion.update(
                            now, lms, shown, call["conf"])
                    if motion_letter:
                        self.text += motion_letter
                        self.text_version += 1
                        self.motion_letter = motion_letter
                        self.recent_commits.append(motion_letter)
                        self._note_commit(motion_letter, now, source="motion")
            # Only a frame at or above the letter floor votes, and the sign is
            # written once 5 of the last 7 frames agree on it (Smoother); the
            # cut-off motion represented by held/blocks_static is unchanged.
            top_letter = call["top3"][0][0] if call["top3"] else None
            smoother_letter = top_letter
            if self.settings["motion"] and self.motion.blocks_static(top_letter, now):
                smoother_letter = None
            if call["top3"] and (call["uncertain"] or call["low_conf"]):
                self.uncertain_at[top_letter] = now
            force, self.force_next = self.force_next, False
            held, typed, held_conf = self.smoother.step(
                smoother_letter, call["conf"], now, force=force,
                hand_present=lms is not None,
                gate=self.settings["conf"],
            )
            if typed:
                self.text += typed
                self.text_version += 1
                self.recent_commits.append(typed)
                self._note_commit(typed, now, call,
                                  confidence=held_conf or call["conf"])
            self.held = held
            self.held_conf = held_conf or call["conf"]
            self.call = call
            self.last_frame_ms = (time.perf_counter() - started) * 1000.0
            self.recent_commits = self.recent_commits[-8:]
            overlay = {
                "hands": ([hand_points(self.landmarks)]
                          if self.landmarks is not None else []),
                "head": {"lines": [], "dots": []},
                "body": [],
            }
            if self.pose is not None and rgb is not None:
                with self._pose_lock:
                    payload = self._pose_payload
                overlay["head"] = payload["head"]
                overlay["body"] = payload["body"]
                self._pose_tick(rgb)
            self.overlay = overlay
            return self.response()

    def _pose_tick(self, rgb):
        """One throttled Holistic pass on a worker thread; the frame never waits."""
        pose = self.pose
        if pose is None:
            return
        with self._pose_lock:
            if self._pose_busy:
                return
            self._pose_busy = True

        def run():
            try:
                payload = pose.update(rgb)
            except Exception:
                payload = None
            with self._pose_lock:
                if payload is not None:
                    self._pose_payload = payload
                self._pose_busy = False

        threading.Thread(target=run, name="pose-overlay", daemon=True).start()

    def _note_commit(self, letter, now, call=None, confidence=0.0,
                     source="classifier"):
        """Record one typed letter: what it was, and what else was possible."""
        call = call or {}
        top = [[str(label), float(probability)]
               for label, probability in (call.get("top3") or [])][:3]
        reason = ""
        if call.get("uncertain"):
            reason = "margin"
        elif call.get("low_conf"):
            reason = "confidence"
        recent_uncertain = self.uncertain_at.get(letter, 0.0) >= now - 2.0
        self.commit_notes.append({
            "letter": str(letter),
            "at": round(now - self.started_wall, 2),
            "guess": bool(source == "classifier"
                          and (reason or recent_uncertain)),
            "source": source,
            "reason": reason,
            "confidence": float(confidence),
            "top": top,
        })
        if len(self.commit_notes) > 120:
            del self.commit_notes[:-120]

    def response(self):
        call = self.call
        return {
            "letter": call["top3"][0][0] if call["top3"] else "-",
            "confidence": float(call["conf"]),
            "hand_found": self.landmarks is not None,
            "held": self.held,
            "held_confidence": float(self.held_conf),
            "text": self.text,
            "text_version": self.text_version,
            "top_predictions": [
                {"text": label, "confidence": float(probability)}
                for label, probability in call["top3"]
            ],
            "uncertain": bool(call["uncertain"]),
            "low_conf": bool(call["low_conf"]),
            "margin": float(call["margin"]),
            "required_margin": float(call["need"]),
            "pair": call["pair"] if call["collide"] else "",
            "progress": float(self.smoother.hold_progress(time.time())),
            "fps": float(self.fps),
            "frame_ms": float(self.last_frame_ms),
            "frames": self.frames,
            "hands": self.hands,
            "backend": getattr(self.backend, "name", self.settings["backend"]),
            "model_profile": self.settings["profile"],
            # True only when this session built the server-side Holistic graph.
            # The page uses it to stop shipping pose images that nothing reads.
            "pose": self.pose is not None,
            "motion_hint": self.motion.hint() if self.settings["motion"] else "",
            "motion_debug": dict(self.motion.debug),
            "last_motion": self.motion.last,
            "motion_letter": self.motion_letter,
            "recovery": self.recovery.summary() if self.recovery else "disabled",
            "recovered_by": self.last_recovery,
            "thresholds": self.motion.thresholds(),
            "threshold_source": self.motion.threshold_source or "shipped defaults",
            "calibration": (
                {"prompt": self.cal.prompt(), "progress": self.cal.progress()}
                if self.cal is not None and not self.cal.done else None
            ),
            "calibration_result": json_safe(
                dict(self.cal_result, defaults=landmark_live.MotionDecider.DEFAULTS)
                if self.cal_result else None
            ),
            "commits": list(self.recent_commits),
            "overlay": self.overlay,
        }

    def action(self, name):
        with self.lock:
            if name == "commit":
                self.force_next = True
            elif name == "space":
                self.text += " "
                self.text_version += 1
            elif name == "backspace":
                removed = self.text[-1:]
                self.text = self.text[:-1]
                self.text_version += 1
                if removed and removed != " ":
                    if self.recent_commits:
                        self.recent_commits.pop()
                    if self.commit_notes:
                        self.commit_notes.pop()
            elif name == "clear":
                self.text = ""
                self.text_version += 1
                self.recent_commits.clear()
                self.commit_notes.clear()
            elif name == "calibrate":
                self.cal = landmark_live.JZCalibrator(
                    self.motion, reps=self.settings["calibrate_reps"])
                self.cal_result = None
            elif name == "cancel_calibration":
                if self.cal is not None:
                    self.cal.cancel()
                self.motion.intended = None
                self.cal = None
            else:
                raise ValueError(f"Unknown live action: {name}")
            self.last_activity = time.monotonic()
            return self.response()

    def close(self):
        with self.lock:
            if self.cal is not None and not self.cal.done:
                self.cal.cancel()
            if self.detector is not None:
                self.detector.close()
            if self.recovery is not None:
                self.recovery.close()
            if self.pose is not None:
                self.pose.close()


class NumberLiveSession:
    """One live digit session: the letter pipeline without motion, J/Z or pose."""

    def __init__(self, raw_settings):
        self.lock = threading.RLock()
        self.owner = None
        self.settings = validate_number_settings(raw_settings)
        self.backend, self.labels = get_number_backend()
        self.detector = None
        self.filter = smoothing.LandmarkFilter() if smoothing.smoothing_enabled() else None
        self.recovery = (
            hand_backend.Recovery(
                conf=self.settings["recover_conf"],
                after=self.settings["recover"],
                every=self.settings["recover_every"],
                flip=self.settings["recover_flip"],
            ) if self.settings["recover"] else None
        )
        self.smoother = landmark_live.Smoother(
            conf=self.settings["conf"],
            vote=self.settings["vote"],
            hold=self.settings["hold"],
            min_votes=self.settings["min_votes"],
            cooldown=self.settings["cooldown"],
        )
        self.text = ""
        self.text_version = 0
        self.landmarks = None
        self.held = None
        self.held_conf = 0.0
        self.call = landmark_live.blank_call()
        self.fps = 0.0
        self.frames = 0
        self.hands = 0
        self.started_at = time.monotonic()
        self.last_activity = self.started_at
        self.last_frame_ms = 0.0
        self._last_frame_mono = 0.0
        self.streak = 0
        self.force_next = False
        self.overlay = {"hands": []}
        self.prediction_notes = []
        self.last_seq = None

    def process_frame(self, image=None, landmarks=None, browser=False,
                      seq=None):
        with self.lock:
            if seq is not None and self.last_seq is not None \
                    and seq <= self.last_seq:
                self.last_activity = time.monotonic()
                return self.response()
            if seq is not None:
                self.last_seq = seq
            started = time.perf_counter()
            now_mono = time.monotonic()
            self.last_activity = now_mono
            self.frames += 1
            if self._last_frame_mono:
                interval = now_mono - self._last_frame_mono
                if interval > 0:
                    instant = 1.0 / interval
                    self.fps = (instant if self.fps <= 0 else
                                self.fps * 0.85 + instant * 0.15)
            self._last_frame_mono = now_mono
            if browser:
                result = hand_backend.HandResult(landmarks, None, 0.0)
                self.streak = 0 if landmarks is not None else self.streak + 1
            else:
                if self.detector is None:
                    self.detector = hand_backend.create_detector(static=False)
                frame = image_to_bgr(reduce_image(image))
                timestamp_ms = int((now_mono - self.started_at) * 1000)
                result, _how = hand_backend.detect_frame(
                    self.detector, frame, timestamp_ms, self.recovery,
                    empty_streak=self.streak + 1,
                )
                self.streak = self.streak + 1 if result.landmarks is None else 0
            lms = result.landmarks
            if lms is None:
                if self.filter is not None:
                    self.filter.reset()
                self.landmarks = None
            elif self.filter is not None:
                self.landmarks = self.filter(lms, now_mono)
            else:
                self.landmarks = lms
            call = landmark_live.blank_call()
            now = time.time()
            if lms is not None:
                self.hands += 1
                probabilities = self.backend(normalize.features(lms))
                call = landmark_live.frame_call(
                    probabilities, self.labels, self.settings["conf"],
                    self.settings["margin"], pairs={},
                )
            top_letter = call["top3"][0][0] if call["top3"] else None
            force, self.force_next = self.force_next, False
            held, typed, held_conf = self.smoother.step(
                top_letter, call["conf"], now, force=force,
                hand_present=lms is not None,
                gate=self.settings["conf"],
            )
            if typed:
                self.text += typed
                self.text_version += 1
                top = [[str(label), float(probability)]
                       for label, probability in (call.get("top3") or [])][:3]
                for digit in typed:
                    if not digit.isspace():
                        self.prediction_notes.append({
                            "letter": str(digit),
                            "confidence": float(call.get("conf") or 0.0),
                            "top": top,
                        })
            self.held = held
            self.held_conf = held_conf or call["conf"]
            self.call = call
            self.last_frame_ms = (time.perf_counter() - started) * 1000.0
            self.overlay = {
                "hands": ([hand_points(self.landmarks)]
                          if self.landmarks is not None else []),
            }
            return self.response()

    def response(self):
        call = self.call
        return {
            "letter": call["top3"][0][0] if call["top3"] else "-",
            "confidence": float(call["conf"]),
            "hand_found": self.landmarks is not None,
            "held": self.held,
            "held_confidence": float(self.held_conf),
            "text": self.text,
            "text_version": self.text_version,
            "top_predictions": [
                {"text": label, "confidence": float(probability)}
                for label, probability in call["top3"]
            ],
            "uncertain": bool(call["uncertain"]),
            "low_conf": bool(call["low_conf"]),
            "margin": float(call["margin"]),
            "required_margin": float(call["need"]),
            "progress": float(self.smoother.hold_progress(time.time())),
            "fps": float(self.fps),
            "frame_ms": float(self.last_frame_ms),
            "frames": self.frames,
            "hands": self.hands,
            "backend": getattr(self.backend, "name", "torch"),
            "model_profile": "numbers",
            "overlay": self.overlay,
        }

    def action(self, name):
        with self.lock:
            if name == "commit":
                self.force_next = True
            elif name == "space":
                self.text += " "
                self.text_version += 1
            elif name == "backspace":
                removed = self.text[-1:]
                self.text = self.text[:-1]
                self.text_version += 1
                if removed and not removed.isspace() and self.prediction_notes:
                    self.prediction_notes.pop()
            elif name == "clear":
                self.text = ""
                self.text_version += 1
                self.prediction_notes.clear()
            else:
                raise ValueError(f"Unknown number live action: {name}")
            self.last_activity = time.monotonic()
            return self.response()

    def close(self):
        with self.lock:
            if self.detector is not None:
                self.detector.close()
            if self.recovery is not None:
                self.recovery.close()


def _static_recovery():
    """One shared retry detector.

    Building a Recovery per photo loaded a whole MediaPipe model for every
    frame without a hand; that is what made the camera pages lag and heat.
    """
    global STATIC_RECOVERY
    if STATIC_RECOVERY is None:
        STATIC_RECOVERY = hand_backend.Recovery(after=1, every=1)
    return STATIC_RECOVERY


def predict_photo(image, settings, model="letters"):
    global STATIC_DETECTOR
    image = reduce_image(image)
    frame = image_to_bgr(image)
    with STATIC_DETECTOR_LOCK:
        if STATIC_DETECTOR is None:
            STATIC_DETECTOR = hand_backend.create_detector(static=True)
        hand = hand_backend.detect_image(STATIC_DETECTOR, frame)
        if hand.landmarks is None:
            hand, _ = _static_recovery().attempt(frame)
    if hand.landmarks is None:
        return {
            "text": "nothing", "confidence": 1.0, "hand_found": False,
            "top_predictions": [], "uncertain": False, "low_conf": False,
        }
    if model == "numbers":
        backend, labels = get_number_backend()
        pairs = {}
    else:
        backend, labels = get_backend(settings["backend"], settings["profile"])
        pairs = settings["pairs"]
    probabilities = backend(normalize.features(hand.landmarks))
    call = landmark_live.frame_call(
        probabilities, labels, settings["conf"], settings["margin"],
        pairs=pairs,
    )
    return {
        "text": call["top3"][0][0], "confidence": call["conf"],
        "hand_found": True,
        "top_predictions": [
            {"text": label, "confidence": probability}
            for label, probability in call["top3"]
        ],
        "uncertain": call["uncertain"], "low_conf": call["low_conf"],
        "margin": call["margin"], "required_margin": call["need"],
        "pair": call["pair"] if call["collide"] else "",
        "features": normalize.features(hand.landmarks).tolist(),
    }


def validate_word_settings(payload):
    settings = dict(WORD_DEFAULT_SETTINGS)
    if payload:
        for key in settings:
            if payload.get(key) is not None:
                settings[key] = payload[key]
    settings["fps"] = float(settings["fps"])
    settings["stride"] = int(settings["stride"])
    settings["buffer"] = float(settings["buffer"])
    settings["conf"] = float(settings["conf"])
    settings["margin"] = float(settings["margin"])
    settings["min_run"] = int(settings["min_run"])
    settings["cooldown"] = float(settings["cooldown"])
    if not 1 <= settings["min_run"] <= 30:
        raise ValueError("min_run must be between 1 and 30 frames")
    if not 0.0 <= settings["cooldown"] <= 10.0:
        raise ValueError("cooldown must be between 0 and 10 seconds")
    if not 5.0 <= settings["fps"] <= 60.0:
        raise ValueError("fps must be between 5 and 60")
    if not 1 <= settings["stride"] <= 8:
        raise ValueError("stride must be between 1 and 8")
    if not 0.5 <= settings["buffer"] <= 10.0:
        raise ValueError("buffer must be between 0.5 and 10 seconds")
    for key in ("conf", "margin"):
        if not 0.0 <= settings[key] <= 1.0:
            raise ValueError(f"{key} must be between 0 and 1")
    return settings


def word_model_info():
    weights = Path(words_config.FOR_RELEASE)
    return {
        "available": weights.is_file(),
        "weights": weights.name,
        "default_settings": WORD_DEFAULT_SETTINGS,
    }


def number_model_info():
    return {
        "available": NUMBER_WEIGHTS.is_file() and NUMBER_META.is_file(),
        "weights": NUMBER_WEIGHTS.name,
        "default_settings": NUMBER_DEFAULT_SETTINGS,
    }


class WordLiveSession:
    """One live word-recognition session over the shared camera frames."""

    def __init__(self, raw_settings):
        from videoModel.src import predictor as word_predictor

        self.lock = threading.RLock()
        self.owner = None
        self.settings = validate_word_settings(raw_settings)
        self.predictor = word_predictor.WordPredictor(
            weights=Path(words_config.FOR_RELEASE),
            fps=self.settings["fps"],
            stride=self.settings["stride"],
            buffer_seconds=self.settings["buffer"],
            min_conf=self.settings["conf"],
            min_margin=self.settings["margin"],
            min_run=self.settings["min_run"],
            commit_cooldown=self.settings["cooldown"],
        )
        self.started_at = time.monotonic()
        self.last_activity = self.started_at
        self.frames = 0
        self.hands = 0
        self.last_frame_ms = 0.0
        self.declared_fps = self.settings["fps"]
        self.frame_fps = 0.0          # measured arrival rate (EMA)
        self._last_arrival = 0.0
        self.last_seq = None          # newest frame sequence number read
        self.last_result = self.predictor.result()
        self.prediction_notes = []
        self.overlay = {"hands": [], "head": {"lines": [], "dots": []},
                        "body": []}

    def process_frame(self, image, seq=None):
        with self.lock:
            # Two frames can be in flight, so one may arrive after a newer one.
            # Reading it would put the landmark buffer out of time order and
            # corrupt the velocity features the word is read from, so drop it
            # and answer with the newest reading instead.
            if seq is not None and self.last_seq is not None \
                    and seq <= self.last_seq:
                self.last_activity = time.monotonic()
                return self.response()
            if seq is not None:
                self.last_seq = seq
            predictor = self.predictor
            if predictor is None:  # closed while a frame was in flight
                return self.response()
            started = time.perf_counter()
            self.last_activity = time.monotonic()
            self._measure_rate(self.last_activity)
            rgb = image_to_rgb(image)
            result = predictor.update(rgb)
            self.frames += 1
            if any(result.get("hand_in_frame") or ()):
                self.hands += 1
            self.last_frame_ms = (time.perf_counter() - started) * 1000.0
            self.last_result = result
            committed_word = result.get("committed_word")
            if committed_word:
                self.prediction_notes.append({
                    "letter": str(committed_word),
                    "confidence": float(result.get("p1") or 0.0),
                    "top": [
                        [str(label), float(probability)]
                        for label, probability in (result.get("top3") or [])[:3]
                    ],
                })
            row = predictor.latest_row()
            self.overlay = {
                "hands": packed_hand_points(row),
                "head": head_payload(row),
                "body": body_points(row),
            }
            return self.response()

    def response(self):
        elapsed = time.monotonic() - self.started_at
        out = dict(self.last_result)
        out.update({
            "notes": list(self.prediction_notes),
            "model": "words",
            "fps": float(self.frame_fps or
                         (self.frames / elapsed if elapsed > 0 else 0.0)),
            "fps_declared": float(self.settings["fps"]),
            "frame_ms": float(self.last_frame_ms),
            "frames": self.frames,
            "hands": self.hands,
            "backend": "torch",
            "model_profile": "words",
            "overlay": self.overlay,
        })
        return out

    def _measure_rate(self, now):
        """Report the rate frames really arrive at (EMA of the intervals).

        This is a measurement only. An earlier version re-timed the
        predictor's buffer and debounce to this number; an A/B over 60 held-out
        clips changed 6 results without improving any, so it was removed.
        """
        if self._last_arrival:
            interval = now - self._last_arrival
            if 0.0 < interval < 2.0:
                instant = 1.0 / interval
                self.frame_fps = (instant if self.frame_fps <= 0 else
                                  0.9 * self.frame_fps + 0.1 * instant)
        self._last_arrival = now

    def action(self, name):
        with self.lock:
            if name not in ("clear", "space", "backspace"):
                raise ValueError(f"Unknown word live action: {name}")
            predictor = self.predictor
            if predictor is None:  # a stopped session has nothing left to edit
                return self.response()
            if name == "clear":
                predictor.reset()
                self._last_arrival, self.frame_fps = 0.0, 0.0
                self.prediction_notes.clear()
            elif name == "backspace":
                predictor.phrases.backspace()
                if self.prediction_notes:
                    self.prediction_notes.pop()
            else:
                predictor.phrases.space()
            self.last_activity = time.monotonic()
            self.last_result = predictor.result()
            return self.response()

    def close(self):
        # Dropping the session first keeps stop instant: MediaPipe's native
        # close can block for tens of seconds, so it finishes in the background.
        with self.lock:
            predictor, self.predictor = self.predictor, None
        if predictor is not None:
            def _drop():
                try:
                    predictor.close()
                finally:
                    gc.collect()
            threading.Thread(target=_drop, daemon=True).start()


def tts_chunks(text, limit=TTS_CHUNK_CHARS):
    chunks = []
    current = ""
    for word in text.split():
        if len(word) > limit:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(
                word[index:index + limit]
                for index in range(0, len(word), limit)
            )
        elif not current:
            current = word
        elif len(current) + 1 + len(word) <= limit:
            current += " " + word
        else:
            chunks.append(current)
            current = word
    if current:
        chunks.append(current)
    return chunks


@lru_cache(maxsize=16)
def synthesize_speech(text, lang, slow):
    audio = b""
    for chunk in tts_chunks(text):
        query = urllib.parse.urlencode({
            "ie": "UTF-8", "q": chunk, "tl": lang, "client": "tw-ob",
            "ttsspeed": "0.3" if slow else "1",
        })
        request_url = "https://translate.google.com/translate_tts?" + query
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
            "Referer": "https://translate.google.com/",
        }
        with urllib.request.urlopen(
            urllib.request.Request(request_url, headers=headers),
            timeout=TTS_TIMEOUT,
        ) as response:
            audio += response.read()
    if not audio:
        raise RuntimeError("Google returned an empty audio response.")
    return audio


@api_bp.post("/api/tts")
def text_to_speech():
    data = request.get_json(silent=True) or {}
    text = str(data.get("text") or "").strip()
    if not text:
        return jsonify({"error": "No text provided."}), 400
    if len(text) > TTS_MAX_CHARS:
        return jsonify({
            "error": f"Text is too long (maximum {TTS_MAX_CHARS} characters)."
        }), 400
    lang = str(data.get("lang") or "en").strip().lower()
    if not TTS_LANG_PATTERN.match(lang):
        return jsonify({
            "error": "lang must be a language code such as 'en' or 'en-gb'."
        }), 400
    slow = bool(data.get("slow", False))
    try:
        audio = synthesize_speech(text, lang, slow)
    except urllib.error.HTTPError as error:
        return jsonify({
            "error": f"Google TTS refused the request (HTTP {error.code})."
        }), 502
    except Exception as error:
        return jsonify({"error": f"Google TTS failed: {error}"}), 502
    return send_file(
        io.BytesIO(audio), mimetype="audio/mpeg",
        download_name="speech.mp3", max_age=0,
    )


@api_bp.get("/api/health")
def health():
    return jsonify({
        "status": "ok",
        "model_loaded": True,
        "profiles": available_profiles(),
        "default_profile": landmark_config.PROFILE_DEFAULT,
        "labels": landmark_config.LABELS,
        "pair_margins": landmark_live.PAIR_MARGINS,
        "default_settings": DEFAULT_SETTINGS,
        "word_model": word_model_info(),
        "number_model": number_model_info(),
    })


@api_bp.post("/api/predict-photo")
def predict_photo_route():
    try:
        data = request.get_json(silent=True) or {}
        if "image" not in data:
            return jsonify({"error": "No image provided."}), 400
        model = str(data.get("model") or "letters")
        if model not in ("letters", "numbers"):
            return jsonify({"error": "model must be 'letters' or 'numbers'"}), 400
        settings = (validate_number_settings(data.get("settings"))
                    if model == "numbers" else
                    validate_settings(data.get("settings")))
        started = time.perf_counter()
        result = predict_photo(decode_image(data["image"]), settings, model)
        latency_ms = round((time.perf_counter() - started) * 1000)
        if data.get("record", True) and result.get("hand_found") and result.get("text") not in (None, "", "nothing"):
            translation_id = record_translation(
                SIGN_TO_TEXT, "photo_numbers" if model == "numbers" else "photo",
                result["text"], confidence=result.get("confidence"),
                result_type="photo", latency_ms=latency_ms,
                prediction_items=[{
                    "label": result["text"],
                    "confidence": result.get("confidence"),
                    "top": result.get("top_predictions", []),
                }],
            )
        else:
            translation_id = None
        result["translation_id"] = translation_id
        return jsonify(result)
    except Exception as error:
        return jsonify({"error": str(error)}), 500


@api_bp.post("/api/predict-word-video")
def predict_word_video_route():
    if not Path(words_config.FOR_RELEASE).is_file():
        return jsonify({"error": "The ASL words model is not installed on the server."}), 503
    video = request.files.get("video")
    if video is None or not video.filename:
        return jsonify({"error": "Choose a video clip first."}), 400
    if request.content_length and request.content_length > MAX_UPLOAD_VIDEO_BYTES + 1024 * 1024:
        return jsonify({"error": "The video must be smaller than 25 MB."}), 413

    filename = secure_filename(video.filename)
    extension = Path(filename).suffix.lower()
    if extension not in UPLOAD_VIDEO_EXTENSIONS:
        return jsonify({"error": "Choose an MP4, MOV, WEBM, AVI, or MKV video."}), 400
    video.stream.seek(0, os.SEEK_END)
    video_size = video.stream.tell()
    video.stream.seek(0)
    if video_size <= 0 or video_size > MAX_UPLOAD_VIDEO_BYTES:
        return jsonify({"error": "The video must be smaller than 25 MB."}), 413

    try:
        raw_settings = json.loads(request.form.get("settings") or "{}")
        settings = validate_word_settings(raw_settings)
    except (TypeError, ValueError, json.JSONDecodeError) as error:
        return jsonify({"error": f"Invalid word model settings: {error}"}), 400

    temporary_path = None
    capture = None
    predictor = None
    try:
        with tempfile.NamedTemporaryFile(suffix=extension, delete=False) as temporary_file:
            temporary_path = Path(temporary_file.name)
            video.save(temporary_file)

        capture = cv2.VideoCapture(str(temporary_path))
        if not capture.isOpened():
            return jsonify({"error": "The video could not be decoded. Try an MP4 or WEBM clip."}), 400

        source_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        if not math.isfinite(source_fps) or source_fps < 1.0 or source_fps > 240.0:
            source_fps = settings["fps"]
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if frame_count > 0 and frame_count / source_fps > MAX_UPLOAD_VIDEO_SECONDS:
            return jsonify({"error": "Keep word clips to 20 seconds or less."}), 413

        from videoModel.src import predictor as word_predictor

        predictor = word_predictor.WordPredictor(
            weights=Path(words_config.FOR_RELEASE),
            fps=settings["fps"],
            stride=settings["stride"],
            buffer_seconds=settings["buffer"],
            min_conf=settings["conf"],
            min_margin=settings["margin"],
            min_run=settings["min_run"],
            commit_cooldown=settings["cooldown"],
        )
        sample_step = max(1, int(round(source_fps / settings["fps"])))
        sampled_frames = 0
        source_index = 0
        saw_hand = False
        prediction_notes = []
        result = predictor.result()
        started = time.perf_counter()

        while True:
            ok, frame = capture.read()
            if not ok:
                break
            timestamp_ms = int(source_index * 1000 / source_fps)
            if timestamp_ms > MAX_UPLOAD_VIDEO_SECONDS * 1000:
                return jsonify({"error": "Keep word clips to 20 seconds or less."}), 413
            if source_index % sample_step == 0:
                height, width = frame.shape[:2]
                longest = max(width, height)
                if longest > MAX_SIDE:
                    scale = MAX_SIDE / longest
                    frame = cv2.resize(
                        frame,
                        (max(1, round(width * scale)), max(1, round(height * scale))),
                        interpolation=cv2.INTER_AREA,
                    )
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = predictor.update(rgb, ts_ms=timestamp_ms)
                sampled_frames += 1
                saw_hand = saw_hand or any(result.get("hand_in_frame") or ())
                committed_word = result.get("committed_word")
                if committed_word:
                    prediction_notes.append({
                        "letter": str(committed_word),
                        "confidence": float(result.get("p1") or 0.0),
                        "top": [
                            [str(label), float(probability)]
                            for label, probability in (result.get("top3") or [])[:3]
                        ],
                    })
            source_index += 1

        if sampled_frames == 0:
            return jsonify({"error": "The video did not contain any readable frames."}), 400

        # An uploaded clip can stop while the sign is still held, where the
        # camera's hands-down cut never arrives and the word would be dropped.
        flushed = predictor.flush()
        if flushed.get("segment_cut"):
            result = flushed
            committed_word = flushed.get("committed_word")
            if committed_word:
                prediction_notes.append({
                    "letter": str(committed_word),
                    "confidence": float(flushed.get("p1") or 0.0),
                    "top": [
                        [str(label), float(probability)]
                        for label, probability in (flushed.get("top3") or [])[:3]
                    ],
                })

        text = str(result.get("text") or "").strip()
        confidence = (
            prediction_notes[-1]["confidence"] if prediction_notes
            else result.get("p1")
        )
        latency_ms = round((time.perf_counter() - started) * 1000)
        translation_id = None
        if text:
            items = prediction_notes or [{
                "label": text,
                "confidence": confidence,
                "top": result.get("top3", []),
            }]
            translation_id = record_translation(
                SIGN_TO_TEXT, "words", text, confidence=confidence,
                result_type="video", latency_ms=latency_ms,
                prediction_items=items,
            )
        return jsonify({
            "text": text,
            "confidence": confidence,
            "hand_found": saw_hand,
            "top_predictions": [
                {"text": label, "confidence": probability}
                for label, probability in (result.get("top3") or [])
            ],
            "notes": prediction_notes,
            "translation_id": translation_id,
            "frames": sampled_frames,
            "latency_ms": latency_ms,
        })
    except Exception as error:
        current_app.logger.exception("Word video prediction failed")
        return jsonify({"error": str(error)}), 500
    finally:
        if capture is not None:
            capture.release()
        if predictor is not None:
            predictor.close()
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


@api_bp.post("/api/live/start")
def live_start():
    try:
        data = request.get_json(silent=True) or {}
        owner = flask_session.get("user_id")
        # Retire an earlier camera session from this account before loading a
        # new model, so a reload/model switch cannot leave two pipelines alive.
        _retire_owned_sessions(owner)
        session = LiveSession(data.get("settings"))
        session.owner = owner
        session_id = uuid.uuid4().hex
        _reap_idle_sessions()
        with SESSIONS_LOCK:
            SESSIONS[session_id] = session
        return jsonify({"session_id": session_id, "state": session.response()})
    except Exception as error:
        return jsonify({"error": str(error)}), 400


@api_bp.post("/api/live/frame")
def live_frame():
    data = request.get_json(silent=True) or {}
    session_id = data.get("session_id")
    if not session_id:
        return jsonify({"error": "session_id required"}), 400
    with SESSIONS_LOCK:
        session = SESSIONS.get(session_id)
    if session is None:
        return jsonify({"error": "Session expired. Start live translation again."}), 404
    if session.owner != flask_session.get("user_id"):
        return jsonify({"error": "This live session belongs to another user."}), 403
    seq = request.args.get("seq", data.get("seq"))
    try:
        seq = int(seq) if seq is not None else None
    except (TypeError, ValueError):
        seq = None
    if "landmarks" in data:
        landmarks = data.get("landmarks")
        if landmarks is None:
            pass  # no hand in this frame
        else:
            try:
                landmarks = np.asarray(landmarks, dtype=np.float32)
            except (TypeError, ValueError):
                landmarks = None
            if (landmarks is None or landmarks.shape != (21, 3)
                    or not np.isfinite(landmarks).all()):
                return jsonify({"error": "landmarks must be 21 [x, y, z] points"}), 400
        image = decode_image(data["image"]) if "image" in data else None
        try:
            return jsonify(session.process_frame(
                image=image, landmarks=landmarks, browser=True, seq=seq))
        except Exception as error:
            return jsonify({"error": str(error)}), 500
    if "image" not in data:
        return jsonify({"error": "image or landmarks required"}), 400
    try:
        return jsonify(session.process_frame(decode_image(data["image"]),
                                             seq=seq))
    except Exception as error:
        return jsonify({"error": str(error)}), 500


@api_bp.post("/api/live/action")
def live_action():
    data = request.get_json(silent=True) or {}
    with SESSIONS_LOCK:
        session = SESSIONS.get(data.get("session_id"))
    if session is None:
        return jsonify({"error": "Session not found"}), 404
    try:
        return jsonify(session.action(data.get("action", "")))
    except ValueError as error:
        return jsonify({"error": str(error)}), 400


@api_bp.post("/api/live/clear")
def live_clear():
    data = request.get_json(silent=True) or {}
    with SESSIONS_LOCK:
        session = SESSIONS.get(data.get("session_id"))
    if session is None:
        return jsonify({"error": "Session not found"}), 404
    return jsonify(session.action("clear"))


@api_bp.post("/api/live/stop")
def live_stop():
    data = request.get_json(silent=True) or {}
    with SESSIONS_LOCK:
        session = SESSIONS.pop(data.get("session_id"), None)
    if session is None:
        return jsonify({"error": "Session not found"}), 404
    text = session.text
    notes = list(session.commit_notes)
    confidence = getattr(session, "held_conf", None)
    session.close()
    translation_id = record_translation(
        SIGN_TO_TEXT, "webcam", text, confidence=confidence, result_type="live",
        prediction_items=[{
            "label": note.get("letter"),
            "confidence": note.get("confidence"),
            "top": note.get("top", []),
        } for note in notes if isinstance(note, dict)],
    )
    return jsonify({"text": text, "notes": notes, "translation_id": translation_id})


@api_bp.post("/api/words/live/start")
def words_live_start():
    try:
        data = request.get_json(silent=True) or {}
        owner = flask_session.get("user_id")
        # See live_start: one camera pipeline per account, so a reload or a
        # switch from letters to words cannot leave a second Holistic graph up.
        _retire_owned_sessions(owner)
        session = WordLiveSession(data.get("settings"))
        session.owner = owner
        session_id = uuid.uuid4().hex
        _reap_idle_sessions()
        with WORD_SESSIONS_LOCK:
            WORD_SESSIONS[session_id] = session
        return jsonify({"session_id": session_id, "state": session.response()})
    except Exception as error:
        return jsonify({"error": str(error)}), 400


@api_bp.post("/api/words/live/frame")
def words_live_frame():
    # The page posts a raw JPEG body with the session in the query string:
    # toBlob() encodes off the main thread and the upload skips base64, which
    # is what keeps the frame loop on its 30 fps grid. Only parse JSON when
    # the body really is JSON, so the JPEG is not held twice in memory.
    data = (request.get_json(silent=True) or {}) if request.is_json else {}
    session_id = data.get("session_id") or request.args.get("session_id")
    if not session_id:
        return jsonify({"error": "session_id required"}), 400
    with WORD_SESSIONS_LOCK:
        session = WORD_SESSIONS.get(session_id)
    if session is None:
        return jsonify(
            {"error": "Word session expired. Start live translation again."}
        ), 404
    if session.owner != flask_session.get("user_id"):
        return jsonify({"error": "This live session belongs to another user."}), 403
    raw = data.get("image")
    if raw is None:
        raw = request.get_data(cache=False) or None
    if raw is None:
        return jsonify({"error": "image required"}), 400
    seq = request.args.get("seq", data.get("seq"))
    try:
        seq = int(seq) if seq is not None else None
    except (TypeError, ValueError):
        seq = None
    try:
        return jsonify(session.process_frame(decode_image(raw), seq=seq))
    except Exception as error:
        return jsonify({"error": str(error)}), 500


@api_bp.post("/api/words/live/action")
def words_live_action():
    data = request.get_json(silent=True) or {}
    with WORD_SESSIONS_LOCK:
        session = WORD_SESSIONS.get(data.get("session_id"))
    if session is None:
        return jsonify({"error": "Session not found"}), 404
    try:
        return jsonify(session.action(data.get("action", "")))
    except ValueError as error:
        return jsonify({"error": str(error)}), 400


@api_bp.post("/api/words/live/stop")
def words_live_stop():
    data = request.get_json(silent=True) or {}
    with WORD_SESSIONS_LOCK:
        session = WORD_SESSIONS.pop(data.get("session_id"), None)
    if session is None:
        return jsonify({"error": "Session not found"}), 404
    text = session.last_result.get("text", "")
    confidence = session.last_result.get("p1")
    notes = list(session.prediction_notes)
    session.close()
    translation_id = record_translation(
        SIGN_TO_TEXT, "words", text, confidence=confidence, result_type="live",
        prediction_items=[{
            "label": note.get("letter"),
            "confidence": note.get("confidence"),
            "top": note.get("top", []),
        } for note in notes],
    )
    return jsonify({"text": text, "notes": notes, "translation_id": translation_id})


@api_bp.post("/api/numbers/live/start")
def numbers_live_start():
    try:
        data = request.get_json(silent=True) or {}
        owner = flask_session.get("user_id")
        _retire_owned_sessions(owner)
        session = NumberLiveSession(data.get("settings"))
        session.owner = owner
        session_id = uuid.uuid4().hex
        _reap_idle_sessions()
        with NUMBER_SESSIONS_LOCK:
            NUMBER_SESSIONS[session_id] = session
        return jsonify({"session_id": session_id, "state": session.response()})
    except Exception as error:
        return jsonify({"error": str(error)}), 400


@api_bp.post("/api/numbers/live/frame")
def numbers_live_frame():
    data = request.get_json(silent=True) or {}
    session_id = data.get("session_id")
    if not session_id:
        return jsonify({"error": "session_id required"}), 400
    with NUMBER_SESSIONS_LOCK:
        session = NUMBER_SESSIONS.get(session_id)
    if session is None:
        return jsonify(
            {"error": "Number session expired. Start live translation again."}
        ), 404
    if session.owner != flask_session.get("user_id"):
        return jsonify({"error": "This live session belongs to another user."}), 403
    seq = request.args.get("seq", data.get("seq"))
    try:
        seq = int(seq) if seq is not None else None
    except (TypeError, ValueError):
        seq = None
    if "landmarks" in data:
        landmarks = data.get("landmarks")
        if landmarks is not None:
            try:
                landmarks = np.asarray(landmarks, dtype=np.float32)
            except (TypeError, ValueError):
                landmarks = None
            if (landmarks is None or landmarks.shape != (21, 3)
                    or not np.isfinite(landmarks).all()):
                return jsonify({"error": "landmarks must be 21 [x, y, z] points"}), 400
        image = decode_image(data["image"]) if "image" in data else None
        try:
            return jsonify(session.process_frame(
                image=image, landmarks=landmarks, browser=True, seq=seq))
        except Exception as error:
            return jsonify({"error": str(error)}), 500
    if "image" not in data:
        return jsonify({"error": "image or landmarks required"}), 400
    try:
        return jsonify(session.process_frame(decode_image(data["image"]),
                                             seq=seq))
    except Exception as error:
        return jsonify({"error": str(error)}), 500


@api_bp.post("/api/numbers/live/action")
def numbers_live_action():
    data = request.get_json(silent=True) or {}
    with NUMBER_SESSIONS_LOCK:
        session = NUMBER_SESSIONS.get(data.get("session_id"))
    if session is None:
        return jsonify({"error": "Session not found"}), 404
    try:
        return jsonify(session.action(data.get("action", "")))
    except ValueError as error:
        return jsonify({"error": str(error)}), 400


@api_bp.post("/api/numbers/live/stop")
def numbers_live_stop():
    data = request.get_json(silent=True) or {}
    with NUMBER_SESSIONS_LOCK:
        session = NUMBER_SESSIONS.pop(data.get("session_id"), None)
    if session is None:
        return jsonify({"error": "Session not found"}), 404
    text = session.text
    confidence = getattr(session, "held_conf", None)
    notes = list(session.prediction_notes)
    session.close()
    translation_id = record_translation(
        SIGN_TO_TEXT, "numbers", text, confidence=confidence, result_type="live",
        prediction_items=[{
            "label": note.get("letter"),
            "confidence": note.get("confidence"),
            "top": note.get("top", []),
        } for note in notes],
    )
    return jsonify({"text": text, "notes": notes, "translation_id": translation_id})
