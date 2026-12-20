"""Lip detection and tracking with MediaPipe Face Landmarker (CPU)."""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions, RunningMode

from .landmarks import LIP_INDICES
from .smoothing import OneEuroFilter

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "face_landmarker.task"


def ensure_model(path: str | Path = DEFAULT_MODEL_PATH) -> Path:
    """Download the face landmarker model (about 3.7 MB) if it is missing."""
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading face landmarker model to {path} ...")
        urllib.request.urlretrieve(MODEL_URL, path)
    return path


@dataclass
class LipFrame:
    """Lip tracking result for one video frame.

    Attributes:
        frame_index: index of the frame in the video.
        timestamp: time of the frame in seconds.
        detected: whether a face was found in this frame.
        raw: lip points straight from the detector, shape (40, 2), in pixels,
            ordered as ``LIP_INDICES`` (outer contour, then inner). None if
            no face was found.
        smoothed: the same points after temporal smoothing. During a short
            detection gap this holds the last known position.
        face_box: (x, y, w, h) box around all face landmarks, in pixels.
    """

    frame_index: int
    timestamp: float
    detected: bool
    raw: np.ndarray | None
    smoothed: np.ndarray | None
    face_box: tuple[int, int, int, int] | None


class LipTracker:
    """Finds the face in each frame, keeps the 40 lip landmarks and smooths
    them over time.

    Args:
        model_path: path to ``face_landmarker.task`` (downloaded if missing).
        smoothing: set False to turn temporal smoothing off.
        min_cutoff, beta: One Euro filter settings (see ``smoothing.py``).
        max_gap: number of frames to keep the last lip position when the face
            is briefly lost (e.g. blur, a hand in front of the mouth). After
            that the track is reset.
        min_confidence: detection and tracking confidence threshold.
    """

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        smoothing: bool = True,
        min_cutoff: float = 1.0,
        beta: float = 0.05,
        max_gap: int = 5,
        min_confidence: float = 0.5,
    ):
        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(ensure_model(model_path))),
            running_mode=RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=min_confidence,
            min_face_presence_confidence=min_confidence,
            min_tracking_confidence=min_confidence,
        )
        self._landmarker = FaceLandmarker.create_from_options(options)
        self._filter = OneEuroFilter(min_cutoff=min_cutoff, beta=beta) if smoothing else None
        self.max_gap = max_gap
        self._last: np.ndarray | None = None
        self._gap = 0
        self._last_ms = -1

    def process(self, frame_bgr: np.ndarray, frame_index: int, timestamp: float) -> LipFrame:
        """Track the lips in one BGR frame (as read by OpenCV)."""
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # MediaPipe needs strictly increasing timestamps in milliseconds.
        ms = max(int(round(timestamp * 1000)), self._last_ms + 1)
        self._last_ms = ms
        result = self._landmarker.detect_for_video(image, ms)

        if not result.face_landmarks:
            return self._missing(frame_index, timestamp)

        face = result.face_landmarks[0]
        all_pts = np.array([(p.x * w, p.y * h) for p in face], dtype=np.float64)
        raw = all_pts[LIP_INDICES]

        x0, y0 = all_pts.min(axis=0)
        x1, y1 = all_pts.max(axis=0)
        box = (int(x0), int(y0), int(x1 - x0), int(y1 - y0))

        # A big jump (scene cut, another person) would make the filter lag
        # behind, so start the smoothing again from the new position.
        if self._filter and self._last is not None:
            jump = np.linalg.norm(raw.mean(axis=0) - self._last.mean(axis=0))
            if jump > 0.5 * max(box[2], 1):
                self._filter.reset()

        smoothed = self._filter(raw, timestamp) if self._filter else raw.copy()
        self._last, self._gap = smoothed, 0
        return LipFrame(frame_index, timestamp, True, raw, smoothed, box)

    def _missing(self, frame_index: int, timestamp: float) -> LipFrame:
        self._gap += 1
        if self._last is not None and self._gap <= self.max_gap:
            return LipFrame(frame_index, timestamp, False, None, self._last.copy(), None)
        self._last = None
        if self._filter:
            self._filter.reset()
        return LipFrame(frame_index, timestamp, False, None, None, None)

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> "LipTracker":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
