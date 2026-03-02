"""Threaded camera capture and motion-aware frame sampling utilities."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np


class CameraInput:
    """Continuously reads frames from a camera device in a background thread."""

    def __init__(
        self,
        camera_index: int = 0,
        width: Optional[int] = 640,
        height: Optional[int] = 480,
        target_fps: float = 20.0,
    ) -> None:
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.target_fps = target_fps

        self._capture: Optional[cv2.VideoCapture] = None
        self._thread: Optional[threading.Thread] = None
        self._running = threading.Event()
        self._lock = threading.Lock()

        self._latest_frame: Optional[np.ndarray] = None
        self._latest_frame_ts: float = 0.0

    def start(self) -> None:
        if self._running.is_set():
            return

        capture = cv2.VideoCapture(self.camera_index)
        if not capture.isOpened():
            raise RuntimeError(f"Unable to open camera index {self.camera_index}")

        if self.width:
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        if self.height:
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)

        self._capture = capture
        self._running.set()
        self._thread = threading.Thread(target=self._capture_loop, name="camera-capture", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running.clear()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None

        if self._capture:
            self._capture.release()
        self._capture = None

    def get_latest_frame(self) -> Tuple[Optional[np.ndarray], float]:
        with self._lock:
            if self._latest_frame is None:
                return None, 0.0
            return self._latest_frame.copy(), self._latest_frame_ts

    def _capture_loop(self) -> None:
        assert self._capture is not None
        frame_interval = 1.0 / self.target_fps if self.target_fps > 0 else 0.0

        while self._running.is_set():
            loop_start = time.monotonic()
            ok, frame = self._capture.read()
            if ok:
                with self._lock:
                    self._latest_frame = frame
                    self._latest_frame_ts = time.time()
            else:
                time.sleep(0.05)

            if frame_interval > 0:
                elapsed = time.monotonic() - loop_start
                sleep_for = frame_interval - elapsed
                if sleep_for > 0:
                    time.sleep(sleep_for)


@dataclass
class SampleDecision:
    should_sample: bool
    motion_score: float
    reason: str


class FrameSampler:
    """Samples frames by time and motion to reduce Gemini API calls."""

    def __init__(
        self,
        min_interval_sec: float = 1.0,
        motion_trigger_threshold: float = 18.0,
        min_motion_interval_sec: float = 0.35,
    ) -> None:
        self.min_interval_sec = min_interval_sec
        self.motion_trigger_threshold = motion_trigger_threshold
        self.min_motion_interval_sec = min_motion_interval_sec

        self._last_sample_time = 0.0
        self._previous_gray: Optional[np.ndarray] = None

    def evaluate(self, frame_bgr: np.ndarray, now: Optional[float] = None) -> SampleDecision:
        now = now if now is not None else time.monotonic()
        motion_score = self._compute_motion_score(frame_bgr)
        time_since_last = now - self._last_sample_time

        if self._last_sample_time == 0:
            self._last_sample_time = now
            return SampleDecision(True, motion_score, "initial_frame")

        if time_since_last >= self.min_interval_sec:
            self._last_sample_time = now
            return SampleDecision(True, motion_score, "interval")

        if motion_score >= self.motion_trigger_threshold and time_since_last >= self.min_motion_interval_sec:
            self._last_sample_time = now
            return SampleDecision(True, motion_score, "motion_trigger")

        return SampleDecision(False, motion_score, "skipped")

    def _compute_motion_score(self, frame_bgr: np.ndarray) -> float:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        if self._previous_gray is None:
            self._previous_gray = gray
            return 0.0

        diff = cv2.absdiff(self._previous_gray, gray)
        self._previous_gray = gray
        return float(diff.mean())
