"""AI perception service orchestrating camera capture and Gemini analysis."""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, Optional

from .camera_input import CameraInput, FrameSampler
from .decision_engine import DecisionEngine, LocalDecisionStore, SecurityDecision
from .gemini_detector import GeminiVisionDetector


class AIService:
    """
    Independent AI perception service.

    Pipeline:
    camera -> frame sampler -> Gemini vision -> normalized security decision.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        camera_index: int = 0,
        camera_width: int = 640,
        camera_height: int = 480,
        camera_fps: float = 20.0,
        sample_interval_sec: float = 1.0,
        motion_trigger_threshold: float = 18.0,
        model: str = "gemini-1.5-flash",
        decision_storage_path: Optional[str] = None,
        loop_sleep_sec: float = 0.03,
    ) -> None:
        self.camera = CameraInput(
            camera_index=camera_index,
            width=camera_width,
            height=camera_height,
            target_fps=camera_fps,
        )
        self.sampler = FrameSampler(
            min_interval_sec=sample_interval_sec,
            motion_trigger_threshold=motion_trigger_threshold,
        )
        self.detector = GeminiVisionDetector(api_key=api_key, model=model)
        self.decision_engine = DecisionEngine()
        self.store = LocalDecisionStore(storage_path=decision_storage_path)
        self.loop_sleep_sec = loop_sleep_sec

        self._thread: Optional[threading.Thread] = None
        self._running = threading.Event()
        self._latest_lock = threading.Lock()
        self._latest_decision = SecurityDecision(
            human_detected=False,
            threat_level="none",
            description="AI service initialized; no frame analyzed yet.",
            confidence=0.0,
            unknown_person=False,
            suspicious_motion=False,
            timestamp=time.time(),
        )

    def start(self) -> None:
        if self._running.is_set():
            return
        self.camera.start()
        self._running.set()
        self._thread = threading.Thread(target=self._analysis_loop, name="ai-perception", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running.clear()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self._thread = None
        self.camera.stop()

    def get_security_state(self) -> Dict[str, Any]:
        with self._latest_lock:
            latest = self._latest_decision.to_dict()
        return {
            "human_detected": latest["human_detected"],
            "threat_level": latest["threat_level"],
            "description": latest["description"],
            "confidence": latest["confidence"],
            "unknown_person": latest["unknown_person"],
            "suspicious_motion": latest["suspicious_motion"],
            "timestamp": latest["timestamp"],
        }

    def publish_event(self, event_data: Dict[str, Any]) -> None:
        """IoT integration hook (intentionally left as a stub for future wiring)."""
        _ = event_data
        return

    def _analysis_loop(self) -> None:
        while self._running.is_set():
            frame, _ = self.camera.get_latest_frame()
            if frame is None:
                time.sleep(self.loop_sleep_sec)
                continue

            sampling = self.sampler.evaluate(frame)
            if not sampling.should_sample:
                time.sleep(self.loop_sleep_sec)
                continue

            try:
                model_result = self.detector.detect(frame, motion_score=sampling.motion_score)
                decision = self.decision_engine.build(model_result, motion_score=sampling.motion_score)
            except Exception as exc:
                decision = SecurityDecision(
                    human_detected=False,
                    threat_level="low",
                    description=f"Perception degraded: {exc}",
                    confidence=0.0,
                    unknown_person=False,
                    suspicious_motion=False,
                    timestamp=time.time(),
                )

            with self._latest_lock:
                self._latest_decision = decision
            self.store.append(decision)

            # Future IoT path: publish events only for non-trivial threat levels.
            if decision.threat_level in {"medium", "high"}:
                self.publish_event(decision.to_dict())

            time.sleep(self.loop_sleep_sec)
