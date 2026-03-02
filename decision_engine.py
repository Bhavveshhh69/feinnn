"""Decision normalization and local temporary decision storage."""

from __future__ import annotations

import json
import os
import tempfile
import time
from collections import deque
from dataclasses import asdict, dataclass
from threading import Lock
from typing import Any, Deque, Dict, Optional


@dataclass
class SecurityDecision:
    human_detected: bool
    threat_level: str
    description: str
    confidence: float
    unknown_person: bool = False
    suspicious_motion: bool = False
    timestamp: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class DecisionEngine:
    """Builds a clean, predictable decision format from model output."""

    VALID_THREAT_LEVELS = {"none", "low", "medium", "high"}

    def build(self, model_result: Dict[str, Any], motion_score: float) -> SecurityDecision:
        human_detected = self._normalize_bool(model_result.get("human_detected", False))
        unknown_person = self._normalize_bool(model_result.get("unknown_person", False))
        suspicious_motion = self._normalize_bool(model_result.get("suspicious_motion", False))
        description = str(model_result.get("description", "")).strip()
        confidence = self._normalize_confidence(model_result.get("confidence", 0.0))
        threat_level = self._normalize_threat_level(model_result.get("threat_level", "none"))

        # Defensive escalation when motion is unusually high and human is present.
        if human_detected and motion_score >= 30.0 and threat_level in {"none", "low"}:
            threat_level = "medium"
            if not suspicious_motion:
                suspicious_motion = True
                if description:
                    description = f"{description} High local motion detected."
                else:
                    description = "High local motion detected around visible person."

        if not description:
            description = self._default_description(human_detected, unknown_person, suspicious_motion)

        return SecurityDecision(
            human_detected=human_detected,
            threat_level=threat_level,
            description=description,
            confidence=confidence,
            unknown_person=unknown_person,
            suspicious_motion=suspicious_motion,
            timestamp=time.time(),
        )

    def _normalize_threat_level(self, value: Any) -> str:
        candidate = str(value).strip().lower()
        return candidate if candidate in self.VALID_THREAT_LEVELS else "none"

    @staticmethod
    def _normalize_confidence(value: Any) -> float:
        try:
            conf = float(value)
        except (TypeError, ValueError):
            return 0.0
        return min(1.0, max(0.0, conf))

    @staticmethod
    def _normalize_bool(value: Any) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return value != 0
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in {"true", "yes", "1"}:
                return True
            if normalized in {"false", "no", "0", ""}:
                return False
        return bool(value)

    @staticmethod
    def _default_description(human_detected: bool, unknown_person: bool, suspicious_motion: bool) -> str:
        if not human_detected:
            return "No person detected in current frame."
        if unknown_person and suspicious_motion:
            return "Unknown person detected with potentially suspicious movement."
        if unknown_person:
            return "Unknown person detected."
        if suspicious_motion:
            return "Person detected with suspicious movement."
        return "Person detected."


class LocalDecisionStore:
    """Temporary local persistence for latest and recent decisions."""

    def __init__(self, storage_path: Optional[str] = None, max_in_memory: int = 300) -> None:
        if storage_path is None:
            storage_dir = os.path.join(tempfile.gettempdir(), "ai_perception")
            os.makedirs(storage_dir, exist_ok=True)
            storage_path = os.path.join(storage_dir, "decisions.jsonl")
        else:
            storage_dir = os.path.dirname(storage_path)
            if storage_dir:
                os.makedirs(storage_dir, exist_ok=True)

        self.storage_path = storage_path
        self._recent: Deque[Dict[str, Any]] = deque(maxlen=max_in_memory)
        self._lock = Lock()

    def append(self, decision: SecurityDecision) -> None:
        payload = decision.to_dict()
        line = json.dumps(payload, separators=(",", ":"))
        with self._lock:
            self._recent.append(payload)
            with open(self.storage_path, "a", encoding="utf-8") as f:
                f.write(line + "\n")

    def latest(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            if not self._recent:
                return None
            return dict(self._recent[-1])
