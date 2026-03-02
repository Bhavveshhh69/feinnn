"""One-shot AI perception demo runner for non-technical review."""

from __future__ import annotations

from typing import Any

import cv2

from gemini_detector import GeminiVisionDetector

def _to_bool(value: Any) -> bool:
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


def _yes_no(value: Any) -> str:
    return "YES" if _to_bool(value) else "NO"


def _normalize_threat_level(value: Any) -> str:
    candidate = str(value).strip().lower()
    if candidate in {"none", "low", "medium", "high"}:
        return candidate
    return "none"


def _normalize_confidence(value: Any) -> float:
    try:
        confidence = float(value)
    except (TypeError, ValueError):
        return 0.0
    return min(1.0, max(0.0, confidence))


def main() -> None:
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        print("Camera not available")
        return

    ok, frame_bgr = camera.read()
    camera.release()
    if not ok or frame_bgr is None:
        print("Camera not available")
        return

    detector = GeminiVisionDetector()
    try:
        result = detector.detect(frame_bgr=frame_bgr, motion_score=0.2)
    except Exception:
        print("AI analysis failed")
        return

    human_detected = _yes_no(result.get("human_detected", False))
    unknown_person = _yes_no(result.get("unknown_person", False))
    suspicious_motion = _yes_no(result.get("suspicious_motion", False))
    threat_level = _normalize_threat_level(result.get("threat_level", "none"))
    confidence = _normalize_confidence(result.get("confidence", 0.0))
    description = str(result.get("description", "")).strip() or "No description provided."

    print("AI SECURITY ANALYSIS RESULT")
    print(f"Human Detected : {human_detected}")
    print(f"Unknown Person : {unknown_person}")
    print(f"Suspicious Motion : {suspicious_motion}")
    print(f"Threat Level : {threat_level}")
    print(f"Confidence : {confidence:.2f}")
    print(f"Description : {description}")


if __name__ == "__main__":
    main()
