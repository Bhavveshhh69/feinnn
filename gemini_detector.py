"""Gemini Vision API adapter for security-focused scene analysis."""

from __future__ import annotations

import base64
import json
import os
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import requests


class GeminiVisionDetector:
    """Sends sampled camera frames to Gemini and extracts structured JSON."""

    API_URL_TEMPLATE = "https://generativelanguage.googleapis.com/{api_version}/models/{model}:generateContent"
    DEFAULT_MODEL = "gemini-2.5-flash"
    SUPPORTED_AUTH_MODES = {"header", "query", "both"}

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = DEFAULT_MODEL,
        api_version: str = "v1beta",
        auth_mode: str = "header",
        request_timeout_sec: float = 8.0,
    ) -> None:
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError("Gemini API key is required. Set GEMINI_API_KEY or pass api_key.")

        self.model = model
        self.api_version = api_version
        self.auth_mode = auth_mode.lower().strip()
        if self.auth_mode not in self.SUPPORTED_AUTH_MODES:
            raise ValueError(
                f"Unsupported auth_mode='{auth_mode}'. Use one of: {sorted(self.SUPPORTED_AUTH_MODES)}"
            )

        self.request_timeout_sec = request_timeout_sec
        self._endpoint = self.API_URL_TEMPLATE.format(api_version=self.api_version, model=self.model)

    def detect(self, frame_bgr: np.ndarray, motion_score: float) -> Dict[str, Any]:
        image_b64 = self._encode_frame_as_jpeg_b64(frame_bgr)
        prompt = self._build_prompt(motion_score)
        headers, params = self._build_auth()

        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"inline_data": {"mime_type": "image/jpeg", "data": image_b64}},
                        {"text": prompt},
                    ],
                }
            ],
            "generationConfig": {
                "temperature": 0.1,
                "topP": 0.9,
                "responseMimeType": "application/json",
                "responseJsonSchema": self._security_schema(),
            },
        }

        response = requests.post(
            self._endpoint,
            params=params or None,
            headers=headers,
            json=payload,
            timeout=self.request_timeout_sec,
        )

        try:
            response.raise_for_status()
        except requests.HTTPError as exc:
            detail = self._extract_error_detail(response)
            raise RuntimeError(f"Gemini request failed ({response.status_code}): {detail}") from exc

        response_json = response.json()
        model_text = self._extract_text_response(response_json)
        return self._parse_model_json(model_text)

    @staticmethod
    def _encode_frame_as_jpeg_b64(frame_bgr: np.ndarray) -> str:
        ok, encoded = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok:
            raise RuntimeError("Failed to encode frame to JPEG.")
        return base64.b64encode(encoded.tobytes()).decode("ascii")

    @staticmethod
    def _build_prompt(motion_score: float) -> str:
        return (
            "You are an AI security perception module.\n"
            "Analyze this camera frame and return exactly one JSON object matching the provided schema.\n"
            "Rules:\n"
            "- Output JSON only, no markdown or extra keys.\n"
            "- If no person is visible, set human_detected=false and unknown_person=false.\n"
            "- unknown_person=true when a visible person cannot be confidently identified as known/authorized from the scene.\n"
            "- suspicious_motion should reflect visually suspicious movement/behavior in the image context.\n"
            f"- Estimated motion magnitude from local sensor: {motion_score:.2f} (higher means more motion).\n"
            "- confidence must be between 0 and 1.\n"
            "- Keep description concise and factual.\n"
        )

    def _build_auth(self) -> Tuple[Dict[str, str], Dict[str, str]]:
        headers: Dict[str, str] = {"Content-Type": "application/json"}
        params: Dict[str, str] = {}

        if self.auth_mode in {"header", "both"}:
            headers["x-goog-api-key"] = self.api_key
        if self.auth_mode in {"query", "both"}:
            params["key"] = self.api_key
        return headers, params

    @staticmethod
    def _security_schema() -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "human_detected": {"type": "boolean"},
                "unknown_person": {"type": "boolean"},
                "suspicious_motion": {"type": "boolean"},
                "threat_level": {"type": "string", "enum": ["none", "low", "medium", "high"]},
                "description": {"type": "string"},
                "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            },
            "required": [
                "human_detected",
                "unknown_person",
                "suspicious_motion",
                "threat_level",
                "description",
                "confidence",
            ],
            "additionalProperties": False,
        }

    @staticmethod
    def _extract_text_response(response_json: Dict[str, Any]) -> str:
        candidates = response_json.get("candidates") or []
        if not candidates:
            prompt_feedback = response_json.get("promptFeedback") or response_json.get("prompt_feedback") or {}
            raise RuntimeError(f"Gemini returned no candidates. prompt_feedback={prompt_feedback}")

        for candidate in candidates:
            parts = (((candidate or {}).get("content") or {}).get("parts")) or []
            for part in parts:
                text = part.get("text")
                if isinstance(text, str) and text.strip():
                    return text.strip()

        finish_reasons = [c.get("finishReason") for c in candidates if isinstance(c, dict)]
        raise RuntimeError(f"Gemini response did not contain text output. finish_reasons={finish_reasons}")

    @staticmethod
    def _parse_model_json(model_text: str) -> Dict[str, Any]:
        candidate = model_text.strip()
        if candidate.startswith("```"):
            candidate = candidate.strip("`")
            if candidate.startswith("json"):
                candidate = candidate[4:].lstrip()

        if not (candidate.startswith("{") and candidate.endswith("}")):
            start = candidate.find("{")
            end = candidate.rfind("}")
            if start != -1 and end != -1 and start < end:
                candidate = candidate[start : end + 1]

        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Failed to parse Gemini JSON output: {exc}") from exc

        if not isinstance(parsed, dict):
            raise RuntimeError("Gemini JSON output is not an object.")
        return parsed

    @staticmethod
    def _extract_error_detail(response: requests.Response) -> str:
        try:
            data = response.json()
        except ValueError:
            body = response.text.strip()
            return body or "unknown error"

        error = data.get("error")
        if isinstance(error, dict):
            message = error.get("message")
            status = error.get("status")
            code = error.get("code")
            return f"code={code}, status={status}, message={message}"
        return json.dumps(data, ensure_ascii=True)
