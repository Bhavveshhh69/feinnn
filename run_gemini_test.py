import cv2
from gemini_detector import GeminiVisionDetector

# Load test image
frame = cv2.imread("test_frame.jpg")

detector = GeminiVisionDetector()

result = detector.detect(frame_bgr=frame, motion_score=0.2)

print("\nGemini Result:")
print(result)