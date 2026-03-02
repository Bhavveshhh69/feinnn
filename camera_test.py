import cv2

cam = cv2.VideoCapture(0)

ret, frame = cam.read()

if ret:
    cv2.imwrite("test_frame.jpg", frame)
    print("Image captured successfully!")
else:
    print("Camera not working!")

cam.release()