import cv2
import time

from handgesture import HAND_DETECTOR

# ================= CONFIGURATION =================

DETECTOR_TYPE = "mediapipe"  # "yolo" or "mediapipe"
CAMERA_INDEX = 0

# ==================================================

detector = HAND_DETECTOR()
cap = cv2.VideoCapture(CAMERA_INDEX)

if not cap.isOpened():
    raise RuntimeError("Could not open camera.")

previous_time = time.time()

while True:
    ret, frame = cap.read()

    if not ret:
        break

    if DETECTOR_TYPE.lower() == "mediapipe":
        detector_image = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )
    else:
        detector_image = frame

    fingers = detector.detect(detector_image)

    # Display detection result in the top-right corner
    display_text = str(fingers) if fingers is not None else "None"

    text_size = cv2.getTextSize(
        display_text,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        2
    )[0]

    x = frame.shape[1] - text_size[0] - 20

    cv2.putText(
        frame,
        display_text,
        (x, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    # Display FPS
    current_time = time.time()
    fps = 1 / max(current_time - previous_time, 1e-6)
    previous_time = current_time

    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    cv2.imshow("Hand Gesture Test", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()