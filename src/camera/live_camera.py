
import cv2
import torch
from ultralytics import YOLO

MODEL_PATH = "models/trained/yolo26n_detection_best.pt"

CONFIDENCE = 0.40
CAMERA_INDEX = 0

DEVICE = 0 if torch.cuda.is_available() else "cpu"

print("Loading model...")
model = YOLO(MODEL_PATH)

print("Model loaded!")
print("Device:", DEVICE)

cap = cv2.VideoCapture(CAMERA_INDEX)

if not cap.isOpened():
    raise RuntimeError("Cannot open laptop camera.")

print("Camera started. Press Q to exit.")

try:
    while True:

        ret, frame = cap.read()

        if not ret:
            print("Cannot read camera frame.")
            break

        results = model.predict(
            source=frame,
            conf=CONFIDENCE,
            device=DEVICE,
            verbose=False
        )

        annotated_frame = results[0].plot()

        cv2.imshow(
            "Forensic Vision - Live Detection",
            annotated_frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()
    print("Camera stopped.")
