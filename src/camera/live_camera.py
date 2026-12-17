
import cv2
import torch
import json
import time

from pathlib import Path
from datetime import datetime
from ultralytics import YOLO


# =====================================
# CONFIGURATION
# =====================================

MODEL_PATH = "models/trained/yolo26n_detection_best.pt"

CAMERA_INDEX = 0
CONFIDENCE = 0.40

SAVE_INTERVAL_SECONDS = 5

OUTPUT_DIR = Path("outputs/evidence")

DEVICE = 0 if torch.cuda.is_available() else "cpu"


# =====================================
# CREATE OUTPUT DIRECTORY
# =====================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =====================================
# LOAD YOLO MODEL
# =====================================

print("Loading YOLO model...")

model = YOLO(MODEL_PATH)

print("Model loaded successfully!")
print("Device:", DEVICE)


# =====================================
# OPEN CAMERA
# =====================================

cap = cv2.VideoCapture(CAMERA_INDEX)

if not cap.isOpened():
    raise RuntimeError("Cannot open laptop camera.")


# =====================================
# TRACKING & CAPTURE SETTINGS
# =====================================

last_saved = {}

frame_number = 0

print("Live Evidence Capture Started")
print("Capture interval:", SAVE_INTERVAL_SECONDS, "seconds")
print("Press Q to stop.")


# =====================================
# MAIN LOOP
# =====================================

try:

    while True:

        ret, frame = cap.read()

        if not ret:
            print("Failed to read camera frame.")
            break

        frame_number += 1

        # Run YOLO tracking
        results = model.track(
            source=frame,
            persist=True,
            tracker="bytetrack.yaml",
            conf=CONFIDENCE,
            device=DEVICE,
            verbose=False
        )

        result = results[0]

        # Draw bounding boxes
        annotated_frame = result.plot()

        current_time = time.time()

        # Check detected objects
        if result.boxes is not None and len(result.boxes) > 0:

            boxes = result.boxes

            coordinates_list = boxes.xyxy.cpu().numpy()
            class_list = boxes.cls.cpu().numpy()
            confidence_list = boxes.conf.cpu().numpy()

            if boxes.id is not None:
                track_ids = boxes.id.cpu().numpy().astype(int)
            else:
                track_ids = [None] * len(coordinates_list)

            for i, coordinates in enumerate(coordinates_list):

                x1, y1, x2, y2 = map(int, coordinates)

                class_id = int(class_list[i])
                class_name = model.names[class_id]

                confidence = float(confidence_list[i])

                track_id = track_ids[i]

                # Identify detected object
                if track_id is not None:

                    object_key = f"{class_id}_{track_id}"

                else:

                    # Fallback when tracking ID is unavailable
                    object_key = f"{class_id}_detection_{i}"

                # Check interval
                previous_save = last_saved.get(object_key, 0)

                if current_time - previous_save < SAVE_INTERVAL_SECONDS:
                    continue

                # Create class directories
                safe_class_name = str(class_name).replace(" ", "_").lower()

                class_folder = OUTPUT_DIR / safe_class_name

                full_folder = class_folder / "full_frames"
                crop_folder = class_folder / "crops"
                metadata_folder = class_folder / "metadata"

                full_folder.mkdir(parents=True, exist_ok=True)
                crop_folder.mkdir(parents=True, exist_ok=True)
                metadata_folder.mkdir(parents=True, exist_ok=True)

                # Unique filename
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

                filename = f"{safe_class_name}_{timestamp}"

                full_path = full_folder / f"{filename}.jpg"
                crop_path = crop_folder / f"{filename}.jpg"
                json_path = metadata_folder / f"{filename}.json"

                # Save full annotated frame
                full_saved = cv2.imwrite(
                    str(full_path),
                    annotated_frame
                )

                # Crop object from original frame
                height, width = frame.shape[:2]

                x1 = max(0, min(x1, width))
                x2 = max(0, min(x2, width))
                y1 = max(0, min(y1, height))
                y2 = max(0, min(y2, height))

                crop = frame[y1:y2, x1:x2]

                crop_saved = False

                if crop.size > 0:
                    crop_saved = cv2.imwrite(
                        str(crop_path),
                        crop
                    )

                # Do not record a successful capture if saving failed
                if not full_saved or not crop_saved:
                    print(f"[ERROR] Could not save {class_name}")
                    continue

                # Detection metadata
                metadata = {
                    "class_id": class_id,
                    "class_name": class_name,
                    "confidence": round(confidence, 4),
                    "track_id": (
                        int(track_id)
                        if track_id is not None
                        else None
                    ),
                    "frame_number": frame_number,
                    "timestamp": datetime.now().isoformat(),
                    "bbox": {
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2
                    },
                    "image_size": {
                        "width": width,
                        "height": height
                    },
                    "files": {
                        "full_frame": str(full_path),
                        "crop": str(crop_path)
                    }
                }

                with open(json_path, "w", encoding="utf-8") as file:

                    json.dump(
                        metadata,
                        file,
                        indent=4,
                        ensure_ascii=False
                    )

                # Update capture time after successful save
                last_saved[object_key] = current_time

                print(
                    f"[SAVED] {class_name} | "
                    f"Confidence: {confidence:.2f} | "
                    f"Track ID: {track_id}"
                )

        # Display live detection
        cv2.imshow(
            "Forensic Vision - Automatic Evidence Capture",
            annotated_frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break


finally:

    cap.release()
    cv2.destroyAllWindows()

    print("Camera stopped.")
