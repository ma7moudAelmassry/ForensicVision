
from ultralytics import YOLO
import torch

MODEL_PATH = "models/trained/yolo26n_detection_best.pt"

print("Loading model...")

model = YOLO(MODEL_PATH)

print("\nModel loaded successfully!")

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("CUDA is not available. Running on CPU.")

print("\nTrained Classes:")

for class_id, class_name in model.names.items():
    print(f"{class_id}: {class_name}")

print("\nModel test completed.")
