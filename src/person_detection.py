from ultralytics import YOLO

def load_pose_model(model_name="yolov8n-pose.pt"):
    """Load a pretrained YOLO pose model. First run downloads the weights."""
    return YOLO(model_name)

def detect_people(model, frame, conf=0.35):
    """Run person/pose detection on one frame and return the first result."""
    results = model.predict(source=frame, conf=conf, verbose=False)
    return results[0] if results else None
