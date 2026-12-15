import numpy as np

# COCO keypoint indices used by YOLO pose models:
# 5/6 shoulders, 11/12 hips, 13/14 knees, 15/16 ankles.
KEYPOINT_NAMES = {
    "left_shoulder": 5, "right_shoulder": 6,
    "left_hip": 11, "right_hip": 12,
    "left_knee": 13, "right_knee": 14,
    "left_ankle": 15, "right_ankle": 16,
}

def extract_people(result, min_keypoint_conf=0.20):
    """Return one dictionary per detected person with box, keypoints and confidence."""
    people = []
    if result is None or result.boxes is None or result.keypoints is None:
        return people

    boxes = result.boxes.xyxy.cpu().numpy()
    box_conf = result.boxes.conf.cpu().numpy()
    xy = result.keypoints.xy.cpu().numpy()
    if result.keypoints.conf is not None:
        kp_conf = result.keypoints.conf.cpu().numpy()
    else:
        kp_conf = np.ones(xy.shape[:2], dtype=float)

    for i in range(len(boxes)):
        people.append({
            "person_id": i,
            "box": boxes[i].astype(int),
            "keypoints": xy[i],
            "keypoint_conf": kp_conf[i],
            "detection_conf": float(box_conf[i]),
        })
    return people

def point_is_valid(person, index, threshold=0.20):
    return (
        index < len(person["keypoints"])
        and float(person["keypoint_conf"][index]) >= threshold
        and np.isfinite(person["keypoints"][index]).all()
    )
