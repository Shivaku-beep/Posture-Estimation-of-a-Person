
import math
import numpy as np
from .pose_estimation import point_is_valid


def _midpoint(person, a, b):
    if not (point_is_valid(person, a) and point_is_valid(person, b)):
        return None
    return (person["keypoints"][a] + person["keypoints"][b]) / 2.0


def _angle_at(a, b, c):
    """Angle ABC in degrees."""
    ba = a - b
    bc = c - b
    denom = np.linalg.norm(ba) * np.linalg.norm(bc)

    if denom < 1e-6:
        return None

    cosine = np.clip(np.dot(ba, bc) / denom, -1.0, 1.0)
    return math.degrees(math.acos(cosine))


def _average_keypoint_conf(person, indices):
    vals = [
        float(person["keypoint_conf"][i])
        for i in indices
        if point_is_valid(person, i)
    ]
    return float(np.mean(vals)) if vals else 0.0


def classify_posture(person):
    """
    Heuristic posture classification using body keypoints.
    Confidence is a heuristic score, not a calibrated probability.
    """

    kp = person["keypoints"]

    shoulders = _midpoint(person, 5, 6)
    hips = _midpoint(person, 11, 12)

    if shoulders is None or hips is None:
        return "Unknown", 0.0

    torso = shoulders - hips
    torso_len = float(np.linalg.norm(torso))

    if torso_len < 1e-6:
        return "Unknown", 0.0

    # 0 = upright, 90 = horizontal
    torso_angle = math.degrees(
        math.atan2(abs(torso[0]), abs(torso[1]))
    )

    knee_flexions = []

    for hip_i, knee_i, ankle_i in [
        (11, 13, 15),
        (12, 14, 16)
    ]:
        if all(
            point_is_valid(person, j)
            for j in (hip_i, knee_i, ankle_i)
        ):
            angle = _angle_at(
                kp[hip_i],
                kp[knee_i],
                kp[ankle_i]
            )

            if angle is not None:
                knee_flexions.append(180.0 - angle)

    if not knee_flexions:
        return "Unknown", 0.0

    knee_flexion = float(np.mean(knee_flexions))

    hips_y = float(hips[1])

    knees = [
        kp[i][1]
        for i in (13, 14)
        if point_is_valid(person, i)
    ]

    if not knees:
        return "Unknown", 0.0

    knee_y = float(np.mean(knees))

    hips_at_or_below_knees = (
        hips_y >= knee_y - 0.05 * torso_len
    )

    used = [5, 6, 11, 12, 13, 14, 15, 16]

    visibility = _average_keypoint_conf(person, used)

    if visibility < 0.20:
        return "Unknown", visibility

    # Posture classification
    if torso_angle >= 65:
        label = "Lying down"
        margin = min(1.0, torso_angle / 90)

    elif knee_flexion >= 65 and hips_at_or_below_knees:
        label = "Squatting"
        margin = min(1.0, knee_flexion / 100)

    elif torso_angle >= 30 and knee_flexion < 65:
        label = "Bending"
        margin = min(1.0, torso_angle / 70)

    elif knee_flexion >= 35:
        label = "Sitting"
        margin = min(1.0, knee_flexion / 90)

    else:
        label = "Standing"
        margin = max(0.0, 1.0 - torso_angle / 55)

    confidence = float(
        np.clip(margin * visibility, 0.0, 1.0)
    )

    return label, confidence
