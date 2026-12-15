
import csv
import time
from pathlib import Path

import cv2

from .person_detection import detect_people
from .pose_estimation import extract_people
from .posture_classification import classify_posture


# COCO 17-keypoint skeleton connections
SKELETON = [
    (5, 6),
    (5, 11),
    (6, 12),
    (11, 12),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
]


def draw_person(frame, person, label, confidence):
    """Draw bounding box, posture label and pose skeleton."""

    x1, y1, x2, y2 = person["box"]

    # Draw person bounding box
    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        (50, 220, 50),
        2
    )

    # Draw posture label and confidence
    text = (
        f'{label} {confidence:.2f} '
        f'| ID {person["person_id"]}'
    )

    cv2.putText(
        frame,
        text,
        (x1, max(25, y1 - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 255),
        2
    )

    points = person["keypoints"]
    scores = person["keypoint_conf"]

    # Draw skeleton connections
    for a, b in SKELETON:
        if scores[a] >= 0.20 and scores[b] >= 0.20:
            pa = tuple(points[a].astype(int))
            pb = tuple(points[b].astype(int))

            cv2.line(
                frame,
                pa,
                pb,
                (255, 100, 0),
                2
            )

    # Draw keypoints
    for i, point in enumerate(points):
        if scores[i] >= 0.20:
            cv2.circle(
                frame,
                tuple(point.astype(int)),
                3,
                (0, 0, 255),
                -1
            )


def process_video(
    video_path,
    output_path,
    model,
    prediction_csv,
    conf=0.35
):
    """Process video and generate annotated MP4 and CSV."""

    # Open input video
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(
            f"Cannot open input video: {video_path}"
        )

    # Read video properties
    fps_in = cap.get(cv2.CAP_PROP_FPS)

    if not fps_in or fps_in <= 0:
        fps_in = 25.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError("Invalid input video dimensions.")

    # Create output directory
    output_path = Path(output_path)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Create MP4 writer
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        str(output_path),
        fourcc,
        fps_in,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError(
            "Could not create output MP4. "
            "Check OpenCV codec support."
        )

    # Prepare CSV file
    csv_path = Path(prediction_csv)
    csv_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    frame_no = 0
    start = time.perf_counter()

    try:
        with csv_path.open(
            "w",
            newline="",
            encoding="utf-8"
        ) as f:

            csv_writer = csv.writer(f)

            csv_writer.writerow([
                "frame",
                "person_id",
                "x1",
                "y1",
                "x2",
                "y2",
                "predicted",
                "confidence"
            ])

            while True:

                # Read next frame
                ok, frame = cap.read()

                if not ok:
                    break

                # Detect people
                result = detect_people(
                    model,
                    frame,
                    conf=conf
                )

                # Extract pose keypoints
                people = extract_people(result)

                # Classify every detected person
                for person in people:

                    label, score = classify_posture(person)

                    # Draw results
                    draw_person(
                        frame,
                        person,
                        label,
                        score
                    )

                    x1, y1, x2, y2 = person["box"]

                    # Save predictions
                    csv_writer.writerow([
                        frame_no,
                        person["person_id"],
                        x1,
                        y1,
                        x2,
                        y2,
                        label,
                        f"{score:.4f}"
                    ])

                # Write annotated frame
                writer.write(frame)

                frame_no += 1

                if frame_no % 100 == 0:
                    print(
                        f"Processed {frame_no}/"
                        f"{total_frames or '?'} frames"
                    )

    finally:
        # Release resources
        cap.release()
        writer.release()

    # Calculate processing speed
    elapsed = time.perf_counter() - start

    measured_fps = (
        frame_no / elapsed
        if elapsed > 0
        else 0
    )

    print(f"Finished: {frame_no} frames in {elapsed:.2f}s")
    print(f"Processing speed: {measured_fps:.2f} FPS")
    print(f"Output video: {output_path.resolve()}")
    print(f"Predictions CSV: {csv_path.resolve()}")

    return measured_fps
