# Human Posture Estimation

A small video pipeline that detects people, extracts body keypoints with a pretrained YOLO pose model, and applies custom Python rules to estimate five postures.

## Classes
Standing, Sitting, Lying down, Bending, Squatting. `Unknown` is used when required body keypoints are unavailable.

## Setup (Windows PowerShell)
```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Place a legally reusable 30-second to 2-minute video (480p or higher) at `input/input_video.mp4`. Record the source URL and licence here before submission:
- Video source URL: TODO
- Licence: TODO

Run:
```powershell
python main.py
```

The first run downloads `yolov8n-pose.pt` automatically. The pipeline creates:
- `output/posture_output.mp4`
- `output/predictions.csv`

## Manual evaluation
Open `output/predictions.csv`. Select at least 200 person-instances spread across the video and covering every posture present. Watch those frames and manually add the correct label in `dataset/ground_truth.csv` using exactly these columns:
`frame,person_id,actual`

Allowed `actual` values: `Standing`, `Sitting`, `Lying down`, `Bending`, `Squatting`.
Then run:
```powershell
python evaluate.py
```
The script prints accuracy, per-class precision/recall/F1 and saves `output/confusion_matrix.png`.

## Method and limitations
YOLO pose supplies person boxes and 17 COCO body keypoints. Custom rules use torso orientation, knee flexion and hip-vs-knee vertical position. The confidence shown is a heuristic based on keypoint visibility and rule margin; it is not a calibrated probability.

A single 2D camera view cannot always determine whether body weight is supported by a chair, floor, feet or knees. Sitting-vs-squatting and unusual camera angles can therefore be misclassified. Record failure cases with timestamps in the final report. The detector's per-frame person index is not a persistent identity tracker.

## FPS and hardware
The program prints measured processing FPS. Record your actual machine CPU/GPU, RAM and measured FPS here:
- Hardware: TODO
- Measured FPS: TODO

## Report checklist
- Approach and why selected
- Assumptions and handling of confusing posture pairs
- Meaning of confidence score
- At least three failure cases with output-video timestamps
- First improvements for another week
- AI tools used
