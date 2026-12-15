# Posture Estimation – Short Report

## Approach
We used YOLOv8n-pose for person detection and body-keypoint extraction. A custom Python rule-based classifier estimates posture from torso orientation, knee flexion and hip position.

## Assumptions
Describe camera angle, visibility, thresholds and how Sitting/Squatting/Bending are distinguished. Explain that 2D keypoints cannot directly establish the physical support under the body.

## Confidence
The displayed score combines average confidence of required keypoints with a rule-margin heuristic. It is not a calibrated probability.

## Evaluation
- Number of manually labelled person-instances: TODO (minimum 200)
- Overall accuracy: TODO
- Per-class precision/recall/F1: TODO
- Confusion matrix: output/confusion_matrix.png
- Hardware: TODO
- Measured FPS: TODO

## Failure cases
1. Timestamp: TODO – what failed and why.
2. Timestamp: TODO – what failed and why.
3. Timestamp: TODO – what failed and why.

## First improvements
TODO

## AI tools used
List each AI tool and what it helped with. Ensure you understand and can explain all submitted code.
