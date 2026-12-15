from pathlib import Path
from src.person_detection import load_pose_model
from src.video_processing import process_video

ROOT = Path(__file__).resolve().parent
INPUT_VIDEO = ROOT / "input" / "input_video.mp4"
OUTPUT_VIDEO = ROOT / "output" / "posture_output.mp4"
PREDICTIONS = ROOT / "output" / "predictions.csv"

def main():
    if not INPUT_VIDEO.exists():
        raise FileNotFoundError(
            f"Place your video at: {INPUT_VIDEO}\n"
            "Rename it to input_video.mp4"
        )
    model = load_pose_model("yolov8n-pose.pt")
    process_video(INPUT_VIDEO, OUTPUT_VIDEO, model, PREDICTIONS)

if __name__ == "__main__":
    main()
