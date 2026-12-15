from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    ConfusionMatrixDisplay
)

ROOT = Path(__file__).resolve().parent
GROUND_TRUTH = ROOT / "dataset" / "ground_truth.csv"
OUTPUT_DIR = ROOT / "output"
PREDICTIONS = OUTPUT_DIR / "predictions.csv"
LABELS = ["Standing", "Sitting", "Lying down", "Bending", "Squatting"]

def main():
    if not GROUND_TRUTH.exists():
        raise FileNotFoundError(
            "Create dataset/ground_truth.csv with columns: "
            "frame,person_id,actual. Use predictions.csv to look up "
            "the frame and person_id, then label actual manually."
        )
    if not PREDICTIONS.exists():
        raise FileNotFoundError("Run python main.py first.")

    gt = pd.read_csv(GROUND_TRUTH)
    pred = pd.read_csv(PREDICTIONS)
    required = {"frame", "person_id", "actual"}
    if not required.issubset(gt.columns):
        raise ValueError(f"Ground truth must contain columns: {sorted(required)}")

    merged = gt.merge(
        pred[["frame", "person_id", "predicted"]],
        on=["frame", "person_id"], how="left"
    )
    if merged["predicted"].isna().any():
        missing = int(merged["predicted"].isna().sum())
        print(f"Warning: {missing} ground-truth rows had no matching detection.")
        merged = merged.dropna(subset=["predicted"])

    if len(merged) < 200:
        print(f"Warning: only {len(merged)} matched person-instances; assignment asks for at least 200.")

    y_true = merged["actual"].astype(str)
    y_pred = merged["predicted"].astype(str)
    print(f"Matched person-instances: {len(merged)}")
    print(f"Accuracy: {accuracy_score(y_true, y_pred):.4f}")
    print(classification_report(
        y_true, y_pred, labels=LABELS, zero_division=0
    ))

    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=LABELS)
    disp.plot(cmap="Blues", xticks_rotation=35)
    plt.tight_layout()
    OUTPUT_DIR.mkdir(exist_ok=True)
    plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=160)
    print(f"Saved: {OUTPUT_DIR / 'confusion_matrix.png'}")

if __name__ == "__main__":
    main()
