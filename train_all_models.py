"""
One-shot runner to train all models on DeepPCB.
"""

import subprocess
import sys
from pathlib import Path

# Training folder
TRAIN_DIR = Path(__file__).parent / "pcb_detection" / "training"


def run_script(name: str):
    print(f"\n=== Running {name} ===")
    script_path = TRAIN_DIR / name
    try:
        subprocess.run([sys.executable, str(script_path)], check=True)
    except subprocess.CalledProcessError as e:
        print(f"[ERROR] {name} failed with exit code {e.returncode}")


def main():
    # 1. Faster R-CNN baseline (default anchors)
    run_script("frcnn_anchor.py")

    # 2. Faster R-CNN custom anchors (fixed/mined)
    run_script("frcnn_customanchor.py")

    # 3. FRCNN / DETR simple loop (run_policy based)
    run_script("frcnn_detr.py")

    # 4. YOLOv11 (all augmentation policies)
    run_script("yolo11_train.py")

    print("\n All trainings completed successfully!")


if __name__ == "__main__":
    main()
