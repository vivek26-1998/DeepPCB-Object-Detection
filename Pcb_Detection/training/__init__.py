from .frcnn_detr import run_policy as train_frcnn_detr
from .yolo11_train import run as train_yolo11

__all__ = ["train_frcnn_detr", "train_yolo11"]
