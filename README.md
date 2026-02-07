#  PCB Defect Detection

Deep learning project for **Printed Circuit Board (PCB) defect detection** using the **DeepPCB dataset**.  
Supports dataset preparation (VOC & YOLO formats, with augmentation) and training of **Faster R-CNN, DETR, and YOLOv11**.

---

##  Project Structure

```
project_root/
│
├── pcb_detection/             # main package
│   ├── datasets/              # dataset builders
│   │   ├── base_builder.py
│   │   ├── voc_builder.py
│   │   ├── voc_augmented.py
│   │   ├── yolo_builder.py
│   │   └── yolo_augmented.py
│   │
│   ├── training/              # training scripts
│   │   ├── frcnn_anchor.py
│   │   ├── frcnn_customanchor.py
│   │   ├── 
│   │   ├── frcnn_detr.py
│   │   └── yolo11_train.py
│   │
│   └── utils/                 # helpers
│       └── io_utils.py
│
├── build_all_datasets.py      # one-shot dataset builder
├── train_all_models.py        # one-shot training runner (all 5 models)
└── README.md
```

---

##  Installation

1. Clone or copy the repo.
2. (Optional but recommended) create a virtual environment.
3. Install dependencies:

```bash
pip install -e .
```

This uses `setup.py` inside the repo (if present). Or manually install:

```bash
pip install torch torchvision albumentations opencv-python ultralytics matplotlib scikit-learn numpy
```

---

##  Dataset

- Project uses **DeepPCB dataset** (download from [https://paperswithcode.com/dataset/deep-pcb](https://paperswithcode.com/dataset/deep-pcb)).  
- Unzip it into:

```
C:\Users\<you>\Desktop\TUB notes and assignments\DL\DeepPCB\PCBData
```

This folder must contain:
```
trainval.txt
test.txt
groupxxxxx/...
```

---

##  Building datasets

Run the one-shot builder:

```bash
python build_all_datasets.py
```

This generates:

- `dataset_voc/`
- `dataset_voc_aug_baseline/`, `dataset_voc_aug_light/`, `dataset_voc_aug_geom/`, `dataset_voc_aug_noise/`
- `dataset_yolo/`
- `dataset_yolo_aug_baseline/`, `dataset_yolo_aug_light/`, `dataset_yolo_aug_geom/`, `dataset_yolo_aug_noise/`

---

## 🤖 Training models

Run the one-shot trainer:

```bash
python train_all_models.py
```

This will sequentially train:

1. **Faster R-CNN (default anchors)** → `frcnn_anchor.py`
2. **Faster R-CNN (custom/mined anchors)** → `frcnn_customanchor.py`
3. **Faster R-CNN/DETR (basic run_policy)** → `frcnn_detr.py`
4. **YOLOv11 (all augmentation policies)** → `yolo11_train.py`

Results (weights, curves, confusion matrices, PR curves) are saved inside their respective output folders (`frcnn_anchor_results/`, `frcnn_custom_anchors/`, `weights_voc2/`, `pcb_aug_results_v4/`).

---

##  Usage in Python

You can also use the package directly:

```python
from pcb_detection.datasets import VocDatasetBuilder, YoloDatasetBuilder

voc = VocDatasetBuilder("path/to/DeepPCB")
voc.build()

yolo = YoloDatasetBuilder("path/to/DeepPCB")
yolo.build()
```

---

##  Models supported

- **YOLOv11 (Ultralytics)**
- **Faster R-CNN (PyTorch, default anchors)**
- **Faster R-CNN (PyTorch, custom/mined anchors)**
- **DETR (PyTorch)**

Each evaluated with:
- Precision / Recall
- mAP@0.5 (VOC 11-point)
- Confusion matrices
- PR curves
- Per-class AP

---

##  Credits

- Dataset: [DeepPCB (Liu et al. 2019)](https://arxiv.org/pdf/1902.06197v1)  
- Frameworks: PyTorch, Ultralytics YOLO, Albumentations
