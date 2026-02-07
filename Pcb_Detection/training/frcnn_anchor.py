"""
Train Faster R-CNN with default anchors (baseline).
"""

import os, time
from pathlib import Path
import torch
import torchvision
from torch.utils.data import DataLoader, Dataset
from PIL import Image

# ========== CONFIG ==========
ROOT = r"C:\Users\K VIVEK\Desktop\TUB notes and assignments\DL\DeepPCB\PCBData\dataset_yolo"
BATCH_SIZE = 4
EPOCHS = 20
LR = 5e-4
NUM_CLASSES = 6
SEED = 0
OUT_DIR = Path("./frcnn_anchor_results")
# ============================

torch.manual_seed(SEED)


class YOLOFolder(Dataset):
    """
    Reads YOLO-format labels: cls xc yc w h
    Converts them to Faster R-CNN style targets.
    """
    def __init__(self, root: str, split="train"):
        self.img_dir = Path(root) / "images" / split
        self.lbl_dir = Path(root) / "labels" / split
        self.items = sorted([p for p in self.img_dir.glob("*.*") if p.suffix.lower() in [".jpg", ".png", ".jpeg", ".bmp"]])

    def __len__(self): return len(self.items)

    def __getitem__(self, idx):
        ip = self.items[idx]
        lp = self.lbl_dir / (ip.stem + ".txt")
        im = Image.open(ip).convert("RGB")
        W, H = im.size

        boxes, labels = [], []
        if lp.exists():
            for ln in lp.read_text().splitlines():
                if not ln.strip(): continue
                c, xc, yc, w, h = map(float, ln.split())
                cls = int(c) + 1
                bw, bh = w*W, h*H
                cx, cy = xc*W, yc*H
                x1, y1 = cx - bw/2, cy - bh/2
                x2, y2 = cx + bw/2, cy + bh/2
                if x2 > x1 and y2 > y1:
                    boxes.append([x1,y1,x2,y2])
                    labels.append(cls)

        image = torchvision.transforms.functional.to_tensor(im)
        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32),
            "labels": torch.tensor(labels, dtype=torch.int64),
            "image_id": torch.tensor([idx]),
        }
        return image, target


def collate(batch):
    images, targets = zip(*batch)
    return list(images), list(targets)


def build_model(num_classes: int, pretrained=True):
    if pretrained:
        model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights="DEFAULT")
    else:
        model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=None)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = torchvision.models.detection.faster_rcnn.FastRCNNPredictor(in_features, num_classes+1)
    return model


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds, val_ds = YOLOFolder(ROOT,"train"), YOLOFolder(ROOT,"val")
    train_loader = DataLoader(train_ds,batch_size=BATCH_SIZE,shuffle=True,collate_fn=collate)
    val_loader   = DataLoader(val_ds,batch_size=1,shuffle=False,collate_fn=collate)

    model = build_model(NUM_CLASSES, pretrained=True).to(device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, EPOCHS+1):
        model.train()
        losses=[]
        t0=time.time()
        for images,targets in train_loader:
            images=[im.to(device) for im in images]
            tgts=[{k:v.to(device) for k,v in t.items()} for t in targets]
            loss_dict=model(images,tgts)
            loss=sum(loss_dict.values())
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            losses.append(loss.item())
        dt=time.time()-t0
        print(f"Epoch {epoch}/{EPOCHS} | Loss {sum(losses)/len(losses):.4f} | {dt:.1f}s")

    torch.save(model.state_dict(), OUT_DIR/"model_last.pth")
    print("✅ Training complete, model saved.")


if __name__=="__main__":
    main()
