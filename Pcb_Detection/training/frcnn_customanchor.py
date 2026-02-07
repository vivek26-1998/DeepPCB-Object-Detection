# train_frcnn_custom_anchors.py
import os, glob, math, time, json, csv
from pathlib import Path
from typing import Tuple, List

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms.functional import to_tensor
from torchvision.ops import box_iou
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor


# =========================
# CONFIG — EDIT THESE
# =========================
DATA_ROOT = r"C:\Users\ashwi\Desktop\SoSE25\PCB\PCBData\dataset_yolo"  # images/{train,val}, labels/{train,val}
SPLIT_TRAIN = "train"
SPLIT_VAL   = "val"

IMG_SIZE    = 640
NUM_CLASSES = 6
BATCH_SIZE  = 4
EPOCHS      = 50
LR          = 5e-4
SEED        = 42
NUM_WORKERS = 0

# Early stopping — uses validation loss
EARLYSTOP_PATIENCE   = 5
EARLYSTOP_MIN_DELTA  = 0.0

# Custom anchors: choose one path
USE_FIXED_CUSTOM = False  # True → use FIXED_CUSTOM; False → mine from train labels

# If using fixed custom anchors: per-level sizes (pixel scales) and ratios
FIXED_CUSTOM = {
    "sizes": (
        (16, 24),        # P3
        (32, 40),        # P4
        (48, 64),        # P5
        (72, 96),        # P6
        (128, 160),      # P7
    ),
    "ratios": (
        (0.5, 1.0, 2.0),
        (0.5, 1.0, 2.0),
        (0.5, 1.0, 2.0),
        (0.5, 1.0, 2.0),
        (0.5, 1.0, 2.0),
    )
}


# =========================
# Utilities
# =========================
def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)


class YOLOFolder(Dataset):
    """
    Reads images and YOLO labels (cls xc yc w h in [0,1]).
    Returns targets with:
      - boxes: [N,4] XYXY (pixels)
      - labels: [N] in 1..NUM_CLASSES (TorchVision reserves 0 for background)
    """
    def __init__(self, root: str, split: str = "train"):
        self.img_dir = Path(root) / "images" / split
        self.lbl_dir = Path(root) / "labels" / split
        exts = [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"]
        self.items = sorted([p for p in self.img_dir.glob("*.*") if p.suffix.lower() in exts])

    def __len__(self): return len(self.items)

    def __getitem__(self, idx):
        ip = self.items[idx]
        lp = self.lbl_dir / (ip.stem + ".txt")
        im = Image.open(ip).convert("RGB")
        W, H = im.size

        boxes, labels = [], []
        if lp.exists():
            with open(lp, "r", encoding="utf-8") as f:
                for ln in f:
                    s = ln.strip()
                    if not s: continue
                    c, xc, yc, w, h = map(float, s.split()[:5])
                    cls = int(c) + 1  # 1..K
                    bw, bh = w * W, h * H
                    cx, cy = xc * W, yc * H
                    x1, y1 = cx - bw/2, cy - bh/2
                    x2, y2 = cx + bw/2, cy + bh/2
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(W-1, x2), min(H-1, y2)
                    if x2 <= x1 or y2 <= y1: continue
                    boxes.append([x1, y1, x2, y2])
                    labels.append(cls)

        image = to_tensor(im)
        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32),
            "labels": torch.tensor(labels, dtype=torch.int64),
            "image_id": torch.tensor([idx]),
        }
        return image, target


def collate_fn(batch):
    images, targets = list(zip(*batch))
    return list(images), list(targets)


def make_dataloaders():
    train_ds = YOLOFolder(DATA_ROOT, SPLIT_TRAIN)
    val_ds   = YOLOFolder(DATA_ROOT, SPLIT_VAL)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, collate_fn=collate_fn)
    val_loader   = DataLoader(val_ds, batch_size=1, shuffle=False,
                              num_workers=NUM_WORKERS, collate_fn=collate_fn)
    return train_loader, val_loader


# ---------- Mining custom anchors from YOLO labels ----------
def mine_sizes_ratios_from_labels(labels_glob: str,
                                  img_size: int = 640,
                                  n_levels: int = 5) -> Tuple[Tuple[Tuple[int,...], ...],
                                                              Tuple[Tuple[float,...], ...]]:
    """
    Heuristic miner for TorchVision AnchorGenerator per-FPN-level configs.
    Steps:
      - Collect GT widths/heights in pixels from YOLO labels (scaled by img_size)
      - Use geometric size s = sqrt(w*h) to define 'scale'
      - Split by size quantiles into n_levels buckets
      - For each level: choose 2 size scales (p30, p70), and 3 aspect ratios (p20, p50, p80)
    """
    wh = []
    for lf in glob.glob(labels_glob):
        with open(lf, "r", encoding="utf-8") as f:
            for ln in f:
                s = ln.strip()
                if not s: continue
                parts = s.split()
                if len(parts) < 5: continue
                _, xc, yc, w, h = map(float, parts[:5])
                if w > 0 and h > 0:
                    wh.append([w * img_size, h * img_size])
    if not wh:
        raise RuntimeError("No labels found to mine anchors.")

    wh = np.array(wh, dtype=np.float32)
    sizes = np.sqrt(wh[:, 0] * wh[:, 1])  # geometric scale
    ratios = wh[:, 0] / np.maximum(wh[:, 1], 1e-9)

    qs = np.linspace(0, 100, n_levels + 1)
    bins = np.percentile(sizes, qs)
    bins[0] -= 1e-6
    levels = []
    for i in range(n_levels):
        mask = (sizes > bins[i]) & (sizes <= bins[i + 1])
        levels.append(np.where(mask)[0])

    per_level_sizes: List[Tuple[int, ...]] = []
    per_level_ratios: List[Tuple[float, ...]] = []

    for idxs in levels:
        if idxs.size == 0:
            s_local = sizes
            r_local = ratios
        else:
            s_local = sizes[idxs]
            r_local = ratios[idxs]

        s_low, s_high = np.percentile(s_local, [30, 70]).tolist()
        s_low = max(4.0, float(s_low))
        s_high = max(s_low + 1.0, float(s_high))

        r_p = np.percentile(r_local, [20, 50, 80]).tolist()
        r_p = [float(max(0.25, min(4.0, r))) for r in r_p]

        per_level_sizes.append((int(round(s_low)), int(round(s_high))))
        per_level_ratios.append(tuple(r_p))

    return tuple(per_level_sizes), tuple(per_level_ratios)

from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models import ResNet50_Weights
import torch
import torch.nn as nn

def build_custom_frcnn(num_classes: int, custom: dict):
    """
    Faster R-CNN with ResNet50-FPN + custom RPN anchors.
    Loads ONLY backbone weights to avoid RPN head shape mismatch.
    Works across TorchVision variants (RPN head may be Sequential).
    """
    ag = AnchorGenerator(
        sizes=custom["sizes"],          # e.g. ((27,29),(31,32),(34,35),(37,39),(44,53))
        aspect_ratios=custom["ratios"]  # e.g. ((0.96,1.11,1.26), ...)
    )

    model = fasterrcnn_resnet50_fpn(
        weights=None,                               # don't load detection head weights
        weights_backbone=ResNet50_Weights.DEFAULT,  # load ImageNet backbone only
        rpn_anchor_generator=ag,                    # build RPN for your anchor count
    )

    # Replace ROI head for your classes (+ background)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes + 1)

    # Optional but harmless: re-init RPN head convs (handles Sequential or Module)
    for m in model.rpn.head.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.normal_(m.weight, std=0.01)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    # Fix transform sizing to your pipeline
    model.transform.min_size = (IMG_SIZE,)
    model.transform.max_size = IMG_SIZE

    # Quick sanity checks (you can keep or remove the prints)
    # print("anchors/location per level:", model.rpn.anchor_generator.num_anchors_per_location())
    # print("backbone out_channels:", getattr(model.backbone, "out_channels", "unknown"))

    return model




@torch.no_grad()
def compute_val_loss(model, loader, device):
    """
    Torchvision Faster R-CNN returns losses only when in training mode AND targets are passed.
    We set train() inside no_grad() to obtain the loss dict without updating anything.
    """
    model.train()
    tot, n = 0.0, 0
    for images, targets in loader:
        images = [im.to(device) for im in images]
        tgts = [{k: v.to(device) for k, v in t.items()} for t in targets]
        loss_dict = model(images, tgts)
        loss = sum(loss_dict.values())
        tot += float(loss.item())
        n += 1
    model.eval()
    return tot / max(n, 1)
@torch.no_grad()
def evaluate_and_save_metrics(
    model,
    loader,
    device,
    num_classes: int,
    out_dir: str,
    epoch: int,
    train_loss: float,
    score_thr: float = 0.25,
    iou_pr: float = 0.5,
    iou_thrs = np.arange(0.5, 0.96, 0.05),
):
    import csv, json
    from pathlib import Path
    from torchvision.ops import box_iou

    def voc_ap(prec, rec):
        mrec = np.concatenate(([0.0], rec, [1.0]))
        mpre = np.concatenate(([0.0], prec, [0.0]))
        for i in range(mpre.size - 1, 0, -1):
            mpre[i - 1] = max(mpre[i - 1], mpre[i])
        idx = np.where(mrec[1:] != mrec[:-1])[0]
        return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))

    model.eval()
    mdir = (Path(out_dir) / "metrics"); mdir.mkdir(parents=True, exist_ok=True)

    detections = [[] for _ in range(num_classes)]
    gts = [{} for _ in range(num_classes)]
    npos = [0 for _ in range(num_classes)]

    BG = num_classes
    cm = np.zeros((num_classes + 1, num_classes + 1), dtype=np.int64)

    img_id_counter = 0
    for images, targets in loader:
        images = [im.to(device) for im in images]
        preds = model(images)
        p, t = preds[0], targets[0]
        img_id = int(t.get("image_id", torch.tensor([img_id_counter])).item())

        pb = p["boxes"].detach().cpu()
        ps = p["scores"].detach().cpu()
        pl = p["labels"].detach().cpu()
        gb = t["boxes"].detach().cpu()
        gl = t["labels"].detach().cpu()

        # GT store
        for j, c in enumerate(gl.tolist()):
            c0 = c - 1
            if 0 <= c0 < num_classes:
                gts[c0].setdefault(img_id, []).append(gb[j].numpy())
                npos[c0] += 1

        # Store detections for AP
        for j in range(pb.size(0)):
            c0 = int(pl[j].item()) - 1
            if 0 <= c0 < num_classes:
                detections[c0].append((img_id, float(ps[j].item()), pb[j].numpy()))

        # YOLO-style P/R + CM @ iou_pr with score threshold
        keep = ps >= score_thr
        pb_th, pl_th = pb[keep], pl[keep]
        if gb.numel() == 0:
            for c_pred in (pl_th.numpy() - 1):
                if 0 <= c_pred < num_classes:
                    cm[BG, int(c_pred)] += 1
        else:
            ious_all = box_iou(pb_th, gb) if pb_th.numel() else torch.zeros((0, gb.size(0)))
            used = torch.zeros(gb.size(0), dtype=torch.bool)
            for k in range(pb_th.size(0)):
                c_pred = int(pl_th[k].item()) - 1
                if not (0 <= c_pred < num_classes):
                    continue
                if ious_all.size(1) == 0:
                    cm[BG, c_pred] += 1; continue
                j = int(ious_all[k].argmax().item())
                iouv = float(ious_all[k, j].item())
                if iouv >= iou_pr and not used[j]:
                    used[j] = True
                    true_c = int(gl[j].item()) - 1
                    if 0 <= true_c < num_classes:
                        cm[true_c, c_pred] += 1
                else:
                    cm[BG, c_pred] += 1
            for j in (~used).nonzero(as_tuple=False).flatten().tolist():
                true_c = int(gl[j].item()) - 1
                if 0 <= true_c < num_classes:
                    cm[true_c, BG] += 1

        img_id_counter += 1

    # ---- Per-class APs over IoU thresholds ----
    per_class, aps50, aps95 = {}, [], []
    for c in range(num_classes):
        dets = detections[c]
        if npos[c] == 0:
            per_class[c] = {"ap50": 0.0, "ap": 0.0, "npos": 0}
            aps50.append(0.0); aps95.append(0.0); continue

        dets.sort(key=lambda x: x[1], reverse=True)
        img_ids = [d[0] for d in dets]
        scores  = np.array([d[1] for d in dets], dtype=np.float32)
        boxes   = np.stack([d[2] for d in dets], axis=0)

        gt_used = [{img: np.zeros(len(gts[c].get(img, [])), dtype=bool)
                    for img in set(list(gts[c].keys()) + img_ids)} for _ in iou_thrs]

        ap_list = []
        for t_idx, thr in enumerate(iou_thrs):
            tp = np.zeros(len(dets), dtype=np.float32)
            fp = np.zeros(len(dets), dtype=np.float32)
            used = gt_used[t_idx]

            for k in range(len(dets)):
                img = img_ids[k]
                gt_list = gts[c].get(img, [])
                if not gt_list:
                    fp[k] = 1; continue
                gt_arr = np.asarray(gt_list, dtype=np.float32)
                ious = box_iou(torch.from_numpy(boxes[k:k+1]), torch.from_numpy(gt_arr)).numpy()[0]
                j = int(np.argmax(ious))
                if ious[j] >= thr and not used[img][j]:
                    tp[k] = 1; used[img][j] = True
                else:
                    fp[k] = 1

            tp_c, fp_c = np.cumsum(tp), np.cumsum(fp)
            rec = tp_c / max(npos[c], 1)
            prec = tp_c / np.maximum(tp_c + fp_c, 1e-9)
            ap_list.append(voc_ap(prec, rec))

            # Save PR at IoU=0.5
            if abs(thr - 0.5) < 1e-6:
                pr_path = mdir / f"pr_epoch{epoch:03d}_c{c}.csv"
                with pr_path.open("w", newline="") as f:
                    w = csv.writer(f); w.writerow(["score_threshold","precision","recall"])
                    for s, p, r in zip(scores, prec, rec):
                        w.writerow([float(s), float(p), float(r)])

        ap_arr = np.array(ap_list, dtype=np.float32)
        ap50_c = float(ap_arr[0])
        ap95_c = float(np.mean(ap_arr))
        per_class[c] = {"ap50": ap50_c, "ap": ap95_c, "npos": int(npos[c])}
        aps50.append(ap50_c); aps95.append(ap95_c)

    valid = [i for i in range(num_classes) if npos[i] > 0]
    map50   = float(np.mean([per_class[i]["ap50"] for i in valid])) if valid else 0.0
    map5095 = float(np.mean([per_class[i]["ap"]   for i in valid])) if valid else 0.0

    tp = int(np.trace(cm[:-1, :-1]))
    fp = int(cm[BG, :-1].sum() + (cm[:-1, :-1].sum() - tp))
    fn = int(cm[:-1, BG].sum())
    micro_prec = tp / max(tp + fp, 1)
    micro_rec  = tp / max(tp + fn, 1)

    cm_trim = cm[:-1, :-1]
    labels = [str(i) for i in range(num_classes)]
    with (mdir / f"cm_epoch{epoch:03d}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["true\\pred"] + labels)
        for i, row in enumerate(cm_trim):
            w.writerow([labels[i]] + row.tolist())
    np.save(mdir / f"cm_epoch{epoch:03d}.npy", cm_trim)

    details = {
        "epoch": int(epoch),
        "train_loss": float(train_loss),
        "score_threshold": float(score_thr),
        "iou_pr": float(iou_pr),
        "mAP@0.5": map50,
        "mAP@0.5:0.95": map5095,
        "precision@0.5": micro_prec,
        "recall@0.5": micro_rec,
        "per_class": per_class,
        "background_index": BG
    }
    (mdir / f"epoch_{epoch:03d}_details.json").write_text(json.dumps(details, indent=2))

    res_csv = mdir / "results.csv"
    hdr = ["epoch","train_loss","mAP50","mAP50_95","precision","recall","score_thr","iou_pr"]
    row = [epoch, train_loss, map50, map5095, micro_prec, micro_rec, score_thr, iou_pr]
    if not res_csv.exists():
        with res_csv.open("w", newline="") as f: csv.writer(f).writerow(hdr)
    with res_csv.open("a", newline="") as f: csv.writer(f).writerow(row)

    return map50, map5095, micro_prec, micro_rec

# =========================
# Train Loop
# =========================
def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader = make_dataloaders()

    # Build custom anchors (fixed or mined)
    if USE_FIXED_CUSTOM:
        custom = FIXED_CUSTOM
    else:
        labels_glob = str(Path(DATA_ROOT) / "labels" / SPLIT_TRAIN / "*.txt")
        sizes, ratios = mine_sizes_ratios_from_labels(labels_glob, img_size=IMG_SIZE, n_levels=5)
        custom = {"sizes": sizes, "ratios": ratios}
        print("Custom anchors (TorchVision format):")
        print("sizes per level :", sizes)
        print("ratios per level:", ratios)

    model = build_custom_frcnn(NUM_CLASSES, custom)
    model.to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=1e-4)

    OUT_DIR = Path(DATA_ROOT).parent / "frcnn_custom_anchors"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    best_val = None
    bad_epochs = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        t0 = time.time()
        losses = []
        for images, targets in train_loader:
            images = [im.to(device) for im in images]
            tgts = [{k: v.to(device) for k, v in t.items()} for t in targets]
            loss_dict = model(images, tgts)
            loss = sum(loss_dict.values())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=5.0)
            opt.step()
            losses.append(float(loss.item()))
        dt = time.time() - t0

        # Metrics (same pipeline)
        map50, map5095, p50, r50 = evaluate_and_save_metrics(
            model=model,
            loader=val_loader,
            device=device,
            num_classes=NUM_CLASSES,
            out_dir=OUT_DIR,
            epoch=epoch,
            train_loss=float(np.mean(losses)),
            score_thr=0.25,
            iou_pr=0.5,
        )
        print("anchors/location per level:", model.rpn.anchor_generator.num_anchors_per_location())

        # Validation loss (for early stopping)
        val_loss = compute_val_loss(model, val_loader, device)

        print(f"Epoch {epoch:03d}/{EPOCHS} | loss {np.mean(losses):.4f} | "
              f"val_loss {val_loss:.4f} | mAP@0.5 {map50:.3f} | mAP@0.5:0.95 {map5095:.3f} | "
              f"P@0.5 {p50:.3f} R@0.5 {r50:.3f} | {dt:.1f}s")

        cur = val_loss
        better = (best_val is None) or (cur < best_val - EARLYSTOP_MIN_DELTA)
        if better:
            best_val = cur
            bad_epochs = 0
            torch.save(model.state_dict(), OUT_DIR / "model_frcnn_best.pth")
        else:
            bad_epochs += 1
            if bad_epochs >= EARLYSTOP_PATIENCE:
                print(f"[EarlyStopping] No improvement ≥ {EARLYSTOP_MIN_DELTA} for {EARLYSTOP_PATIENCE} epochs. "
                      f"Stopping at epoch {epoch}. Best val_loss={best_val:.4f}.")
                break

    torch.save(model.state_dict(), OUT_DIR / "model_frcnn_last.pth")
    print(f"Saved best → {OUT_DIR / 'model_frcnn_best.pth'}")
    print(f"Saved last → {OUT_DIR / 'model_frcnn_last.pth'}")
    print(f"Metrics under → {OUT_DIR / 'metrics'}")


if __name__ == "__main__":
    main()
