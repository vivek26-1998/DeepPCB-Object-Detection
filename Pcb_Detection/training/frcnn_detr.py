import os, time
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision
from torchvision.ops import box_iou
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# --------------------
# CONFIG
# --------------------
ROOT = r"C:\Users\K VIVEK\Desktop\TUB notes and assignments\DL\DeepPCB\PCBData"
AUG_POLICIES = ["light"]
MODEL_TYPE = "frcnn"      # "frcnn" or "detr"
EPOCHS = 50
PATIENCE = 5
BATCH_SIZE = 4
LR = 5e-4
NUM_CLASSES = 6
OUT_DIR = "./weights_voc3"
SEED = 0
USE_PRETRAINED = True

# --------------------
# Dataset
# --------------------
class VocFolderDetDataset(Dataset):
    def __init__(self, root, split="train"):
        self.img_dir = Path(root) / "images" / split
        self.lab_dir = Path(root) / "labels" / split
        self.items = sorted([p for p in self.img_dir.glob("*.*")
                             if p.suffix.lower() in [".jpg", ".png", ".jpeg", ".bmp"]])

    def __len__(self): return len(self.items)

    def __getitem__(self, idx):
        img_path = self.items[idx]
        lab_path = self.lab_dir / (img_path.stem + ".txt")

        im = Image.open(img_path).convert("RGB")
        W, H = im.size
        img = torchvision.transforms.functional.to_tensor(im)

        boxes, labels = [], []
        if lab_path.exists():
            for ln in Path(lab_path).read_text(encoding="utf-8").splitlines():
                if not ln.strip(): continue
                xmin, ymin, xmax, ymax, cls = ln.split()
                xmin, ymin, xmax, ymax = map(float, (xmin, ymin, xmax, ymax))
                cls = int(float(cls))  # already 1..6
                xmin, ymin = max(0, xmin), max(0, ymin)
                xmax, ymax = min(W-1, xmax), min(H-1, ymax)
                if xmax > xmin and ymax > ymin:
                    boxes.append([xmin, ymin, xmax, ymax])
                    labels.append(cls)

        target = {
            "boxes": torch.as_tensor(boxes, dtype=torch.float32),
            "labels": torch.as_tensor(labels, dtype=torch.int64),
            "image_id": torch.tensor([idx]),
        }
        return img, target

def collate(batch):
    imgs, targets = list(zip(*batch))
    return list(imgs), list(targets)

# --------------------
# Evaluator (mAP@0.5, VOC 11-point)
# --------------------
@torch.no_grad()
def evaluate_map50(model, loader, device):
    model.eval()
    aps_per_class = {c: [] for c in range(1, NUM_CLASSES+1)}

    for images, targets in loader:
        images = [im.to(device) for im in images]
        preds = model(images)

        for pred, gt in zip(preds, targets):
            pb, ps, pl = pred["boxes"].cpu(), pred.get("scores", torch.tensor([])).cpu(), pred["labels"].cpu()
            gb, gl = gt["boxes"].cpu(), gt["labels"].cpu()
            classes = torch.unique(torch.cat([pl, gl], dim=0))
            for c in classes:
                pb_c, ps_c, gb_c = pb[pl==c], ps[pl==c], gb[gl==c]
                if len(gb_c)==0 and len(pb_c)==0:
                    aps_per_class[c.item()].append(1.0); continue
                if len(gb_c)==0 or len(pb_c)==0:
                    aps_per_class[c.item()].append(0.0); continue

                order = torch.argsort(ps_c, descending=True)
                pb_c, ps_c = pb_c[order], ps_c[order]

                matched=set(); tp=[]
                for b in pb_c:
                    ious = box_iou(b.unsqueeze(0), gb_c)[0]
                    iou,j=(ious.max().item(), int(ious.argmax()))
                    if iou>=0.5 and j not in matched:
                        matched.add(j); tp.append(1)
                    else: tp.append(0)
                tp=torch.tensor(tp, dtype=torch.float32); fp=1-tp
                cum_tp, cum_fp=torch.cumsum(tp,0), torch.cumsum(fp,0)
                recalls=cum_tp/max(len(gb_c),1)
                precisions=cum_tp/torch.clamp(cum_tp+cum_fp, min=1)

                ap=0.0
                for thr in torch.linspace(0,1,11):
                    p=precisions[recalls>=thr].max().item() if (recalls>=thr).any() else 0.0
                    ap+=p/11.0
                aps_per_class[c.item()].append(ap)

    ap_results = {c: (np.mean(aps_per_class[c]) if len(aps_per_class[c])>0 else 0.0)
                  for c in aps_per_class}
    mean_ap = float(np.mean(list(ap_results.values())))
    return mean_ap, ap_results

# --------------------
# Confusion Matrix
# --------------------
@torch.no_grad()
def compute_confusion_matrix(model, loader, device, iou_thr=0.5, score_thr=0.5):
    model.eval()
    y_true, y_pred = [], []
    TP, FP, FN = 0, 0, 0

    for images, targets in loader:
        images = [im.to(device) for im in images]
        preds = model(images)

        for pred, gt in zip(preds, targets):
            pb, ps, pl = pred["boxes"].cpu(), pred["scores"].cpu(), pred["labels"].cpu()
            gb, gl = gt["boxes"].cpu(), gt["labels"].cpu()

            keep = ps > score_thr
            pb, ps, pl = pb[keep], ps[keep], pl[keep]

            matched_gt = set()
            for b, c in zip(pb, pl):
                if len(gb) == 0:
                    FP += 1
                    continue
                ious = box_iou(b.unsqueeze(0), gb)[0]
                iou, j = ious.max().item(), int(ious.argmax())
                if iou >= iou_thr and j not in matched_gt:
                    matched_gt.add(j)
                    y_true.append(gl[j].item())
                    y_pred.append(c.item())
                    TP += 1
                else:
                    y_true.append(0)
                    y_pred.append(c.item())
                    FP += 1

            for j in range(len(gb)):
                if j not in matched_gt:
                    y_true.append(gl[j].item())
                    y_pred.append(0)
                    FN += 1

    labels = list(range(0, NUM_CLASSES+1))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    precision = TP / (TP + FP + 1e-8)
    recall = TP / (TP + FN + 1e-8)
    return cm, labels, precision, recall

# --------------------
# Dataset-level PR Curves (VOC 11-point)
# --------------------
@torch.no_grad()
def compute_pr_curves(model, loader, device, out_dir, policy, iou_thr=0.5):
    model.eval()
    aps = {}
    plt.figure()

    for c in range(1, NUM_CLASSES+1):
        scores_all, tp_all, fp_all = [], [], []
        npos = 0  # number of GTs for this class

        for images, targets in loader:
            images = [im.to(device) for im in images]
            preds = model(images)
            for pred, gt in zip(preds, targets):
                pb, ps, pl = pred["boxes"].cpu(), pred["scores"].cpu(), pred["labels"].cpu()
                gb, gl = gt["boxes"].cpu(), gt["labels"].cpu()

                npos += (gl == c).sum().item()

                mask = pl == c
                boxes_c, scores_c = pb[mask], ps[mask]
                order = torch.argsort(scores_c, descending=True)
                boxes_c, scores_c = boxes_c[order], scores_c[order]

                matched = set()
                for b, s in zip(boxes_c, scores_c):
                    if len(gb) == 0:
                        tp_all.append(0); fp_all.append(1); scores_all.append(float(s))
                        continue
                    ious = box_iou(b.unsqueeze(0), gb)[0]
                    iou, j = ious.max().item(), int(ious.argmax())
                    if iou >= iou_thr and gl[j].item() == c and j not in matched:
                        tp_all.append(1); fp_all.append(0); matched.add(j)
                    else:
                        tp_all.append(0); fp_all.append(1)
                    scores_all.append(float(s))

        if npos == 0 or len(scores_all) == 0:
            continue

        scores_all = np.array(scores_all)
        order = np.argsort(-scores_all)
        tp_all = np.array(tp_all)[order]
        fp_all = np.array(fp_all)[order]

        cum_tp = np.cumsum(tp_all)
        cum_fp = np.cumsum(fp_all)

        recalls = cum_tp / npos
        precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1)

        # VOC 11-point AP
        ap = 0.0
        for thr in np.linspace(0, 1, 11):
            p = precisions[recalls >= thr].max() if (recalls >= thr).any() else 0.0
            ap += p / 11.0
        aps[c] = ap

        # Monotone precision curve
        mprec = np.maximum.accumulate(precisions[::-1])[::-1]
        plt.plot(recalls, mprec, label=f"class {c} {ap:.3f}")

    map50 = np.mean(list(aps.values())) if aps else 0.0
    plt.xlabel("Recall"); plt.ylabel("Precision")
    plt.title("Precision–Recall Curve (VOC 11-point; AP matches logs)")
    plt.legend(loc="lower left")
    plt.savefig(Path(out_dir) / "pr_curve.png")
    plt.close()
    print(f"[PRCurve-{policy}] mAP@0.5={map50:.3f}")

# --------------------
# Build models
# --------------------
def build_frcnn(num_classes, pretrained=True):
    if pretrained:
        model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights="DEFAULT")
    else:
        model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=None)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = torchvision.models.detection.faster_rcnn.FastRCNNPredictor(
        in_features, num_classes + 1
    )
    return model

def build_detr(num_classes, pretrained=True):
    return torchvision.models.detection.detr_resnet50(
        weights="DEFAULT" if pretrained else None,
        num_classes=num_classes + 1
    )

# --------------------
# Training helpers
# --------------------
def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total = 0.0
    for i,(images,targets) in enumerate(loader):
        images=[im.to(device) for im in images]
        for t in targets:
            t["boxes"]=t["boxes"].to(device); t["labels"]=t["labels"].to(device)
        losses=model(images, targets)
        loss=sum(v for v in losses.values())
        optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
        total += float(loss.detach().cpu())
    return total/max(1,len(loader))

# --------------------
# Run one policy
# --------------------
def run_policy(policy):
    torch.manual_seed(SEED)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n=== Training on VOC policy={policy} ===")
    DATA_ROOT=Path(ROOT)/f"dataset_voc_aug_{policy}"
    train_ds, val_ds = VocFolderDetDataset(DATA_ROOT,"train"), VocFolderDetDataset(DATA_ROOT,"val")
    train_loader=DataLoader(train_ds,batch_size=BATCH_SIZE,shuffle=True,num_workers=0,collate_fn=collate,pin_memory=True)
    val_loader=DataLoader(val_ds,batch_size=4,shuffle=False,num_workers=0,collate_fn=collate,pin_memory=True)
    model=build_frcnn(NUM_CLASSES,USE_PRETRAINED) if MODEL_TYPE=="frcnn" else build_detr(NUM_CLASSES,USE_PRETRAINED)
    model.to(device)
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=LR,weight_decay=1e-4)
    out_dir=Path(OUT_DIR)/policy; out_dir.mkdir(parents=True,exist_ok=True)

    best_map=-1.0
    epochs_no_improve=0
    history = {"loss": [], "map50": [], "ap_classes": []}

    for epoch in range(1,EPOCHS+1):
        t0=time.time()
        train_loss=train_one_epoch(model,train_loader,optimizer,device)
        map50, ap_per_class = evaluate_map50(model,val_loader,device)

        history["loss"].append(train_loss)
        history["map50"].append(map50)
        history["ap_classes"].append(ap_per_class)

        print(f"epoch {epoch} | loss {train_loss:.4f} | mAP@0.5 {map50:.4f} | {time.time()-t0:.1f}s")
        print("  Per-class AP:", {f"cls{c}": f"{ap:.3f}" for c, ap in ap_per_class.items()})

        if map50>best_map:
            best_map=map50
            epochs_no_improve=0
            torch.save(model.state_dict(), out_dir/f"{MODEL_TYPE}_best.pt")
        else:
            epochs_no_improve+=1

        if epochs_no_improve>=PATIENCE:
            print(f"Early stopping at epoch {epoch} (no improvement for {PATIENCE} epochs).")
            break

    torch.save(model.state_dict(), out_dir/f"{MODEL_TYPE}_last.pt")
    print(f"[DONE] {policy}: Best mAP@0.5={best_map:.4f}")

    # --- Loss curve ---
    plt.figure()
    plt.plot(range(1, len(history["loss"]) + 1), history["loss"], label="Train Loss", color="red")
    plt.xlabel("Epoch"); plt.ylabel("Loss")
    plt.title(f"Training Loss ({policy})")
    plt.legend()
    plt.savefig(out_dir / "loss_curve.png"); plt.close()

    # --- mAP curve ---
    plt.figure()
    plt.plot(range(1, len(history["map50"]) + 1), history["map50"], label="mAP@0.5", color="blue")
    plt.xlabel("Epoch"); plt.ylabel("mAP@0.5")
    plt.title(f"Validation mAP ({policy})")
    plt.legend()
    plt.savefig(out_dir / "map_curve.png"); plt.close()

    # --- Per-class AP curves ---
    for c in range(1, NUM_CLASSES+1):
        plt.plot(range(1,len(history["ap_classes"])+1), [epoch_ap.get(c, 0.0) for epoch_ap in history["ap_classes"]],
                 label=f"class {c}")
    plt.xlabel("Epoch"); plt.ylabel("AP@0.5"); plt.title(f"Per-class AP ({policy})")
    plt.legend(); plt.savefig(out_dir / "per_class_ap.png"); plt.close()

    # --- Confusion matrix ---
    cm, labels, precision, recall = compute_confusion_matrix(model, val_loader, device, iou_thr=0.5, score_thr=0.5)
    disp = ConfusionMatrixDisplay(cm, display_labels=["bg"]+[f"cls{i}" for i in range(1, NUM_CLASSES+1)])
    disp.plot(cmap="Blues", xticks_rotation=45)
    plt.title(f"Confusion Matrix ({policy})")
    plt.savefig(out_dir / "confusion_matrix.png"); plt.close()
    print(f"[ConfMatrix-{policy}] Precision={precision:.3f}, Recall={recall:.3f}")

    # --- PR curves ---
    compute_pr_curves(model, val_loader, device, out_dir, policy)

if __name__=="__main__":
    for policy in AUG_POLICIES:
        run_policy(policy)
