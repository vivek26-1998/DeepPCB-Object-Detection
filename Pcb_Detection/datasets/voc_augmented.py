import cv2, shutil
from pathlib import Path
import albumentations as A
from .base_builder import BaseDatasetBuilder

class VocAugmentedDatasetBuilder(BaseDatasetBuilder):
    def __init__(self, root, policy_name: str, img_size=640, aug_multiplier=1):
        out = Path(root).parent / f"dataset_voc_aug_{policy_name}"
        super().__init__(root, out)
        self.policy_name = policy_name
        self.img_size = img_size
        self.aug_multiplier = aug_multiplier

    def make_policy(self):
        base_geom = [
            A.LongestMaxSize(max_size=self.img_size, interpolation=cv2.INTER_LINEAR),
            A.PadIfNeeded(min_height=self.img_size, min_width=self.img_size, border_mode=cv2.BORDER_CONSTANT),
            A.Resize(self.img_size, self.img_size, interpolation=cv2.INTER_LINEAR),
        ]
        try:
            rot_small = A.SafeRotate(limit=3, p=0.5)
        except Exception:
            rot_small = A.Rotate(limit=3, border_mode=cv2.BORDER_CONSTANT, p=0.5)

        if self.policy_name == "light":
            return A.Compose(
                [A.HorizontalFlip(p=0.5), rot_small,
                 A.RandomBrightnessContrast(0.1,0.1,p=0.5),
                 A.GaussianBlur(blur_limit=(3,5), p=0.3)] + base_geom,
                bbox_params=A.BboxParams(format="pascal_voc", label_fields=["class_labels"], min_visibility=0.2),
            )
        elif self.policy_name == "geom":
            return A.Compose(
                [A.HorizontalFlip(p=0.5),
                 A.Affine(rotate=(-10,10), scale=(0.9,1.1),
                          translate_percent={"x":(-0.05,0.05),"y":(-0.05,0.05)},
                          shear={"x":(-3,3),"y":(-3,3)}, p=0.8)] + base_geom,
                bbox_params=A.BboxParams(format="pascal_voc", label_fields=["class_labels"], min_visibility=0.2),
            )
        elif self.policy_name == "noise":
            ops = [A.HorizontalFlip(p=0.5),
                   A.ImageCompression(40,90,p=0.6),
                   A.GaussNoise(var_limit=(5.0,25.0),p=0.5),
                   A.MotionBlur(blur_limit=(3,5),p=0.3)]
            try:
                ops.append(A.ZoomBlur(max_factor=1.15, step_factor=(0.01,0.03), p=0.3))
            except Exception:
                ops.append(A.GaussianBlur(blur_limit=(3,5), p=0.2))
            return A.Compose(
                ops+base_geom,
                bbox_params=A.BboxParams(format="pascal_voc", label_fields=["class_labels"], min_visibility=0.2),
            )
        elif self.policy_name == "baseline":
            return None
        else:
            raise ValueError(f"Unknown policy {self.policy_name}")

    def build(self):
        self.mirror_structure(["images/train","images/val","labels/train","labels/val"])
        src = Path(self.root)
        aug = self.make_policy()

        # copy val
        for img_path in (src/"images/val").glob("*.*"):
            shutil.copy2(img_path, self.out/"images/val"/img_path.name)
            lab_src = src/"labels/val"/(img_path.stem+".txt")
            if lab_src.exists():
                shutil.copy2(lab_src, self.out/"labels/val"/lab_src.name)

        # train
        if self.policy_name=="baseline":
            for img_path in (src/"images/train").glob("*.*"):
                shutil.copy2(img_path, self.out/"images/train"/img_path.name)
                lab_src = src/"labels/train"/(img_path.stem+".txt")
                if lab_src.exists():
                    shutil.copy2(lab_src, self.out/"labels/train"/lab_src.name)
        else:
            for img_path in (src/"images/train").glob("*.*"):
                img = cv2.imread(str(img_path))
                if img is None: continue
                lab_path = src/"labels/train"/(img_path.stem+".txt")
                if not lab_path.exists(): continue
                boxes=[]; classes=[]
                with open(lab_path,"r") as f:
                    for ln in f:
                        xmin,ymin,xmax,ymax,cls = ln.split()
                        boxes.append([float(xmin),float(ymin),float(xmax),float(ymax)])
                        classes.append(int(cls))
                for k in range(self.aug_multiplier):
                    res=aug(image=img,bboxes=boxes,class_labels=classes)
                    img_aug,b_aug,c_aug=res["image"],res["bboxes"],res["class_labels"]
                    out_img=f"{img_path.stem}_aug{k}.jpg" if self.aug_multiplier>1 else img_path.name
                    out_lab=f"{img_path.stem}_aug{k}.txt" if self.aug_multiplier>1 else img_path.stem+".txt"
                    cv2.imwrite(str(self.out/"images/train"/out_img), img_aug)
                    with open(self.out/"labels/train"/out_lab,"w") as f:
                        for (xmin,ymin,xmax,ymax),cls in zip(b_aug,c_aug):
                            f.write(f"{xmin:.0f} {ymin:.0f} {xmax:.0f} {ymax:.0f} {cls}\n")

        print(f"✅ Built VOC augmented ({self.policy_name}) at {self.out}")
