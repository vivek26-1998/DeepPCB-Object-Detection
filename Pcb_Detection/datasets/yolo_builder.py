import shutil
from pathlib import Path, PurePosixPath
from .base_builder import BaseDatasetBuilder

class YoloDatasetBuilder(BaseDatasetBuilder):
    IMG_W, IMG_H = 640, 640
    IMG_EXTS = [".jpg", ".JPG", ".jpeg", ".JPEG", ".png", ".bmp"]

    def __init__(self, root):
        out = Path(root) / "dataset_yolo"
        super().__init__(root, out)

    def posix_to_path(self, p: str) -> Path:
        return Path(*PurePosixPath(p).parts)

    def resolve_test_image(self, abs_first_token: Path):
        parent = abs_first_token.parent
        stem_base = abs_first_token.stem
        for suf in ("_temp", "_test"):
            if stem_base.endswith(suf):
                stem_base = stem_base[:-len(suf)]
                break
        for ext in self.IMG_EXTS:
            cand = parent / f"{stem_base}_test{ext}"
            if cand.exists():
                return cand
        if parent.exists():
            target = f"{stem_base}_test".lower()
            for f in parent.iterdir():
                if f.is_file() and f.stem.lower() == target:
                    return f
        return None

    def voc_to_yolo(self, xmin, ymin, xmax, ymax, cls):
        xc = (xmin + xmax) / 2.0 / self.IMG_W
        yc = (ymin + ymax) / 2.0 / self.IMG_H
        w = (xmax - xmin) / self.IMG_W
        h = (ymax - ymin) / self.IMG_H
        return f"{cls} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}"

    def process_split(self, list_file: Path, img_dst: Path, lab_dst: Path):
        with open(list_file, "r", encoding="utf-8-sig") as f:
            lines = [ln.strip() for ln in f if ln.strip()]
        for line in lines:
            parts = line.split()
            if len(parts) < 2:
                continue
            img_rel, ann_rel = parts[0], parts[1]
            img_token_abs = Path(self.root) / self.posix_to_path(img_rel)
            ann_abs = Path(self.root) / self.posix_to_path(ann_rel)
            img_abs = self.resolve_test_image(img_token_abs)
            if not img_abs or not img_abs.exists() or not ann_abs.exists():
                continue

            shutil.copy2(img_abs, img_dst / img_abs.name)

            lab_out = lab_dst / (img_abs.stem + ".txt")
            with open(ann_abs, "r", encoding="utf-8-sig") as fin, open(lab_out, "w") as fout:
                for ln in fin:
                    ln = ln.strip()
                    if not ln:
                        continue
                    xmin, ymin, xmax, ymax, cls = ln.split()
                    xmin, ymin, xmax, ymax, cls = map(int, [xmin, ymin, xmax, ymax, cls])
                    cls0 = cls - 1
                    fout.write(self.voc_to_yolo(xmin, ymin, xmax, ymax, cls0) + "\n")

    def build(self):
        img_train = self.out / "images/train"
        img_val = self.out / "images/val"
        lab_train = self.out / "labels/train"
        lab_val = self.out / "labels/val"
        for p in [img_train, img_val, lab_train, lab_val]:
            p.mkdir(parents=True, exist_ok=True)

        self.process_split(Path(self.root) / "trainval.txt", img_train, lab_train)
        self.process_split(Path(self.root) / "test.txt", img_val, lab_val)

        yaml_path = self.out / "deep_pcb.yaml"
        yaml_path.write_text(
            f"""path: {self.out.as_posix()}
train: images/train
val: images/val
names:
  0: class1
  1: class2
  2: class3
  3: class4
  4: class5
  5: class6
""",
            encoding="utf-8",
        )
        print(f" Built YOLO dataset at {self.out}")
