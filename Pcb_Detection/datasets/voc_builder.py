from pathlib import Path, PurePosixPath
import shutil
from .base_builder import BaseDatasetBuilder

class VocDatasetBuilder(BaseDatasetBuilder):
    def __init__(self, root):
        out = Path(root) / "dataset_voc"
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
        for ext in [".jpg", ".png", ".bmp"]:
            cand = parent / f"{stem_base}_test{ext}"
            if cand.exists():
                return cand
        return None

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
            if img_abs and img_abs.exists() and ann_abs.exists():
                shutil.copy2(img_abs, img_dst / img_abs.name)
                shutil.copy2(ann_abs, lab_dst / (img_abs.stem + ".txt"))

    def build(self):
        img_train = self.out / "images/train"
        img_val = self.out / "images/val"
        lab_train = self.out / "labels/train"
        lab_val = self.out / "labels/val"
        for p in [img_train, img_val, lab_train, lab_val]:
            p.mkdir(parents=True, exist_ok=True)

        self.process_split(Path(self.root) / "trainval.txt", img_train, lab_train)
        self.process_split(Path(self.root) / "test.txt", img_val, lab_val)
        print(f"Built dataset_voc at {self.out}")
