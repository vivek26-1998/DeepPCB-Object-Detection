from pathlib import Path
import shutil

class BaseDatasetBuilder:
    def __init__(self, root: str, out: str):
        self.root = Path(root)
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)

    def mirror_structure(self, subdirs):
        for sub in subdirs:
            (self.out / sub).mkdir(parents=True, exist_ok=True)

    def copy_file(self, src, dst):
        if Path(src).exists():
            shutil.copy2(src, dst)
