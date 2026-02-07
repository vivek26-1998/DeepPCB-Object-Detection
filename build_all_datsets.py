from Pcb_Detection.datasets import (
    VocDatasetBuilder,
    VocAugmentedDatasetBuilder,
    YoloDatasetBuilder,
    YoloAugmentedDatasetBuilder,
)

# === CHANGE THIS to your DeepPCB root path ===
DEEPPCB_ROOT = r"C:\Users\K VIVEK\Desktop\TUB notes and assignments\DL\DeepPCB\PCBData"


def main():
    print("=== Building VOC dataset ===")
    voc_builder = VocDatasetBuilder(DEEPPCB_ROOT)
    voc_builder.build()

    print("\n=== Building VOC augmented datasets ===")
    voc_root = f"{DEEPPCB_ROOT}\\dataset_voc"
    for policy in ["baseline", "light", "geom", "noise"]:
        builder = VocAugmentedDatasetBuilder(voc_root, policy)
        builder.build()

    print("\n=== Building YOLO dataset ===")
    yolo_builder = YoloDatasetBuilder(DEEPPCB_ROOT)
    yolo_builder.build()

    print("\n=== Building YOLO augmented datasets ===")
    yolo_root = f"{DEEPPCB_ROOT}\\dataset_yolo"
    for policy in ["baseline", "light", "geom", "noise"]:
        builder = YoloAugmentedDatasetBuilder(yolo_root, policy)
        builder.build()

    print("\n All datasets built successfully!")


if __name__ == "__main__":
    main()
