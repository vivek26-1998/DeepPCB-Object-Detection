from ultralytics import YOLO
import torch.multiprocessing as mp

def run():
    for policy in ["baseline", "light", "geom", "noise"]:
        model = YOLO("yolo11s.pt")
        data_yaml = fr"C:\Users\K VIVEK\Desktop\TUB notes and assignments\DL\DeepPCB\PCBData\dataset_yolo_aug_{policy}\deep_pcb.yaml"
        model.train(
            data=data_yaml,
            imgsz=640,
            epochs=50,
            batch=16,
            project="pcb_aug_results_v4",
            name=f"aug_{policy}",
            seed=0,
            patience=5,
            mosaic=0.0, mixup=0.0, copy_paste=0.0,
            hsv_h=0.0, hsv_s=0.0, hsv_v=0.0,
            degrees=0.0, translate=0.0, scale=0.0,
            shear=0.0, perspective=0.0,
            fliplr=0.0, flipud=0.0,
            erasing=0.0,
            workers=2,
        )

if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    run()
