import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':

    model = YOLO('.yaml')

    model.train(
        data='.yaml',   # GC10-DET: datasets/GC10-DET/data10.yaml
        cache=False,
        imgsz=640,
        epochs=500,
        batch=16,
        close_mosaic=0,      # close mosaic augmentation in the last N epochs (0 = keep on)
        workers=4,           # set to 0 on Windows if training hangs
        optimizer='SGD',
        lr0=0.01,
        project='runs/train',
        name='YOLO',
    )
