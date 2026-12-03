import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO('.pt')  # select your model.pt path
    model.predict(source='test',
                  imgsz=640,
                  project='runs/detect',
                  name='exp',
                  save=True,
                  # conf=0.2,
                  # iou=0.7,
                  # agnostic_nms=True,
                  # visualize=True,
                  # line_width=2,
                  # show_conf=False,
                  # show_labels=False,
                  # save_txt=True,
                  # save_crop=True,
                )
