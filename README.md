# MSCF-YOLO

**MSCF-YOLO: A High-efficiency Multi-Scale Complementary Feature Fusion Network for
Steel Surface Defect Detection.**

MSCF-YOLO is an improved YOLO11 detector for steel surface defect detection. To
balance detection accuracy and computational efficiency, it introduces a
**Hybrid Dilated Separable Spatial Pyramid Pooling Fast (HDSPPF)** module in the
backbone for multi-scale receptive-field modeling, and a **Multi-feature Fusion
Network (MFFN)** in the neck for cross-layer complementary fusion of shallow
details and deep semantics.

![Overall architecture of MSCF-YOLO](img/architecture.png)

- **NEU-DET:** 81.9% mAP@0.7, 9.1 GFLOPs, 185 FPS
- **GC10-DET:** 72.3% mAP@0.7, 9.1 GFLOPs

## 1. Installation

### Requirements

- Python >= 3.8, CUDA-capable GPU
- PyTorch >= 1.10, torchvision >= 0.11

We recommend using Anaconda to create an isolated environment:

```bash
conda create -n mscf-yolo python=3.8 pip
conda activate mscf-yolo
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Core packages: torch, torchvision, numpy, pillow, pyyaml, opencv-python,
matplotlib, tqdm, pandas, seaborn, prettytable, einops.

## 2. Dataset preparation

The original dataset images are **not** included in this repository. Download the
public datasets and place the splits under `datasets/` as follows:

```
datasets/
├── NEU-DET/
│   ├── images/{train,val,test}
│   └── labels/{train,val,test}
└── GC10-DET/
    ├── train/{images,labels}
    ├── val/{images,labels}
    └── test/{images,labels}
```

Create one YOLO-format data yaml per dataset (e.g. `datasets/NEU-DET/data6.yaml`
for the 6-class NEU-DET and `datasets/GC10-DET/data10.yaml` for the 10-class
GC10-DET), and update its `path` field to your local absolute dataset root if the
validation split cannot be located.

## 3. Model configurations

All model configs are located in `ultralytics/cfg/models/11/`:

| Config | Description |
|---|---|
| `yolo11-HDSPPF+MFFN.yaml` | Final MSCF-YOLO: HDSPPF (backbone) + MFFN (neck) |
| `yolo11-HDSPPF.yaml` | Backbone HDSPPF with kernel decomposition + dilated convolution (`decomposed=True`) |
| `yolo11-MFFN.yaml` | Neck MFFN only |
| `yolo11.yaml` | Baseline YOLO11 |

## 4. Method

### 4.1 HDSPPF (Hybrid Dilated Separable SPPF)

HDSPPF keeps the serial 5×5 max-pooling pyramid to stack small receptive fields,
and adds parallel direction-aware branches. Each branch first decomposes the
convolution into horizontal 1×3 and vertical 3×1 depthwise separable kernels,
followed by a 3×3 dilated convolution with dilation 1/2/3/4, yielding receptive
fields of 5×5, 11×11, 17×17 and 23×23. The outputs of the pyramid and the dilated
branches are concatenated and fused by a 1×1 convolution.

![HDSPPF module](img/hdspf.png)

### 4.2 MFFN (Multi-feature Fusion Network)

MFFN fuses a shallow detail feature `Fs` and a deep semantic feature `Fd` through
two sub-modules:

- **ICM (Information Complementary Module):** the two streams are concatenated,
  globally pooled, and passed through cascaded convolutions with Sigmoid to learn a
  channel gate `g`. The gate reweights the opposite branch to produce the
  complementary enhanced features `Fes` and `Fed`.
- **ISM (Information Screening Module):** the enhanced features are concatenated
  and reduced in dimension, then refined by a parallel channel-attention branch
  and spatial-attention branch. The two weights are fused by Sigmoid to obtain an
  adaptive weight `w`, and the final feature is `Ff = w·Fes + (1-w)·Fed`.

![MFFN module](img/mffn.png)
## 5. Results

### 5.1 NEU-DET

![Comparison on NEU-DET](img/results_neu.png)

| Method | mAP (%) | GFLOPs (G) | FPS |
|---|---:|---:|---:|
| Faster R-CNN | 72.6 | 137.2 | 46 |
| SSD | 68.3 | 88.2 | 58 |
| RetinaNet | 68.4 | 87.0 | 39 |
| EfficientDet | 76.6 | 135.0 | 52 |
| YOLOv5 | 74.3 | 7.1 | 178 |
| YOLOX | 76.9 | 26.8 | 78 |
| YOLOv8 | 76.2 | 8.1 | 152 |
| YOLOv10 | 78.1 | 8.2 | 192 |
| YOLOv11 (baseline) | 78.2 | 6.3 | 159 |
| RT-DETR | 73.5 | 100.6 | 102 |
| **MSCF-YOLO (Ours)** | **81.9** | **9.1** | **185** |

### 5.2 GC10-DET

![Comparison on GC10-DET](img/results_gc10.png)

| Method | mAP (%) | GFLOPs (G) |
|---|---:|---:|
| Faster R-CNN | 51.6 | 137.2 |
| SSD | 53.0 | 88.2 |
| RetinaNet | 55.9 | 87.0 |
| EfficientDet | 61.4 | 135.0 |
| YOLOv5 | 65.3 | 7.1 |
| YOLOX | 64.5 | 26.8 |
| YOLOv8 | 67.0 | 8.1 |
| YOLOv10 | 66.3 | 8.2 |
| YOLOv11 (baseline) | 67.4 | 6.3 |
| Huang's | 71.1 | 21.1 |
| Liu's | 71.6 | - |
| **MSCF-YOLO (Ours)** | **72.3** | **9.1** |

## 6. Training

The default entry trains MSCF-YOLO on NEU-DET (500 epochs, batch 16, imgsz 640,
SGD, lr0 0.01, momentum 0.937):

```bash
python train.py
```

To train on GC10-DET, change the `data` argument in `train.py` to
`datasets/GC10-DET/data10.yaml`. Replace the model config in `YOLO(...)` to select
the baseline, ablation or final model.

Key training settings (paper):

| Parameter | Value |
|---|---|
| Initial learning rate | 0.01 |
| Optimizer | SGD |
| Momentum | 0.937 |
| Batch size | 16 |
| Epochs | 500 |
| IoU threshold | 0.7 |
| Input size | 640 |

## 7. Validation

```bash
python val.py
```

`val.py` loads the trained checkpoint and prints per-class Precision, Recall,
F1, mAP50, mAP75 and mAP50-95, together with parameters, GFLOPs, FPS and the
checkpoint file size.

## 8. Inference and Export

Inference on a folder of images:

```bash
python detect.py
```

Export to ONNX:

```bash
python export.py
```

## 9. Acknowledgement

This project is built on the [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) framework.

## Citation

If you use this work in your research, please cite the corresponding paper:

```bibtex
@article{zhang2026mscf,
  title   = {A High-efficiency Multi-Scale Complementary Feature Fusion Network for Steel Surface Defect Detection},
  author  = {Zhang, Xinliang and Wang, Rui and Li, Yuntai and Jia, Lijie},
  journal = {Submitted for publication},
  year    = {2026}
}
```

