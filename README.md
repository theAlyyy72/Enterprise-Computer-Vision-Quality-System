# Enterprise Computer Vision Quality System

Automated surface-defect inspection: Camera -> Image Pipeline -> CV Model -> Defect Detection -> Decision -> Dashboard.

## Phase 1: Vision Core (classification)

- Dataset: NEU-DET steel surface defects (1,800 images, 6 classes, 300 each)
- Split: stratified 70/15/15 (train/val/test)
- Preprocessing: resize to 224x224, ImageNet normalization, light augmentation (flips, rotation, color jitter)
- Hardware: MacBook Air M3 (PyTorch MPS backend)

| Model | Test accuracy | Macro F1 |
|---|---|---|
| Baseline CNN (from scratch) | 0.94 | 0.95 |
| ResNet18 (transfer learning) | 1.00 | 1.00 |

Notes:
- Transfer learning reached ~0.98 validation accuracy after one epoch; the scratch CNN needed 15 epochs and stayed unstable.
- The test set is small (270 images), so near-perfect scores do not imply production readiness.

## Usage

```bash
python src/data.py
python src/train.py cnn 15
python src/train.py resnet 8
```

## Phase 2A: Decision layer and API

The data contains only defective samples, so the decision layer uses confidence thresholds:
FAIL (confident defect, auto-reject) or REVIEW (low confidence, check).

| threshold | CNN auto-decision / wrong | ResNet18 auto-decided / wrong |
|---|---|---|
| 0.50 | 99 % / 13 | 100% / 0 |
| 0.80 | 87 % / 1 | 99% / 0 |
| 0.90 | 77 % / 0 | 99% / 0 |
| 0.99 | 51 % / 0 | 93% / 0 |

A better model reduces human review workload at the same error rate. The API uses a 0.90 threshold.

```bash
python src/decision.py resnet
uvicorn api:app --app-dir src
```

## Phase 2B: Object detection 

- Models: Faster R-CNN (MobileNetV3-Large FPN, COCO-pretrained), 320 px input
- Data: NEU-DET Pascal VOC annotation (1,439 train / 360 validation images)
- Training: 12 epochs, SGD with a step learning-rate schedule, best checkpoint kept
- Metric: image-level hit rate (a confident box with the correct class and IoU >= 0.5): 0.94 on validation

Limitations: this is not COCO MAP and the checkpoint was selected on the same validation set, so the figure is slightly optimistic.
```bash
python src/detect.py 12
```

## Roadmap

- Phase 2: object detection and decision layer
- Phase 3: model versioning, edge vs cloud benchmark, drift monitoring
- Phase 4: SageMaker, CloudWatch, dashboard