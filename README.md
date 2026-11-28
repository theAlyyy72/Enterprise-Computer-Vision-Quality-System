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

## Roadmap

- Phase 2: object detection and decision layer
- Phase 3: model versioning, edge vs cloud benchmark, drift monitoring
- Phase 4: SageMaker, CloudWatch, dashboard