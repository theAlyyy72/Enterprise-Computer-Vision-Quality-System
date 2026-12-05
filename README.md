# Enterprise Computer Vision Quality System

Automated surface-defect inspection for steel: image classification, defect localization, a confidence-based decision layer, edge and cloud inference, and drift monitoring. Built with PyTorch and AWS.

```mermaid
flowchart LR
    A[Image] --> B[Preprocessing]
    B --> C[ResNet18 classifier]
    C --> D{Confidence >= 0.90}
    D -->|yes| E[FAIL with defect class]
    D -->|no| F[REVIEW by human]
    B --> G[Faster R-CNN defect localization]
    E --> H[CloudWatch metrics and alarm]
    F --> H
    H --> I[Dashboard]
```

## Key results

| Area | Result |
|---|---|
| Classification | ResNet18 transfer learning: 1.00 test accuracy vs 0.94 for a scratch CNN |
| Decision layer | At a 0.90 threshold the CNN auto-decides 77% of images with 0 wrong; ResNet18 auto-decides 99% |
| Detection | Faster R-CNN, 0.94 image-level hit rate (not COCO mAP) |
| Edge latency | 5.5 ms (MPS), 7.8 ms (CPU) |
| Cloud latency | 509 ms client side, 5.4 s cold start (SageMaker Serverless) |
| Drift | Blur raised the REVIEW rate from 0.01 to 0.85 and triggered a CloudWatch alarm |

## Repository layout

- `src/data.py`, `models.py`, `train.py`: data pipeline, models, training
- `src/decision.py`, `api.py`: confidence thresholds and the FastAPI service
- `src/detect.py`: object detection
- `src/registry.py`, `benchmark.py`, `drift.py`: versioning, latency benchmark, drift test
- `src/sm_inference.py`, `cloud.py`, `monitor.py`: SageMaker deployment and CloudWatch monitoring
- `dashboard/`⁠: React (Vite) dashboard for live inspection, model registry and AWS measurements


## Phase 1: Vision Core (classification)

- Dataset: NEU-DET steel surface defects (1,800 images, 6 classes, 300 each)
- Split: stratified 70/15/15 (train/val/test)
- Preprocessing: resize to 224x224, ImageNet normalization, light augmentation (flips, rotation, color jitter)
- Hardware: MacBook Air M3 (PyTorch MPS backend)

| Models | Test accuracy | Macro F1 |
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
- Data: NEU-DET Pascal VOC annotations (1,439 train / 360 validation images)
- Training: 12 epochs, SGD with a step learning-rate schedule, best checkpoint kept
- Metric: image-level hit rate (a confident box with the correct class and IoU >= 0.5): 0.94 on validation

Limitations: this is not COCO MAP and the checkpoint was selected on the same validation set, so the figure is slightly optimistic.

```bash
python src/detect.py 12
```

## Phase 3: Model versioning, edge vs cloud, drift monitoring

- Versioning: `src/registry.py` records version, metrics, git commit and weights hash in `models/registry.json`.
- Latency (ResNet18, batch size 1, M3 laptop, after warm-up):

| Runtime | Mean | p95 |
|---|---|---|
| PyTorch CPU | 7.8 ms | 8.2 ms |
| PyTorch MPS | 5.5 ms | 7.0 ms |
| ONNX Runtime CPU | 12.3 ms | 12.4 ms |

ONNX Runtime was not faster here; its value is portability. Cloud latency (network round trip included) is measured in Phase 4.

- Drift: 150 images, darkened and blurred variants compared against a baseline.

| Variant | Brightness KS p | Contrast KS p | Mean confidence | REVIEW rate |
|---|---|---|---|---|
| baseline | 1 | 1 | 0.996 | 0.01 |
| darker | 3e-31 | 2e-13 | 0.969 | 0.08 |
| blurred | 1 | 0.03 | 0.690 | 0.82 |

Input-statistics monitoring caught the darkening but missed the blur, while the REVIEW rate caught the blur. Both signals are needed. Limitation: the baseline sample was compared against itself, so its p-values are trivially 1.

```bash
python src/registry.py resnet "note"
python src/benchmark.py
python src/drift.py
```

## Phase 4: Cloud deployment and monitoring (AWS)

- Deployment: ResNet18 on SageMaker Serverless Inference (PyTorch 2.6 CPU container, 3 GB memory), packaged by `src/cloud.py` with a custom handler in `src/sm_inference.py`.
- Monitoring: `src/monitor.py` publishes the REVIEW rate and mean confidence as CloudWatch custom metrics, raises an alarm when more than 30% of images need human review, and builds a CloudWatch dashboard.

Edge vs cloud latency (single image):

| Where | Latency |
|---|---|
| Edge (M3 laptop, PyTorch CPU) | 7.8 ms mean |
| Edge (M3 laptop, PyTorch MPS) | 5.5 ms mean |
| Cloud, client side (Sydney region, includes internet round trip) | 509 ms mean, 577 ms p95 |
| Cloud, cold start | 5.4 s |
| Cloud, server side (CloudWatch) | ModelLatency 143 ms, OverheadLatency 175 ms (averages) |

Drift detection on the live endpoint (40 validation images per run):

| Traffic | REVIEW rate | Mean confidence | Alarm |
|---|---|---|---|
| normal | 0.00 | 0.996 | OK |
| blurred | 0.85 | 0.673 | ALARM |

Takeaways:
- Per-item decisions on a production line belong on the edge. The cloud is for the model registry, retraining, monitoring and dashboards.
- Serverless inference has no idle cost, but a cold start of several seconds makes it unsuitable for a latency-critical path.

Limitations: CloudWatch averages include cold-start outliers, client-side latency includes the network path from a home connection, and the alarm changes state but sends no notification yet.

```bash
python src/cloud.py deploy
python src/cloud.py test <image.jpg>
python src/monitor.py alarm
python src/monitor.py dashboard
# remove everything when finished
python src/cloud.py teardown
python src/monitor.py cleanup
```
## Dashboard

A React (Vite) dashboard on top of the FastAPI service: live image inspection, confidence trend, model registry and recorded AWS measurements. All inspection metrics come from real requests, nothing is mocked.

![Dashboard](docs/ui-dashboard.png)

```bash
uvicorn api:app --app-dir src
cd dashboard && npm install && npm run dev
```

## Roadmap

- Phases 1-4 complete
- Possible next steps: SNS notifications for the alarms, COCO-style mAP evaluation for the detector, a defect-free class for PASS/FAIL decisions