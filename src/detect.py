import os
import sys
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # CPU fallback for ops without MPS kernels
import xml.etree.ElementTree as ET
from pathlib import Path
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops import box_iou
from torchvision.transforms.functional import to_tensor

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]


class NeuDet(Dataset):
    """NEU-DET images with Pascal VOC XML boxes. Label 0 is reserved for background."""

    def __init__(self, split, root="data"):
        base = Path(root) / split
        imgs = {p.stem: p for p in (base / "images").rglob("*.jpg")}
        xmls = sorted((base / "annotations").glob("*.xml"))
        self.items = [(imgs[x.stem], x) for x in xmls if x.stem in imgs]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        img_path, xml_path = self.items[i]
        label = CLASSES.index(img_path.stem.rsplit("_", 1)[0]) + 1
        boxes = [[float(b.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax")]
                 for b in ET.parse(xml_path).getroot().iter("bndbox")]
        img = to_tensor(Image.open(img_path).convert("RGB"))
        target = {"boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
                  "labels": torch.full((len(boxes),), label, dtype=torch.int64)}
        return img, target


def collate(batch):
    return tuple(zip(*batch))


def build_model():
    m = fasterrcnn_mobilenet_v3_large_fpn(weights="DEFAULT", min_size=320, max_size=320)
    m.roi_heads.box_predictor = FastRCNNPredictor(
        m.roi_heads.box_predictor.cls_score.in_features, len(CLASSES) + 1)
    return m


def evaluate(model, loader):
    """Image hit rate: a confident box with the right class and IoU >= 0.5 against a ground-truth box."""
    model.eval()
    hits = n = 0
    with torch.no_grad():
        for imgs, targets in loader:
            outs = model([i.to(device) for i in imgs])
            for o, t in zip(outs, targets):
                n += 1
                keep = (o["scores"] > 0.5).cpu()
                if keep.any():
                    iou = box_iou(o["boxes"].cpu()[keep], t["boxes"])
                    same = o["labels"].cpu()[keep][:, None] == t["labels"][None, :]
                    hits += int(((iou >= 0.5) & same).any())
    return hits / n


def main(epochs):
    train_ds, val_ds = NeuDet("train"), NeuDet("validation")
    print("train images:", len(train_ds), "| validation images:", len(val_ds))
    train_dl = DataLoader(train_ds, batch_size=8, shuffle=True, collate_fn=collate)
    val_dl = DataLoader(val_ds, batch_size=8, collate_fn=collate)
    model = build_model().to(device)
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad],
                          lr=0.005, momentum=0.9, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=4, gamma=0.1)
    best = 0.0
    for ep in range(epochs):
        model.train()
        total = 0.0
        for imgs, targets in train_dl:
            imgs = [i.to(device) for i in imgs]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            loss = sum(model(imgs, targets).values())
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item()
        hit = evaluate(model, val_dl)
        print(f"ep {ep + 1}/{epochs} loss {total / len(train_dl):.3f} val_hit_rate {hit:.3f}")
        if hit > best:
            best = hit
            torch.save(model.state_dict(), "models/detector.pt")
        sched.step()

if __name__ == "__main__":
    main(int(sys.argv[1]))