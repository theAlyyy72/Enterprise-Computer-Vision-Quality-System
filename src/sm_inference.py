import io
import json
import os

import torch
from PIL import Image
from torchvision import models, transforms as T

CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
CONF_THRESHOLD = 0.90  # below this, the image goes to human review
TF = T.Compose([T.Resize((224, 224)), T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


def model_fn(model_dir):
    model = models.resnet18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, len(CLASSES))
    model.load_state_dict(torch.load(os.path.join(model_dir, "resnet.pt"), map_location="cpu"))
    return model.eval()


def input_fn(body, content_type):
    if content_type not in ("application/x-image", "image/jpeg", "image/png"):
        raise ValueError(f"Unsupported content type: {content_type}")
    return TF(Image.open(io.BytesIO(body)).convert("RGB")).unsqueeze(0)


def predict_fn(x, model):
    with torch.no_grad():
        return model(x).softmax(1)[0]


def output_fn(prob, accept):
    conf, idx = prob.max(0)
    return json.dumps({"defect": CLASSES[int(idx)], "confidence": round(float(conf), 4),
                       "decision": "FAIL" if conf >= CONF_THRESHOLD else "REVIEW"})