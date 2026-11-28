import io
import time
import torch
from fastapi import FastAPI, File, UploadFile
from PIL import Image
from data import transforms, list_samples
from models import resnet18_tl

CONF_THRESHOLD = 0.90 # below this, the image is send to human review
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

_, classes = list_samples()
model = resnet18_tl(len(classes)).to(device)
model.load_state_dict(torch.load("models/resnet.pt", map_location=device))
model.eval()
tf = transforms(train=False)
app = FastAPI(title="CV Quality API")


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    img = Image.open(io.BytesIO(await file.read())).convert("RGB")
    start = time.perf_counter()
    with torch.no_grad():
        prob = model(tf(img).unsqueeze(0).to(device)).softmax(1)[0].cpu()
    latency_ms = (time.perf_counter() - start) * 1000
    conf, idx = prob.max(0)
    return {
        "defect": classes[int(idx)],
        "confidence": round(float(conf), 4),
        "decision": "FAIL" if conf >= CONF_THRESHOLD else "REVIEW",
        "latency_ms": round(latency_ms, 1),
    }      