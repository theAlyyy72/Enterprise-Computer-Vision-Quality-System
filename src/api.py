import io
import time
import torch
import json 
from pathlib import Path
from fastapi import FastAPI, File, UploadFile
from PIL import Image
from data import transforms, list_samples
from models import resnet18_tl
from fastapi.middleware.cors import CORSMiddleware

CONF_THRESHOLD = 0.90 # below this, the image is send to human review
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

_, classes = list_samples()
model = resnet18_tl(len(classes)).to(device)
model.load_state_dict(torch.load("models/resnet.pt", map_location=device))
model.eval()
tf = transforms(train=False)
app = FastAPI(title="CV Quality API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/models")
def model_registry():
    path = Path("models/registry.json")
    return json.loads(path.read_text()) if path.exists() else []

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