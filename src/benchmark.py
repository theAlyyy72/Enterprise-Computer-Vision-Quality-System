import os
import time 
import numpy as np
import onnxruntime as ort
import torch
import glob
from models import resnet18_tl

N_CLASSES = 6
WARMUP, RUNS = 20, 100

def bench(fn):
    for _ in range(WARMUP): #warm-up runs are excluded from the statistics
        fn()
    times = []
    for _ in range(RUNS):
        start = time.perf_counter(); fn(); times.append((time.perf_counter() - start) * 1000)
    return np.mean(times),  np.percentile(times, 95)

def main():
    x = torch.randn(1, 3, 224, 224)
    model = resnet18_tl(N_CLASSES)
    model.load_state_dict(torch.load("models/resnet.pt", map_location="cpu"))
    model.eval()
    torch.onnx.export(model, x, "models/resnet.onnx", input_names=["image"], output_names=["logits"])
    results = {}
    with torch.no_grad():
        results["PyTorch CPU"] = bench(lambda: model(x))
        if torch.backends.mps.is_available():
            m, xm = model.to("mps"), x.to("mps")
            def run():
                m(xm); torch.mps.synchronize()
            results["PyTorch MPS"] = bench(run)
    sess = ort.InferenceSession("models/resnet.onnx", prooviders=["CPUExecutionProvider"])
    xn = x.numpy()
    results["ONNX Runtime CPU"] = bench(lambda: sess.run(None, {"image": xn}))
    for name, (mean, p95) in results.items():
        print(f"{name:18s} mean {mean:6.1f} ms | p95 {p95:6.1f} ms")
    size = sum(os.path.getsize(p) for p in glob.glob("models/resnet.onnx*")) / 1e6
    print(f"ONNX size (graph + weights): {size:.1f} MB")
    
if __name__ == "__main__":
    main()                            