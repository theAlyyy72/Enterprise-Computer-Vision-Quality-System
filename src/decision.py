import sys
import numpy as np
import torch
from data import get_loaders
from models import BaselineCNN, resnet18_tl

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu" )

def main(name):
    _,_, test_dl, classes = get_loaders()
    model = (BaselineCNN if name == "cnn" else resnet18_tl)(len(classes)).to(device)
    model.load_state_dict(torch.load(f"models/{name}.pt", map_location=device))
    model.eval()
    ys, ps, cs = [], [], []
    with torch.no_grad():
        for x, y in test_dl:
            conf, pred = model(x.to(device)).softmax(1).cpu().max(1)
            ys += y.tolist(); ps += pred.tolist(); cs += conf.tolist()
    ys, ps, cs = map(np.array, (ys, ps, cs))
    print(f"model: {name} | overall accuracy {(ps == ys).mean():.3f}")
    for t in [0.5, 0.7, 0.8, 0.9, 0.95, 0.99]:
        auto = cs >= t # auto-decided; the rest goes to human REVIEW
        acc = (ps[auto] == ys[auto]).mean() if auto.any() else float("nan")
        print(f"threshold {t:.2f} | auto-decided {auto.mean():.2f} | "
              f"accuracy on auto {acc:.3f} | wrong auto-decision {(ps[auto] != ys[auto]).sum()}")

if __name__ == "__main__":
    main(sys.argv[1])                