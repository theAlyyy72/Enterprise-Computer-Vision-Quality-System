import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
from scipy.stats import ks_2samp
from data import list_samples, transforms
from models import resnet18_tl

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
THRESHOLD = 0.90  # same confidence threshold as the API


def features(img):
    g = np.asarray(img.convert("L"), dtype=np.float32)
    return g.mean(), g.std()  # brightness, contrast


def confidences(model, imgs):
    tf = transforms(train=False)
    with torch.no_grad():
        x = torch.stack([tf(i) for i in imgs]).to(device)
        return model(x).softmax(1).max(1).values.cpu().numpy()


def main():
    samples, classes = list_samples()
    model = resnet18_tl(len(classes)).to(device)
    model.load_state_dict(torch.load("models/resnet.pt", map_location=device))
    model.eval()
    idx = np.random.default_rng(0).choice(len(samples), 150, replace=False)
    base = [Image.open(samples[i][0]).convert("RGB") for i in idx]
    variants = {"baseline": base,
                "darker (x0.5)": [ImageEnhance.Brightness(i).enhance(0.5) for i in base],
                "blurred (r=3)": [i.filter(ImageFilter.GaussianBlur(3)) for i in base]}
    base_f = np.array([features(i) for i in base])
    for name, imgs in variants.items():
        f = np.array([features(i) for i in imgs])
        c = confidences(model, imgs)
        print(f"{name:14s} | brightness KS p={ks_2samp(base_f[:, 0], f[:, 0]).pvalue:.3g} | "
              f"contrast KS p={ks_2samp(base_f[:, 1], f[:, 1]).pvalue:.3g} | "
              f"mean conf {c.mean():.3f} | REVIEW rate {(c < THRESHOLD).mean():.2f}")


if __name__ == "__main__":
    main()