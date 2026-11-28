from pathlib import Path
from collections import Counter
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]  # ImageNet stats


def list_samples(root="data"):
    # Class is inferred from the filename prefix, e.g. crazing_12.jpg -> crazing
    files = sorted(p for p in Path(root).rglob("*") if p.suffix.lower() in IMG_EXT)
    classes = sorted({p.stem.rsplit("_", 1)[0] for p in files})
    idx = {c: i for i, c in enumerate(classes)}
    return [(p, idx[p.stem.rsplit("_", 1)[0]]) for p in files], classes


def transforms(train):
    aug = [T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
           T.RandomRotation(10), T.ColorJitter(0.2, 0.2)] if train else []
    return T.Compose([T.Resize((224, 224)), *aug, T.ToTensor(), T.Normalize(MEAN, STD)])


class DefectDS(Dataset):
    def __init__(self, samples, tf):
        self.samples, self.tf = samples, tf

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, y = self.samples[i]
        return self.tf(Image.open(path).convert("RGB")), y


def get_loaders(root="data", batch=32, seed=42):
    samples, classes = list_samples(root)
    labels = [y for _, y in samples]
    # Stratified 70/15/15 split
    tr, rest = train_test_split(samples, test_size=0.30, stratify=labels, random_state=seed)
    va, te = train_test_split(rest, test_size=0.50, stratify=[y for _, y in rest], random_state=seed)
    mk = lambda s, train: DataLoader(DefectDS(s, transforms(train)), batch_size=batch, shuffle=train)
    return mk(tr, True), mk(va, False), mk(te, False), classes


if __name__ == "__main__":
    s, c = list_samples()
    print(len(s), "images |", c)
    print(Counter(c[y] for _, y in s))