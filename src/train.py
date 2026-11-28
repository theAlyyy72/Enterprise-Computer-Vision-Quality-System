import sys, json, torch, torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from data import get_loaders
from models import BaselineCNN, resnet18_tl

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

def run_epoch(model, loader, loss_fn, opt=None):
    train = opt is not None
    model.train(train)
    n = correct = 0
    loss_sum = 0.0 
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = loss_fn(out, y)
            if train:
                opt.zero_grad(); loss.backward(); opt.step()
            n += len(y); loss_sum += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum ().item()
    return loss_sum / n,correct / n 

def predict(model, loader):
    model.eval(); ys, ps =[], [] 
    with torch.no_grad():
        for x, y in loader:
            ps += model(x.to(device)).argmax(1).cpu().tolist(); ys += y.tolist()
    return ys, ps 

def main(name, epochs):
    train_dl, val_dl, test_dl, classes = get_loaders()
    model = (BaselineCNN if name == "cnn" else resnet18_tl)(len(classes)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3 if name == "cnn" else 3e-4)
    loss_fn, best = nn.CrossEntropyLoss(), 0.0
    for ep in range(epochs):
        tl, ta = run_epoch(model, train_dl, loss_fn, opt)
        vl, va = run_epoch(model, val_dl, loss_fn)
        print(f"ep {ep+1}/{epochs} train_acc {ta:.3f} val_acc {va:.3f} val_loss{vl:.3f}")
        if va > best:
            best = va; torch.save(model.state_dict(), f"models/{name}.pt")
    model.load_state_dict(torch.load(f"models/{name}.pt"))
    y, p = predict(model, test_dl)
    print(classification_report(y, p, target_names=classes))
    json.dump({"model": name, "best_val_acc" : best, "test_macro_f1": f1_score(y, p, average="macro")}, 
              open (f"models/{name}_metrics.json", "w"), indent=2)
 
if __name__ == "__main__":
     main(sys.argv[1], int(sys.argv[2]))   
                    