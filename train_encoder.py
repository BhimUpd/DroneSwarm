"""
train_encoder.py: train FormationEncoder on the synthetic dataset with Chamfer loss.

Usage:
    python train_encoder.py --data data/processed --epochs 30 --out runs/encoder
    python train_encoder.py --data data/processed --epochs 2 --no_pretrained   # quick smoke test
"""
import argparse
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from losses import chamfer, formation_fidelity
from models.encoder import FormationEncoder

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


class FormationDataset(Dataset):
    def __init__(self, path):
        d = np.load(path, allow_pickle=True)
        self.images = d["images"]                    # (M, H, W, 3) uint8
        self.points = d["points"].astype(np.float32)
        self.names = d["shape_names"]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        img = torch.from_numpy(self.images[i]).permute(2, 0, 1).float() / 255.0
        img = (img - MEAN) / STD                     # ImageNet normalization
        return img, torch.from_numpy(self.points[i])


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    tot_loss, tot_ff, n = 0.0, 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        p = model(x)
        b = len(x)
        tot_loss += chamfer(p, y).item() * b
        tot_ff += formation_fidelity(p, y).sum().item()
        n += b
    return tot_loss / n, tot_ff / n


@torch.no_grad()
def save_predictions(model, ds, device, path, k=6):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    model.eval()
    idx = np.linspace(0, len(ds) - 1, k).astype(int)
    fig, axes = plt.subplots(1, k, figsize=(2.6 * k, 2.9))
    for ax, i in zip(np.atleast_1d(axes), idx):
        x, y = ds[i]
        p = model(x.unsqueeze(0).to(device))[0].cpu().numpy()
        y = y.numpy()
        ax.scatter(y[:, 0], y[:, 1], s=10, c="tab:blue", label="ground truth")
        ax.scatter(p[:, 0], p[:, 1], s=10, c="tab:orange", marker="x", label="predicted")
        ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_aspect("equal")
        ax.set_title(str(ds.names[i]), fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])
    np.atleast_1d(axes)[0].legend(fontsize=6, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", default="runs/encoder")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--no_pretrained", action="store_true", help="skip ImageNet weights (offline / smoke test)")
    ap.add_argument("--max_train", type=int, default=0, help="limit train samples (0 = all)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)

    train_ds = FormationDataset(os.path.join(args.data, "train.npz"))
    val_ds = FormationDataset(os.path.join(args.data, "val.npz"))
    if args.max_train:
        train_ds.images, train_ds.points, train_ds.names = (
            train_ds.images[:args.max_train], train_ds.points[:args.max_train], train_ds.names[:args.max_train])
    n_points = train_ds.points.shape[1]
    print(f"device={device} train={len(train_ds)} val={len(val_ds)} n_points={n_points}")

    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, drop_last=True)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

    model = FormationEncoder(n_points=n_points, pretrained=not args.no_pretrained).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best, log = float("inf"), []
    for ep in range(1, args.epochs + 1):
        model.train()
        t0, run, n = time.time(), 0.0, 0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            loss = chamfer(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            run += loss.item() * len(x)
            n += len(x)
        sched.step()
        val_loss, val_ff = evaluate(model, val_dl, device)
        log.append((ep, run / n, val_loss, val_ff))
        print(f"epoch {ep:3d}  train {run / n:.5f}  val {val_loss:.5f}  FF {val_ff:.3f}  ({time.time() - t0:.0f}s)")

        if val_loss < best:
            best = val_loss
            torch.save({"model": model.state_dict(), "n_points": n_points, "epoch": ep, "val_chamfer": val_loss},
                       os.path.join(args.out, "best.pt"))
        if ep % 5 == 0 or ep == args.epochs:
            save_predictions(model, val_ds, device, os.path.join(args.out, f"pred_ep{ep:03d}.png"))

    np.savetxt(os.path.join(args.out, "log.csv"), np.array(log), delimiter=",",
               header="epoch,train_chamfer,val_chamfer,val_ff", comments="")
    print(f"best val chamfer {best:.5f}, saved to {args.out}/best.pt")


if __name__ == "__main__":
    main()