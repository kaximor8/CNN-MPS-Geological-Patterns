"""CNN inpainting for categorical and continuous geological patterns.

Categorical configuration follows the supplied 19 x 19 implementation.
Continuous training settings not supplied by the authors must be specified.
"""
import argparse
import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, Subset

from export_patterns import export_pattern_banks


SEED = 42
BATCH_SIZE = 32
FILL_VALUE = -1.0


def seed_all():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


# Step 1 — Load the training image.
def load_training_image(filename, kind):
    dims = (101, 101) if kind == "categorical" else (200, 200)
    values = np.genfromtxt(filename, comments="%", dtype=float)
    if values.size != np.prod(dims) or not np.isfinite(values).all():
        raise ValueError(f"Expected {np.prod(dims)} finite TI values.")
    original = values.reshape(dims, order="C")
    if kind == "categorical":
        mapping = {0.0: 0, 0.333333: 1, 0.666667: 2, 1.0: 3}
        rounded = np.round(original, 6)
        if not np.isin(rounded, list(mapping)).all():
            raise ValueError("Unexpected categorical value; check input encoding.")
        ti = np.vectorize(mapping.__getitem__, otypes=[np.int64])(rounded)
        if not np.array_equal(np.unique(ti), np.arange(4)):
            raise ValueError("Expected all four facies.")
        return ti, ti, None, None
    lo, hi = float(original.min()), float(original.max())
    if hi <= lo:
        raise ValueError("A constant training image cannot be normalized.")
    return ((original - lo) / (hi - lo)).astype(np.float32), original, lo, hi


# Step 2A — Extract all complete templates, with valid centers only.
def extract_templates(ti, k, *, coordinate_order="shuffled"):
    h = k // 2
    coords = [(row, col) for row in range(h, ti.shape[0] - h)
              for col in range(h, ti.shape[1] - h)]
    if coordinate_order == "shuffled":
        random.Random(SEED).shuffle(coords)
    elif coordinate_order != "row-major":
        raise ValueError("Unknown coordinate order.")
    bank = np.stack([ti[r-h:r+h+1, c-h:c+h+1] for r, c in coords])
    assert len(bank) == (ti.shape[0] - k + 1) * (ti.shape[1] - k + 1)
    return torch.from_numpy(bank), np.asarray(coords, dtype=np.int64)


# Step 2B — Apply a separate independent mask to each template.
def make_inpainting_samples(bank, fraction):
    k = bank.shape[-1]
    n_hidden = round(k * k * fraction)
    Y = bank.clone().unsqueeze(1)
    X = Y.float().clone()
    M = torch.ones_like(X)
    rng = np.random.default_rng(SEED)
    for i in range(len(bank)):
        selected = rng.choice(k*k, size=n_hidden, replace=False)
        rows, cols = selected // k, selected % k
        M[i, 0, rows, cols] = 0
        X[i, 0, rows, cols] = FILL_VALUE
    assert torch.all((M == 0).sum(dim=(1, 2, 3)) == n_hidden)
    assert torch.equal(X[M == 1], Y[M == 1].float())
    assert torch.all(X[M == 0] == FILL_VALUE)
    print(f"Step 2: {len(bank)} templates; {n_hidden}/{k*k} masked pixels "
          f"({100*n_hidden/(k*k):.4f}%).")
    return X, M, Y


class GeoDataset(Dataset):
    def __init__(self, X, M, Y):
        assert len(X) == len(M) == len(Y)
        self.X, self.M, self.Y = X, M, Y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.M[idx], self.Y[idx]


# Step 3 — Spatial TRAIN/TEST split by template-center columns.
def spatial_split(coords, k, train_max_col, test_min_col):
    cols = coords[:, 1]
    train = np.flatnonzero(cols <= train_max_col)
    test = np.flatnonzero(cols >= test_min_col)
    excluded = np.flatnonzero((cols > train_max_col) & (cols < test_min_col))
    if not len(train) or not len(test):
        raise ValueError("TRAIN and TEST must both be non-empty.")
    if cols[test].min() - cols[train].max() < k:
        raise ValueError("TRAIN and TEST templates overlap in the TI.")
    assert len(train) + len(test) + len(excluded) == len(coords)
    print(f"Step 3: TRAIN={len(train)}, TEST={len(test)}, excluded={len(excluded)}")
    return train, test, excluded


def make_loaders(dataset, train, test):
    train_loader = DataLoader(
        Subset(dataset, train.tolist()), batch_size=BATCH_SIZE, shuffle=True,
        generator=torch.Generator().manual_seed(SEED))
    test_loader = DataLoader(
        Subset(dataset, test.tolist()), batch_size=BATCH_SIZE, shuffle=False)
    return train_loader, test_loader


# Step 4 — Two-channel encoder-decoder CNN.
class CNNInpainting(nn.Module):
    def __init__(self, output_channels=4, output_activation="linear"):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(2, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2, ceil_mode=True),
            nn.Conv2d(128, 256, 3, padding=1), nn.ReLU())
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 2, stride=2), nn.ReLU(),
            nn.Conv2d(128, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, output_channels, 3, padding=1))
        self.output_activation = output_activation

    def forward(self, x, m):
        out = self.decoder(self.encoder(torch.cat([x, m], dim=1)))
        out = out[:, :, :x.shape[-2], :x.shape[-1]]
        return torch.sigmoid(out) if self.output_activation == "sigmoid" else out


def train_cnn(model, train_loader, kind, epochs, learning_rate,
              continuous_loss=None, continuous_loss_region=None):
    device = next(model.parameters()).device
    class_counts = class_weights = None
    if kind == "categorical":
        # Original weighted cross-entropy uses the entire TRAIN template.
        class_counts = torch.zeros(4, dtype=torch.long)
        for _, _, y in train_loader.dataset:
            class_counts += torch.bincount(y.flatten().long(), minlength=4)
        if torch.any(class_counts == 0):
            raise ValueError("A facies is absent from TRAIN.")
        class_weights = class_counts.sum().float() / (4 * class_counts.float())
        class_weights /= class_weights.mean()
        criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    else:
        criterion = {"mse": nn.MSELoss, "mae": nn.L1Loss}[continuous_loss]()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum, count = 0.0, 0
        for x, m, y in train_loader:
            x, m, y = x.to(device), m.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            output = model(x, m)
            if kind == "categorical":
                loss = criterion(output, y.squeeze(1).long())
            elif continuous_loss_region == "hidden":
                loss = criterion(output[m == 0], y.float()[m == 0])
            else:
                loss = criterion(output, y.float())
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(x)
            count += len(x)
        history.append(loss_sum / count)
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(f"Epoch {epoch:03d}/{epochs} | TRAIN loss = {history[-1]:.6f}")
    return history, class_counts, class_weights


# Step 5 — Independent evaluation of masked TEST pixels only.
def evaluate_cnn(model, test_loader, kind, output_dir):
    device = next(model.parameters()).device
    model.eval()
    true, predicted = [], []
    with torch.inference_mode():
        for x, m, y in test_loader:
            output = model(x.to(device), m.to(device)).cpu()
            pred = output.argmax(dim=1) if kind == "categorical" else output[:, 0]
            hidden = m[:, 0] == 0
            true.append(y[:, 0][hidden].numpy())
            predicted.append(pred[hidden].numpy())
    a, b = np.concatenate(true), np.concatenate(predicted)
    results = {"evaluated_hidden_pixels": len(a)}
    if kind == "categorical":
        from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
        results["accuracy"] = float(accuracy_score(a, b))
        results["accuracy_percent"] = 100 * results["accuracy"]
        results["classification_report"] = classification_report(
            a, b, labels=[0, 1, 2, 3], output_dict=True, zero_division=0)
        np.savetxt(output_dir / "test_confusion_matrix.csv",
                   confusion_matrix(a, b, labels=[0, 1, 2, 3]), fmt="%d", delimiter=",")
    else:
        error = b.astype(np.float64) - a.astype(np.float64)
        results.update(mse=float(np.mean(error**2)),
                       rmse=float(np.sqrt(np.mean(error**2))),
                       mae=float(np.mean(np.abs(error))), scale="normalized")
    (output_dir / "test_metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    print("Step 5:", {key: value for key, value in results.items()
                      if key != "classification_report"})
    return results


# Step 6 — Optional full-TI visualization (not a simulation database).
def visualize_full_ti(model, dataset, coords, ti, kind, output_dir, k):
    """Project masked predictions from all templates; not independent testing."""
    h = k // 2
    counts = np.zeros(ti.shape, dtype=np.int64)
    votes = np.zeros((*ti.shape, 4), dtype=np.int64) if kind == "categorical" else None
    sums = np.zeros(ti.shape, dtype=np.float64)
    device = next(model.parameters()).device
    offset = 0
    model.eval()
    with torch.inference_mode():
        for x, m, _ in DataLoader(dataset, batch_size=256, shuffle=False):
            out = model(x.to(device), m.to(device)).cpu()
            pred = (out.argmax(1) if kind == "categorical" else out[:, 0]).numpy()
            for j, (r, c) in enumerate(coords[offset:offset+len(x)]):
                rows, cols = np.where(m[j, 0].numpy() == 0)
                rr, cc = rows + r - h, cols + c - h
                np.add.at(counts, (rr, cc), 1)
                if votes is not None:
                    np.add.at(votes, (rr, cc, pred[j, rows, cols]), 1)
                else:
                    np.add.at(sums, (rr, cc), pred[j, rows, cols])
            offset += len(x)
    covered = counts > 0
    reconstructed = ti.copy()
    if votes is not None:
        reconstructed[covered] = votes.argmax(2)[covered]
    else:
        reconstructed[covered] = sums[covered] / counts[covered]
    np.savez_compressed(output_dir / "diagnostic_full_ti.npz", original=ti,
                        reconstructed=reconstructed, prediction_count=counts)
    cmap = ListedColormap([(0.1, 0.2, 0.8), (0.9, 0.7, 0.1),
                           (0.8, 0.2, 0.2), (0.3, 0.8, 0.3)]) if votes is not None else "viridis"
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    for ax, data, title in zip(axes, [ti, reconstructed],
                               ["Training image", "Optional reconstructed TI"]):
        ax.imshow(data, cmap=cmap, vmin=0, vmax=3 if votes is not None else 1)
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_dir / "diagnostic_full_ti.png", dpi=200)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kind", choices=["categorical", "continuous"], required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--train-max-col", type=int)
    p.add_argument("--test-min-col", type=int)
    p.add_argument("--epochs", type=int)
    p.add_argument("--learning-rate", type=float)
    p.add_argument("--continuous-loss", choices=["mse", "mae"])
    p.add_argument("--continuous-loss-region", choices=["full", "hidden"])
    p.add_argument("--continuous-output", choices=["linear", "sigmoid"])
    p.add_argument("--coordinate-order", choices=["shuffled", "row-major"])
    p.add_argument("--visualize-full-ti", action="store_true")
    p.add_argument("--export-all-diagnostic", action="store_true",
                   help="Export all patterns separately; never use these banks for Article 2.")
    args = p.parse_args()
    cat = args.kind == "categorical"
    if cat:
        k, fraction = 19, 0.20
        # Keep the original categorical experimental configuration.
        settings = (("train_max_col", 60), ("test_min_col", 79),
                    ("epochs", 200), ("learning_rate", 2e-4),
                    ("coordinate_order", "shuffled"))
        for name, value in settings:
            given = getattr(args, name)
            if given is not None and given != value:
                p.error(f"Categorical {name} is fixed at {value}.")
            setattr(args, name, value)
        activation = "linear"
    else:
        k, fraction = 21, 0.15
        needed = ("train_max_col", "test_min_col", "epochs", "learning_rate",
                  "continuous_loss", "continuous_loss_region", "continuous_output",
                  "coordinate_order")
        missing = [name for name in needed if getattr(args, name) is None]
        if missing:
            p.error("Provide the original continuous settings: " + ", ".join(missing))
        activation = args.continuous_output
    if args.epochs <= 0 or not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        p.error("Epochs and learning rate must be positive.")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    seed_all()
    ti, original, lo, hi = load_training_image(args.input, args.kind)
    bank, coords = extract_templates(ti, k, coordinate_order=args.coordinate_order)
    X, M, Y = make_inpainting_samples(bank, fraction)
    train, test, excluded = spatial_split(coords, k, args.train_max_col, args.test_min_col)
    dataset = GeoDataset(X, M, Y)
    train_loader, test_loader = make_loaders(dataset, train, test)
    seed_all()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CNNInpainting(4 if cat else 1, activation).to(device)
    history, class_counts, class_weights = train_cnn(
        model, train_loader, args.kind, args.epochs, args.learning_rate,
        args.continuous_loss, args.continuous_loss_region)
    torch.save({"model_state_dict": model.state_dict(), "loss_history": history,
                "class_counts": class_counts, "class_weights": class_weights,
                "train_indices": train.tolist(), "test_indices": test.tolist(),
                "excluded_indices": excluded.tolist(), "config": vars(args),
                "template_size": k, "masking_fraction": fraction, "seed": SEED,
                "min_val": lo, "max_val": hi}, out / "cnn_model.pt")
    np.savez_compressed(out / "spatial_split.npz", coordinates=coords,
                        train=train, test=test, excluded=excluded)
    fig, ax = plt.subplots()
    ax.plot(range(1, len(history)+1), history)
    ax.set(xlabel="Epoch", ylabel="TRAIN loss")
    fig.savefig(out / "training_loss.png", dpi=200)
    plt.close(fig)
    evaluate_cnn(model, test_loader, args.kind, out)
    if args.visualize_full_ti:
        visualize_full_ti(model, dataset, coords, ti, args.kind, out, k)
    # STEP 7 — complete TRAIN banks, same indices and coordinates.
    export_pattern_banks(model, X, M, Y, coords, train, out / "simulation_banks",
                         kind=args.kind, original_ti=None if cat else original,
                         min_val=lo, max_val=hi)
    if args.export_all_diagnostic:
        export_pattern_banks(model, X, M, Y, coords, np.arange(len(coords)),
                             out / "diagnostic_all_patterns", kind=args.kind,
                             original_ti=None if cat else original,
                             min_val=lo, max_val=hi, purpose="diagnostic_all_not_for_simulation")


if __name__ == "__main__":
    main()
