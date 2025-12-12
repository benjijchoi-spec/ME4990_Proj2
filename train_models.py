# train_models.py
import os
from pathlib import Path
from PIL import Image
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
import matplotlib.pyplot as plt
import time

from models import ModelA, ModelB, ModelC, DEVICE, MODEL_FILENAMES

# ---------------------------
# Dataset: read images under folder/{0..9}/*.jpg
# ---------------------------
class MNISTImagesDataset(Dataset):
    def __init__(self, root_folder):
        self.root = Path(root_folder)
        self.samples = []
        for root, _, files in os.walk(self.root):
            for f in files:
                if f.lower().endswith(('.png','.jpg','.jpeg')):
                    fpath = Path(root) / f
                    parent = Path(root).name
                    label = None
                    if len(parent) == 1 and parent.isdigit():
                        label = int(parent)
                    else:
                        if f and f[0].isdigit():
                            label = int(f[0])
                    if label is not None:
                        self.samples.append((str(fpath), label))
        self.transform = transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((28,28)),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert('L')
        img = self.transform(img)
        return img, label

# ---------------------------
# Training utilities
# ---------------------------
def train_one_model(model, train_loader, val_loader, save_fname,
                    lr=1e-3, epochs=12, weight_decay=1e-5):
    model = model.to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val_loss = float('inf')
    history = {'train_loss': [], 'val_loss': []}
    best_state = None

    for epoch in range(1, epochs+1):
        model.train()
        running_loss = 0.0
        n = 0
        start = time.time()
        for xb, yb in train_loader:
            xb = xb.to(DEVICE); yb = yb.to(DEVICE)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * xb.size(0)
            n += xb.size(0)
        train_loss = running_loss / n
        history['train_loss'].append(train_loss)

        # validation
        model.eval()
        vloss = 0.0; vn = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(DEVICE); yb = yb.to(DEVICE)
                out = model(xb)
                loss = criterion(out, yb)
                vloss += loss.item() * xb.size(0)
                vn += xb.size(0)
        val_loss = vloss / vn if vn>0 else 0.0
        history['val_loss'].append(val_loss)

        elapsed = time.time() - start
        print(f"Epoch {epoch}/{epochs}  lr={lr:.4g}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  time={elapsed:.1f}s")

        # save best
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = model.state_dict().copy()
            torch.save(best_state, save_fname)

    # return history and best_state
    return history, best_state

def plot_loss(history, title, outpath):
    plt.figure(figsize=(6,4))
    plt.plot(history['train_loss'], label='train')
    plt.plot(history['val_loss'], label='val')
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()

def save_conv_weights_as_images(state_dict, conv_key, out_prefix):
    # conv_key should be something like 'conv1.weight'
    w = state_dict.get(conv_key, None)
    if w is None:
        return
    w = w.cpu().numpy()
    # w shape: (out_ch, in_ch, H, W)
    out_ch = w.shape[0]
    fig_cols = min(8, out_ch)
    fig_rows = (out_ch + fig_cols - 1) // fig_cols
    plt.figure(figsize=(fig_cols, fig_rows))
    for i in range(out_ch):
        plt.subplot(fig_rows, fig_cols, i+1)
        # if single in_channel, just show it
        kernel = w[i, 0]
        plt.imshow(kernel, cmap='seismic', vmin=-np.max(np.abs(w)), vmax=np.max(np.abs(w)))
        plt.axis('off')
    plt.suptitle(f"{out_prefix} conv kernels")
    plt.tight_layout()
    plt.savefig(f"{out_prefix}_conv_kernels.png")
    plt.close()

# ---------------------------
# Main training driver
# ---------------------------
if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent
    dataset_parent = base_dir / "MNIST Dataset JPG format"
    train_folder = dataset_parent / "MNIST - jpg - training"

    if not train_folder.exists():
        raise RuntimeError(f"Train folder not found: {train_folder}. Make sure your dataset folder structure matches the spec.")

    dataset = MNISTImagesDataset(train_folder)
    print("Found", len(dataset), "training images (labels 0..9)")

    # small validation split to emulate provided validation (if you had separate folder you could use it)
    val_frac = 0.15
    val_len = int(len(dataset) * val_frac)
    train_len = len(dataset) - val_len
    train_ds, val_ds = random_split(dataset, [train_len, val_len])

    # Dataloaders
    batch_size = 64
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2)

    # Model instances & hyperparams: tuned small values for good accuracy but not overfit
    experiments = [
        ('Method 1', ModelA(), {'lr': 1e-3, 'epochs': 12}),
        ('Method 2', ModelB(), {'lr': 5e-4, 'epochs': 14}),
        ('Method 3', ModelC(), {'lr': 5e-4, 'epochs': 14})
    ]

    results = {}
    for name, model, hparams in experiments:
        print("\n=== Training", name, "===")
        out_fname = base_dir / MODEL_FILENAMES[name]
        hist, best_state = train_one_model(model, train_loader, val_loader, out_fname, lr=hparams['lr'], epochs=hparams['epochs'])
        # plot loss
        plot_loss(hist, f"{name} loss", str(base_dir / f"{name.replace(' ','_')}_loss.png"))
        # save conv kernels image
        if best_state is not None:
            # figure out first conv key
            if 'conv1.weight' in best_state:
                save_conv_weights_as_images(best_state, 'conv1.weight', str(base_dir / name.replace(' ','_')))
            else:
                # search for first conv key
                conv_key = None
                for k in best_state.keys():
                    if k.endswith('.weight') and 'conv' in k:
                        conv_key = k; break
                if conv_key:
                    save_conv_weights_as_images(best_state, conv_key, str(base_dir / name.replace(' ','_')))
        results[name] = {'history': hist, 'hparams': hparams}

    print("\nFinished training. Saved models:", [MODEL_FILENAMES[k] for k in MODEL_FILENAMES])
