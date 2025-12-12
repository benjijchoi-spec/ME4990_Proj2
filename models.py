# models.py
from pathlib import Path
from typing import Optional, Tuple, Dict, Any
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms

# Filenames (consistent)
MODEL_FILENAMES = {
    'Method 1': 'model_A.pt',
    'Method 2': 'model_B.pt',
    'Method 3': 'model_C.pt'
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Preprocess: grayscale 28x28, tensor, normalize
_PREPROCESS_TRANSFORM = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((28, 28)),
    transforms.ToTensor(),                       # -> [0,1]
    transforms.Normalize((0.5,), (0.5,))         # center to ~[-1,1]
])

def preprocess_image(img: Image.Image) -> torch.Tensor:
    """
    Accepts a PIL.Image (RGB or L) and returns a tensor shape (1,1,28,28) on CPU.
    """
    if not isinstance(img, Image.Image):
        raise TypeError("preprocess_image expects a PIL.Image.Image")
    arr = np.array(img.convert('L'))
    if arr.mean() > 127:
        img = Image.fromarray(255 - arr)
    t = _PREPROCESS_TRANSFORM(img)      # shape (1,28,28)
    t = t.unsqueeze(0)                  # shape (1,1,28,28)
    return t

# -----------------------
# Models (these must match train_models.py)
# -----------------------
class ModelA(nn.Module):
    """Small 2-conv block -> pool -> fc"""
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)   # 16x28x28
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)  # 32x28x28
        self.pool = nn.MaxPool2d(2, 2)                # 32x14x14
        self.dropout = nn.Dropout(0.2)
        self.fc = nn.Linear(32 * 14 * 14, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        return self.fc(x)

class ModelB(nn.Module):
    """Deeper: 3 convs, more channels, dropout"""
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2,2)   # after pool: 64x14x14
        self.dropout = nn.Dropout(0.3)
        self.fc1 = nn.Linear(64 * 14 * 14, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = self.pool(F.relu(self.conv3(x)))
        x = x.view(x.size(0), -1)
        x = self.dropout(F.relu(self.fc1(x)))
        return self.fc2(x)

class ModelC(nn.Module):
    """BatchNorm variant: conv -> bn -> pool -> conv -> bn -> pool -> fc"""
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool = nn.MaxPool2d(2,2)
        self.dropout = nn.Dropout(0.35)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)                 # 32x14x14
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)                 # 64x7x7
        x = x.view(x.size(0), -1)
        x = self.dropout(F.relu(self.fc1(x)))
        return self.fc2(x)

# -----------------------
# Instantiate helper
# -----------------------
def _instantiate_model_by_name(name: str) -> nn.Module:
    if name == 'Method 1':
        return ModelA()
    elif name == 'Method 2':
        return ModelB()
    elif name == 'Method 3':
        return ModelC()
    else:
        raise ValueError(f"Unknown model name: {name}")

def load_models(model_dir: Optional[Path] = None) -> Dict[str, Dict[str, Any]]:
    """
    Load models from model_dir. Returns dict with keys 'Method 1'.. etc.
    """
    if model_dir is None:
        model_dir = Path(__file__).resolve().parent
    else:
        model_dir = Path(model_dir)

    results = {}
    for method, fname in MODEL_FILENAMES.items():
        fpath = model_dir / fname
        model = _instantiate_model_by_name(method)
        loaded = False
        if fpath.exists():
            try:
                state = torch.load(str(fpath), map_location=DEVICE)
                if isinstance(state, dict):
                    # assume state_dict
                    model.load_state_dict(state)
                else:
                    model.load_state_dict(state)
                model.to(DEVICE)
                model.eval()
                loaded = True
            except Exception as e:
                print(f"[models.load_models] Failed to load {fpath}: {e}")
                model = None
                loaded = False
        else:
            model = None
            loaded = False
        results[method] = {'model': model, 'loaded': loaded, 'path': (fpath if fpath.exists() else None)}
    return results

def load_all_models(model_dir: Optional[Path] = None) -> Tuple[Optional[nn.Module], Optional[nn.Module], Optional[nn.Module]]:
    info = load_models(model_dir)
    return info['Method 1']['model'], info['Method 2']['model'], info['Method 3']['model']

# -----------------------
# Predict helper
# -----------------------
def predict(model_or_none: Optional[nn.Module], image_or_tensor) -> Tuple[int, np.ndarray]:
    """
    Return (pred_label, probs ndarray shape (10,))
    """
    if isinstance(image_or_tensor, Image.Image):
        t = preprocess_image(image_or_tensor)
    elif isinstance(image_or_tensor, torch.Tensor):
        t = image_or_tensor
        if t.dim() == 3:
            t = t.unsqueeze(0)
    else:
        raise TypeError("image_or_tensor must be PIL.Image or torch.Tensor")

    if model_or_none is None:
        probs = np.random.dirichlet(np.ones(10)).astype(float)
        pred = int(np.argmax(probs))
        return pred, probs

    model = model_or_none
    model.to(DEVICE)
    model.eval()
    with torch.no_grad():
        t = t.to(DEVICE)
        out = model(t)                       # shape (1,10)
        probs_t = F.softmax(out, dim=1).cpu().numpy().squeeze()
        pred = int(np.argmax(probs_t))
        return pred, probs_t

# -----------------------
# Extract conv weights
# -----------------------
def get_first_conv_weights(model: nn.Module) -> Optional[np.ndarray]:
    if model is None:
        return None
    for _, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            w = module.weight.detach().cpu().numpy().copy()
            return w
    return None

# Optional smoke test
if __name__ == '__main__':
    print("Device:", DEVICE)
    info = load_models()
    for k,v in info.items():
        print(k, v['loaded'], v['path'])
