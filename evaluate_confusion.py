import torch
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import numpy as np

from models import ModelA, ModelB, ModelC, DEVICE, MODEL_FILENAMES
from train_models import MNISTImagesDataset

def evaluate_confusion(model_class, weights_path, dataset_path, batch_size=64):
    # Load dataset
    dataset = MNISTImagesDataset(dataset_path)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    # Load model
    model = model_class().to(DEVICE)
    model.load_state_dict(torch.load(weights_path, map_location=DEVICE))
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(DEVICE)
            out = model(xb)
            preds = torch.argmax(out, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(yb.numpy())

    cm = confusion_matrix(all_labels, all_preds)
    return cm


def plot_confusion_matrix(cm, title):
    fig = plt.figure(figsize=(7,7))
    plt.imshow(cm, interpolation='nearest')
    plt.title(title)
    plt.colorbar()
    plt.xlabel("Predicted")
    plt.ylabel("True Label")
    plt.xticks(np.arange(10))
    plt.yticks(np.arange(10))

    # Allow window to open but not freeze the script
    plt.show(block=False)

    # Let the window render
    plt.pause(0.1)


if __name__ == "__main__":
    # Path to dataset (must match your training dir)
    dataset_path = "MNIST Dataset JPG format/MNIST - jpg - training"

    # Evaluate Model A
    cmA = evaluate_confusion(ModelA, MODEL_FILENAMES["Method 1"], dataset_path)
    print("Confusion Matrix – Model A\n", cmA)
    plot_confusion_matrix(cmA, "Model A Confusion Matrix")

    # Evaluate Model B
    cmB = evaluate_confusion(ModelB, MODEL_FILENAMES["Method 2"], dataset_path)
    print("Confusion Matrix – Model B\n", cmB)
    plot_confusion_matrix(cmB, "Model B Confusion Matrix")

    # Evaluate Model C
    cmC = evaluate_confusion(ModelC, MODEL_FILENAMES["Method 3"], dataset_path)
    print("Confusion Matrix – Model C\n", cmC)
    plot_confusion_matrix(cmC, "Model C Confusion Matrix")