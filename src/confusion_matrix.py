import os

import torch
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix,
    classification_report
)

from src.gtsrb import (
    get_dataloaders,
    GTSRB_CLASSES
)

from src.models import CNNModel


# ==================================================
# CONFIG
# ==================================================

MODEL_PATH = "results/models/adam_32.pth"

IMG_SIZE = 32

BATCH_SIZE = 128


# ==================================================
# DEVICE
# ==================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"Using device: {DEVICE}")


# ==================================================
# DATALOADER
# ==================================================

train_loader, val_loader, test_loader = get_dataloaders(
    img_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    num_workers=0
)

print("DataLoaders carregados.")


# ==================================================
# MODEL
# ==================================================

model = CNNModel().to(DEVICE)

model.load_state_dict(
    torch.load(MODEL_PATH)
)

model.eval()

print("Modelo carregado.")


# ==================================================
# PREDICTIONS
# ==================================================

y_true = []

y_pred = []

with torch.no_grad():

    for images, labels in val_loader:

        images = images.to(DEVICE)

        outputs = model(images)

        _, predicted = outputs.max(1)

        y_true.extend(labels.numpy())

        y_pred.extend(predicted.cpu().numpy())


y_true = np.array(y_true)

y_pred = np.array(y_pred)


# ==================================================
# CONFUSION MATRIX
# ==================================================

cm = confusion_matrix(
    y_true,
    y_pred
)

os.makedirs(
    "results/confusion_matrix",
    exist_ok=True
)

plt.figure(figsize=(18, 18))

sns.heatmap(
    cm,
    cmap="Blues"
)

plt.title("Confusion Matrix")

plt.xlabel("Predicted")

plt.ylabel("True")

plt.tight_layout()

plt.savefig(
    "results/confusion_matrix/confusion_matrix.png"
)

plt.close()

print("Confusion Matrix salva.")


# ==================================================
# CLASSIFICATION REPORT
# ==================================================

report = classification_report(
    y_true,
    y_pred,
    target_names=[
        GTSRB_CLASSES[i]
        for i in range(43)
    ]
)

with open(
    "results/confusion_matrix/classification_report.txt",
    "w"
) as f:

    f.write(report)

print("Classification Report salvo.")


# ==================================================
# TOP CLASSES
# ==================================================

report_dict = classification_report(
    y_true,
    y_pred,
    target_names=[
        GTSRB_CLASSES[i]
        for i in range(43)
    ],
    output_dict=True
)

class_acc = []

for class_name, metrics in report_dict.items():

    if class_name in ["accuracy", "macro avg", "weighted avg"]:
        continue

    class_acc.append(
        (
            class_name,
            metrics["f1-score"]
        )
    )

class_acc.sort(
    key=lambda x: x[1],
    reverse=True
)

print("\nTOP 5 MELHORES CLASSES:\n")

for cls, acc in class_acc[:5]:

    print(f"{cls}: {acc:.4f}")

print("\nTOP 5 PIORES CLASSES:\n")

for cls, acc in class_acc[-5:]:

    print(f"{cls}: {acc:.4f}")