import os

import matplotlib.pyplot as plt


def plot_loss(
    train_losses,
    val_losses,
    save_path
):

    folder = os.path.dirname(save_path)

    os.makedirs(
        folder,
        exist_ok=True
    )

    plt.figure(figsize=(8, 5))

    plt.plot(
        train_losses,
        label="Train Loss"
    )

    plt.plot(
        val_losses,
        label="Validation Loss"
    )

    plt.xlabel("Epoch")

    plt.ylabel("Loss")

    plt.title("Loss Curve")

    plt.legend()

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(save_path)

    plt.close()


def plot_accuracy(
    train_accuracies,
    val_accuracies,
    save_path
):

    folder = os.path.dirname(save_path)

    os.makedirs(
        folder,
        exist_ok=True
    )

    plt.figure(figsize=(8, 5))

    plt.plot(
        train_accuracies,
        label="Train Accuracy"
    )

    plt.plot(
        val_accuracies,
        label="Validation Accuracy"
    )

    plt.xlabel("Epoch")

    plt.ylabel("Accuracy")

    plt.title("Accuracy Curve")

    plt.legend()

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(save_path)

    plt.close()