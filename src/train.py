import os
import time

import pandas as pd

import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import transforms

from src.gtsrb import get_dataloaders

from src.models import CNNModel

from src.evaluate import evaluate

from src.plots import (
    plot_loss,
    plot_accuracy
)


if __name__ == "__main__":

    # ==================================================
    # CONFIGURE HERE
    # ==================================================

    EXPERIMENT_NAME = "adam_aug_32"

    OPTIMIZER_TYPE = "adam"

    IMG_SIZE = 32

    EPOCHS = 10

    BATCH_SIZE = 128

    LEARNING_RATE = 0.001


    # ==================================================
    # DEVICE
    # ==================================================

    DEVICE = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Using device: {DEVICE}")


    # ==================================================
    # DATA AUGMENTATION
    # ==================================================

    train_transform = transforms.Compose([

        transforms.Resize((IMG_SIZE, IMG_SIZE)),

        transforms.RandomRotation(10),

        transforms.ColorJitter(
            brightness=0.2,
            contrast=0.2
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=[0.3403, 0.3121, 0.3214],
            std=[0.2724, 0.2608, 0.2669]
        )
    ])


    # ==================================================
    # DATALOADERS
    # ==================================================

    train_loader, val_loader, test_loader = get_dataloaders(

        img_size=IMG_SIZE,

        batch_size=BATCH_SIZE,

        train_transform=train_transform,

        num_workers=0
    )

    print("DataLoaders carregados.")

    print(f"IMG_SIZE: {IMG_SIZE}")


    # ==================================================
    # MODEL
    # ==================================================

    model = CNNModel().to(DEVICE)

    print("Modelo criado.")


    # ==================================================
    # LOSS
    # ==================================================

    criterion = nn.CrossEntropyLoss()


    # ==================================================
    # OPTIMIZER
    # ==================================================

    if OPTIMIZER_TYPE == "sgd":

        optimizer = optim.SGD(
            model.parameters(),
            lr=LEARNING_RATE
        )

    elif OPTIMIZER_TYPE == "momentum":

        optimizer = optim.SGD(
            model.parameters(),
            lr=LEARNING_RATE,
            momentum=0.9
        )

    elif OPTIMIZER_TYPE == "adam":

        optimizer = optim.Adam(
            model.parameters(),
            lr=LEARNING_RATE
        )

    else:

        raise ValueError("Optimizer inválido.")


    # ==================================================
    # HISTORY
    # ==================================================

    train_losses = []

    val_losses = []

    train_accuracies = []

    val_accuracies = []

    history_rows = []


    # ==================================================
    # TRAINING
    # ==================================================

    best_val_acc = 0.0

    start_time = time.time()

    for epoch in range(EPOCHS):

        model.train()

        running_loss = 0.0

        correct = 0

        total = 0

        for images, labels in train_loader:

            images = images.to(DEVICE)

            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(outputs, labels)

            loss.backward()

            optimizer.step()

            running_loss += loss.item()

            _, predicted = outputs.max(1)

            total += labels.size(0)

            correct += predicted.eq(labels).sum().item()

        train_acc = 100.0 * correct / total

        train_loss = running_loss / len(train_loader)

        val_loss, val_acc, _ = evaluate(
            model,
            val_loader,
            criterion,
            DEVICE
        )

        # ==========================================
        # SAVE HISTORY LISTS
        # ==========================================

        train_losses.append(train_loss)

        val_losses.append(val_loss)

        train_accuracies.append(train_acc)

        val_accuracies.append(val_acc)

        # ==========================================
        # SAVE HISTORY CSV DATA
        # ==========================================

        history_rows.append({

            "epoch": epoch + 1,

            "train_loss": train_loss,

            "val_loss": val_loss,

            "train_acc": train_acc,

            "val_acc": val_acc
        })

        # ==========================================
        # PRINT
        # ==========================================

        print(
            f"Epoch [{epoch+1}/{EPOCHS}] | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.2f}%"
        )

        # ==========================================
        # SAVE BEST MODEL
        # ==========================================

        if val_acc > best_val_acc:

            best_val_acc = val_acc

            os.makedirs(
                "results/models",
                exist_ok=True
            )

            torch.save(
                model.state_dict(),
                f"results/models/{EXPERIMENT_NAME}.pth"
            )

            print("Melhor modelo salvo.")


    # ==================================================
    # TOTAL TIME
    # ==================================================

    total_time = time.time() - start_time

    print(f"Tempo total: {total_time:.2f} segundos")


    # ==================================================
    # SAVE METRICS SUMMARY
    # ==================================================

    metrics_path = "results/metrics/results.csv"

    os.makedirs(
        "results/metrics",
        exist_ok=True
    )

    new_result = pd.DataFrame([{

        "experiment": EXPERIMENT_NAME,

        "optimizer": OPTIMIZER_TYPE,

        "img_size": IMG_SIZE,

        "val_accuracy": best_val_acc,

        "training_time_sec": total_time
    }])

    if os.path.exists(metrics_path):

        old_results = pd.read_csv(metrics_path)

        results_df = pd.concat(
            [old_results, new_result],
            ignore_index=True
        )

    else:

        results_df = new_result

    results_df.to_csv(
        metrics_path,
        index=False
    )

    print("Métricas finais salvas.")


    # ==================================================
    # SAVE FULL HISTORY
    # ==================================================

    history_df = pd.DataFrame(history_rows)

    os.makedirs(
        "results/history",
        exist_ok=True
    )

    history_df.to_csv(
        f"results/history/{EXPERIMENT_NAME}.csv",
        index=False
    )

    print("Histórico salvo.")


    # ==================================================
    # SAVE PLOTS
    # ==================================================

    plot_loss(
        train_losses,
        val_losses,
        f"plots/exp1_optimizers/{EXPERIMENT_NAME}_loss.png"
    )

    plot_accuracy(
        train_accuracies,
        val_accuracies,
        f"plots/exp1_optimizers/{EXPERIMENT_NAME}_accuracy.png"
    )

    print("Plots salvos.")


    # ==================================================
    # FINISHED
    # ==================================================

    print("Treinamento concluído.")