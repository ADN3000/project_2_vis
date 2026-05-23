import numpy as np
import torch
import torch.nn as nn

from src.gtsrb import (
    get_dataloaders,
    save_predictions
)

from src.models import CNNModel

from src.evaluate import evaluate


if __name__ == "__main__":

    # ==================================================
    # DEVICE
    # ==================================================

    DEVICE = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Using device: {DEVICE}")


    # ==================================================
    # PARAMETERS
    # ==================================================

    BATCH_SIZE = 128


    # ==================================================
    # DATALOADERS
    # ==================================================

    train_loader, val_loader, test_loader = get_dataloaders(
        img_size=32,
        batch_size=BATCH_SIZE,
        num_workers=0
    )

    print(f"Test samples: {len(test_loader.dataset)}")


    # ==================================================
    # MODEL
    # ==================================================

    model = CNNModel()

    model.load_state_dict(
        torch.load(
            "results/models/best_model.pth",
            map_location=DEVICE
        )
    )

    model.to(DEVICE)

    print("Modelo carregado com sucesso.")


    # ==================================================
    # LOSS
    # ==================================================

    criterion = nn.CrossEntropyLoss()


    # ==================================================
    # EVALUATION
    # ==================================================

    test_loss, test_acc, predictions = evaluate(
        model,
        test_loader,
        criterion,
        DEVICE
    )

    print(f"Test Loss: {test_loss:.4f}")

    print(f"Test Accuracy: {test_acc:.2f}%")

    print(f"Predictions: {len(predictions)}")


    # ==================================================
    # EXPORT CSV
    # ==================================================

    predictions = np.array(predictions)

    save_predictions(
        predictions,
        "results/csv/test_predictions.csv",
        experiment_name="Baseline CNN"
    )

    print("CSV salvo com sucesso.")