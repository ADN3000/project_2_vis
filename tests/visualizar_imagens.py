import matplotlib.pyplot as plt

from src.gtsrb import get_dataloaders


def main():

    train_loader, val_loader, test_loader = get_dataloaders(
        img_size=32,
        batch_size=8
    )

    images, labels = next(iter(train_loader))

    fig, axes = plt.subplots(2, 4, figsize=(10, 5))

    for i, ax in enumerate(axes.flat):

        img = images[i].permute(1, 2, 0).numpy()

        ax.imshow(img)

        ax.set_title(f"Classe: {labels[i].item()}")

        ax.axis("off")

    plt.tight_layout()

    plt.show()


if __name__ == "__main__":
    main()