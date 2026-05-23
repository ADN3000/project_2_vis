import torch


def evaluate(
    model,
    loader,
    criterion,
    device
):

    model.eval()

    running_loss = 0.0

    correct = 0

    total = 0

    predictions = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)

            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            running_loss += loss.item()

            _, predicted = outputs.max(1)

            predictions.extend(
                predicted.cpu().numpy()
            )

            total += labels.size(0)

            correct += predicted.eq(labels).sum().item()

    accuracy = 100.0 * correct / total

    avg_loss = running_loss / len(loader)

    return avg_loss, accuracy, predictions