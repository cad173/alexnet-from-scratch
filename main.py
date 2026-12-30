import torch
import argparse
import time

import matplotlib.pyplot as plt
import numpy as np
import torch.nn as nn

from torch.utils.data import DataLoader
from pathlib import Path
from sklearn.metrics import accuracy_score, confusion_matrix

from dataset import SkinLesionDataset
from model import AlexNet



def train_fn(model, criterion, optimizer, loader, device):
    model.train()
    running_loss = 0.0

    for image, label in loader:
        image = image.to(device).float()
        label = label.to(device)

        outputs = model(image)
        loss = criterion(outputs, label)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * image.size(0)

    return running_loss

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    test_predictions = []
    test_labels = []

    for images, labels in loader:
        images = images.to(device).float()
        labels = labels.to(device)

        outputs = model(images)
        prob = torch.softmax(outputs, dim=1)

        predict = torch.argmax(prob, dim=1)
        test_predictions.append(predict.cpu().numpy())
        test_labels.append(labels.cpu().numpy())

    test_labels = np.concatenate(test_labels)
    test_predictions = np.concatenate(test_predictions)

    # compute accuarcy
    test_accuracy = accuracy_score(test_labels, test_predictions)
    print(f"test_accuracy: {test_accuracy:.4f}")

    cm = confusion_matrix(test_labels, test_predictions)
    print("Confusion Matrix:\n", cm)


def plot_training_loss(train_losses, loss_plot_path):
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(train_losses) + 1), train_losses, marker="o")
    plt.title("Training Loss per Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(loss_plot_path)
    print(f"Saved training loss plot to: {loss_plot_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=Path, required=True, help="Path to the dataset")
    args = parser.parse_args()

    csv_file_training = args.data_dir / "ISBI2016_ISIC_Part3_Training_GroundTruth.csv"
    root_dir_traing = args.data_dir / "ISBI2016_ISIC_Part3_Training_Data"
    csv_file_testing = args.data_dir / "ISBI2016_ISIC_Part3_Test_GroundTruth.csv"
    root_dir_testing = args.data_dir / "ISBI2016_ISIC_Part3_Test_Data"

    epochs = 10
    batch_size = 16
    learning_rate = 1e-4
    weight_decay = 0.005


    # pick device
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print("Device:", device)

    # create train and test dataset
    train_dataset = SkinLesionDataset(csv_file_training, root_dir_traing, is_train=True)
    test_dataset = SkinLesionDataset(csv_file_testing, root_dir_testing, is_train=False)
    print('Total training samples', len(train_dataset))
    print('Total testing samples', len(test_dataset))

    # create dataloaders
    train_loader = DataLoader(train_dataset, batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, 1)

    model = AlexNet().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    train_losses = []

    for epoch in range(1, epochs + 1):
        time1 = time.time()

        running_loss = train_fn(model, criterion, optimizer, train_loader, device)
        avg_loss = running_loss / len(train_dataset)
        train_losses.append(avg_loss)
        time2 = time.time()
        print("-------------------------------------------")
        print(f"Epoch {epoch}, total_time {time2 - time1:.2f}s")
        print(f"train_loss: {avg_loss:.4f}")


    evaluate(model, test_loader, device)
    plot_training_loss(train_losses, Path.cwd() / "training_loss.png")


if __name__ == "__main__":
    main()
