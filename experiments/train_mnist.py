import torch
import random
import numpy as np

from torch.utils.data import DataLoader, Subset
from torchvision.datasets import MNIST
from torchvision import transforms

from models.mlp import MLP


# ----------------------------
# Set seed
# ----------------------------
def set_seed(seed):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)


# ----------------------------
# Train model
# ----------------------------
def train_model(model, train_loader, loss_fn, optimizer, device, epochs):
    for _ in range(epochs):
        model.train()
        for X, y in train_loader:
            X = X.to(device)
            y = y.to(device)

            X = X.view(X.size(0), -1)

            logits = model(X)
            loss = loss_fn(logits, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


# ----------------------------
# Evaluate
# ----------------------------
def evaluate(model, dataloader, loss_fn, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for X, y in dataloader:
            X = X.to(device)
            y = y.to(device)

            X = X.view(X.size(0), -1)

            logits = model(X)
            loss = loss_fn(logits, y)

            total_loss += loss.item() * X.size(0)
            preds = torch.argmax(logits, dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)

    return total_loss / total, correct / total


# ----------------------------
# Core experiment
# ----------------------------
def run_experiment(width, seed, train_loader, test_loader, device):
    set_seed(seed)

    model = MLP(hidden_dim=width).to(device)
    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

    train_model(model, train_loader, loss_fn, optimizer, device, epochs=5)

    train_loss, train_acc = evaluate(model, train_loader, loss_fn, device)
    test_loss, test_acc = evaluate(model, test_loader, loss_fn, device)

    return train_acc, test_acc


# ----------------------------
# Subset dataset
# ----------------------------
def get_subset(dataset, fraction):
    total_size = len(dataset)
    subset_size = int(total_size * fraction)
    indices = np.random.permutation(total_size)[:subset_size]
    return Subset(dataset, indices)


# ============================
# Experiment Modes
# ============================

def run_width_experiment(train_loader, test_loader, device):
    widths = [16, 32, 64, 128, 256, 512]

    print("\nRunning WIDTH experiment\n")

    for width in widths:
        train_acc, test_acc = run_experiment(
            width, seed=0,
            train_loader=train_loader,
            test_loader=test_loader,
            device=device
        )

        print(f"Width {width} | Train: {train_acc:.4f} | Test: {test_acc:.4f}")


def run_multiseed_experiment(train_loader, test_loader, device):
    widths = [16, 32, 64, 128, 256, 512]
    seeds = [0, 1, 2, 3, 4]

    print("\nRunning MULTI-SEED experiment\n")

    for width in widths:
        test_accs = []

        for seed in seeds:
            _, test_acc = run_experiment(
                width, seed,
                train_loader,
                test_loader,
                device
            )
            test_accs.append(test_acc)

        mean_acc = np.mean(test_accs)
        std_acc = np.std(test_accs)

        print(f"Width {width} | Mean: {mean_acc:.4f} | Std: {std_acc:.4f}")


def run_dataset_experiment(full_train_dataset, test_loader, device):
    widths = [16, 32, 64, 128, 256, 512]
    fractions = [0.1, 0.5, 1.0]
    seeds = [0, 1, 2]

    print("\nRunning DATASET SIZE experiment\n")

    for frac in fractions:
        print(f"\nDataset Fraction: {frac}")

        train_dataset = get_subset(full_train_dataset, frac)
        train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)

        for width in widths:
            test_accs = []

            for seed in seeds:
                _, test_acc = run_experiment(
                    width, seed,
                    train_loader,
                    test_loader,
                    device
                )
                test_accs.append(test_acc)

            mean_acc = np.mean(test_accs)
            std_acc = np.std(test_accs)

            print(f"Width {width} | Mean: {mean_acc:.4f} | Std: {std_acc:.4f}")


# ============================
# Main function
# ============================

def main():
    # CHANGE THIS TO SWITCH EXPERIMENT
    mode = "width"   # "width" | "multiseed" | "dataset"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    full_train_dataset = MNIST(root="data", train=True, download=True, transform=transform)
    test_dataset = MNIST(root="data", train=False, download=True, transform=transform)

    train_loader = DataLoader(full_train_dataset, batch_size=128, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)

    if mode == "width":
        run_width_experiment(train_loader, test_loader, device)

    elif mode == "multiseed":
        run_multiseed_experiment(train_loader, test_loader, device)

    elif mode == "dataset":
        run_dataset_experiment(full_train_dataset, test_loader, device)

    else:
        print("Invalid mode selected")


if __name__ == "__main__":
    main()