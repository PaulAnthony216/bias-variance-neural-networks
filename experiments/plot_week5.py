import pandas as pd
import matplotlib.pyplot as plt
import os

os.makedirs("plots", exist_ok=True)

# Load dataset size experiment
df = pd.read_csv("results/dataset_size_experiment.csv")

# Unique dataset fractions
fractions = df["dataset_fraction"].unique()

# -----------------------------
# Plot 1: Width vs Accuracy
# -----------------------------
plt.figure()

for frac in fractions:
    subset = df[df["dataset_fraction"] == frac]
    plt.plot(
        subset["width"],
        subset["mean_test_acc"],
        marker="o",
        label=f"{int(frac*100)}% data"
    )

plt.xlabel("Width")
plt.ylabel("Mean Test Accuracy")
plt.title("Width vs Accuracy (Different Dataset Sizes)")
plt.legend()
plt.grid(True)
plt.savefig("plots/width_vs_accuracy_multidatasize.png")
plt.close()

# -----------------------------
# Plot 2: Width vs Std
# -----------------------------
plt.figure()

for frac in fractions:
    subset = df[df["dataset_fraction"] == frac]
    plt.plot(
        subset["width"],
        subset["std_test_acc"],
        marker="o",
        label=f"{int(frac*100)}% data"
    )

plt.xlabel("Width")
plt.ylabel("Std of Test Accuracy")
plt.title("Width vs Variance (Different Dataset Sizes)")
plt.legend()
plt.grid(True)
plt.savefig("plots/width_vs_std_multidatasize.png")
plt.close()

print("Week 5 plots saved.")