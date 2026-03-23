import os
import pandas as pd
import matplotlib.pyplot as plt

# Create plots folder if it doesn't exist
os.makedirs("plots", exist_ok=True)

# ---------------------------
# Load data
# ---------------------------

width_exp = pd.read_csv("results/width_experiment.csv")
multiseed = pd.read_csv("results/width_multiseed.csv")

# Merge both files on width
df = pd.merge(width_exp, multiseed, on="width")

# Compute generalization gap
df["gap"] = df["train_acc"] - df["test_acc"]

# ---------------------------
# Plot 1: Width vs Mean Test Accuracy
# ---------------------------

plt.figure()
plt.plot(df["width"], df["mean_test_acc"], marker="o")
plt.xlabel("Width")
plt.ylabel("Mean Test Accuracy")
plt.title("Width vs Mean Test Accuracy")
plt.grid(True)
plt.savefig("plots/width_vs_accuracy.png")
plt.close()

# ---------------------------
# Plot 2: Width vs Std (Variance Proxy)
# ---------------------------

plt.figure()
plt.plot(df["width"], df["std_test_acc"], marker="o")
plt.xlabel("Width")
plt.ylabel("Std of Test Accuracy")
plt.title("Width vs Variance (Std)")
plt.grid(True)
plt.savefig("plots/width_vs_std.png")
plt.close()

# ---------------------------
# Plot 3: Width vs Generalization Gap
# ---------------------------

plt.figure()
plt.plot(df["width"], df["gap"], marker="o")
plt.xlabel("Width")
plt.ylabel("Generalization Gap")
plt.title("Width vs Generalization Gap")
plt.grid(True)
plt.savefig("plots/width_vs_gap.png")
plt.close()

print("Plots saved in 'plots/' folder.")
