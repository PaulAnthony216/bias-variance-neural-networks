# Bias–Variance Tradeoff in Neural Networks: Empirical Study of Model Width

## Overview

This project investigates how model capacity (via hidden layer width) affects generalization in neural networks.
We empirically evaluate whether increasing model size leads to higher variance, as predicted by the classical bias–variance tradeoff.

---

## Key Question

Does increasing model width increase variance and harm generalization, or can modern neural networks achieve both low bias and low variance?

---

## Methodology

* **Dataset:** MNIST
* **Model:** 1-hidden-layer MLP (ReLU activation)
* **Widths tested:** 16, 32, 64, 128, 256, 512
* **Optimizer:** SGD with momentum (0.9)
* **Learning rate:** 0.01
* **Batch size:** 128
* **Epochs:** 5

### Variance Estimation

* Multiple random seeds: [0, 1, 2, 3, 4]
* Report mean ± standard deviation of test accuracy

### Extension

* Dataset sizes: 10%, 50%, 100%
* Studied interaction between data availability and model capacity

---

## Results

### Width vs Accuracy

![Width vs Accuracy](plots/width_vs_accuracy.png)
Test accuracy increases with width and saturates at higher values, indicating decreasing bias and diminishing returns.

---

### Width vs Generalization Gap

![Width vs Gap](plots/width_vs_gap.png)
The generalization gap increases slightly with width but remains small, indicating controlled overfitting.

---

### Width vs Variance (Std)

![Width vs Std](plots/width_vs_std.png)
Variance remains low across all widths, showing that larger models are stable.

---

### Width vs Accuracy (Different Dataset Sizes)

![Width vs Accuracy Multi](plots/width_vs_accuracy_multidatasize.png)
All dataset sizes show similar trends, with larger models consistently performing better.

---

### Width vs Variance (Different Dataset Sizes)

![Width vs Std Multi](plots/width_vs_std_multidatasize.png)
Smaller datasets show slightly higher variance, but overall stability is maintained.

---

## Key Findings

* Increasing width consistently improves test accuracy: **bias decreases**
* Variance (std across seeds) remains low: **models are stable**
* Generalization gap increases slightly but remains small: **no severe overfitting**
* Performance saturates at higher widths: **diminishing returns**
* Larger models perform better even with limited data

---

## Conclusion

The results show that increasing model width improves generalization without causing a significant increase in variance.
This contradicts the classical bias–variance tradeoff and supports modern observations that overparameterized neural networks can achieve both low bias and low variance.

---

## Project Structure

```
data/
experiments/
models/
notes/
plots/
results/
README.md
requirements.txt
```

---

## How to Run

Install dependencies:

```
pip install -r requirements.txt
```

Run experiments:

```
python3 -m experiments.train_mnist
```

### Run Different Experiments

Inside `train_mnist.py`, change:

```
mode = "width"       # Basic width experiment  
mode = "multiseed"   # Variance estimation  
mode = "dataset"     # Dataset size experiment  
```

---

## Notes

* This project is a lightweight reproduction of:
  *A Modern Take on the Bias–Variance Tradeoff in Neural Networks* (Neal et al., 2018)
* Full bias–variance decomposition was approximated using multi-seed variance

---

