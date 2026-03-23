# Final Experiment Summary — Bias–Variance Tradeoff Study

## Title

Bias–Variance Tradeoff in Neural Networks: An Empirical Study of Model Width

---

## Goal

The goal of this project is to empirically study how increasing model capacity (via hidden layer width) affects generalization in neural networks, and to evaluate whether the classical bias–variance tradeoff holds in modern deep learning settings.

---

## Dataset

* MNIST dataset
* Training set: 60,000 samples
* Test set: 10,000 samples

---

## Model

* Architecture: 1-hidden-layer Multi-Layer Perceptron (MLP)
* Input dimension: 784 (28×28 flattened images)
* Hidden layer widths: 16, 32, 64, 128, 256, 512
* Output dimension: 10 classes
* Activation: ReLU
* No explicit regularization (no dropout, weight decay, or data augmentation)

---

## Training Setup

* Optimizer: Stochastic Gradient Descent (SGD)
* Momentum: 0.9
* Learning rate: 0.01
* Batch size: 128
* Loss function: CrossEntropyLoss
* Epochs: 5

---

## Experiments Conducted

### 1. Width Experiment

* Trained models with varying hidden layer widths
* Measured train and test accuracy
* Analyzed how model capacity affects performance

---

### 2. Multi-Seed Variance Experiment

* Each configuration trained with multiple random seeds
* Seeds used: [0, 1, 2, 3, 4]
* Recorded mean and standard deviation of test accuracy
* Used standard deviation as a proxy for variance

---

### 3. Dataset Size Experiment

* Trained models on different fractions of the training data
* Fractions used: 10%, 50%, 100%
* Evaluated how dataset size interacts with model capacity
* Measured both accuracy and variance across seeds

---

## Metrics Recorded

* Train accuracy
* Test accuracy
* Mean test accuracy (across seeds)
* Standard deviation of test accuracy (variance proxy)
* Generalization gap (train accuracy − test accuracy)

---

## Experimental Results and Plots

The results of the experiments are summarized through the following plots:

### 1. Width vs Mean Test Accuracy

This plot shows how test accuracy changes as model width increases.

* Test accuracy increases with width across all configurations
* The improvement is steep for small widths and gradually saturates at larger widths
* This indicates that increasing model capacity reduces bias

---

### 2. Width vs Standard Deviation (Variance Proxy)

This plot shows the standard deviation of test accuracy across different random seeds.

* The standard deviation remains very small across all widths
* No significant increase in variance is observed as width increases
* This suggests that larger models are stable and not highly sensitive to randomness

---

### 3. Width vs Generalization Gap

This plot shows the difference between training and test accuracy.

* The gap increases slightly with width
* However, the gap remains small across all configurations
* This indicates mild overfitting but no severe degradation in generalization

---

### 4. Width vs Accuracy (Different Dataset Sizes)

This plot compares performance across dataset fractions (10%, 50%, 100%).

* All curves increase with width, showing consistent benefits of larger models
* Smaller datasets result in lower overall accuracy
* However, the trend with width remains the same across all dataset sizes

---

### 5. Width vs Variance (Different Dataset Sizes)

This plot shows how variance behaves across dataset sizes.

* Smaller datasets exhibit slightly higher variance
* Larger datasets lead to more stable performance
* Variance remains low overall, even for large models

---

## Key Findings

1. Increasing model width consistently improves test accuracy, indicating a reduction in bias.

2. Variance (measured via standard deviation across seeds) remains low across all widths, showing that larger models are stable.

3. Generalization gap increases slightly with width, but remains small, indicating controlled overfitting.

4. Performance gains saturate at higher widths, suggesting diminishing returns beyond a certain capacity.

5. Larger models continue to perform better even with reduced dataset size, and no catastrophic overfitting is observed.

---

## Conclusion

The experimental results show that increasing model width improves generalization performance without causing a significant increase in variance. This contradicts the classical bias–variance tradeoff, which predicts that higher model capacity should lead to increased variance and worse generalization.

Instead, the results support modern deep learning observations that overparameterized neural networks can achieve both low bias and low variance, leading to strong and stable generalization.

---

## Scope and Limitations

* Experiments were conducted only on MNIST using a simple MLP architecture
* Full bias–variance decomposition (e.g., bootstrap estimation) was not implemented
* Variance was approximated using multiple random seeds
* Results may differ for more complex datasets or architectures

---
