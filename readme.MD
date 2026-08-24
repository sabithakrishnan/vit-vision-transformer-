
# CIFAR-100 Vision Transformer (ViT) Implementation

A clean, textbook-compliant implementation of a Vision Transformer (ViT) built from scratch using TensorFlow and Keras. This repository focuses on pure computer vision classification using the CIFAR-100 dataset.

## 📐 Architecture Overview

The system splits a raw input image into an organized grid of sequential patches, projects those patches into an embedding space, injects learnable positional data, and feeds the sequence through a stack of Transformer Encoder blocks.

## 🛠️ Critical Engineering Optimizations

This implementation addresses and corrects common mathematical configuration errors found in standard online notebook tutorials:
**Direct Raw Pixel Patching:** Bypasses incorrect preprocessing convolutional layers (`Conv2D`) that bloat sequence matrices. Patches are cut straight from the raw 3-channel input tensor to preserve intended attention dimensions (6 × 6 × 3 = 108).
**Dynamic Batch Resolution:** Replaced static integer dimension assertions with `tf.shape()` hooks inside custom execution layers, preventing runtime crashes during partial edge-batch validation passes.
**Optimization Alignment:** Uses `AdamW` (Adam with Weight Decay) to stabilize training, backed by a regularized cross-entropy loss function.

---

## 📊 Dataset Specifications (CIFAR-100)

It is highly important to note that **this repository processes pure image arrays, not text data.**
*   **Data Types:** 60,000 32 × 32 low-resolution color images.
*   **Target Arrays:** Split cleanly into 100 distinct structural classes (e.g., vehicles, mammals, trees, insects).
*   **Label Formatting:** Handled natively via raw integer tokens (0-99) evaluated by a `SparseCategoricalCrossentropy` loss engine.

---

## 🚀 Getting Started

### 1. Installation
Deploy your local Python workspace environment using the accompanying requirements configuration:
```bash
pip install -r requirements.txt
```

---

