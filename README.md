# Saliency-Guided AttentionNet (SGAN)

> **Dual-Branch Deep Learning for Breast Ultrasound Image Classification**

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MohsinFurkh/Saliency-Guided-AttentionNet/blob/main/sgan.ipynb)
[![View on NBViewer](https://img.shields.io/badge/Jupyter-NBViewer-orange?logo=jupyter)](https://nbviewer.org/github/MohsinFurkh/Saliency-Guided-AttentionNet/blob/main/sgan.ipynb)
[![GitHub](https://img.shields.io/badge/GitHub-Repository-black?logo=github)](https://github.com/MohsinFurkh/Saliency-Guided-AttentionNet)

---

## 📓 Full Notebook

> **The complete implementation, experiments, and results are documented in the Jupyter notebook below.**

👉 **[`sgan.ipynb`](./sgan.ipynb)** — View it directly on GitHub, or use one of the badges above to open it in Google Colab or NBViewer.

---

## 📌 Overview

**SGAN (Saliency-Guided AttentionNet)** is a novel dual-branch deep learning architecture designed for breast ultrasound image classification. It leverages saliency maps to guide an attention mechanism, enabling the model to focus on diagnostically relevant regions for improved classification performance.

The work is based on the paper:

> *"Saliency-Guided AttentionNet: Dual-Branch Deep Learning for Breast Ultrasound Classification"*
> **Mohsin Furkh Dar, Avatharam Ganivada**

---

## 🏗️ Architecture Summary

| Component | Description |
|---|---|
| **Branch 1** | Dual-Modal Saliency Map Generation |
| **Branch 2** | Attention-guided feature extraction |
| **Fusion** | Late fusion of dual-branch outputs |
| **Classifier** | Fully connected classifier head |

---

## 📂 Repository Structure

```
Saliency-Guided-AttentionNet/
│
├── sgan.ipynb          # 📓 Main notebook: full implementation & experiments
│
├── config.py           # Hyperparameters and global settings
├── data.py             # Dataset loading and preprocessing (BUSI dataset)
├── models.py           # SGAN model architecture definition
├── training.py         # Training loop and utilities
├── callbacks.py        # Keras/PyTorch training callbacks
├── comparison.py       # Comparison with baseline / pre-trained models
├── statistics.py       # Statistical significance testing (Wilcoxon, etc.)
├── saliency.py         # Saliency map generation utilities
├── profiling.py        # Model profiling and performance analysis
└── main.py             # Entry point for training pipeline
```

---

## 🚀 Getting Started

### Prerequisites

```bash
pip install tensorflow numpy matplotlib scikit-learn scipy opencv-python
```

### Run via Notebook (Recommended)

Open [`sgan.ipynb`](./sgan.ipynb) in [Google Colab](https://colab.research.google.com/github/MohsinFurkh/Saliency-Guided-AttentionNet/blob/main/sgan.ipynb) or Jupyter Lab for an end-to-end walkthrough of the implementation and experiments.

### Run as a Python Script

```bash
python main.py
```

---

## 📊 Dataset

This project uses the **BUSI (Breast Ultrasound Images)** dataset for training and evaluation. The dataset contains ultrasound images classified into three categories: **normal**, **benign**, and **malignant**.

---

## 📈 Results

All experimental results, comparison tables, and statistical significance tests are documented and reproducible in [`sgan.ipynb`](./sgan.ipynb).

---

## 👤 Author

**Mohsin Furkh Dar**
- GitHub: [@MohsinFurkh](https://github.com/MohsinFurkh)

---

## 📄 License

This project is open source. See the [LICENSE](LICENSE) file for details.
