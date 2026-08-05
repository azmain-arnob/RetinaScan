# VisionGuard — Multi-Label Retinal Disease Detection from Fundus Scans

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-RFMiD-6E44FF)
![Colab](https://img.shields.io/badge/Runs%20on-Google%20Colab-F9AB00?logo=googlecolab&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

VisionGuard is a two-part study on **automatically detecting multiple retinal diseases from a single fundus photograph** — a multi-label classification problem on the **RFMiD** dataset (45 disease labels + an overall disease-risk flag). Diabetic Retinopathy, Glaucoma, and Age-related Macular Degeneration are leading causes of preventable blindness; automated screening can extend early diagnosis to regions with few ophthalmologists.

The repository brings together two university projects that attack the same problem from two angles:

* **Part 1 — VisionGuard (Classical ML + custom CNN):** builds classifiers largely from scratch (Random Forest, XGBoost on HOG features, a custom 3-layer CNN), with DBSCAN/UMAP feature exploration and Grad-CAM explainability.
* **Part 2 — SimCNN vs ResNet-50 (Deep Learning):** a controlled comparison between a lightweight similarity-based CNN trained from scratch and a fine-tuned pretrained ResNet-50, measuring not just accuracy but **training time and GPU/CPU memory cost**.

Together they trace a natural progression — from classical baselines to modern deep architectures — on one consistent medical-imaging benchmark, with a recurring theme: **severe class imbalance across 45 diseases and why it makes macro-F1 hard.**

---

## Why Two Projects, One Repository

Both projects use the **same RFMiD dataset and the same multi-label framing**, so keeping them together tells a complete story rather than two fragments:

| | Part 1 — VisionGuard | Part 2 — SimCNN vs ResNet-50 |
| --- | --- | --- |
| **Course** | CSE 445: Machine Learning | CSE 465: Pattern Recognition & Neural Network |
| **Focus** | Classical ML + custom CNN, interpretability | Deep learning comparison + resource profiling |
| **Frameworks** | TensorFlow/Keras, scikit-learn, XGBoost | PyTorch, torchvision |
| **Headline result** | Ensemble micro-F1 ≈ 0.27 | ResNet-50 macro-F1 0.265 vs SimCNN 0.051 |
| **Extra** | DBSCAN, UMAP, Grad-CAM | Early stopping, LoRA fine-tuning, memory/time tracking |

---

## Repository Structure

```text
VisionGuard/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
│
├── CSE445-VisionGuard-ML/
│   ├── data/
│   │   ├── Train.csv                # RFMiD multi-label annotations
│   │   └── Train.images.zip         # Training fundus images
│   └── reports/
│       ├── Final_Project_Report.pdf
│       ├── Project_Proposal.pdf
│       └── Project_Update.pdf
│
└── CSE465-SimCNN-vs-ResNet-DL/
    ├── simcnn_with_early_stopping.ipynb
    ├── resnet50_with_early_stopping.ipynb
    └── reports/
        ├── SimCNN_Analysis_Report.md
        ├── ResNet50_Analysis_Report.md
        ├── Project_Idea.pdf
        └── Project_Presentation.pptx
```

---

## Part 1 — VisionGuard (CSE 445, Machine Learning)

**Goal:** detect multiple retinal diseases from fundus scans using models built largely from scratch, with an emphasis on interpretability.

**Pipeline**
1. **Preprocessing** — RFMiD images resized to 224×224, normalized; multi-label encoding across 45 disease categories; stratified 70/15/15 split (~1,000-image subset).
2. **Classical models** — Random Forest and XGBoost (per-label) trained on **HOG** features; Decision Tree and SVM baselines.
3. **Custom CNN** — a 3-layer Conv–BatchNorm–ReLU–Pool network with global average pooling and 45 sigmoid outputs (multi-label), Dropout + BatchNorm regularization, Adam + binary cross-entropy, early stopping.
4. **Unsupervised exploration** — DBSCAN on CNN embeddings and UMAP for 2D visualization of class separability.
5. **Ensemble** — weighted average of CNN + Random Forest + XGBoost predictions.
6. **Explainability** — Grad-CAM highlights the retinal regions driving each prediction.

**Result:** the weighted ensemble reached a **micro-F1 ≈ 0.27** across 45 classes. High raw accuracy early on was misleading (the model mostly predicted common disease labels); the honest finding is that **extreme class imbalance and rare labels** dominate performance — which directly motivated the deep-learning comparison in Part 2.

![Label Distribution](assets/445_label_distribution.png)
*Class distribution across the 45 RFMiD disease labels — showing the severe imbalance that dominates results.*

![UMAP Embeddings](assets/445_umap_embeddings.png)
*UMAP projection of learned features into 2D, revealing cluster structure and overlap between disease categories.*

![Grad-CAM](assets/445_gradcam.png)
*Grad-CAM overlay highlighting the retinal regions driving the CNN's prediction.*

<p align="center">
  <img src="assets/445_per_class_f1.png" width="48%" alt="Per-class F1">
  <img src="assets/445_confusion_matrix.png" width="48%" alt="Confusion matrix">
</p>

*Left: per-class F1 scores. Right: confusion matrix — common diseases classify well while rare labels collapse.*

---

## Part 2 — SimCNN vs ResNet-50 (CSE 465, Deep Learning)

**Goal:** compare a lightweight similarity-based CNN (**SimCNN**, trained from scratch) against a fine-tuned **ResNet-50**, evaluating accuracy *and* computational cost — with early stopping to study convergence and overfitting.

**Key results (RFMiD, multi-label):**

| Model      | Macro-F1 | Micro-F1 | Epochs (early stop) | Training time |
| ---------- | -------- | -------- | ------------------- | ------------- |
| ResNet-50  | 0.2648   | —        | 28                  | ~1.36 h       |
| SimCNN     | 0.0511   | 0.4145   | 8                   | ~0.40 h       |

**Findings**
* ResNet-50 fine-tuning (backbone frozen for 5 epochs, then unfrozen) peaked at epoch 23 and was correctly stopped at epoch 28 — minimal overfitting, ~5× stronger macro-F1 than SimCNN.
* SimCNN converged extremely fast (peak at epoch 5) and then *degraded* with more training; early stopping cut training time by ~72% while slightly improving F1.
* The comparison also profiles **GPU/CPU memory and training time**, showing the accuracy-vs-efficiency trade-off between a pretrained heavyweight and a lightweight architecture.
* Both models struggle on rare diseases — reinforcing that class imbalance, not architecture alone, is the core bottleneck.

![SimCNN vs ResNet-50 F1](assets/465_simcnn_vs_resnet_f1.png)
*Macro/Micro-F1 comparison between SimCNN and fine-tuned ResNet-50.*

![Training Curves](assets/465_training_curves.png)
*Training dynamics with early stopping — ResNet-50 improves steadily to epoch 23, while SimCNN peaks at epoch 5 then degrades.*

<p align="center">
  <img src="assets/465_resource_comparison.png" width="48%" alt="Resource comparison">
  <img src="assets/465_per_class_performance.png" width="48%" alt="Per-class performance">
</p>

*Left: training-time and memory trade-off between the lightweight and pretrained models. Right: per-class performance breakdown.*

---

## Getting Started

### Option A — Google Colab (recommended, no setup)

The CSE465 notebooks are written for Colab with a GPU runtime.

1. Upload `simcnn_with_early_stopping.ipynb` or `resnet50_with_early_stopping.ipynb` to [Google Colab](https://colab.research.google.com/).
2. Enable GPU: *Runtime → Change runtime type → T4 GPU*.
3. Provide the RFMiD data (see **Dataset** below) — either upload `Train.csv` + the extracted images, or mount Google Drive.
4. Run all cells top to bottom. Metrics, plots, and memory/time logs are produced inline.

### Option B — Local (VS Code / Jupyter)

Requires an NVIDIA GPU for reasonable training speed (CPU works for inference/testing but is slow).

```bash
# 1. Clone
git clone https://github.com/azmain-arnob/RetinaScan.git
cd RetinaScan

# 2. Create a virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch Jupyter and open a notebook
jupyter notebook
```

> **PyTorch + CUDA:** if you have an NVIDIA GPU, install the CUDA build of PyTorch from the selector at https://pytorch.org/get-started/locally/ for GPU acceleration. Otherwise the default CPU build in `requirements.txt` still runs.

### Dataset

Both projects use the **RFMiD (Retinal Fundus Multi-disease Image Dataset)**.

* A ready subset for Part 1 is included at `CSE445-VisionGuard-ML/data/` (`Train.csv` + `Train.images.zip`). Unzip the images next to the CSV before running.
* The full dataset is publicly available on Kaggle. If you download it via the Kaggle API, keep your `kaggle.json` **outside** the repo — it is git-ignored on purpose and must never be committed.

---

## Tools & Techniques

| Area                | Part 1 (VisionGuard)                  | Part 2 (DL comparison)          |
| ------------------- | ------------------------------------- | ------------------------------- |
| Frameworks          | TensorFlow/Keras, scikit-learn        | PyTorch, torchvision            |
| Models              | Custom CNN, Random Forest, XGBoost    | SimCNN (scratch), ResNet-50     |
| Features            | HOG, raw pixels                       | Learned representations         |
| Fine-tuning         | —                                     | ResNet-50 ± LoRA                |
| Regularization      | Dropout, BatchNorm, early stopping    | Early stopping, weighted sampling |
| Interpretability    | Grad-CAM                              | Feature-representation analysis |
| Exploration / viz   | DBSCAN, UMAP                          | Training-dynamics + memory profiling |
| Metrics             | Micro/Macro-F1, Jaccard, Hamming loss | Macro/Micro-F1, memory, time    |

---

## Team & Academic Context

**Institution:** North South University, Department of Electrical and Computer Engineering

**Part 1 — CSE 445: Machine Learning (Section 6, Summer 2025)**
Instructor: Dr. Mohammad Mahmudul Alam

| Member               | Student ID |
| -------------------- | ---------- |
| Azmain Iqtidar Arnob | 2211786042 |

**Part 2 — CSE 465: Pattern Recognition & Neural Network (Section 03, Fall 2025)**
Instructor: Dr. Mohammad Ashrafuzzaman Khan

| Member               | Student ID |
| -------------------- | ---------- |
| Azmain Iqtidar Arnob | 2211786042 |
| Aqib Ahmed           | 2211335042 |

---

## License

Released under the MIT License. See the `LICENSE` file for details.

*Note: the RFMiD dataset is subject to its own license/terms from the dataset authors; please cite and use it accordingly.*
