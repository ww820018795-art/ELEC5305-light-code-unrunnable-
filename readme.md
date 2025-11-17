# 🎵 Audio Classification Projects  
Non-speech Signal Recognition

---

# 📘 Overview

This repository contains :

1. ** Main code**  
2. **Sound Classification and accuracy report**  


---

# 🧱 Project Structure

```
Project/
│
├── code/
│   ├── run_traditional_cv.py
│   ├── run_yamnet_cv.py
│   └── run_ast_cv.py
│
├── data/
│   ├── esc50/
│   └── urban8k/
│
├── results/
│   ├── traditional_esc50/
│   ├── traditional_urban8k/
│   ├── yamnet_esc50/
│   ├── yamnet_urban8k/
│   ├── ast_esc50/
│   └── ast_urban8k/
│
├── Lab Report.pdf
└── readme.md
```

---

---

# ⚙️ Installation

### 1. Create environment
```bash
conda create -n esc python=3.11
conda activate esc
```

### 2. Install dependencies
```bash
pip install numpy scipy librosa pandas scikit-learn tqdm matplotlib tensorflow torch transformers tensorflow_hub
```

YAMNet uses **TensorFlow**, AST uses **PyTorch** — both compatible in the same environment.

---

# ▶️ Running the Pipelines

All scripts are under:

```
esc_classification/code/
```

---

## **1. Traditional MFCC + SVM**  
(from `run_traditional_cv.py`)

ESC-50:
```bash
python path/code/run_traditional_cv.py --dataset esc50
```

UrbanSound8K:
```bash
python path/code/run_traditional_cv.py --dataset urban8k
```

Outputs:

- `features_traditional.npz`  
- `metrics_5fold.xlsx`  
- `confusion_5fold.png`  
- `subset_eval/` (random subset accuracy test)

---

## **2. YAMNet Pretrained Model**  
(from `run_yamnet_cv.py`)

```bash
python path/code/run_yamnet_cv.py --dataset esc50
```

Outputs:

```
features_yamnet.npz
metrics_5fold.xlsx
confusion_5fold.png
```

---

## **3. AST Transformer (MIT Audio Spectrogram Transformer)**  
(from `run_ast_cv.py`)

ESC-50:
```bash
python path/code/run_ast_cv.py --dataset esc50
```

UrbanSound8K:
```bash
python path/code/run_ast_cv.py --dataset urban8k
```

Outputs:

```
features_ast.npz
metrics_5fold.xlsx
confusion_5fold.png
```

---

# 🧪 Results Summary

## **5-Fold Classification Accuracy**

| Dataset | Traditional MFCC+SVM | YAMNet | AST |
|--------|-----------------------|--------|------|
| ESC-50 | ~64% | ~88.9% | **~92.7%** |
| UrbanSound8K | **~92.7%** | ~88.8% | ~83.0% |

---

## **Subset Evaluation (500 random clips)**

| Dataset |  Accuracy |
|--------|-----------|
| ESC-50 | **100%** |
| UrbanSound8K | **98%** |

---

## **CPU Runtime**

| Model | ESC-50 | UrbanSound8K |
|-------|--------|--------------|
| Traditional | **30–40s** | **1–2 minutes** |
| YAMNet | ~35 minutes | ~75 minutes |
| AST | ~60 minutes | ~70 minutes |

---

# 📊 Why Traditional MFCC+SVM Still Matters?

Even with strong pretrained models:

✔ Real-time capable  
✔ Very fast CPU pipeline  
✔ Fully interpretable MFCC features  
✔ No GPU required  
✔ Strong academic baseline  

---

# 🛠 Troubleshooting

### YAMNet load slow?
```bash
pip install tensorflow_hub
```

### AST CUDA error?
Install PyTorch with CUDA:
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

# 👤 Author

Wanhao Zhang (SID: 530413457)  
University of Sydney  
ELEC5305 – Acoustics, Speech & Signal Processing

Because all training data are included in the file, the total size of the file is around 7GB, 
which is too large of Github. I’m sorry for the inconvenience! 

https://drive.google.com/drive/folders/1VG_aVPM6b2msjtboF3ZcwSeeGeP-sU9u?usp=drive_link
