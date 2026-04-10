# Quantum-based Satellite Land Monitoring System

## Overview
Hybrid Quantum-Classical ML system for satellite image land cover classification using EuroSAT dataset.

## Features
- Hybrid SVM + Variational Quantum Classifier (VQC)
- Flask API with real-time frontend
- Custom training (2-4 classes, configurable qubits/layers)
- EuroSAT 10-class land cover classification
- PCA dimensionality reduction for quantum encoding

## Quick Start
```
pip install -r requirements.txt
python app.py
open http://localhost:5000
```

## Architecture
```
Satellite Image → 32x32 Grayscale → PCA (4 qubits) → Quantum VQC → Land Class
```

## Tech Stack
- Backend: PennyLane, PyTorch, Scikit-learn, Flask
- Frontend: Vanilla JS, Chart.js
- Dataset: EuroSAT (Sentinel-2 derived)

## Training
```
POST /train
{
  "classes": ["Forest", "Highway"],
  "mode": "binary",
  "n_qubits": 4,
  "n_layers": 2,
  "epochs": 20
}
```

## Prediction
```
POST /predict (multipart/form-data)
- image: satellite JPG/TIFF
```

Models saved to `saved_models/`

## Stage 1
Project pushed to GitHub with initial structure.

### Changes Made
- Cleaned repo: removed 94MB miniconda.exe from history (git filter-branch).
- Updated .gitignore: added miniconda.exe, TODO*.md.
- Backend: train.py, model.py, utils.py, inference.py (Quantum VQC + classical).
- Frontend: app.js, index.html, style.css (image upload + viz).
- App: Flask API (/train, /predict).
- Notebooks: Quantum model dev.
- Models saved with metadata.
- Tag: stage1.

