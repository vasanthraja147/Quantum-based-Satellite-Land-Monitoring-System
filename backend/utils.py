# ==============================================================================
# utils.py - Data Loading, Preprocessing, PCA, Normalization
# ==============================================================================

import os
import shutil
import numpy as np
from pathlib import Path

import torch
from torchvision import datasets, transforms
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from PIL import Image


# ==============================================================================
# Dataset Loading
# ==============================================================================

def load_local_eurosat(local_dataset_path, classes_to_use, images_per_class=50,
                       test_size=0.3, random_state=42):
    """
    Load EuroSAT dataset from local directory.

    Args:
        local_dataset_path (str): Path to EuroSAT root folder.
        classes_to_use (list): List of class names e.g. ["Forest", "Highway"].
        images_per_class (int): How many images to load per class.
        test_size (float): Fraction for test split.
        random_state (int): Seed for reproducibility.

    Returns:
        X_train, X_test, y_train, y_test, class_names, DATA_DIR
    """
    print("=" * 70)
    print("LOADING EUROSAT DATASET")
    print("=" * 70)

    DATA_DIR = "EuroSAT_subset"

    # Locate source base directory
    source_base = os.path.join(local_dataset_path, "2750")
    if not os.path.exists(source_base):
        class_folders = [
            d for d in os.listdir(local_dataset_path)
            if os.path.isdir(os.path.join(local_dataset_path, d))
        ]
        if any(f in ["AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial"]
               for f in class_folders):
            source_base = local_dataset_path
        elif os.path.basename(local_dataset_path) == "2750":
            source_base = local_dataset_path
        else:
            raise FileNotFoundError(
                f"Could not find valid EuroSAT structure in: {local_dataset_path}"
            )

    print(f"\n✓ Dataset source: {source_base}")

    # Build fresh subset directory
    if os.path.exists(DATA_DIR):
        shutil.rmtree(DATA_DIR)
    os.makedirs(DATA_DIR, exist_ok=True)

    print(f"\n📁 Preparing subset — {len(classes_to_use)} classes, "
          f"{images_per_class} images each:")

    for class_name in classes_to_use:
        source_dir = os.path.join(source_base, class_name)
        dest_dir = os.path.join(DATA_DIR, class_name)
        os.makedirs(dest_dir, exist_ok=True)

        if not os.path.exists(source_dir):
            raise FileNotFoundError(f"Class folder not found: {source_dir}")

        image_files = list(Path(source_dir).glob("*.jpg"))
        if not image_files:
            raise FileNotFoundError(f"No JPG images in: {source_dir}")

        for img_file in image_files[:images_per_class]:
            shutil.copy(img_file, dest_dir)

        print(f"   ✓ {class_name}: {min(len(image_files), images_per_class)} images")

    # Load and transform
    print("\n📊 Transforming images (32×32 grayscale → flattened vector)...")
    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.Grayscale(),
        transforms.ToTensor(),
        transforms.Lambda(lambda x: torch.flatten(x))
    ])

    full_dataset = datasets.ImageFolder(root=DATA_DIR, transform=transform)

    if len(full_dataset) == 0:
        raise ValueError("No images loaded. Check directory structure.")

    data = np.array([d[0].numpy() for d in full_dataset])
    labels = np.array([d[1] for d in full_dataset])
    class_names = full_dataset.classes

    print(f"   ✓ Total: {len(data)} images | Feature size: {data.shape[1]}")
    print(f"   ✓ Classes: {class_names}")

    X_train, X_test, y_train, y_test = train_test_split(
        data, labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels
    )

    print(f"\n📈 Split → Train: {len(X_train)} | Test: {len(X_test)}")
    print("=" * 70)

    return X_train, X_test, y_train, y_test, class_names, DATA_DIR


# ==============================================================================
# PCA Dimensionality Reduction
# ==============================================================================

def apply_pca(X_train, X_test, n_components=4):
    """
    Fit PCA on training data, transform both train and test.

    Returns:
        X_train_pca, X_test_pca, pca_model, explained_variance (%)
    """
    print("\n" + "=" * 70)
    print("APPLYING PCA DIMENSIONALITY REDUCTION")
    print("=" * 70)

    pca = PCA(n_components=n_components)
    X_train_pca = pca.fit_transform(X_train)
    X_test_pca = pca.transform(X_test)

    explained_variance = float(np.sum(pca.explained_variance_ratio_) * 100)

    print(f"\n✓ Original features : {X_train.shape[1]}")
    print(f"✓ After PCA         : {n_components} components")
    print(f"✓ Explained variance: {explained_variance:.2f}%")
    print("=" * 70)

    return X_train_pca, X_test_pca, pca, explained_variance


# ==============================================================================
# Normalization for Quantum Circuit Input
# ==============================================================================

def normalize_data(X_train, X_test):
    """
    Scale data to [0, π] range required by AngleEmbedding.

    Args:
        X_train: Training feature array.
        X_test : Test feature array.

    Returns:
        Normalized X_train, X_test (numpy arrays, scaled to [0, π])
    """
    def _scale(x):
        x_min, x_max = x.min(), x.max()
        if x_max - x_min == 0:
            return np.zeros_like(x)
        return (x - x_min) / (x_max - x_min) * np.pi

    return _scale(X_train), _scale(X_test)


# ==============================================================================
# Single Image Preprocessing (for inference)
# ==============================================================================

def preprocess_image(image_path):
    """
    Load a single image and convert it to a flat numpy vector (same pipeline as training).

    Args:
        image_path (str): Path to input image file.

    Returns:
        np.ndarray of shape (1024,) — flattened 32×32 grayscale image
    """
    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.Grayscale(),
        transforms.ToTensor(),
        transforms.Lambda(lambda x: torch.flatten(x))
    ])

    img = Image.open(image_path).convert("RGB")
    tensor = transform(img)
    return tensor.numpy()