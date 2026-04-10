# ==============================================================================
# Enhanced Quantum Variational Classifier for Satellite Images
# FIXED VERSION: Binary Classification + One-vs-Rest Multi-class
# ==============================================================================

import joblib
import pennylane as qml
from pennylane import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.svm import SVC
import matplotlib.pyplot as plt
import seaborn as sns
import os
from PIL import Image
from pathlib import Path
import shutil
import time
import pandas as pd
from collections import defaultdict
import joblib

# ==============================================================================
# CONFIGURATION - CHOOSE YOUR MODE
# ==============================================================================
"""
MODE 1: BINARY_CLASSIFICATION - Use only 2 classes for best quantum performance
MODE 2: MULTI_CLASS_OVR - Use multiple classes with One-vs-Rest strategy
"""

USE_BINARY_MODE = True  # Set to True for binary, False for multi-class

# PERFORMANCE TIP: Start with smaller values for faster testing!
# Once it works, gradually increase for better accuracy

if USE_BINARY_MODE:
    # BINARY MODE: Best for quantum advantage
    CLASSES = ["Forest", "Highway"]  # Two distinct classes
    IMAGES_PER_CLASS = 50  # REDUCED for faster testing (was 200)
    N_QUBITS = 4  # REDUCED for faster computation (was 6)
    EPOCHS = 20  # REDUCED for faster training (was 50)
    BATCH_SIZE = 5  # REDUCED batch size (was 10)
    LEARNING_RATE = 0.01
    N_LAYERS = 2  # REDUCED layers for speed (was 3)
else:
    # MULTI-CLASS MODE: One-vs-Rest approach
    CLASSES = ["Forest", "Highway", "Residential"]  # 3 classes
    IMAGES_PER_CLASS = 40  # REDUCED (was 150)
    N_QUBITS = 4  # REDUCED (was 6)
    EPOCHS = 15  # REDUCED (was 40)
    BATCH_SIZE = 5  # REDUCED (was 8)
    LEARNING_RATE = 0.01
    N_LAYERS = 2  # REDUCED (was 3)

# ==============================================================================
# Dataset Preparation Function
# ==============================================================================

def load_local_eurosat(local_dataset_path=None, classes_to_use=None, 
                       images_per_class=200, test_size=0.3, random_state=42):
    """Load EuroSAT dataset from local directory"""
    print("=" * 70)
    print("SETTING UP EUROSAT DATASET FROM LOCAL DIRECTORY")
    print("=" * 70)
    
    DATA_DIR = "EuroSAT_subset"
    
    if local_dataset_path is None:
        local_dataset_path = input("\nEnter the full path to your EuroSAT dataset directory: ").strip()
    
    if not os.path.exists(local_dataset_path):
        raise FileNotFoundError(f"Error: Local dataset path does not exist: {local_dataset_path}")
    
    source_base = os.path.join(local_dataset_path, "2750")
    if not os.path.exists(source_base):
        class_folders = [d for d in os.listdir(local_dataset_path) if os.path.isdir(os.path.join(local_dataset_path, d))]
        if any(folder in ["AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial"] for folder in class_folders):
            source_base = local_dataset_path
        elif os.path.basename(local_dataset_path) == "2750":
            source_base = local_dataset_path
        else:
            raise FileNotFoundError(f"Could not find valid EuroSAT dataset structure in {local_dataset_path}")
    
    print(f"\n✓ Using dataset from: {source_base}")
    
    if os.path.exists(DATA_DIR):
        shutil.rmtree(DATA_DIR)
    os.makedirs(DATA_DIR, exist_ok=True)
    
    print(f"\n📁 Creating subset with {len(classes_to_use)} classes:")
    print(f"   Classes: {', '.join(classes_to_use)}")
    print(f"   Images per class: {images_per_class}")
    
    for class_name in classes_to_use:
        source_dir = os.path.join(source_base, class_name)
        dest_dir = os.path.join(DATA_DIR, class_name)
        os.makedirs(dest_dir, exist_ok=True)
        
        if not os.path.exists(source_dir):
            raise FileNotFoundError(f"Source directory not found: {source_dir}")
        
        image_files = list(Path(source_dir).glob("*.jpg"))
        
        if not image_files:
            raise FileNotFoundError(f"No JPG images found in: {source_dir}")
        
        files_to_copy = image_files[:images_per_class]
        
        for img_file in files_to_copy:
            shutil.copy(img_file, dest_dir)
        
        print(f"   ✓ {class_name}: {len(files_to_copy)} images copied")
    
    print("\n📊 Loading and transforming images...")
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
    
    print(f"   ✓ Total images loaded: {len(data)}")
    print(f"   ✓ Image shape: 32x32 grayscale (flattened to {data.shape[1]} features)")
    print(f"   ✓ Classes: {class_names}")
    
    X_train, X_test, y_train, y_test = train_test_split(
        data, labels, test_size=test_size, random_state=random_state, stratify=labels
    )
    
    print(f"\n📈 Dataset Split:")
    print(f"   Training samples: {len(X_train)}")
    print(f"   Testing samples: {len(X_test)}")
    
    print("\n" + "=" * 70)
    
    return X_train, X_test, y_train, y_test, class_names, DATA_DIR

# ==============================================================================
# PCA Dimensionality Reduction
# ==============================================================================

def apply_pca(X_train, X_test, n_components=6):
    """Apply PCA dimensionality reduction"""
    print("\n" + "=" * 70)
    print("APPLYING PCA DIMENSIONALITY REDUCTION")
    print("=" * 70)
    
    pca = PCA(n_components=n_components)
    X_train_pca = pca.fit_transform(X_train)
    X_test_pca = pca.transform(X_test)
    
    explained_variance = np.sum(pca.explained_variance_ratio_) * 100
    
    print(f"\n✓ Original features: {X_train.shape[1]}")
    print(f"✓ Reduced to: {n_components} principal components")
    print(f"✓ Explained variance: {explained_variance:.2f}%")
    
    print("\n" + "=" * 70)
    
    return X_train_pca, X_test_pca, pca, explained_variance

# ==============================================================================
# Classical SVM Baseline
# ==============================================================================

def train_classical_svm(X_train, X_test, y_train, y_test, class_names):
    """Train classical SVM classifier"""
    print("\n" + "=" * 70)
    print("TRAINING CLASSICAL SVM")
    print("=" * 70)
    
    print("\n⚙️  Training SVM with RBF kernel...")
    start_time = time.time()
    
    svm_model = SVC(kernel='rbf', gamma='auto', random_state=42)
    svm_model.fit(X_train, y_train)
    
    training_time = time.time() - start_time
    
    predictions = svm_model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions, average='weighted')
    
    print(f"\n📊 SVM Performance:")
    print(f"   Accuracy: {accuracy * 100:.2f}%")
    print(f"   F1-Score: {f1:.4f}")
    print(f"   Training Time: {training_time:.2f}s")
    
    print("\n📋 Classification Report:")
    print(classification_report(y_test, predictions, target_names=class_names, labels=list(range(len(class_names)))))
    
    print("=" * 70)
    
    return svm_model, accuracy, predictions, training_time, f1

# ==============================================================================
# Quantum Circuit with Multiple Layers
# ==============================================================================

def create_quantum_circuit(n_qubits=6, n_layers=3):
    """Create a deeper parameterized quantum circuit"""
    dev = qml.device("qiskit.aer", wires=n_qubits)
    
    @qml.qnode(dev, interface="torch")
    def quantum_circuit(inputs, weights):
        # Feature encoding
        qml.AngleEmbedding(inputs, wires=range(n_qubits))
        
        # Multiple variational layers for better expressibility
        for layer in range(n_layers):
            # Rotation gates
            for i in range(n_qubits):
                qml.RY(weights[layer, i, 0], wires=i)
                qml.RZ(weights[layer, i, 1], wires=i)
            
            # Entangling layer
            for i in range(n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            # Close the loop
            qml.CNOT(wires=[n_qubits - 1, 0])
        
        return qml.expval(qml.PauliZ(0))
    
    return quantum_circuit, dev, n_layers

# ==============================================================================
# Hybrid Quantum-Classical Model
# ==============================================================================

class HybridQuantumClassifier(nn.Module):
    """Hybrid quantum-classical neural network"""
    def __init__(self, n_qubits, n_layers=3):
        super(HybridQuantumClassifier, self).__init__()
        circuit, _, _ = create_quantum_circuit(n_qubits, n_layers)
        self.q_layer = qml.qnn.TorchLayer(circuit, weight_shapes={"weights": (n_layers, n_qubits, 2)})
    
    def forward(self, x):
        return self.q_layer(x)

def normalize_data(X_train, X_test):
    """Normalize data for quantum circuit"""
    def normalize(x):
        x_min, x_max = x.min(), x.max()
        if x_max - x_min == 0:
            return np.zeros_like(x)
        return (x - x_min) / (x_max - x_min) * np.pi
    
    return normalize(X_train), normalize(X_test)

# ==============================================================================
# BINARY CLASSIFICATION - Train Single Quantum Model
# ==============================================================================

def train_quantum_binary(X_train, X_test, y_train, y_test, n_qubits=6, 
                        epochs=50, batch_size=10, learning_rate=0.01, n_layers=3):
    """Train quantum model for binary classification"""
    print("\n" + "=" * 70)
    print("TRAINING QUANTUM VARIATIONAL CLASSIFIER (BINARY)")
    print("=" * 70)
    
    # Normalize data
    X_train_norm, X_test_norm = normalize_data(X_train, X_test)
    
    # Convert to PyTorch tensors
    X_train_torch = torch.tensor(X_train_norm, dtype=torch.float32)
    y_train_torch = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
    X_test_torch = torch.tensor(X_test_norm, dtype=torch.float32)
    
    # Create model
    print("\n⚙️  Initializing quantum circuit...")
    q_model = HybridQuantumClassifier(n_qubits=n_qubits, n_layers=n_layers)
    optimizer = torch.optim.Adam(q_model.parameters(), lr=learning_rate)
    loss_fn = nn.BCEWithLogitsLoss()
    
    train_loader = DataLoader(
        list(zip(X_train_torch, y_train_torch)), 
        batch_size=batch_size, 
        shuffle=True
    )
    
    print(f"\n⚙️  Configuration:")
    print(f"   Qubits: {n_qubits}, Layers: {n_layers}")
    print(f"   Epochs: {epochs}, Batch: {batch_size}, LR: {learning_rate}")
    print(f"   Training samples: {len(X_train_torch)}")
    print(f"   Batches per epoch: {len(train_loader)}")
    
    print("\n🔄 Training Progress:")
    print("   (This may take several minutes per epoch...)")
    
    loss_history = []
    start_time = time.time()
    
    for epoch in range(epochs):
        epoch_losses = []
        epoch_start = time.time()
        
        for batch_idx, (features, labels) in enumerate(train_loader):
            # Print progress for first epoch to show it's working
            if epoch == 0 and batch_idx == 0:
                print(f"   Processing first batch... (this may take 1-2 minutes)")
            
            optimizer.zero_grad()
            outputs = q_model(features).unsqueeze(1)
            loss = loss_fn(outputs, labels)
            loss.backward()
            optimizer.step()
            epoch_losses.append(loss.item())
            
            # Show batch progress for first epoch
            if epoch == 0:
                print(f"   Batch {batch_idx+1}/{len(train_loader)} complete", end='\r')
        
        avg_loss = np.mean(epoch_losses)
        loss_history.append(avg_loss)
        epoch_time = time.time() - epoch_start
        
        if epoch == 0:
            print()  # New line after batch progress
        print(f"   Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f} - Time: {epoch_time:.1f}s")
    
    training_time = time.time() - start_time
    
    # Evaluation
    with torch.no_grad():
        test_outputs = q_model(X_test_torch)
        predictions = (test_outputs >= 0).float().numpy().flatten()
    
    accuracy = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions, average='binary')
    
    print(f"\n📊 Quantum Model Performance:")
    print(f"   Accuracy: {accuracy * 100:.2f}%")
    print(f"   F1-Score: {f1:.4f}")
    print(f"   Training Time: {training_time:.2f}s")
    
    print("\n" + "=" * 70)
    
    return q_model, accuracy, predictions, training_time, loss_history, f1

# ==============================================================================
# MULTI-CLASS CLASSIFICATION - One-vs-Rest Strategy (FIXED)
# ==============================================================================

def train_quantum_ovr(X_train, X_test, y_train, y_test, class_names, 
                     n_qubits=6, epochs=40, batch_size=8, learning_rate=0.01, n_layers=3):
    """Train multiple quantum classifiers using One-vs-Rest strategy"""
    print("\n" + "=" * 70)
    print("TRAINING QUANTUM CLASSIFIERS (ONE-VS-REST)")
    print("=" * 70)
    
    n_classes = len(class_names)
    models = []
    all_loss_histories = []
    
    start_time = time.time()
    
    # Train one classifier per class
    for class_idx, class_name in enumerate(class_names):
        print(f"\n🔹 Training classifier {class_idx + 1}/{n_classes} for '{class_name}' vs Rest")
        
        # Create binary labels: 1 for current class, 0 for others
        y_train_binary = (y_train == class_idx).astype(int)
        
        # Normalize data
        X_train_norm, X_test_norm = normalize_data(X_train, X_test)
        
        # Convert to PyTorch
        X_train_torch = torch.tensor(X_train_norm, dtype=torch.float32)
        y_train_torch = torch.tensor(y_train_binary, dtype=torch.float32).unsqueeze(1)
        
        # Create and train model
        model = HybridQuantumClassifier(n_qubits=n_qubits, n_layers=n_layers)
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        loss_fn = nn.BCEWithLogitsLoss()
        
        train_loader = DataLoader(
            list(zip(X_train_torch, y_train_torch)), 
            batch_size=batch_size, 
            shuffle=True
        )
        
        loss_history = []
        
        # FIXED: Proper indentation for epoch and batch loops
        for epoch in range(epochs):
            epoch_losses = []
            for features, labels in train_loader:
                optimizer.zero_grad()
                outputs = model(features).unsqueeze(1)
                loss = loss_fn(outputs, labels)
                loss.backward()
                optimizer.step()
                epoch_losses.append(loss.item())
            
            avg_loss = np.mean(epoch_losses)
            loss_history.append(avg_loss)
            
            if (epoch + 1) % 10 == 0:
                print(f"      Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f}")
        
        models.append(model)
        all_loss_histories.append(loss_history)
    
    training_time = time.time() - start_time
    
    # Aggregate predictions from all classifiers
    print("\n🔍 Making predictions with ensemble...")
    X_test_norm = normalize_data(X_train, X_test)[1]
    X_test_torch = torch.tensor(X_test_norm, dtype=torch.float32)
    
    all_scores = []
    with torch.no_grad():
        for model in models:
            scores = model(X_test_torch).numpy()
            all_scores.append(scores)
    
    all_scores = np.array(all_scores).T  # Shape: (n_test, n_classes)
    predictions = np.argmax(all_scores, axis=1)
    
    accuracy = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions, average='weighted')
    
    print(f"\n📊 Ensemble Quantum Model Performance:")
    print(f"   Accuracy: {accuracy * 100:.2f}%")
    print(f"   F1-Score: {f1:.4f}")
    print(f"   Total Training Time: {training_time:.2f}s")
    
    print("\n📋 Classification Report:")
    print(classification_report(y_test, predictions, target_names=class_names))
    
    print("=" * 70)
    
    return models, accuracy, predictions, training_time, all_loss_histories, f1

# ==============================================================================
# Visualization Functions
# ==============================================================================

def plot_results(y_test, svm_pred, qvc_pred, class_names, svm_acc, qvc_acc, 
                svm_time, qvc_time, loss_history):
    """Generate all visualization plots"""
    
    # 1. Confusion Matrices
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    cm_svm = confusion_matrix(y_test, svm_pred)
    sns.heatmap(cm_svm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names, ax=axes[0])
    axes[0].set_title('Classical SVM', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('True Label')
    axes[0].set_xlabel('Predicted Label')
    
    cm_qvc = confusion_matrix(y_test, qvc_pred)
    sns.heatmap(cm_qvc, annot=True, fmt='d', cmap='Greens', 
                xticklabels=class_names, yticklabels=class_names, ax=axes[1])
    axes[1].set_title('Quantum QVC', fontsize=14, fontweight='bold')
    axes[1].set_ylabel('True Label')
    axes[1].set_xlabel('Predicted Label')
    
    plt.tight_layout()
    plt.savefig('confusion_matrices.png', dpi=300, bbox_inches='tight')
    print("\n✓ Confusion matrices saved")
    plt.close()
    
    # 2. Training Loss
    if isinstance(loss_history[0], list):
        # Multiple loss histories (OVR)
        plt.figure(figsize=(10, 6))
        for idx, history in enumerate(loss_history):
            plt.plot(history, label=f'Class {idx}: {class_names[idx]}', linewidth=2)
        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('Loss', fontsize=12)
        plt.title('Training Loss (One-vs-Rest)', fontweight='bold', fontsize=14)
        plt.legend()
        plt.grid(alpha=0.3)
    else:
        # Single loss history
        plt.figure(figsize=(10, 6))
        plt.plot(loss_history, marker='o', linewidth=2, color='purple')
        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('Loss', fontsize=12)
        plt.title('Training Loss', fontweight='bold', fontsize=14)
        plt.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('training_loss.png', dpi=300, bbox_inches='tight')
    print("✓ Training loss plot saved")
    plt.close()
    
    # 3. Comparison Chart
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    models = ['Classical SVM', 'Quantum QVC']
    accuracies = [svm_acc * 100, qvc_acc * 100]
    colors = ['#3498db', '#2ecc71']
    
    bars = axes[0].bar(models, accuracies, color=colors, alpha=0.8, edgecolor='black')
    axes[0].set_ylabel('Accuracy (%)', fontsize=12)
    axes[0].set_title('Accuracy Comparison', fontweight='bold', fontsize=14)
    axes[0].set_ylim([0, 100])
    axes[0].grid(axis='y', alpha=0.3)
    
    for bar in bars:
        height = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.2f}%', ha='center', va='bottom', fontweight='bold')
    
    times = [svm_time, qvc_time]
    bars = axes[1].bar(models, times, color=colors, alpha=0.8, edgecolor='black')
    axes[1].set_ylabel('Training Time (s)', fontsize=12)
    axes[1].set_title('Training Time', fontweight='bold', fontsize=14)
    axes[1].grid(axis='y', alpha=0.3)
    
    for bar in bars:
        height = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.2f}s', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
    print("✓ Comparison charts saved")
    plt.close()

# ==============================================================================
# Main Execution
# ==============================================================================

def main():
    """Main execution pipeline"""
    print("\n")
    print("╔" + "=" * 68 + "╗")
    print("║" + "QUANTUM vs CLASSICAL SATELLITE IMAGE CLASSIFIER".center(68) + "║")
    print("║" + f"Mode: {'BINARY' if USE_BINARY_MODE else 'MULTI-CLASS (OVR)'}".center(68) + "║")
    print("╚" + "=" * 68 + "╝")
    
    # Load dataset
    LOCAL_DATASET_PATH = "EuroSAT"
    X_train, X_test, y_train, y_test, class_names, subset_dir = load_local_eurosat(
        local_dataset_path=LOCAL_DATASET_PATH,
        classes_to_use=CLASSES,
        images_per_class=IMAGES_PER_CLASS
    )
    
    # Apply PCA
    X_train_pca, X_test_pca, pca_model, pca_variance = apply_pca(
        X_train, X_test, n_components=N_QUBITS
    )
    
    # Train Classical SVM
    svm_model, svm_acc, svm_pred, svm_time, svm_f1 = train_classical_svm(
        X_train_pca, X_test_pca, y_train, y_test, class_names
    )
    
    # Train Quantum Model
    if USE_BINARY_MODE:
        qvc_model, qvc_acc, qvc_pred, qvc_time, loss_history, qvc_f1 = train_quantum_binary(
            X_train_pca, X_test_pca, y_train, y_test,
            n_qubits=N_QUBITS, epochs=EPOCHS, batch_size=BATCH_SIZE, 
            learning_rate=LEARNING_RATE, n_layers=N_LAYERS
        )
    else:
        qvc_models, qvc_acc, qvc_pred, qvc_time, loss_history, qvc_f1 = train_quantum_ovr(
            X_train_pca, X_test_pca, y_train, y_test, class_names,
            n_qubits=N_QUBITS, epochs=EPOCHS, batch_size=BATCH_SIZE, 
            learning_rate=LEARNING_RATE, n_layers=N_LAYERS
        )
    
    joblib.dump(svm_model, 'svm_model.pkl')
    joblib.dump(pca_model, 'pca_model.pkl')
    # Binary mode
    torch.save(qvc_model.state_dict(), 'qvc_model.pth')

    # Multi-class mode (list of models)
    for i, model in enumerate(qvc_models):
        torch.save(model.state_dict(), f'qvc_model_class_{i}.pth')
        
    # Generate visualizations
    print("\n" + "=" * 70)
    print("GENERATING VISUALIZATIONS")
    print("=" * 70)
    plot_results(y_test, svm_pred, qvc_pred, class_names, svm_acc, qvc_acc, 
                svm_time, qvc_time, loss_history)
    
    # Results table
    results = {
        'Metric': ['Accuracy (%)', 'F1-Score', 'Training Time (s)'],
        'Classical SVM': [f'{svm_acc*100:.2f}', f'{svm_f1:.4f}', f'{svm_time:.2f}'],
        'Quantum QVC': [f'{qvc_acc*100:.2f}', f'{qvc_f1:.4f}', f'{qvc_time:.2f}']
    }
    df = pd.DataFrame(results)
    
    print("\n" + "=" * 70)
    print("FINAL RESULTS")
    print("=" * 70)
    print("\n" + df.to_string(index=False))
    print("\n" + "=" * 70)
    
    df.to_csv('results_comparison.csv', index=False)
    print("\n✓ All results saved!")
    print("\nGenerated files:")
    print("  • confusion_matrices.png")
    print("  • training_loss.png")
    print("  • model_comparison.png")
    print("  • results_comparison.csv")


if __name__ == "__main__":
    main()