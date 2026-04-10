# ==============================================================================
# model.py - Quantum Circuit & Hybrid Classifier
# ==============================================================================

import pennylane as qml
from pennylane import numpy as np
import torch
from torch import nn


def create_quantum_circuit(n_qubits=4, n_layers=2):
    """
    Create a parameterized variational quantum circuit.
    Uses angle embedding + entanglement layers + PauliZ measurement.
    """
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev, interface="torch")
    def quantum_circuit(inputs, weights):
        # Feature encoding via angle embedding
        qml.AngleEmbedding(inputs, wires=range(n_qubits))

        # Variational layers
        for layer in range(n_layers):
            for i in range(n_qubits):
                qml.RY(weights[layer, i, 0], wires=i)
                qml.RZ(weights[layer, i, 1], wires=i)

            # Entangling layer
            for i in range(n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            qml.CNOT(wires=[n_qubits - 1, 0])  # Close the loop

        return qml.expval(qml.PauliZ(0))

    return quantum_circuit, dev, n_layers


class HybridQuantumClassifier(nn.Module):
    """
    Hybrid quantum-classical neural network.
    Wraps the quantum circuit as a PyTorch layer.
    """
    def __init__(self, n_qubits=4, n_layers=2):
        super(HybridQuantumClassifier, self).__init__()
        circuit, _, _ = create_quantum_circuit(n_qubits, n_layers)
        self.q_layer = qml.qnn.TorchLayer(
            circuit,
            weight_shapes={"weights": (n_layers, n_qubits, 2)}
        )

    def forward(self, x):
        return self.q_layer(x)