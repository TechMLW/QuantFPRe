import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.svm import SVC
from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from qiskit import QuantumCircuit
from qiskit.primitives import Sampler
from qiskit.circuit.library import ZZFeatureMap
from qiskit_machine_learning.kernels import FidelityQuantumKernel

X, y = make_blobs(
    n_samples=300,
    centers=2,
    n_features=2,
    cluster_std=1.5,
    random_state=42
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

classical_metrics = {
    "accuracy": []
}

train_sizes = np.linspace(20, len(X_train), 10, dtype=int)

for size in train_sizes:
    svm = SVC(kernel="rbf", gamma="scale")
    svm.fit(X_train[:size], y_train[:size])
    
    preds = svm.predict(X_test)
    acc = accuracy_score(y_test, preds)
    
    classical_metrics["accuracy"].append(acc)

print("Classical SVM final accuracy:", classical_metrics["accuracy"][-1])

feature_map = ZZFeatureMap(feature_dimension=2, reps=2, entanglement='linear')

sampler = Sampler()

quantum_kernel = FidelityQuantumKernel(feature_map=feature_map, fidelity=sampler)

quantum_metrics = {
    "accuracy": []
}

for size in train_sizes:
    K_train = quantum_kernel.evaluate(x_vec=X_train[:size])
    K_test = quantum_kernel.evaluate(x_vec=X_test, y_vec=X_train[:size])
    
    qsvm = SVC(kernel="precomputed")
    qsvm.fit(K_train, y_train[:size])
    
    preds = qsvm.predict(K_test)
    acc = accuracy_score(y_test, preds)
    
    quantum_metrics["accuracy"].append(acc)

print("Quantum SVM final accuracy:", quantum_metrics["accuracy"][-1])

plt.figure(figsize=(8, 5))
plt.plot(train_sizes, classical_metrics["accuracy"], marker="o", label="Classical SVM")
plt.plot(train_sizes, quantum_metrics["accuracy"], marker="s", label="Quantum SVM")

plt.xlabel("Training Set Size")
plt.ylabel("Accuracy")
plt.title("SVM Accuracy vs Training Size")
plt.legend()
plt.grid(True)
plt.show()

results = pd.DataFrame({
    "Model": ["Classical SVM", "Quantum SVM"],
    "Final Accuracy": [
        classical_metrics["accuracy"][-1],
        quantum_metrics["accuracy"][-1]
    ]
})

print(results)