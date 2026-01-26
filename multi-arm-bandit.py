import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import time

from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.circuit.library import RealAmplitudes
from qiskit.quantum_info import SparsePauliOp
from qiskit.primitives import StatevectorEstimator
from qiskit_machine_learning.neural_networks import EstimatorQNN


N_ARMS = 3
TIME_STEPS = 300

ARM_PROBS = [0.2, 0.5, 0.8]

def pull_arm(arm):
    return 1 if np.random.rand() < ARM_PROBS[arm] else 0


metrics_classical = {
    "progress": [],
    "performance": [],
    "actions": [],
    "rewards": [],
    "cumulative_regret": []
}

best_arm_prob = float(np.max(ARM_PROBS))
Q = np.zeros(N_ARMS)
epsilon = 0.1
alpha = 0.1
cumulative_reward = 0
cumulative_regret = 0.0

for t in range(TIME_STEPS):
    if np.random.rand() < epsilon:
        action = np.random.randint(N_ARMS)
    else:
        action = np.argmax(Q)

    reward = pull_arm(action)
    Q[action] += alpha * (reward - Q[action])

    cumulative_reward += reward
    cumulative_regret += best_arm_prob - ARM_PROBS[action]

    metrics_classical["progress"].append(t)
    metrics_classical["performance"].append(cumulative_reward)
    metrics_classical["actions"].append(action)
    metrics_classical["rewards"].append(reward)
    metrics_classical["cumulative_regret"].append(cumulative_regret)


metrics_quantum = {
    "progress": [],
    "performance": [],
    "actions": [],
    "rewards": [],
    "cumulative_regret": [],
    "circuit_exec_time_s": []
}

N_QUBITS = 3
inputs = ParameterVector("input", N_QUBITS)

qc = QuantumCircuit(N_QUBITS)
for i in range(N_QUBITS):
    qc.ry(inputs[i], i)

ansatz = RealAmplitudes(N_QUBITS, reps=2)
qc.compose(ansatz, inplace=True)

observables = [
    SparsePauliOp.from_list(
        [("Z" + "I" * i + "I" * (N_QUBITS - i - 1), 1)]
    )
    for i in range(N_QUBITS)
]

estimator = StatevectorEstimator()

qnns = [
    EstimatorQNN(
        circuit=qc,
        observables=obs,
        input_params=inputs,
        weight_params=ansatz.parameters,
        estimator=estimator
    )
    for obs in observables
]

weights = np.random.randn(len(ansatz.parameters))
learning_rate = 0.1
cumulative_reward = 0
cumulative_regret = 0.0

for t in range(TIME_STEPS):
    state = np.random.rand(N_QUBITS)

    t0 = time.perf_counter()
    logits = np.array([qnn.forward(state, weights)[0][0] for qnn in qnns])
    t1 = time.perf_counter()
    metrics_quantum["circuit_exec_time_s"].append(t1 - t0)

    exp_logits = np.exp(logits - np.max(logits))
    probs = exp_logits / np.sum(exp_logits)

    action = np.random.choice(N_ARMS, p=probs)
    reward = pull_arm(action)

    if reward > 0:
        weights += learning_rate * np.random.randn(len(weights)) * 0.01

    cumulative_reward += reward
    cumulative_regret += best_arm_prob - ARM_PROBS[action]

    metrics_quantum["progress"].append(t)
    metrics_quantum["performance"].append(cumulative_reward)
    metrics_quantum["actions"].append(action)
    metrics_quantum["rewards"].append(reward)
    metrics_quantum["cumulative_regret"].append(cumulative_regret)


plt.figure(figsize=(8, 5))
plt.plot(metrics_classical["progress"], metrics_classical["performance"], label="Classical ε-Greedy")
plt.plot(metrics_quantum["progress"], metrics_quantum["performance"], label="Quantum Policy")
plt.xlabel("Time Step")
plt.ylabel("Cumulative Reward")
plt.title("Classical vs Quantum Bandit Performance")
plt.legend()
plt.grid(True)
plt.show()


def cumulative_action_probs(actions, n_arms):
    actions = np.asarray(actions, dtype=int)
    T = len(actions)
    mat = np.zeros((n_arms, T))
    counts = np.zeros(n_arms)
    for t, a in enumerate(actions):
        counts[a] += 1
        mat[:, t] = counts / (t + 1)
    return mat

mat_classical = cumulative_action_probs(metrics_classical["actions"], N_ARMS)
mat_quantum = cumulative_action_probs(metrics_quantum["actions"], N_ARMS)

plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.imshow(mat_classical, aspect="auto", origin="lower")
plt.title("Classical ε-Greedy")
plt.xlabel("Time Step")
plt.ylabel("Arm")
plt.colorbar()

plt.subplot(1, 2, 2)
plt.imshow(mat_quantum, aspect="auto", origin="lower")
plt.title("Quantum Policy")
plt.xlabel("Time Step")
plt.ylabel("Arm")
plt.colorbar()

plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 5))
plt.plot(metrics_classical["progress"], metrics_classical["cumulative_regret"], label="Classical")
plt.plot(metrics_quantum["progress"], metrics_quantum["cumulative_regret"], label="Quantum")
plt.xlabel("Time Step")
plt.ylabel("Cumulative Regret")
plt.title("Cumulative Regret")
plt.legend()
plt.grid(True)
plt.show()

times = np.array(metrics_quantum["circuit_exec_time_s"])
smooth = pd.Series(times).rolling(window=10, min_periods=1).mean()

plt.figure(figsize=(8, 5))
plt.plot(times, label="Exec time per step")
plt.plot(smooth, label="10-step moving avg")
plt.xlabel("Time Step")
plt.ylabel("Seconds")
plt.title("Quantum Circuit Execution Time")
plt.legend()
plt.grid(True)
plt.show()

results = pd.DataFrame({
    "Model": ["Classical Bandit", "Quantum Bandit"],
    "Total Reward": [
        metrics_classical["performance"][-1],
        metrics_quantum["performance"][-1]
    ],
    "Average Reward / Step": [
        metrics_classical["performance"][-1] / TIME_STEPS,
        metrics_quantum["performance"][-1] / TIME_STEPS
    ]
})

print(results)
