import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import time

from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.circuit.library import RealAmplitudes
from qiskit_machine_learning.neural_networks import EstimatorQNN
from qiskit.primitives import Estimator
from qiskit.quantum_info import SparsePauliOp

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

metrics_quantum = {
    "progress": [],
    "performance": [],
    "actions": [],
    "rewards": [],
    "cumulative_regret": [],
    "circuit_exec_time_s": []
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

    instant_regret = best_arm_prob - ARM_PROBS[action]
    cumulative_regret += instant_regret

    metrics_classical["progress"].append(t)
    metrics_classical["performance"].append(cumulative_reward)
    metrics_classical["actions"].append(action)
    metrics_classical["rewards"].append(reward)
    metrics_classical["cumulative_regret"].append(cumulative_regret)

N_QUBITS = 3

inputs = ParameterVector('input', N_QUBITS)

qc = QuantumCircuit(N_QUBITS)

for i in range(N_QUBITS):
    qc.ry(inputs[i], i)

ansatz = RealAmplitudes(N_QUBITS, reps=2)
qc.compose(ansatz, inplace=True)

observables = [SparsePauliOp.from_list([("Z" + "I" * i + "I" * (N_QUBITS - i - 1), 1)]) for i in range(N_QUBITS)]

estimator = Estimator()

qnns = [EstimatorQNN(
    circuit=qc,
    observables=obs,
    input_params=inputs,
    weight_params=ansatz.parameters,
    estimator=estimator
) for obs in observables]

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

    loss_value = -np.log(probs[action] + 1e-10) * reward

    if reward > 0:
        param_gradients = qnns[action].backward(state, weights)[0][0]
        gradient = -reward / (probs[action] + 1e-10) * param_gradients
        weights -= learning_rate * gradient

    cumulative_reward += reward

    instant_regret = best_arm_prob - ARM_PROBS[action]
    cumulative_regret += instant_regret

    metrics_quantum["progress"].append(t)
    metrics_quantum["performance"].append(cumulative_reward)
    metrics_quantum["actions"].append(action)
    metrics_quantum["rewards"].append(reward)
    metrics_quantum["cumulative_regret"].append(cumulative_regret)

plt.figure(figsize=(8, 5))

plt.plot(
    metrics_classical["progress"],
    metrics_classical["performance"],
    label="Classical ε-Greedy Bandit"
)

plt.plot(
    metrics_quantum["progress"],
    metrics_quantum["performance"],
    label="Quantum Policy Bandit"
)

plt.xlabel("Time Step")
plt.ylabel("Cumulative Reward")
plt.title("Classical vs Quantum Multi-Armed Bandit Performance")
plt.legend()
plt.grid(True)
plt.show()

def cumulative_action_probs(actions, n_arms):
    actions = np.asarray(actions, dtype=int)
    T = len(actions)
    mat = np.zeros((n_arms, T))
    counts = np.zeros(n_arms, dtype=float)
    for t, a in enumerate(actions):
        counts[a] += 1.0
        mat[:, t] = counts / (t + 1)
    return mat

mat_classical = cumulative_action_probs(metrics_classical["actions"], N_ARMS)
mat_quantum = cumulative_action_probs(metrics_quantum["actions"], N_ARMS)

plt.figure(figsize=(12, 4))

ax1 = plt.subplot(1, 2, 1)
im1 = ax1.imshow(mat_classical, aspect="auto", origin="lower")
ax1.set_title("Classical ε-Greedy")
ax1.set_xlabel("Time Step")
ax1.set_ylabel("Arm")
plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)

ax2 = plt.subplot(1, 2, 2)
im2 = ax2.imshow(mat_quantum, aspect="auto", origin="lower")
ax2.set_title("Quantum Policy")
ax2.set_xlabel("Time Step")
ax2.set_ylabel("Arm")
plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)

plt.suptitle("Bandit Action Probabilities Heatmap (Cumulative)")
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 5))

plt.plot(
    metrics_classical["progress"],
    metrics_classical["cumulative_regret"],
    label="Classical ε-Greedy"
)

plt.plot(
    metrics_quantum["progress"],
    metrics_quantum["cumulative_regret"],
    label="Quantum Policy"
)

plt.xlabel("Time Step")
plt.ylabel("Cumulative Regret")
plt.title("Bandit Cumulative Regret")
plt.legend()
plt.grid(True)
plt.show()

times = np.array(metrics_quantum["circuit_exec_time_s"], dtype=float)
steps = np.arange(len(times))

window = 10
if len(times) >= window:
    smooth = pd.Series(times).rolling(window=window, min_periods=1).mean().to_numpy()
else:
    smooth = times

plt.figure(figsize=(8, 5))
plt.plot(steps, times, label="Per-step exec time (s)")
plt.plot(steps, smooth, label=f"{window}-step moving avg (s)")

plt.xlabel("Time Step")
plt.ylabel("Execution Time (seconds)")
plt.title("Quantum Circuit Execution Time vs Time Step")
plt.legend()
plt.grid(True)
plt.show()

results = pd.DataFrame({
    "Model": ["Classical Bandit", "Quantum Bandit"],
    "Total Reward": [
        metrics_classical["performance"][-1],
        metrics_quantum["performance"][-1]
    ],
    "Average Reward per Step": [
        metrics_classical["performance"][-1] / TIME_STEPS,
        metrics_quantum["performance"][-1] / TIME_STEPS
    ]
})

print(results)