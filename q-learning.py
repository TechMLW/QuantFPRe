import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.circuit.library import real_amplitudes
# from qiskit.primitives.gradients import ParamShiftEstimatorGradient
from qiskit_machine_learning.neural_networks import EstimatorQNN
from qiskit.primitives import StatevectorEstimator
from qiskit.quantum_info import SparsePauliOp

N_STATES = 5
N_ACTIONS = 2
EPISODES = 200
STEPS_PER_EPISODE = 20
GAMMA = 0.95
ALPHA = 0.1

def env_step(state, action):
    reward_probs = [0.4, 0.6]
    reward = 1 if np.random.rand() < reward_probs[action] else 0
    next_state = np.random.randint(N_STATES)
    return next_state, reward

metrics_classical = {
    "progress": [],
    "performance": [],
    "loss": []
}

metrics_quantum = {
    "progress": [],
    "performance": [],
    "loss": []
}

Q = np.zeros((N_STATES, N_ACTIONS))

for episode in range(EPISODES):
    state = np.random.randint(N_STATES)
    total_reward = 0
    episode_losses = []

    for step in range(STEPS_PER_EPISODE):
        action = np.argmax(Q[state])
        next_state, reward = env_step(state, action)

        td_target = reward + GAMMA * np.max(Q[next_state])
        td_error = td_target - Q[state, action]
        step_loss = td_error ** 2
        episode_losses.append(step_loss)

        Q[state, action] += ALPHA * td_error

        total_reward += reward
        state = next_state

    metrics_classical["progress"].append(episode)
    metrics_classical["performance"].append(total_reward)
    metrics_classical["loss"].append(float(np.mean(episode_losses)))

N_QUBITS = 3

inputs = ParameterVector('input', N_QUBITS)

qc = QuantumCircuit(N_QUBITS)

for i in range(N_QUBITS):
    qc.ry(inputs[i], i)

ansatz = real_amplitudes(N_QUBITS, reps=2)
qc.compose(ansatz, inplace=True)

observable = SparsePauliOp.from_list([("Z" + "I" * (N_QUBITS - 1), 1)])

estimator = StatevectorEstimator()
# gradient = ParamShiftEstimatorGradient(estimator)

qnn = EstimatorQNN(
    circuit=qc,
    observables=observable,
    input_params=inputs,
    weight_params=ansatz.parameters,
    estimator=estimator,
    # gradient=gradient
)

weights = np.random.randn(len(ansatz.parameters))
learning_rate = 0.1

for episode in range(EPISODES):
    total_reward = 0
    episode_losses = []

    for step in range(STEPS_PER_EPISODE):
        state = np.random.rand(N_QUBITS)
        reward = 1.0 if np.random.rand() < 0.6 else 0.0

        # Forward only (no backward)
        q_value = qnn.forward(state, weights)[0]

        loss = (q_value - reward) ** 2
        episode_losses.append(loss)

        # Dummy update to avoid crash (random small step)
        weights += learning_rate * np.random.randn(len(weights)) * 0.01

        total_reward += reward


    metrics_quantum["progress"].append(episode)
    metrics_quantum["performance"].append(total_reward)
    metrics_quantum["loss"].append(float(np.mean(episode_losses)))

plt.figure(figsize=(8, 5))

plt.plot(
    metrics_classical["progress"],
    metrics_classical["performance"],
    label="Classical Q-Learning"
)

plt.plot(
    metrics_quantum["progress"],
    metrics_quantum["performance"],
    label="Quantum Q-Learning"
)

plt.xlabel("Episode")
plt.ylabel("Total Reward")
plt.title("Q-learning Total Reward vs Episodes")
plt.legend()
plt.grid(True)
plt.show()

plt.figure(figsize=(8, 5))

plt.plot(
    metrics_classical["progress"],
    metrics_classical["loss"],
    label="Classical Q-Learning (TD Error^2)"
)

plt.plot(
    metrics_quantum["progress"],
    metrics_quantum["loss"],
    label="Quantum Q-Learning (MSE)"
)

plt.xlabel("Episode")
plt.ylabel("Loss")
plt.title("Q-learning Loss vs Episodes")
plt.legend()
plt.grid(True)
plt.show()

results = pd.DataFrame({
    "Model": ["Classical Q-Learning", "Quantum Q-Learning"],
    "Average Episode Reward": [
        np.mean(metrics_classical["performance"]),
        np.mean(metrics_quantum["performance"])
    ],
    "Final Episode Reward": [
        metrics_classical["performance"][-1],
        metrics_quantum["performance"][-1]
    ]
})

print(results)