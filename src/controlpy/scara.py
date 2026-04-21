import numpy as np
from tqdm import tqdm
from controlpy.mpc.control import MPC
from controlpy.models.puma560 import Puma560Model
import matplotlib.pyplot as plt


# Sim configuration
dt = 0.005
sim_duration = 2.0

# Model
model = Puma560Model()
x = np.zeros((12, 1))

# MPC
horizon = 10
X_ref = np.ones((12,horizon))
X_ref[6:, :] = np.zeros((6, horizon)) # Zeros vel
U_init = np.zeros((6,horizon))

# MATRIZ COMPLETA
# Q = np.array([
#     [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
#     [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
#     [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
#     [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
#     [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
#     [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
#     [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
#     [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
#     [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
#     [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
#     [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
#     [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
# ])

# Versão só com a posição
Q = np.block([
    [4e3*np.eye(6), np.zeros((6,6))],
    [np.zeros((6,6)), np.zeros((6,6))]
])

Q = np.diag([6e3, 6e3, 6e3, 4e3, 4e3, 4e3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

# COMPLETA
# R = np.array([
#     [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
#     [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
#     [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
#     [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
#     [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
#     [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
# ])

# Só diagonal
R = 0.01 * np.eye(6)

control = MPC(Q, R, model, dt)

# Simulation
N = int(sim_duration/dt)
X = np.zeros((12, N))
U = np.zeros((6, N))

for iter in tqdm(range(N)):
    u, U_opt = control.action(x, X_ref, U_init)

    X[:, iter:iter+1] = x
    U[:, iter:iter+1] = u

    x = model.step(x, u, dt)
    U_init = np.hstack([U_opt[:,1:], U_opt[:,-1:]])

#Plot
t = np.arange(N) * dt

fig, axs = plt.subplots(3, 2, sharex=True, figsize=(10, 8))
axs = axs.flatten()

for i in range(6):
    axs[i].plot(t, X[i, :], label=f"q{i+1}")
    axs[i].axhline(y=X_ref[i, 0], linestyle='--', label="ref")

    axs[i].set_title(f"Joint {i+1}")
    axs[i].grid()
    axs[i].legend()

axs[-1].set_xlabel("Tempo [s]")

plt.tight_layout()
plt.show()

import roboticstoolbox as rtb
import time

robot = rtb.models.DH.Puma560()


robot.plot(X[:6, :].T, dt=dt)