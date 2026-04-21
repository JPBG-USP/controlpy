import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from controlpy.models.simple import MassSpringDamper
from controlpy.mpc import MPC
from controlpy.vizualization import animate_mass_spring_damper

# Sim configuration
dt = 0.005 # s
sim_duration = 2.0 # s

# Model
model = MassSpringDamper(1.0, 10.0, 0.5)
x = np.array([[0.0], [0.0]])

# MPC
horizon = 20 
x_ref = np.array([[0.75], [0.0]])
X_ref = np.tile(x_ref, (1, horizon))  # (2, N)
U_init = np.zeros((1, horizon))

Q = np.array([
    [5e3, 0.0],
    [0.0, 10.0]
])
R = np.array([[0.1]])

control = MPC(Q, R, model, dt)

# Simulation
N = int(sim_duration/dt)
X = np.zeros((2, N))
U = np.zeros((1, N))

for iter in tqdm(range(N)):
    u, _ = control.action(x, X_ref, U_init)

    X[:, iter:iter+1] = x
    U[:, iter:iter+1] = u

    x = model.step(x, u, dt)

# tempo
N = X.shape[1]
t = np.arange(N) * dt

fig, axs = plt.subplots(2, 1, sharex=True)

# 📈 Estados (posição e velocidade)
axs[0].plot(t, X[0, :], label="posição")
axs[0].plot(t, X[1, :], label="velocidade")
axs[0].set_ylabel("Estados")
axs[0].legend()
axs[0].grid()
axs[0].axhline(y=x_ref[0, 0], linestyle='--', label='referência posição')

# 📉 Controle
axs[1].plot(t, U[0, :], label="controle (u)")
axs[1].set_ylabel("Controle")
axs[1].set_xlabel("Tempo [s]")
axs[1].legend()
axs[1].grid()

# Animação do sistema
ani = animate_mass_spring_damper(t, X[0, :])

plt.show()