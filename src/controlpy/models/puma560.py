import numpy as np
import roboticstoolbox as rtb
from controlpy.models.base import BaseModel


class Puma560Model(BaseModel):
    def __init__(self):
        super().__init__()
        self.robot = rtb.models.DH.Puma560()

        self.n = 6  # DOF
        self.state_dim = 12
        self.input_dim = 6

    def f(self, x, u):
        q = x[:6]
        qd = x[6:]

        tau = u.flatten()

        qdd = self.robot.accel(q, qd, tau)

        xdot = np.concatenate([qd, qdd])

        return xdot

    def step(self, x, u, dt):
        x = x.flatten()

        xdot = self.f(x, u)

        x_next = x + dt * xdot  

        return x_next.reshape(-1, 1)
