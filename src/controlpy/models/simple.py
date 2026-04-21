import numpy as np
from controlpy.models.base import BaseModel

class MassSpringDamper(BaseModel):
    def __init__(self, mass, stiffness, damping):
        super().__init__()
        
        self.m = mass
        self.k = stiffness
        self.b = damping

    def step(self, x, u, dt):
        Ad = np.array([
            [1, dt],
            [-self.k/self.m * dt, 1 - (self.b/self.m)*dt]
        ])

        Bd = np.array([
            [0.0],
            [dt/self.m]
        ])

        xk = Ad @ x + Bd @ u

        return xk