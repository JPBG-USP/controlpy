import numpy as np
from scipy.optimize import minimize
from controlpy.models.base import BaseModel

class MPC:
    def __init__(self, Q: np.ndarray, R: np.ndarray, model: BaseModel, dt: float):
        self._check_matrix(Q, "Q")
        self._check_matrix(Q, "R")

        self.Q = Q
        self.R = R
        self.model = model
        self.dt = dt


    @staticmethod
    def _check_matrix(M: np.ndarray, name: str):
        if M.ndim != 2:
            raise ValueError(f"{name} must be 2D")
        
        if M.shape[0] != M.shape[1]:
            raise ValueError(f"{name} must be square")
        
        if not np.allclose(M, M.T):
            raise ValueError(f"{name} must be symmetric")

        eigvals = np.linalg.eigvals(M)
        if np.any(eigvals < 0):
            raise ValueError(f"{name} must be positive semi-definite")


    def cost(self, x: np.ndarray, X_ref: np.ndarray, U: np.ndarray) -> float:
        N = U.shape[1]
        x = x.copy()

        total_cost = 0.0
        for i in range(N):
            u = U[:, i:i+1]
            x_ref = X_ref[:, i:i+1] 

            total_cost += (x - x_ref).T @ self.Q @ (x - x_ref) + u.T @ self.R @ u
            x = self.model.step(x, u, self.dt)

        return total_cost.item()
    

    def action(self, x0: np.ndarray, X_ref: np.ndarray, U_init: np.ndarray):

        m, N = U_init.shape

        def objective(U_flat):
            U = U_flat.reshape(m, N)
            return self.cost(x0, X_ref, U)

        res = minimize(
            objective,
            x0=U_init.flatten(),
            method='SLSQP',
            options={"maxiter": 20, 'ftol': 1e-2}
        )

        U_opt = res.x.reshape(m, N)

        u0 = U_opt[:, 0:1]

        return u0, U_opt