import numpy as np
from abc import abstractmethod

class BaseModel:
    def __init__(self):
        pass

    @abstractmethod
    def step(self, x, u, dt):
        raise NotImplementedError